//! Conservative projection of tracked hulls into one calibrated scene image.
//!
//! Missing or invalid depth uses each uncertainty-inflated hull part's world
//! AABB, which can over-mask pixels but cannot omit the inflated part. Valid
//! depth uses primitive entry with outward-rounded error bounds, falling back
//! to the AABB when a boundary or arithmetic result is indeterminate or the
//! primitive variant has no exact intersection test; a ray
//! starting inside a primitive enters at zero. An AABB test whose own
//! arithmetic overflows masks the pixel. A row whose
//! camera or hull pose cannot be resolved is fully masked, and every failing
//! body is listed in the report.

use crate::detmath::norm3;
use auga_core::hull::{Hull, PlacedHull, Primitive};
use auga_core::seam::geometry::{FrameTransformUncertainty, ResolvedView};
use auga_core::seam::pose::{PoseBuffer, PoseError, SensorMount, sensor_pose_at};
use auga_core::{BodyId, Pose, Sensor, Timestamp, World};

/// A binary, row-major image mask and the pose-coverage failures encountered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HullImageMask {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major pixels, with `1` masked and `0` retained.
    pub pixels: Vec<u8>,
    /// Rows fully masked because pose coverage failed or part bounds were
    /// non-finite.
    pub uncovered_rows: Vec<UncoveredRow>,
}

/// A row conservatively masked because projection could not establish finite
/// bounds or pose coverage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncoveredRow {
    /// Image row, where zero is the top row.
    pub row: u32,
    /// Body whose pose or hull placement failed, or `None` for a row-time
    /// or camera-pose failure or non-finite bounds.
    pub body: Option<BodyId>,
    /// Instant used for the failed query.
    pub stamp: Timestamp,
    /// Refusal category; avoids formatting/allocation on failure paths.
    pub reason: UncoveredReason,
}

/// Typed reason for conservatively masking a complete row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UncoveredReason {
    /// The shutter model could not resolve the requested row time.
    RowTime,
    /// A tracked body has a history gap.
    PoseGap,
    /// A tracked body query exceeded its extrapolation bound.
    PoseExtrapolation,
    /// Required pose history was evicted.
    PoseEvicted,
    /// The body is absent from the pose buffer.
    PoseUnknownBody,
    /// Another pose refusal prevented projection.
    PoseOther,
    /// Non-finite part bounds required conservative full-row masking.
    NonFiniteBounds,
}

/// Renderer configuration/input error.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum HullImageRenderError {
    /// The resolved view has no calibrated camera intrinsics.
    #[error("resolved view has no camera intrinsics")]
    MissingIntrinsics,
    /// Dimensions overflow `usize` or cannot be represented as an image size.
    #[error("image dimensions are not representable")]
    InvalidDimensions,
    /// Optional depth image length differs from width × height.
    #[error("depth image length does not match image dimensions")]
    DepthDimensions,
    /// A required output buffer could not be reserved.
    #[error("could not reserve image mask storage")]
    ReservationFailed,
    /// A requested mask or report buffer could not be reserved.
    #[error("could not reserve report storage")]
    ReportReservationFailed,
    /// Camera mount belongs to a different source than the resolved view.
    #[error("camera mount source does not match resolved view source")]
    MountSourceMismatch,
}

/// Renders hulls into one scene image using per-row shutter times.
///
/// `view` supplies calibrated intrinsics, the declared shutter and the fixed
/// world-camera pose when `mount` is absent. `width` and `height` must match
/// those intrinsics. `hulls` are the tracked hull definitions; their own
/// placement inflation carries configured margin, hull error and hull pose σ.
/// Camera pose and calibration uncertainty add a per-part dilation using the
/// same `InflationPolicy::k_sigma()` as hull placement; this renderer adds no
/// `HullRender` sweep dilation. `poses` is queried anew for every row and hull. `depth_m` is an optional row-major camera-axis
/// depth image in metres, matching `DepthMap`; finite positive entries are
/// valid and other entries are treated as missing. `mount` composes a tracked body's pose with the calibrated camera
/// extrinsics at each row time.
///
/// Pixels are rays through pixel centres. Intersection uses the placed
/// parts' inflated world AABBs when depth is missing. With valid depth, exact
/// box, cylinder, capsule and sphere formulas decide occlusion with outward
/// error bounds; uncertain boundaries or numeric failure fall back to the AABB
/// (conservative over-masking). Depth is metric camera-axis z, so ray range
/// is converted to axial z. A valid depth masks only intersections strictly
/// in front of the measured surface; the margin is zero because this input
/// carries no per-pixel depth uncertainty. Invalid depth masks every hull intersection.
/// A failed placement masks the entire row and adds one row-specific report
/// per failing body. An AABB slab test whose arithmetic overflows masks the
/// pixel.
///
/// # Errors
///
/// Returns an error for missing intrinsics, mismatched dimensions/depth, a
/// source-mismatched mount, or output allocation failure.
pub fn render_hulls(
    view: &ResolvedView,
    width: u32,
    height: u32,
    hulls: &[Hull],
    poses: &PoseBuffer,
    depth_m: Option<&[f64]>,
    mount: Option<&SensorMount>,
) -> Result<HullImageMask, HullImageRenderError> {
    let intrinsics = view
        .intrinsics
        .as_ref()
        .ok_or(HullImageRenderError::MissingIntrinsics)?;
    if width == 0 || height == 0 || width != intrinsics.width() || height != intrinsics.height() {
        return Err(HullImageRenderError::InvalidDimensions);
    }
    if mount.is_some_and(|m| m.sensor != view.source) {
        return Err(HullImageRenderError::MountSourceMismatch);
    }
    let len = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or(HullImageRenderError::InvalidDimensions)?;
    if depth_m.is_some_and(|d| d.len() != len) {
        return Err(HullImageRenderError::DepthDimensions);
    }
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(len)
        .map_err(|_| HullImageRenderError::ReservationFailed)?;
    pixels.resize(len, 0_u8);
    let mut uncovered_rows = Vec::new();
    uncovered_rows
        .try_reserve_exact(
            usize::try_from(height).map_err(|_| HullImageRenderError::InvalidDimensions)?,
        )
        .map_err(|_| HullImageRenderError::ReportReservationFailed)?;

    for row in 0..height {
        let stamp = match view.row_time(row, height) {
            Ok(t) => t,
            Err(_error) => {
                fill_row(&mut pixels, width, row, 1);
                uncovered_rows
                    .try_reserve(1)
                    .map_err(|_| HullImageRenderError::ReservationFailed)?;
                uncovered_rows.push(UncoveredRow {
                    row,
                    body: None,
                    stamp: view.stamp,
                    reason: UncoveredReason::RowTime,
                });
                continue;
            }
        };
        let (camera_pose, camera_uncertainty) = match mount {
            Some(camera_mount) => {
                match sensor_pose_at(camera_mount, poses, stamp, view.uncertainty.stamp_std_dev) {
                    Ok(answer) => answer,
                    Err(error) => {
                        fill_row(&mut pixels, width, row, 1);
                        uncovered_rows
                            .try_reserve(1)
                            .map_err(|_| HullImageRenderError::ReservationFailed)?;
                        uncovered_rows.push(UncoveredRow {
                            row,
                            body: Some(camera_mount.body),
                            stamp,
                            reason: pose_reason(error),
                        });
                        continue;
                    }
                }
            }
            None => (view.view, view.uncertainty),
        };
        let mut placed = Vec::new();
        placed
            .try_reserve_exact(hulls.len())
            .map_err(|_| HullImageRenderError::ReservationFailed)?;
        // Every hull is placed so that each failing body is reported, not
        // only the first; one failure already masks the whole row.
        let mut any_failed = false;
        for hull in hulls {
            match hull.place_at(poses, stamp) {
                Ok(p) => placed.push((p, hull.inflation().k_sigma())),
                Err(error) => {
                    any_failed = true;
                    uncovered_rows
                        .try_reserve(1)
                        .map_err(|_| HullImageRenderError::ReservationFailed)?;
                    uncovered_rows.push(UncoveredRow {
                        row,
                        body: Some(hull.body()),
                        stamp,
                        reason: match error {
                            auga_core::hull::HullError::Pose(error) => pose_reason(error),
                            _ => UncoveredReason::PoseOther,
                        },
                    });
                }
            }
        }
        if any_failed {
            fill_row(&mut pixels, width, row, 1);
            continue;
        }
        if !project_row(
            &mut pixels,
            row,
            width,
            intrinsics.fx(),
            intrinsics.fy(),
            intrinsics.cx(),
            intrinsics.cy(),
            camera_pose,
            camera_sigmas(&camera_uncertainty),
            &placed,
            depth_m,
        )? {
            fill_row(&mut pixels, width, row, 1);
            uncovered_rows.push(UncoveredRow {
                row,
                body: None,
                stamp,
                reason: UncoveredReason::NonFiniteBounds,
            });
        }
    }
    Ok(HullImageMask {
        width,
        height,
        pixels,
        uncovered_rows,
    })
}

fn pose_reason(error: PoseError) -> UncoveredReason {
    match error {
        PoseError::Gap => UncoveredReason::PoseGap,
        PoseError::Extrapolation => UncoveredReason::PoseExtrapolation,
        PoseError::EvictedHistory => UncoveredReason::PoseEvicted,
        PoseError::UnknownBody(_) => UncoveredReason::PoseUnknownBody,
        _ => UncoveredReason::PoseOther,
    }
}

fn fill_row(pixels: &mut [u8], width: u32, row: u32, value: u8) {
    let Ok(width) = usize::try_from(width) else {
        return;
    };
    let Some(start) = usize::try_from(row).ok().and_then(|r| r.checked_mul(width)) else {
        return;
    };
    let Some(end) = start.checked_add(width) else {
        return;
    };
    if let Some(line) = pixels.get_mut(start..end) {
        line.fill(value);
    }
}

#[allow(clippy::too_many_arguments)]
fn project_row(
    pixels: &mut [u8],
    row: u32,
    width: u32,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    camera: Pose<Sensor, World>,
    camera_sigmas: [f64; 2],
    placed: &[(PlacedHull, f64)],
    depth_m: Option<&[f64]>,
) -> Result<bool, HullImageRenderError> {
    let origin = camera.translation();
    let mut parts = Vec::new();
    for (hull, k_sigma) in placed {
        parts
            .try_reserve(hull.parts().len())
            .map_err(|_| HullImageRenderError::ReservationFailed)?;
        for part in hull.parts() {
            let (mut min, mut max) = padded_bounds(part);
            let inflation = camera_inflation(origin, min, max, camera_sigmas, *k_sigma);
            if inflation != 0.0 {
                for axis in 0..3 {
                    min[axis] = (min[axis] - inflation).next_down();
                    max[axis] = (max[axis] + inflation).next_up();
                }
            }
            if !inflation.is_finite() || min.iter().chain(&max).any(|v| !v.is_finite()) {
                return Ok(false);
            }
            parts.push((part, min, max, inflation));
        }
    }
    for col in 0..width {
        let Ok(index) = usize::try_from(row)
            .ok()
            .and_then(|r| usize::try_from(width).ok().and_then(|w| r.checked_mul(w)))
            .and_then(|base| usize::try_from(col).ok().and_then(|c| base.checked_add(c)))
            .ok_or(())
        else {
            continue;
        };
        let x = (f64::from(col) + 0.5 - cx) / fx;
        let y = (f64::from(row) + 0.5 - cy) / fy;
        let norm = norm3(x, y, 1.0);
        if !norm.is_finite() || norm == 0.0 {
            if let Some(pixel) = pixels.get_mut(index) {
                *pixel = 1;
            }
            continue;
        }
        let ray = camera
            .rotation()
            .rotate_vector([x / norm, y / norm, 1.0 / norm]);
        let mut nearest_aabb = f64::INFINITY;
        let mut nearest_exact = f64::INFINITY;
        let mut exact_failed = false;
        let mut aabb_failed = false;
        for (part, min, max, inflation) in &parts {
            let distance = match ray_aabb(origin, ray, *min, *max) {
                Entry::Hit(distance) => distance,
                Entry::Miss => continue,
                Entry::Indeterminate => {
                    aabb_failed = true;
                    continue;
                }
            };
            nearest_aabb = nearest_aabb.min(distance);
            match ray_primitive(
                origin,
                ray,
                part.center(),
                part.rotation(),
                part.primitive(),
                *inflation,
            ) {
                Entry::Hit(distance) => nearest_exact = nearest_exact.min(distance),
                Entry::Miss => {}
                Entry::Indeterminate => exact_failed = true,
            }
        }
        let visible = aabb_failed
            || match depth_m.and_then(|d| d.get(index)).copied() {
                Some(depth) if depth.is_finite() && depth > 0.0 => {
                    let nearest = if exact_failed {
                        nearest_aabb
                    } else {
                        nearest_exact
                    };
                    // Both positive operations round down: rounding the axial
                    // conversion must not move an entry behind valid depth.
                    let axial = (nearest * (1.0 / norm).next_down()).next_down();
                    axial < depth
                }
                _ => nearest_aabb.is_finite(),
            };
        if visible && let Some(pixel) = pixels.get_mut(index) {
            *pixel = 1;
        }
    }
    Ok(true)
}

/// Covariance6::as_row_major supplies translation-first m²/rad² blocks,
/// not scalar sigmas or an eigenvalue bound. Each block's maximum absolute
/// maximum absolute row or column sum bounds its largest eigenvalue
/// (including correlated axes and the accepted symmetry tolerance).
/// Sum the pose and calibration standard-deviation bounds conservatively;
/// no independence between these two error sources is assumed. Covariance6
/// requires finite entries; neither matrix can be absent. Any arithmetic
/// overflow becomes unbounded and uses the existing NonFiniteBounds report.
fn camera_sigmas(uncertainty: &FrameTransformUncertainty) -> [f64; 2] {
    [0, 3].map(|offset| {
        [
            &uncertainty.pose_covariance,
            &uncertainty.calibration_covariance,
        ]
        .into_iter()
        .map(|covariance| {
            let rows = covariance.as_row_major();
            let row_bound = (offset..offset + 3)
                .map(|row| {
                    (offset..offset + 3)
                        .map(|column| rows[row * 6 + column].abs())
                        .fold(Interval::point(0.0), |sum, value| {
                            sum.add(Interval::point(value))
                        })
                        .hi
                })
                .fold(0.0_f64, f64::max);
            let column_bound = (offset..offset + 3)
                .map(|column| {
                    (offset..offset + 3)
                        .map(|row| rows[row * 6 + column].abs())
                        .fold(Interval::point(0.0), |sum, value| {
                            sum.add(Interval::point(value))
                        })
                        .hi
                })
                .fold(0.0_f64, f64::max);
            let variance = row_bound.max(column_bound);
            if variance == 0.0 {
                Interval::point(0.0)
            } else {
                Interval::point(variance).sqrt()
            }
        })
        .fold(Interval::point(0.0), Interval::add)
        .hi
    })
}

/// Let q be a point of the already hull-inflated part and C the nominal
/// camera centre. Inverting a camera perturbation maps q onto the nominal
/// ray at the SAME ray parameter, with displacement at most
/// |translation| + |(DeltaR-I)(q-C)| <= k*sigma_t + k*sigma_theta*|q-C|.
/// The small-angle relaxation |2 sin(theta/2)| <= theta is valid for all
/// angles. Rotation preserves the translation's norm, so there is no
/// translation/rotation cross term and no further terms are needed.
/// Thus delta = k*(sigma_t + sigma_theta*r_max) encloses every such nominal
/// ray point: outward AABB and primitive dilation give a mask superset.
/// Entry can only move nearer, including in the camera-z depth comparison.
///
/// r_max is the Euclidean norm of the farthest per-axis AABB offsets,
/// enclosed by interval arithmetic. Keep it factored as 4*scale*norm:
/// even finite AABBs can have an unrepresentable distance, while sigma*r_max
/// remains finite. Scale coordinates BEFORE subtraction and the norm BEFORE
/// squaring; multiply sigma before restoring scale.
fn camera_inflation(
    camera: [f64; 3],
    min: [f64; 3],
    max: [f64; 3],
    [sigma_t, sigma_theta]: [f64; 2],
    k: f64,
) -> f64 {
    if sigma_t == 0.0 && sigma_theta == 0.0 {
        return 0.0;
    }
    let rotational = if sigma_theta == 0.0 {
        Interval::point(0.0)
    } else {
        let quarter = Interval::point(0.25);
        let offsets = core::array::from_fn::<_, 3, _>(|axis| {
            let c = Interval::point(camera[axis]).mul(quarter);
            let lo = Interval::point(min[axis]).mul(quarter).sub(c);
            let hi = Interval::point(max[axis]).mul(quarter).sub(c);
            lo.lo
                .abs()
                .max(lo.hi.abs())
                .max(hi.lo.abs())
                .max(hi.hi.abs())
        });
        let scale = offsets.into_iter().fold(0.0_f64, f64::max);
        if scale == 0.0 {
            Interval::point(0.0)
        } else {
            let normalized = offsets.map(|v| Interval::point(v).div(Interval::point(scale)));
            let sum = normalized
                .into_iter()
                .fold(Interval::point(0.0), |s, v| s.add(v.square()));
            Interval {
                lo: sum.lo.max(0.0),
                hi: sum.hi,
            }
            .sqrt()
            .mul(Interval::point(sigma_theta))
            .mul(Interval::point(scale))
            .mul(Interval::point(4.0))
        }
    };
    Interval::point(sigma_t)
        .add(rotational)
        .mul(Interval::point(k))
        .hi
}

/// Expands rounded center ± support bounds by a forward-error envelope.
/// `Rotation::rotate_vector` uses nalgebra's unit-quaternion cross-product
/// form: per matrix entry, each output has 4 operations for the first cross
/// and scale, 3 for the second cross, then one multiply and two additions
/// (10 rounded operations total). Each three-term support sum uses 3
/// multiplies and 2 additions. The cylinder/capsule/sphere norm support
/// normal paths need at most 15 rounded operations. The scaled norm fallback
/// also evaluates the initial sum (6 operations), then 3 divides, 3 products,
/// 3 sum additions, sqrt and a scale multiply (17 total); cylinder support
/// adds 2 products and a sum (20 total). With rotation's 10 and center ± half's
/// one, the worst total is 31; doubling gives 62, and K=64 leaves margin.
/// For each rotation column j, its unit norm gives Σ_i |R_ij| ≥ 1; therefore
/// Σ_i half_i bounds Σ_j h_j |R_ij|'s accumulated contribution per axis.
/// Below the normal range each rounded operation adds at most 2^-1075
/// absolute error. The same doubled K=64 count needs <=64*2^-1074 even
/// allowing for the envelope arithmetic. Add 64*MIN_POSITIVE instead:
/// MIN_POSITIVE=2^52*2^-1074, so this dominates that sum with a 2^52 margin
/// and is itself exactly representable. Round the pad and final faces out.
fn padded_bounds(part: &auga_core::hull::PlacedPart) -> ([f64; 3], [f64; 3]) {
    let (min, max) = part.bounds_f64();
    let center = part.center();
    let half = core::array::from_fn::<_, 3, _>(|axis| max[axis] * 0.5 - min[axis] * 0.5);
    let mut padded_min = [0.0; 3];
    let mut padded_max = [0.0; 3];
    for axis in 0..3 {
        // Scale before summing so finite bounds near f64::MAX do not
        // overflow while forming the error envelope.
        let scale = 64.0 * f64::EPSILON;
        let pad = (scale * center[axis].abs()
            + half.iter().map(|extent| scale * extent).sum::<f64>()
            + 64.0 * f64::MIN_POSITIVE)
            .next_up();
        padded_min[axis] = (min[axis] - pad).next_down();
        padded_max[axis] = (max[axis] + pad).next_up();
    }
    (padded_min, padded_max)
}

/// Closed intervals carry the forward error of every operation, including
/// subnormal rounding. For +, -, *, / and sqrt, IEEE round-to-nearest lies
/// within one adjacent float of the exact result. Rounding BOTH endpoints
/// outward therefore encloses the real result; induction through the expression
/// encloses all accumulated errors, without a cancellation-sensitive relative
/// tolerance. Zero identities below are exact, including underflow. Overflow,
/// an invalid square root or a denominator containing zero yields ALL, which
/// can only produce Indeterminate, never a definite miss.
#[derive(Clone, Copy, Debug)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    const ALL: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };

    fn point(x: f64) -> Self {
        if x.is_finite() {
            Self { lo: x, hi: x }
        } else {
            Self::ALL
        }
    }

    fn rounded(lo: f64, hi: f64) -> Self {
        if lo.is_finite() && hi.is_finite() {
            Self {
                lo: lo.next_down(),
                hi: hi.next_up(),
            }
        } else {
            Self::ALL
        }
    }

    fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }
    fn zero(self) -> bool {
        self.lo == 0.0 && self.hi == 0.0
    }
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    fn add(self, rhs: Self) -> Self {
        if self.zero() {
            return rhs;
        }
        if rhs.zero() {
            return self;
        }
        Self::rounded(self.lo + rhs.lo, self.hi + rhs.hi)
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    fn mul(self, rhs: Self) -> Self {
        if self.zero() || rhs.zero() {
            return Self::point(0.0);
        }
        if !self.finite() || !rhs.finite() {
            return Self::ALL;
        }
        let products = [
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ];
        Self::rounded(
            products.into_iter().fold(f64::INFINITY, f64::min),
            products.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }

    fn div(self, rhs: Self) -> Self {
        if !rhs.finite() || (rhs.lo <= 0.0 && rhs.hi >= 0.0) {
            return Self::ALL;
        }
        self.mul(Self::rounded(1.0 / rhs.hi, 1.0 / rhs.lo))
    }

    fn square(self) -> Self {
        if !self.finite() {
            return Self::ALL;
        }
        let bound = self.mul(self);
        Self {
            lo: if self.lo <= 0.0 && self.hi >= 0.0 {
                0.0
            } else {
                bound.lo.max(0.0)
            },
            hi: bound.hi,
        }
    }

    fn sqrt(self) -> Self {
        if !self.finite() || self.lo < 0.0 {
            return Self::ALL;
        }
        let bound = Self::rounded(self.lo.sqrt(), self.hi.sqrt());
        Self {
            lo: bound.lo.max(0.0),
            hi: bound.hi,
        }
    }
}

fn dot(a: [Interval; 3], b: [Interval; 3]) -> Interval {
    a.into_iter()
        .zip(b)
        .fold(Interval::point(0.0), |sum, (x, y)| sum.add(x.mul(y)))
}

fn cross(a: [Interval; 3], b: [Interval; 3]) -> [Interval; 3] {
    let [ax, ay, az] = a;
    let [bx, by, bz] = b;
    [
        ay.mul(bz).sub(az.mul(by)),
        az.mul(bx).sub(ax.mul(bz)),
        ax.mul(by).sub(ay.mul(bx)),
    ]
}

/// Enclose the local transform rather than treating its rounded output as
/// exact. nalgebra 0.35.0 rotates v as v + w*t + q_xyz cross t, with
/// t=2*(q_xyz cross v). Every multiply/add/subtract is enclosed above (and
/// origin-center is enclosed before rotation). Dividing the correction by
/// |q|^2 also encloses the exact rotation represented by the stored quaternion;
/// including 1 in that denominator covers nalgebra's unit-quaternion formula
/// and its finite normalization residual. Thus direction need not be assumed
/// exactly unit length: the quadratic retains a=dot(d,d).
fn rotate_interval(rotation: auga_core::Rotation, v: [Interval; 3]) -> [Interval; 3] {
    let [w, x, y, z] = rotation.quaternion().map(Interval::point);
    let vector = [x, y, z];
    let t = cross(vector, v).map(|c| c.mul(Interval::point(2.0)));
    let second = cross(vector, t);
    let norm = w.square().add(dot(vector, vector));
    let norm = Interval {
        lo: norm.lo.min(1.0),
        hi: norm.hi.max(1.0),
    };
    core::array::from_fn(|axis| v[axis].add(t[axis].mul(w).add(second[axis]).div(norm)))
}

fn ray_primitive(
    origin: [f64; 3],
    direction: [f64; 3],
    center: [f64; 3],
    rotation: auga_core::Rotation,
    primitive: &Primitive,
    inflation: f64,
) -> Entry {
    let delta = core::array::from_fn(|axis| {
        Interval::point(origin[axis]).sub(Interval::point(center[axis]))
    });
    let o = rotate_interval(rotation.inverse(), delta);
    let d = rotate_interval(rotation.inverse(), direction.map(Interval::point));
    if !o.into_iter().chain(d).all(Interval::finite) {
        return Entry::Indeterminate;
    }
    // Each primitive is a superset of its Euclidean outward dilation:
    // boxes/cylinders grow flat extents; capsules only grow their radius.
    // Zero addition remains exact; nonzero dimensions round outward.
    let grow = |v| Interval::point(v).add(Interval::point(inflation)).hi;
    match primitive {
        Primitive::Sphere(s) => ray_sphere(o, d, grow(s.radius())),
        Primitive::Box(b) => ray_box(o, d, b.half_extents().map(grow)),
        Primitive::Cylinder(c) => ray_cylinder(o, d, grow(c.radius()), grow(c.half_height())),
        Primitive::Capsule(c) => {
            // A capsule is exactly the union of its cylinder and the TWO FULL
            // endpoint spheres. The inward hemispheres lie in that same union;
            // no rounded hemisphere/cap rejection is necessary.
            let mut best = ray_cylinder(o, d, grow(c.radius()), c.half_height());
            for z in [-c.half_height(), c.half_height()] {
                let shifted = [o[0], o[1], o[2].sub(Interval::point(z))];
                best = union_entry(best, ray_sphere(shifted, d, grow(c.radius())));
            }
            best
        }
        _ => Entry::Indeterminate,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Entry {
    Miss,
    Hit(f64),
    Indeterminate,
}

fn union_entry(a: Entry, b: Entry) -> Entry {
    match (a, b) {
        (Entry::Indeterminate, _) | (_, Entry::Indeterminate) => Entry::Indeterminate,
        (Entry::Hit(x), Entry::Hit(y)) => Entry::Hit(x.min(y)),
        (Entry::Hit(t), _) | (_, Entry::Hit(t)) => Entry::Hit(t),
        _ => Entry::Miss,
    }
}

/// A quadratic's roots enclose entry/exit of a*t^2+2*b*t+c <= 0.
/// Miss requires the ENTIRE discriminant enclosure to be negative. A
/// discriminant straddling zero is Indeterminate (the AABB fallback). Root
/// bounds also propagate sqrt/division error, so Hit never overstates entry.
fn quadratic(a: Interval, b: Interval, c: Interval) -> Result<(Interval, Interval), Entry> {
    if !a.finite() || !b.finite() || !c.finite() {
        return Err(Entry::Indeterminate);
    }
    if a.zero() {
        return if c.hi <= 0.0 {
            Ok((
                Interval::point(0.0),
                Interval {
                    lo: f64::INFINITY,
                    hi: f64::INFINITY,
                },
            ))
        } else if c.lo > 0.0 {
            Err(Entry::Miss)
        } else {
            Err(Entry::Indeterminate)
        };
    }
    if a.lo <= 0.0 {
        return Err(Entry::Indeterminate);
    }
    let q = b.square().sub(a.mul(c));
    if !q.finite() {
        return Err(Entry::Indeterminate);
    }
    if q.hi < 0.0 {
        return Err(Entry::Miss);
    }
    if q.lo <= 0.0 {
        return Err(Entry::Indeterminate);
    }
    let root = q.sqrt();
    let near = b.neg().sub(root).div(a);
    let far = b.neg().add(root).div(a);
    if !near.finite() || !far.finite() {
        return Err(Entry::Indeterminate);
    }
    Ok((near, far))
}

fn finish_entry(near: Interval, far: Interval) -> Entry {
    // Intersect with the forward half-ray. Only disjoint enclosing intervals
    // prove a miss; overlapping uncertainty at a slab edge stays Indeterminate.
    let lo = near.lo.max(0.0);
    let hi = near.hi.max(0.0);
    if far.hi < lo {
        Entry::Miss
    } else if far.lo < hi {
        Entry::Indeterminate
    } else {
        Entry::Hit(lo)
    }
}

fn ray_sphere(o: [Interval; 3], d: [Interval; 3], r: f64) -> Entry {
    let c = dot(o, o).sub(Interval::point(r).square());
    if c.finite() && c.hi <= 0.0 {
        return Entry::Hit(0.0);
    }
    match quadratic(dot(d, d), dot(o, d), c) {
        Ok((near, far)) => finish_entry(near, far),
        Err(entry) => entry,
    }
}

/// Slab errors include subtraction, division and local-transform uncertainty.
/// The interval overlap test bounds near-far directly, including almost
/// parallel rays; no fixed epsilon is divided by a tiny direction component.
fn clip_slab(
    o: Interval,
    d: Interval,
    lo: f64,
    hi: f64,
    near: &mut Interval,
    far: &mut Interval,
) -> Result<(), Entry> {
    if !o.finite() || !d.finite() || !lo.is_finite() || !hi.is_finite() {
        return Err(Entry::Indeterminate);
    }
    if d.zero() {
        if o.hi < lo || o.lo > hi {
            return Err(Entry::Miss);
        }
        return if o.lo >= lo && o.hi <= hi {
            Ok(())
        } else {
            Err(Entry::Indeterminate)
        };
    }
    if d.lo <= 0.0 && d.hi >= 0.0 {
        return Err(Entry::Indeterminate);
    }
    let a = Interval::point(lo).sub(o).div(d);
    let b = Interval::point(hi).sub(o).div(d);
    if !a.finite() || !b.finite() {
        return Err(Entry::Indeterminate);
    }
    let (a, b) = if d.lo > 0.0 { (a, b) } else { (b, a) };
    near.lo = near.lo.max(a.lo);
    near.hi = near.hi.max(a.hi);
    far.lo = far.lo.min(b.lo);
    far.hi = far.hi.min(b.hi);
    if far.hi < near.lo {
        Err(Entry::Miss)
    } else {
        Ok(())
    }
}

fn ray_box(o: [Interval; 3], d: [Interval; 3], h: [f64; 3]) -> Entry {
    let mut near = Interval::point(0.0);
    let mut far = Interval {
        lo: f64::INFINITY,
        hi: f64::INFINITY,
    };
    for ((o, d), h) in o.into_iter().zip(d).zip(h) {
        if let Err(entry) = clip_slab(o, d, -h, h, &mut near, &mut far) {
            return entry;
        }
    }
    finish_entry(near, far)
}

fn ray_cylinder(o: [Interval; 3], d: [Interval; 3], r: f64, h: f64) -> Entry {
    let c = o[0]
        .square()
        .add(o[1].square())
        .sub(Interval::point(r).square());
    if c.finite() && c.hi <= 0.0 && o[2].lo >= -h && o[2].hi <= h {
        return Entry::Hit(0.0);
    }
    let a = d[0].square().add(d[1].square());
    let b = o[0].mul(d[0]).add(o[1].mul(d[1]));
    let (mut near, mut far) = match quadratic(a, b, c) {
        Ok(range) => range,
        Err(entry) => return entry,
    };
    // Intersect the infinite radial cylinder with its z slab. This also
    // bounds cap/rim comparisons; no separately rounded |p_z|-h rejection.
    if let Err(entry) = clip_slab(o[2], d[2], -h, h, &mut near, &mut far) {
        return entry;
    }
    finish_entry(near, far)
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod conservative_bounds_tests {
    use super::*;
    use auga_core::hull::{BoxShape, GeometryProvenance, HullPart, InflationPolicy};
    use auga_core::{Body, BodyId, Duration, PoseSource, RigidBodySample, Rotation};

    #[test]
    fn exact_hits_in_rotated_slender_box_sweep_hit_the_padded_aabb() {
        let body = BodyId::new(91);
        let stamp = Timestamp::from_nanos(4_000_000);
        let mut poses = PoseBuffer::new().with_max_extrapolation(Duration::from_millis(1));
        poses
            .ingest(RigidBodySample {
                body,
                stamp,
                pose: Pose::<Body, World>::from_parts(
                    body,
                    (),
                    [0.0, 0.0, 4.0],
                    Rotation::identity(),
                )
                .unwrap(),
                mean_marker_error: 0.001,
            })
            .unwrap();

        for step in 1..64 {
            let rotation =
                Rotation::from_axis_angle([0.0, 1.0, 0.0], f64::from(step) * 0.047).unwrap();
            let hull = Hull::new(
                body,
                "bound sweep",
                vec![
                    HullPart::new(
                        "slender",
                        Primitive::Box(BoxShape::new([0.04, 0.4, 1.8]).unwrap()),
                        [0.0; 3],
                        rotation,
                        GeometryProvenance::Assumed,
                    )
                    .unwrap(),
                ],
                InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
            )
            .unwrap();
            let placed = hull.place_at(&poses, stamp).unwrap();
            let part = &placed.parts()[0];
            let (min, max) = padded_bounds(part);
            for local in [
                [-0.039, -0.39, -1.7],
                [-0.039, 0.0, -1.7],
                [0.0, 0.39, -1.7],
                [0.039, -0.39, 0.0],
                [0.039, 0.39, 0.0],
                [-0.039, 0.0, 1.7],
                [0.0, -0.39, 1.7],
                [0.039, 0.39, 1.7],
            ] {
                let offset = rotation.rotate_vector(local);
                let target = [offset[0], offset[1], 4.0 + offset[2]];
                let norm = norm3(target[0], target[1], target[2]);
                let ray = [target[0] / norm, target[1] / norm, target[2] / norm];
                if matches!(
                    ray_primitive(
                        [0.0; 3],
                        ray,
                        part.center(),
                        part.rotation(),
                        part.primitive(),
                        0.0
                    ),
                    Entry::Hit(_)
                ) {
                    assert!(matches!(ray_aabb([0.0; 3], ray, min, max), Entry::Hit(_)));
                }
            }
        }
    }
}

/// Slab test against an axis-aligned box. Any non-finite input or slab
/// distance is `Indeterminate`: an overflowed `(bound - origin) / direction`
/// no longer orders the slabs, so it can neither prove a miss nor place the
/// entry, and the caller masks the pixel.
fn ray_aabb(origin: [f64; 3], direction: [f64; 3], min: [f64; 3], max: [f64; 3]) -> Entry {
    let mut near = Interval::point(0.0);
    let mut far = Interval {
        lo: f64::INFINITY,
        hi: f64::INFINITY,
    };
    for (((o, d), lo), hi) in origin.into_iter().zip(direction).zip(min).zip(max) {
        if let Err(entry) = clip_slab(
            Interval::point(o),
            Interval::point(d),
            lo,
            hi,
            &mut near,
            &mut far,
        ) {
            return entry;
        }
    }
    finish_entry(near, far)
}

#[cfg(test)]
mod underflow_allowance_tests {
    use super::*;
    use auga_core::hull::{BoxShape, GeometryProvenance, HullPart, InflationPolicy};
    use auga_core::{Body, PoseSample, PositiveFinite, Rotation};

    #[test]
    fn subnormal_bounds_keep_an_absolute_rounding_allowance() {
        // PoseBuffer has micrometre sigma floors. Use the existing placement
        // low-level function directly to exercise subnormal inflated geometry.
        let body = BodyId::new(92);
        let hull = Hull::new(
            body,
            "tiny",
            vec![
                HullPart::new(
                    "tiny",
                    Primitive::Box(BoxShape::new([1.0e-310; 3]).unwrap()),
                    [0.0; 3],
                    Rotation::from_quaternion(0.3, 0.4, 0.5, 0.6).unwrap(),
                    GeometryProvenance::Assumed,
                )
                .unwrap(),
            ],
            InflationPolicy::new(0.0, 0.0, 1.0).unwrap(),
        )
        .unwrap();
        let placed = hull
            .place_with(&PoseSample {
                pose: Pose::<Body, World>::from_parts(body, (), [0.0; 3], Rotation::identity())
                    .unwrap(),
                sigma_t: PositiveFinite::new(1.0e-320).unwrap(),
                sigma_r: PositiveFinite::new(1.0e-320).unwrap(),
                interpolated: false,
            })
            .unwrap();
        let part = &placed.parts()[0];
        let (raw_min, raw_max) = part.bounds_f64();
        let (min, max) = padded_bounds(part);
        for axis in 0..3 {
            assert!(raw_max[axis].is_subnormal());
            assert!(
                max[axis] - raw_max[axis] >= 64.0 * f64::MIN_POSITIVE,
                "subnormal upper pad must retain its absolute allowance"
            );
            assert!(
                raw_min[axis] - min[axis] >= 64.0 * f64::MIN_POSITIVE,
                "subnormal lower pad must retain its absolute allowance"
            );
        }
        assert!(matches!(
            ray_aabb([0.0; 3], [0.0, 0.0, 1.0], min, max),
            Entry::Hit(0.0)
        ));
    }
}

#[cfg(test)]
mod camera_sigma_tests {
    use super::*;
    use auga_core::{Covariance6, PositiveFinite};

    #[test]
    fn camera_sigma_uses_larger_column_sum_for_admissible_asymmetry() {
        let mut rows = [0.0; 36];
        rows[0] = 1.0;
        rows[7] = 0.01;
        rows[14] = 0.01;
        // Each difference from the transposed entry is within Covariance6's
        // 1e-9 relative symmetry tolerance. The first column sum is larger
        // than every row sum in the translation block.
        rows[6] = 5.0e-10;
        rows[12] = 5.0e-10;
        let pose_covariance = Covariance6::from_row_major(rows).unwrap();
        let zero_covariance = Covariance6::from_row_major([0.0; 36]).unwrap();
        let uncertainty = FrameTransformUncertainty {
            pose_covariance,
            calibration_covariance: zero_covariance,
            stamp_std_dev: PositiveFinite::new(1.0).unwrap(),
        };

        assert!(camera_sigmas(&uncertainty)[0] > 1.0 + 1.0e-10);
    }
}
