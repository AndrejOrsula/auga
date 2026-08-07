//! Generators turning closed-form scenes into exact [`GeometryObs`]
//! evidence.
//!
//! Every emitted value is either a closed-form quantity of the scene or a
//! caller-stated parameter; the only randomness is *where* the truth is
//! sampled, drawn from a [`SplitMix64`] stream seeded by
//! the caller (derive seeds with [`auga_core::seed_for`]) — same seed, same
//! bytes, on every machine.
//!
//! # Camera convention (frozen for this module)
//!
//! The synthetic pinhole camera uses the standard optical frame: `+x`
//! right, `+y` down, `+z` forward along the optical axis; SI metres. Pixel
//! `(u, v)` is sampled at its centre `(u + ½, v + ½)`; its sensor-frame ray
//! direction is `((u + ½ − cx)/fx, (v + ½ − cy)/fy, 1)`, so the ray
//! parameter `t` of a hit **is** the metric z-depth, which is what the
//! depth buffer stores (row-major, `v` major).
//!
//! # Validity is stated, never defaulted
//!
//! Depth pixels whose ray misses the scene or hits beyond `max_range`
//! carry `0.0` in the buffer and `false` in the [`ValidityMask`]; every σ
//! slot is still filled (a [`PositiveFinite`](auga_core::PositiveFinite)
//! cannot encode "absent"), and consumers must consult the mask — exactly
//! the contract real providers live under.

use auga_core::{
    Buf, FrameInstance, FrameRef, FrameTransformUncertainty, GeometryEvidence, GeometryObs,
    Intrinsics, Pose, ProviderId, RaySegment, Sensor, Timestamp, ValidityMask, World,
};

use super::AnalyticError;
use super::rng::SplitMix64;
use super::scene::AnalyticScene;
use super::sigma::SigmaModel;

/// Shared provider, acquisition time, uncertainty model, and frame uncertainty.
///
/// `stamp` is supplied on the session timeline; generators read no clock.
#[derive(Debug, Clone)]
pub struct EvidenceCtx {
    /// The emitting provider's identity.
    pub provider: ProviderId,
    /// The synthetic acquisition instant.
    pub stamp: Timestamp,
    /// The σ model filling every uncertainty field.
    pub sigma: SigmaModel,
    /// The evidence-frame resolution uncertainty to carry.
    pub frame: FrameTransformUncertainty,
}

/// An axis-aligned horizontal sampling rectangle, `World`-frame metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleRegion {
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
}

impl SampleRegion {
    /// A rectangle `[x_min, x_max] × [y_min, y_max]`.
    ///
    /// # Errors
    ///
    /// [`AnalyticError::Invalid`] on non-finite bounds or `min > max`.
    pub fn new(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> Result<Self, AnalyticError> {
        if ![x_min, x_max, y_min, y_max].iter().all(|v| v.is_finite()) {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        if x_min > x_max || y_min > y_max {
            // Real cause: a reversed interval (min > max), as the `# Errors`
            // doc states. `InvalidValue` has no dedicated reversed-interval
            // variant and adding one to the public `#[non_exhaustive]` enum
            // would ripple across crates, so we reuse `LengthMismatch` as an
            // honest-enough "bounds don't agree" stand-in; the {0, 0} payload
            // is a placeholder, not a measured length.
            return Err(AnalyticError::Invalid(
                auga_core::InvalidValue::LengthMismatch {
                    expected: 0,
                    found: 0,
                },
            ));
        }
        Ok(Self {
            x_min,
            x_max,
            y_min,
            y_max,
        })
    }

    /// One uniform draw from the rectangle.
    fn sample(&self, rng: &mut SplitMix64) -> (f64, f64) {
        (
            rng.next_f64_in(self.x_min, self.x_max),
            rng.next_f64_in(self.y_min, self.y_max),
        )
    }
}

/// Render exact synthetic depth from `view` as [`GeometryEvidence::DepthMap`].
///
/// Depth is closed-form first-hit metric z-depth. Misses and hits beyond
/// `max_range` have zero filler with an invalid mask; the mask is authoritative.
pub fn depth_map(
    scene: &impl AnalyticScene,
    ctx: &EvidenceCtx,
    intrinsics: &Intrinsics,
    view: &Pose<Sensor, World>,
    max_range: f64,
) -> Result<GeometryObs, AnalyticError> {
    if !max_range.is_finite() || max_range <= 0.0 {
        return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonPositive));
    }
    let (w, h) = (intrinsics.width() as usize, intrinsics.height() as usize);
    let n = w * h;
    let origin = view.transform_point([0.0, 0.0, 0.0]);
    let mut depth = Vec::with_capacity(n);
    let mut valid = Vec::with_capacity(n);
    for v in 0..h {
        for u in 0..w {
            let dir_sensor = [
                (u as f64 + 0.5 - intrinsics.cx()) / intrinsics.fx(),
                (v as f64 + 0.5 - intrinsics.cy()) / intrinsics.fy(),
                1.0,
            ];
            let dir_world = view.transform_vector(dir_sensor);
            match scene.raycast(origin, dir_world) {
                Some(t) if t <= max_range => {
                    // `t` is metric z-depth because `dir_sensor.z == 1`.
                    depth.push(t as f32);
                    valid.push(true);
                }
                _ => {
                    depth.push(0.0);
                    valid.push(false);
                }
            }
        }
    }
    let range_std_dev = Buf::from_vec(vec![ctx.sigma.range_std_m; n]);
    Ok(GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::DepthMap {
            depth: Buf::from_vec(depth),
            intrinsics: *intrinsics,
            view: *view,
            uncertainty: auga_core::DepthUncertainty {
                range_std_dev,
                view: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&valid),
    })
}

/// Samples `count` exact surface points with their true free-side normals
/// and wraps them as [`GeometryEvidence::OrientedSurfacePoints`].
///
/// Sample *locations* `(x, y)` are drawn uniformly from `region` by a
/// [`SplitMix64`] stream at `seed`; the point and normal at each location
/// are closed-form. All points are on the surface by construction, so the
/// validity mask is explicitly all-true — a stated claim, not a default.
///
/// # Errors
///
/// [`AnalyticError::Invalid`] if a support-type constructor rejects its
/// input (not expected for any valid region).
pub fn oriented_points(
    scene: &impl AnalyticScene,
    ctx: &EvidenceCtx,
    region: &SampleRegion,
    count: usize,
    seed: u64,
) -> Result<GeometryObs, AnalyticError> {
    let mut rng = SplitMix64::new(seed);
    let mut xyz = Vec::with_capacity(count);
    let mut normals = Vec::with_capacity(count);
    for _ in 0..count {
        let (x, y) = region.sample(&mut rng);
        let (p, n) = scene.surface_point_and_normal(x, y);
        xyz.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        normals.push([n[0] as f32, n[1] as f32, n[2] as f32]);
    }
    let position_covariance = Buf::from_vec(vec![ctx.sigma.position_covariance()?; count]);
    let normal_angular_std_dev = Buf::from_vec(vec![ctx.sigma.normal_angle_std_rad; count]);
    Ok(GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::OrientedSurfacePoints {
            xyz: Buf::from_vec(xyz),
            normals: Buf::from_vec(normals),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: auga_core::OrientedPointUncertainty {
                position_covariance,
                normal_angular_std_dev,
                frame: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; count]),
    })
}

/// Emits `count` exact free-space ray segments from `origin` to first-hit
/// surface points and wraps them as [`GeometryEvidence::FreeSpaceRays`].
///
/// Each segment aims at a surface point sampled from `region` (same
/// seeding discipline as [`oriented_points`]) and ends at the ray's
/// **first** scene hit, so its interior is genuinely observed-free —
/// negative evidence that can never create a surface. Segments
/// whose direction is degenerate or that (numerically) fail to hit are
/// skipped deterministically.
///
/// # Errors
///
/// [`AnalyticError::ViewpointInsideSurface`] when `origin` is not in free
/// space (`sdf(origin) <= 0`) — rays from inside material would be a lie;
/// [`AnalyticError::Invalid`] if a support-type constructor rejects its
/// input.
pub fn free_space_rays(
    scene: &impl AnalyticScene,
    ctx: &EvidenceCtx,
    origin: [f64; 3],
    region: &SampleRegion,
    count: usize,
    seed: u64,
) -> Result<GeometryObs, AnalyticError> {
    if scene.sdf(origin) <= 0.0 {
        return Err(AnalyticError::ViewpointInsideSurface);
    }
    let mut rng = SplitMix64::new(seed);
    let mut rays = Vec::with_capacity(count);
    for _ in 0..count {
        let (x, y) = region.sample(&mut rng);
        let (target, _) = scene.surface_point_and_normal(x, y);
        let dir = [
            target[0] - origin[0],
            target[1] - origin[1],
            target[2] - origin[2],
        ];
        let Some(t) = scene.raycast(origin, dir) else {
            continue; // deterministic skip: aimed along the surface itself
        };
        let end = [
            origin[0] + t * dir[0],
            origin[1] + t * dir[1],
            origin[2] + t * dir[2],
        ];
        rays.push(RaySegment::new(
            [origin[0] as f32, origin[1] as f32, origin[2] as f32],
            [end[0] as f32, end[1] as f32, end[2] as f32],
        )?);
    }
    let n = rays.len();
    let confidence = Buf::from_vec(vec![ctx.sigma.ray_confidence; n]);
    Ok(GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::FreeSpaceRays {
            rays: Buf::from_vec(rays),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: auga_core::RayUncertainty {
                confidence,
                frame: ctx.frame,
            },
        },
        validity: ValidityMask::from_bools(&vec![true; n]),
    })
}
