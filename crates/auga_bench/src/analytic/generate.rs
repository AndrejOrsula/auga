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
    /// [`AnalyticError::Invalid`] on non-finite bounds, an unrepresentable
    /// interval span, or `min > max`.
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
        if !(x_max - x_min).is_finite() || !(y_max - y_min).is_finite() {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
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
    let w = usize::try_from(intrinsics.width())
        .map_err(|_| AnalyticError::Invalid(auga_core::InvalidValue::AllocationFailed))?;
    let h = usize::try_from(intrinsics.height())
        .map_err(|_| AnalyticError::Invalid(auga_core::InvalidValue::AllocationFailed))?;
    let n = w.checked_mul(h).ok_or(AnalyticError::Invalid(
        auga_core::InvalidValue::AllocationFailed,
    ))?;
    let origin = view.transform_point([0.0, 0.0, 0.0]);
    let mut depth = reserve_exact(n)?;
    let mut valid = reserve_exact(n)?;
    let mut range_std_dev = reserve_exact(n)?;
    range_std_dev.resize(n, ctx.sigma.range_std_m);
    for v in 0..h {
        for u in 0..w {
            let dir_sensor = [
                (u as f64 + 0.5 - intrinsics.cx()) / intrinsics.fx(),
                (v as f64 + 0.5 - intrinsics.cy()) / intrinsics.fy(),
                1.0,
            ];
            let dir_world = view.transform_vector(dir_sensor);
            match scene
                .raycast(origin, dir_world)
                .and_then(|t| valid_depth_f32(t, max_range))
            {
                Some(depth_f32) => {
                    // `t` is metric z-depth because `dir_sensor.z == 1`.
                    // Keep the representability check paired with the mask:
                    // finite f64 values can overflow (or underflow) f32.
                    depth.push(depth_f32);
                    valid.push(true);
                }
                _ => {
                    depth.push(0.0);
                    valid.push(false);
                }
            }
        }
    }
    let range_std_dev = Buf::from_vec(range_std_dev);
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
        validity: ValidityMask::try_from_fn(n, |index| valid[index])?,
    })
}

fn valid_depth_f32(depth_m: f64, max_range: f64) -> Option<f32> {
    if !depth_m.is_finite() || depth_m <= 0.0 || depth_m > max_range {
        return None;
    }
    let depth_f32 = depth_m as f32;
    (depth_f32.is_finite() && depth_f32 > 0.0).then_some(depth_f32)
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
/// input or a sampled surface point is not representable in `f32`.
pub fn oriented_points(
    scene: &impl AnalyticScene,
    ctx: &EvidenceCtx,
    region: &SampleRegion,
    count: usize,
    seed: u64,
) -> Result<GeometryObs, AnalyticError> {
    let mut rng = SplitMix64::new(seed);
    let mut xyz = reserve_exact(count)?;
    let mut normals = reserve_exact(count)?;
    let mut position_covariance = reserve_exact(count)?;
    let mut normal_angular_std_dev = reserve_exact(count)?;
    position_covariance.resize(count, ctx.sigma.position_covariance()?);
    normal_angular_std_dev.resize(count, ctx.sigma.normal_angle_std_rad);
    for _ in 0..count {
        let (x, y) = region.sample(&mut rng);
        let (p, n) = scene.surface_point_and_normal(x, y);
        let point = [p[0] as f32, p[1] as f32, p[2] as f32];
        if !point.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite));
        }
        xyz.push(point);
        normals.push([n[0] as f32, n[1] as f32, n[2] as f32]);
    }
    let validity = ValidityMask::try_from_fn(count, |_| true)?;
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
                position_covariance: Buf::from_vec(position_covariance),
                normal_angular_std_dev: Buf::from_vec(normal_angular_std_dev),
                frame: ctx.frame,
            },
        },
        validity,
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
    let mut rays = reserve_exact(count)?;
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
    let mut confidence = reserve_exact(n)?;
    confidence.resize(n, ctx.sigma.ray_confidence);
    let validity = ValidityMask::try_from_fn(n, |_| true)?;
    Ok(GeometryObs {
        provider: ctx.provider,
        stamp: ctx.stamp,
        evidence: GeometryEvidence::FreeSpaceRays {
            rays: Buf::from_vec(rays),
            frame: FrameRef {
                instance: FrameInstance::World,
            },
            uncertainty: auga_core::RayUncertainty {
                confidence: Buf::from_vec(confidence),
                frame: ctx.frame,
            },
        },
        validity,
    })
}

fn reserve_exact<T>(count: usize) -> Result<Vec<T>, AnalyticError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| AnalyticError::Invalid(auga_core::InvalidValue::AllocationFailed))?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::{EvidenceCtx, SampleRegion, oriented_points, reserve_exact, valid_depth_f32};
    use crate::analytic::{AnalyticError, AnalyticScene, SigmaModel};
    use auga_core::{ProviderId, Timestamp};

    struct UnrepresentablePoint;

    impl AnalyticScene for UnrepresentablePoint {
        fn sdf(&self, _p: [f64; 3]) -> f64 {
            1.0
        }

        fn dem_height(&self, _x: f64, _y: f64) -> f64 {
            0.0
        }

        fn surface_point_and_normal(&self, _x: f64, _y: f64) -> ([f64; 3], [f64; 3]) {
            ([f64::from(f32::MAX) * 2.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        }

        fn raycast(&self, _origin: [f64; 3], _dir: [f64; 3]) -> Option<f64> {
            None
        }
    }

    #[test]
    fn oriented_points_reject_coordinates_that_overflow_f32() {
        let sigma = SigmaModel::truth().expect("truth sigma is valid");
        let ctx = EvidenceCtx {
            provider: ProviderId::new(1),
            stamp: Timestamp::from_nanos(0),
            frame: sigma.frame_uncertainty().expect("truth frame is valid"),
            sigma,
        };
        let region = SampleRegion::new(0.0, 0.0, 0.0, 0.0).expect("point region is valid");

        assert!(matches!(
            oriented_points(&UnrepresentablePoint, &ctx, &region, 1, 0),
            Err(AnalyticError::Invalid(auga_core::InvalidValue::NonFinite))
        ));
    }

    #[test]
    fn depth_conversion_rejects_nonrepresentable_measurements() {
        assert!(valid_depth_f32(1.0, 2.0).is_some());
        assert!(valid_depth_f32(f64::from(f32::MAX) * 2.0, f64::MAX).is_none());
        assert!(valid_depth_f32(f64::from(f32::MIN_POSITIVE) / 2.0, 1.0).is_some());
        assert!(valid_depth_f32(f64::from(f32::from_bits(1)) / 2.0, 1.0).is_none());
        assert!(valid_depth_f32(f64::INFINITY, f64::MAX).is_none());
    }

    #[test]
    fn sample_region_rejects_unrepresentable_spans() {
        assert!(SampleRegion::new(-f64::MAX, f64::MAX, 0.0, 1.0).is_err());
        assert!(SampleRegion::new(0.0, 1.0, -f64::MAX, f64::MAX).is_err());
    }

    #[test]
    fn sample_count_capacity_failure_is_returned() {
        assert!(matches!(
            reserve_exact::<u8>(usize::MAX),
            Err(super::AnalyticError::Invalid(
                auga_core::InvalidValue::AllocationFailed
            ))
        ));
    }

    #[test]
    fn depth_map_rejects_unallocatable_pixel_count_without_panicking() {
        use auga_core::{Intrinsics, Pose, PositiveFinite, Sensor, SourceId, World};

        let sigma = SigmaModel::truth().expect("truth sigma is valid");
        let ctx = EvidenceCtx {
            provider: ProviderId::new(1),
            stamp: Timestamp::from_nanos(0),
            frame: sigma.frame_uncertainty().expect("truth frame is valid"),
            sigma,
        };
        let intrinsics = Intrinsics::new(
            u32::MAX,
            u32::MAX,
            PositiveFinite::new(1.0).expect("positive focal length"),
            PositiveFinite::new(1.0).expect("positive focal length"),
            0.0,
            0.0,
        )
        .expect("dimensions are nonzero");
        let view = Pose::<Sensor, World>::identity(SourceId::new(1), ());

        let result = std::panic::catch_unwind(|| {
            super::depth_map(&UnrepresentablePoint, &ctx, &intrinsics, &view, 1.0)
        });
        assert!(matches!(
            result,
            Ok(Err(AnalyticError::Invalid(
                auga_core::InvalidValue::AllocationFailed
            )))
        ));
    }
}
