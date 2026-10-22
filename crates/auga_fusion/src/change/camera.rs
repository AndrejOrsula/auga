//! The fixed camera station: lifting an image-space box to a world-space
//! [`Aabb`].
//!
//! # This is not a geometry measurement
//!
//! The lift answers "*where could the pixels that changed possibly be?*", not
//! "*where is the surface?*". It intersects the box's corner rays with a
//! configured **elevation band** — a pair of planes the terrain is known to
//! lie between — and returns the box that contains every such intersection.
//! Widening the band
//! only ever widens the hint.

use auga_core::map::Aabb;
use auga_core::{Intrinsics, Pose, Sensor, SourceId, World};

use super::ChangeError;
use super::regions::ImageBox;

/// Converts a lower bound to `f32`, rounding outwards when the cast rounded
/// above the source value. Non-finite casts remain unchanged for `Aabb::new`
/// to reject as before.
fn lower_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if !rounded.is_finite() || f64::from(rounded) <= value {
        rounded
    } else {
        rounded.next_down()
    }
}

/// Converts an upper bound to `f32`, rounding outwards when the cast rounded
/// below the source value. Non-finite casts remain unchanged for `Aabb::new`
/// to reject as before.
fn upper_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if !rounded.is_finite() || f64::from(rounded) >= value {
        rounded
    } else {
        rounded.next_up()
    }
}

/// The elevation slab the terrain is known to lie inside, in world metres.
///
/// A conservative operator-supplied bound (e.g. the arena's floor and its
/// highest possible spoil heap). It is **not** an elevation measurement: it
/// only bounds where a changed pixel's ray can have hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundBand {
    min_z: f64,
    max_z: f64,
}

impl GroundBand {
    /// Builds the band from its lower and upper world-`z` bounds, in metres.
    ///
    /// # Errors
    ///
    /// [`ChangeError::InvalidParams`] when either bound is non-finite or
    /// `min_z > max_z`.
    pub fn new(min_z: f64, max_z: f64) -> Result<Self, ChangeError> {
        if !min_z.is_finite() || !max_z.is_finite() {
            return Err(ChangeError::InvalidParams {
                what: "ground band bounds must be finite",
            });
        }
        if min_z > max_z {
            return Err(ChangeError::InvalidParams {
                what: "ground band min_z must not exceed max_z",
            });
        }
        Ok(Self { min_z, max_z })
    }

    /// The lower bound, metres.
    #[must_use]
    pub const fn min_z(&self) -> f64 {
        self.min_z
    }

    /// The upper bound, metres.
    #[must_use]
    pub const fn max_z(&self) -> f64 {
        self.max_z
    }
}

/// A fixed (non-moving) pinhole scene camera: intrinsics, the measured
/// `Sensor → World` pose, and the elevation band its rays are cut against.
///
/// The pose is a frame-tagged [`Pose<Sensor, World>`] — a bare `Isometry3`
/// never crosses this boundary. The optical convention is the one the
/// rest of the workspace uses: `+x` right, `+y` down, `+z` forward along the
/// optical axis.
#[derive(Debug, Clone, Copy)]
pub struct FixedCameraModel {
    intrinsics: Intrinsics,
    pose: Pose<Sensor, World>,
    band: GroundBand,
}

impl FixedCameraModel {
    /// Builds the model from the frozen pinhole
    /// [`Intrinsics`] currency, the measured `Sensor → World` pose and the
    /// elevation band. `Intrinsics` has already validated the dimensions,
    /// focal lengths and principal point, so this constructor is infallible
    /// today; it stays `Result` because the band/pose consistency checks a
    /// production detector needs belong here.
    ///
    /// # Errors
    ///
    /// [`ChangeError::InvalidParams`] is reserved for future consistency
    /// checks; no input currently rejects.
    pub fn new(
        intrinsics: Intrinsics,
        pose: Pose<Sensor, World>,
        band: GroundBand,
    ) -> Result<Self, ChangeError> {
        Ok(Self {
            intrinsics,
            pose,
            band,
        })
    }

    /// Image width the model expects, in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.intrinsics.width()
    }

    /// Image height the model expects, in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.intrinsics.height()
    }

    /// The sensor instance this station's pose is tagged with.
    #[must_use]
    pub fn source(&self) -> SourceId {
        match self.pose.from_instance() {
            auga_core::FrameInstance::Sensor(id) => id,
            // Unreachable for a `Pose<Sensor, _>`; the fallback keeps the
            // accessor total rather than panicking.
            _ => SourceId::new(0),
        }
    }

    /// The world point where the ray through pixel corner `(u, v)` crosses
    /// the plane `z = plane_z`. `None` when the ray is parallel to the plane
    /// or crosses it behind the camera.
    fn ray_plane_hit(&self, u: f64, v: f64, plane_z: f64) -> Option<[f64; 3]> {
        let dir_sensor = [
            (u - self.intrinsics.cx()) / self.intrinsics.fx(),
            (v - self.intrinsics.cy()) / self.intrinsics.fy(),
            1.0,
        ];
        let dir = self.pose.transform_vector(dir_sensor);
        let origin = self.pose.translation();
        let dz = dir.get(2).copied()?;
        if !dz.is_finite() || dz == 0.0 {
            return None;
        }
        let oz = origin.get(2).copied()?;
        let lambda = (plane_z - oz) / dz;
        if !lambda.is_finite() || lambda <= 0.0 {
            return None;
        }
        let mut out = [0.0_f64; 3];
        for axis in 0..3 {
            let o = origin.get(axis).copied()?;
            let d = dir.get(axis).copied()?;
            let value = o + lambda * d;
            if !value.is_finite() {
                return None;
            }
            *out.get_mut(axis)? = value;
        }
        Some(out)
    }

    /// Lifts an image box to the world box that contains every point its
    /// pixels could have imaged inside the elevation band.
    ///
    /// A pinhole maps straight lines to straight lines, so the image of the
    /// pixel rectangle on each bounding plane is a quadrilateral: the four
    /// **outer pixel corners** (not centres) on the two planes bound it
    /// exactly. `None` when the box leaves the image, or when any corner ray
    /// misses the band — the caller then degrades to
    /// [`ChangeMask::All`](auga_core::ChangeMask::All) rather than reporting
    /// a box it cannot justify.
    pub(super) fn lift(&self, region: ImageBox) -> Option<Aabb> {
        if region.max_u >= self.width() || region.max_v >= self.height() {
            return None;
        }
        // Outer corners of the pixel footprint: pixel (u, v) covers
        // [u, u+1) × [v, v+1) in continuous image coordinates.
        let u0 = f64::from(region.min_u);
        let v0 = f64::from(region.min_v);
        let u1 = f64::from(region.max_u) + 1.0;
        let v1 = f64::from(region.max_v) + 1.0;

        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &plane in &[self.band.min_z(), self.band.max_z()] {
            for &(u, v) in &[(u0, v0), (u1, v0), (u0, v1), (u1, v1)] {
                let p = self.ray_plane_hit(u, v, plane)?;
                for axis in 0..3 {
                    let value = p.get(axis).copied()?;
                    let l = lo.get_mut(axis)?;
                    *l = l.min(value);
                    let h = hi.get_mut(axis)?;
                    *h = h.max(value);
                }
            }
        }
        // The z extent is the band itself: the corner hits only reproduce the
        // two planes, and stating the band is the honest bound.
        let min = [
            lower_f32(*lo.first()?),
            lower_f32(*lo.get(1)?),
            lower_f32(self.band.min_z()),
        ];
        let max = [
            upper_f32(*hi.first()?),
            upper_f32(*hi.get(1)?),
            upper_f32(self.band.max_z()),
        ];
        Aabb::new(min, max).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{PositiveFinite, Rotation};

    fn intrinsics(w: u32, h: u32, f: f64) -> Intrinsics {
        Intrinsics::new(
            w,
            h,
            PositiveFinite::new(f).expect("fx"),
            PositiveFinite::new(f).expect("fy"),
            f64::from(w) / 2.0,
            f64::from(h) / 2.0,
        )
        .expect("intrinsics")
    }

    /// A nadir station 2 m up: optical `+z` must point at world `−z`, which
    /// is the rotation `diag(1, −1, −1)`, quaternion `(w,x,y,z) = (0,1,0,0)`.
    fn nadir_pose() -> Pose<Sensor, World> {
        let rot = Rotation::from_quaternion(0.0, 1.0, 0.0, 0.0).expect("rotation");
        Pose::<Sensor, World>::from_parts(SourceId::new(1), (), [0.0, 0.0, 2.0], rot)
            .expect("finite pose")
    }

    fn nadir(band: GroundBand) -> FixedCameraModel {
        FixedCameraModel::new(intrinsics(100, 100, 100.0), nadir_pose(), band).expect("camera")
    }

    /// Worked example, checked by hand: fx = 100 px, station 2 m above the
    /// plane, so the ground sample distance is 2/100 = 20 mm/px. The pixel
    /// block u ∈ [50, 59], v ∈ [50, 59] spans image corners (50,50)–(60,60),
    /// i.e. 0 … 10 px right of and below the principal point, which is
    /// x = 0 … +0.200 m and y = 0 … −0.200 m in world metres (optical +y
    /// points down, world −y).
    #[test]
    fn nadir_lift_matches_hand_computed_footprint() {
        let cam = nadir(GroundBand::new(0.0, 0.0).expect("band"));
        let region = ImageBox {
            min_u: 50,
            min_v: 50,
            max_u: 59,
            max_v: 59,
            pixels: 100,
        };
        let aabb = cam.lift(region).expect("lift");
        assert!((f64::from(aabb.min()[0]) - 0.0).abs() < 1e-5, "{aabb:?}");
        assert!((f64::from(aabb.max()[0]) - 0.2).abs() < 1e-5, "{aabb:?}");
        assert!((f64::from(aabb.min()[1]) + 0.2).abs() < 1e-5, "{aabb:?}");
        assert!((f64::from(aabb.max()[1]) - 0.0).abs() < 1e-5, "{aabb:?}");
    }

    /// A thicker band smears the footprint along the view ray — and only ever
    /// outwards, so the hint stays conservative.
    #[test]
    fn a_thicker_band_only_widens_the_box() {
        let region = ImageBox {
            min_u: 60,
            min_v: 60,
            max_u: 69,
            max_v: 69,
            pixels: 100,
        };
        let thin = nadir(GroundBand::new(0.0, 0.0).expect("band"))
            .lift(region)
            .expect("lift");
        let thick = nadir(GroundBand::new(-0.2, 0.2).expect("band"))
            .lift(region)
            .expect("lift");
        for axis in 0..2 {
            assert!(thick.min()[axis] <= thin.min()[axis], "axis {axis}");
            assert!(thick.max()[axis] >= thin.max()[axis], "axis {axis}");
        }
        assert!((f64::from(thick.min()[2]) + 0.2).abs() < 1e-6);
        assert!((f64::from(thick.max()[2]) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn out_of_frame_box_is_rejected() {
        let cam = nadir(GroundBand::new(0.0, 0.0).expect("band"));
        assert!(
            cam.lift(ImageBox {
                min_u: 90,
                min_v: 90,
                max_u: 120,
                max_v: 99,
                pixels: 10,
            })
            .is_none()
        );
    }

    /// A station whose optical axis points away from the band cannot localise
    /// anything — the honest answer is `None`, never a fabricated box.
    #[test]
    fn a_ray_that_never_meets_the_band_is_rejected() {
        // Identity rotation: optical +z points along world +z, away from the
        // ground plane below.
        let pose = Pose::<Sensor, World>::from_parts(
            SourceId::new(1),
            (),
            [0.0, 0.0, 2.0],
            Rotation::identity(),
        )
        .expect("finite pose");
        let cam = FixedCameraModel::new(
            intrinsics(100, 100, 100.0),
            pose,
            GroundBand::new(0.0, 0.0).expect("band"),
        )
        .expect("camera");
        assert!(
            cam.lift(ImageBox {
                min_u: 40,
                min_v: 40,
                max_u: 49,
                max_v: 49,
                pixels: 100,
            })
            .is_none()
        );
    }

    /// The station reports the sensor instance its pose is tagged with.
    #[test]
    fn source_comes_from_the_tagged_pose() {
        assert_eq!(
            nadir(GroundBand::new(0.0, 0.0).expect("band")).source(),
            SourceId::new(1)
        );
    }

    #[test]
    fn invalid_band_is_rejected() {
        assert!(GroundBand::new(1.0, 0.0).is_err());
        assert!(GroundBand::new(f64::NAN, 0.0).is_err());
        assert!(GroundBand::new(0.0, f64::INFINITY).is_err());
    }

    /// An oblique station, worked by hand, so the ray's world `z` slope is
    /// not ±1 and the plane-crossing distance depends on it.
    ///
    /// Rotation about world `x` by φ with cos φ = −0.8, sin φ = 0.6
    /// (quaternion `(√0.1, √0.9, 0, 0)`): optical `x ↦ (1, 0, 0)`,
    /// `y ↦ (0, −0.8, 0.6)`, `z ↦ (0, −0.6, −0.8)`. The sensor ray through
    /// image point `(u, v)` is `(x_s, y_s, 1)` with `x_s = (u − 50)/100`,
    /// `y_s = (v − 50)/100`, i.e. world `(x_s, −0.8·y_s − 0.6, 0.6·y_s − 0.8)`.
    /// From 2 m up it meets `z = 0` at `λ = 2 / (0.8 − 0.6·y_s)`.
    ///
    /// Pixel (50, 50) has corners `x_s, y_s ∈ {0, 0.01}`:
    /// `y_s = 0` gives `λ = 2.5`, `y = −1.5`, `x ∈ {0, 0.025}`;
    /// `y_s = 0.01` gives `λ = 2/0.794`, `y = −0.608·λ = −1.531486…`,
    /// `x ∈ {0, 0.01·λ = 0.0251889…}`.
    #[test]
    fn oblique_lift_matches_hand_computed_footprint() {
        let rot =
            Rotation::from_quaternion(0.1_f64.sqrt(), 0.9_f64.sqrt(), 0.0, 0.0).expect("rotation");
        let pose = Pose::<Sensor, World>::from_parts(SourceId::new(1), (), [0.0, 0.0, 2.0], rot)
            .expect("finite pose");
        let cam = FixedCameraModel::new(
            intrinsics(100, 100, 100.0),
            pose,
            GroundBand::new(0.0, 0.0).expect("band"),
        )
        .expect("camera");
        let aabb = cam
            .lift(ImageBox {
                min_u: 50,
                min_v: 50,
                max_u: 50,
                max_v: 50,
                pixels: 1,
            })
            .expect("lift");
        // The far row (y_s = 0.01) bounds x above (0.0252 > 0.025) and y
        // below; the near row (y_s = 0) bounds y above.
        let far = 2.0 / 0.794;
        let expected_min = [0.0, -0.608 * far, 0.0];
        let expected_max = [0.01 * far, -1.5, 0.0];
        for axis in 0..3 {
            assert!(
                (f64::from(aabb.min()[axis]) - expected_min[axis]).abs() < 1e-5,
                "min[{axis}]: {aabb:?}"
            );
            assert!(
                (f64::from(aabb.max()[axis]) - expected_max[axis]).abs() < 1e-5,
                "max[{axis}]: {aabb:?}"
            );
        }
    }

    #[test]
    fn lower_bound_cast_that_rounds_inward_is_stepped_outward() {
        let exact = 0.3_f64;
        let direct = exact as f32;
        assert!(f64::from(direct) > exact);
        let cam = nadir(GroundBand::new(exact, exact).expect("band"));
        let aabb = cam
            .lift(ImageBox {
                min_u: 50,
                min_v: 50,
                max_u: 50,
                max_v: 50,
                pixels: 1,
            })
            .expect("lift");
        assert!(f64::from(aabb.min()[2]) <= exact);
        assert_eq!(aabb.min()[2].to_bits(), direct.to_bits() - 1);
    }
}
