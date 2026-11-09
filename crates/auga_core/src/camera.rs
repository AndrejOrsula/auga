//! Validated imaging models, independent of transport and extrinsics.
//!
//! Optical coordinates are x right, y down, z forward. Integer image
//! coordinates denote pixel centres. Intrinsics are in **imager** pixels;
//! decimation maps image `u` to `(u + 0.5) * s - 0.5` on the imager.
//! Projection is restricted by the lens domain, not the image rectangle.
//! Calls allocate nothing and never retain a pose.
//!
//! ```
//! use auga_core::camera::{CameraModel, Lens};
//! let camera = CameraModel::new(640, 480, 2, 800.0, 800.0, 639.5, 479.5,
//!                               Lens::Pinhole)?;
//! assert_eq!(camera.project([0.0, 0.0, 1.0]), Some([319.5, 239.5]));
//! assert_eq!(camera.ray([319.5, 239.5]), Some([0.0, 0.0, 1.0]));
//! # Ok::<(), auga_core::camera::CameraError>(())
//! ```

use crate::{InvalidValue, Pose, PositiveFinite, Sensor, World};

// Bisection has a fixed cap; the final pixel check is authoritative.
const SOLVE_STEPS: usize = 96;
const BROWN_STEPS: usize = 48;
const BACKTRACK_STEPS: usize = 20;
const PIXEL_TOLERANCE: f64 = 1e-9;

/// Which radius the radial polynomial takes as input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// `r_distorted = b(r_undistorted)`.
    Forward,
    /// `r_undistorted = b(r_distorted)`.
    Inverse,
}

/// Units used inside a radial polynomial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalisation {
    /// Radius normalised by focal length (`sigma = 1`).
    Focal,
    /// Radius normalised by imager width (`sigma = fx / width_imager`).
    ImagerWidth,
}

/// Lens parameters, validated when passed to [`CameraModel::new`].
///
/// Coefficients and the Brown radius must be finite. The Brown radius is
/// strictly positive. No variant supplies an implicit calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lens {
    /// Ideal perspective projection.
    Pinhole,
    /// OpenCV radial and tangential distortion in focal-normalised units.
    BrownConrady {
        /// Quadratic radial coefficient.
        k1: f64,
        /// Quartic radial coefficient.
        k2: f64,
        /// Sextic radial coefficient.
        k3: f64,
        /// First tangential coefficient.
        p1: f64,
        /// Second tangential coefficient.
        p2: f64,
        /// Closed valid imager-pixel radius about the principal point.
        valid_radius_px: f64,
    },
    /// Radial-only distortion, restricted to its first increasing branch.
    Radial {
        /// Forward or inverse polynomial convention.
        direction: Direction,
        /// Focal-length or imager-width normalisation.
        normalisation: Normalisation,
        /// Quadratic radial coefficient.
        k1: f64,
        /// Quartic radial coefficient.
        k2: f64,
        /// Sextic radial coefficient.
        k3: f64,
    },
}

/// Refusal to construct a camera with invalid parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CameraError {
    /// A named parameter violated a scalar or dimension invariant.
    #[error("invalid camera parameter {parameter}: {source}")]
    InvalidParameter {
        /// Parameter that failed validation.
        parameter: &'static str,
        /// Reused core validation error.
        #[source]
        source: InvalidValue,
    },
    /// Derived radial normalisation or domain cannot be represented in f64.
    #[error("camera radial domain is not representable")]
    UnrepresentableDomain,
}

/// Intrinsics and a validated lens, with no extrinsic pose or implicit default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraModel {
    width: u32,
    height: u32,
    decimation: u32,
    fx: PositiveFinite<f64>,
    fy: PositiveFinite<f64>,
    cx: f64,
    cy: f64,
    lens: Lens,
    // Radius in the polynomial's normalised units. Infinity means no fold.
    stationary_radius: f64,
    sigma: f64,
    // Only radial lenses have a finite image-derived cap.
    radial_cap: f64,
}

impl CameraModel {
    /// Builds a camera from image dimensions and imager-pixel intrinsics.
    ///
    /// `width` and `height` describe the delivered image. The imager size is
    /// `(width * decimation, height * decimation)`, computed in f64 without
    /// integer overflow. Principal points may lie outside the image.
    ///
    /// # Errors
    ///
    /// [`CameraError::InvalidParameter`] for zero dimensions or decimation,
    /// non-positive/non-finite focal lengths or Brown radius, or non-finite
    /// principal points or coefficients. [`CameraError::UnrepresentableDomain`]
    /// if radial normalisation or the image-derived cap overflows/underflows.
    #[allow(clippy::too_many_arguments)] // Explicit imager calibration fields.
    pub fn new(
        width: u32,
        height: u32,
        decimation: u32,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        lens: Lens,
    ) -> Result<Self, CameraError> {
        for (parameter, value) in [
            ("width", width),
            ("height", height),
            ("decimation", decimation),
        ] {
            if value == 0 {
                return Err(invalid(parameter, InvalidValue::ZeroDimension));
            }
        }
        let fx = positive("fx", fx)?;
        let fy = positive("fy", fy)?;
        finite("cx", cx)?;
        finite("cy", cy)?;
        let mut model = Self {
            width,
            height,
            decimation,
            fx,
            fy,
            cx,
            cy,
            lens,
            stationary_radius: f64::INFINITY,
            sigma: 1.0,
            radial_cap: f64::INFINITY,
        };
        match lens {
            Lens::Pinhole => {}
            Lens::BrownConrady {
                k1,
                k2,
                k3,
                p1,
                p2,
                valid_radius_px,
            } => {
                validate_radial(k1, k2, k3)?;
                finite("p1", p1)?;
                finite("p2", p2)?;
                positive("valid_radius_px", valid_radius_px)?;
                model.stationary_radius = first_stationary_radius(k1, k2, k3);
            }
            Lens::Radial {
                normalisation,
                k1,
                k2,
                k3,
                ..
            } => {
                validate_radial(k1, k2, k3)?;
                let w = f64::from(width) * f64::from(decimation);
                let h = f64::from(height) * f64::from(decimation);
                model.sigma = match normalisation {
                    Normalisation::Focal => 1.0,
                    Normalisation::ImagerWidth => fx.get() / w,
                };
                model.radial_cap = 4.0 * (cx.max(w - cx).hypot(cy.max(h - cy)) / fx.get());
                if !(model.sigma.is_finite()
                    && model.sigma > 0.0
                    && model.radial_cap.is_finite()
                    && model.radial_cap > 0.0)
                {
                    return Err(CameraError::UnrepresentableDomain);
                }
                model.stationary_radius = first_stationary_radius(k1, k2, k3);
            }
        }
        Ok(model)
    }

    /// Delivered image width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Delivered image height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Integer imager-to-image decimation.
    #[must_use]
    pub const fn decimation(&self) -> u32 {
        self.decimation
    }

    /// Imager-pixel intrinsics in `[fx, fy, cx, cy]` order.
    #[must_use]
    pub fn intrinsics(&self) -> [f64; 4] {
        [self.fx.get(), self.fy.get(), self.cx, self.cy]
    }

    /// Validated lens parameters.
    #[must_use]
    pub const fn lens(&self) -> Lens {
        self.lens
    }

    /// Projects an optical-frame point to delivered-image pixels.
    ///
    /// Returns `None` for non-finite input/arithmetic, `z <= 0`, a point
    /// outside the lens domain, or a failed inverse-polynomial round trip.
    /// Does not clip to the image rectangle. Stationary points are excluded;
    /// the image-derived radial cap and Brown pixel radius are closed.
    #[must_use]
    pub fn project(&self, p_optical: [f64; 3]) -> Option<[f64; 2]> {
        let [x, y, z] = p_optical;
        if !p_optical.into_iter().all(f64::is_finite) || z <= 0.0 {
            return None;
        }
        let [xd, yd] = self.distort([x / z, y / z])?;
        let imager = self.imager_pixel([xd, yd])?;
        if !self.valid_pixel(imager) {
            return None;
        }
        let [u, v] = imager;
        let s = f64::from(self.decimation);
        finite_pair([(u + 0.5) / s - 0.5, (v + 0.5) / s - 0.5])
    }

    /// Casts an image pixel to a unit optical direction with positive z.
    ///
    /// Inversion uses 96 bisections for radial polynomials, or 48 Newton
    /// steps with at most 20 backtracking trials each for Brown distortion.
    /// Every successful ray is reprojected: Euclidean error must be at most
    /// `1e-9 * fx` **imager** pixels. Failure returns `None`.
    #[must_use]
    pub fn ray(&self, uv: [f64; 2]) -> Option<[f64; 3]> {
        let [u, v] = finite_pair(uv)?;
        let s = f64::from(self.decimation);
        let imager = finite_pair([(u + 0.5) * s - 0.5, (v + 0.5) * s - 0.5])?;
        if !self.valid_pixel(imager) {
            return None;
        }
        let [ui, vi] = imager;
        let distorted = finite_pair([
            (ui - self.cx) / self.fx.get(),
            (vi - self.cy) / self.fy.get(),
        ])?;
        let xy = match self.lens {
            Lens::Pinhole => distorted,
            Lens::BrownConrady { .. } => self.invert_brown(distorted)?,
            Lens::Radial {
                direction,
                k1,
                k2,
                k3,
                ..
            } => self.map_radius(distorted, direction == Direction::Forward, k1, k2, k3)?,
        };
        let [x, y] = xy;
        let norm = x.hypot(y).hypot(1.0);
        let ray = [x / norm, y / norm, 1.0 / norm];
        let [up, vp] = self.project(ray)?;
        let projected = [(up + 0.5) * s - 0.5, (vp + 0.5) * s - 0.5];
        self.pixel_close(projected, imager).then_some(ray)
    }

    /// Projects a world point using the caller's acquisition-time pose.
    ///
    /// `sensor_to_world` maps the optical sensor frame into World. Returns
    /// `(image_pixel, optical_z_metres)`. No pose is stored or cached.
    #[must_use]
    pub fn project_world(
        &self,
        sensor_to_world: &Pose<Sensor, World>,
        p_world: [f64; 3],
    ) -> Option<([f64; 2], f64)> {
        // Subtract before rotating: unlike forming an inverse isometry,
        // this does not overflow its translation for large common offsets.
        let [wx, wy, wz] = p_world;
        let [tx, ty, tz] = sensor_to_world.translation();
        let optical =
            sensor_to_world
                .rotation()
                .inverse()
                .rotate_vector([wx - tx, wy - ty, wz - tz]);
        let [_, _, z] = optical;
        Some((self.project(optical)?, z))
    }

    fn imager_pixel(&self, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
        finite_pair([self.fx.get() * x + self.cx, self.fy.get() * y + self.cy])
    }

    fn valid_pixel(&self, [u, v]: [f64; 2]) -> bool {
        match self.lens {
            Lens::BrownConrady {
                valid_radius_px, ..
            } => (u - self.cx).hypot(v - self.cy) <= valid_radius_px,
            _ => true,
        }
    }

    fn pixel_close(&self, [u, v]: [f64; 2], [a, b]: [f64; 2]) -> bool {
        (u - a).hypot(v - b) / self.fx.get() <= PIXEL_TOLERANCE
    }

    fn distort(&self, xy: [f64; 2]) -> Option<[f64; 2]> {
        finite_pair(xy)?;
        match self.lens {
            Lens::Pinhole => Some(xy),
            Lens::BrownConrady { .. } => self.brown(xy).map(|(value, _)| value),
            Lens::Radial {
                direction,
                k1,
                k2,
                k3,
                ..
            } => self.map_radius(xy, direction == Direction::Inverse, k1, k2, k3),
        }
    }

    fn radial_input_valid(&self, r: f64) -> bool {
        r.is_finite() && r <= self.radial_cap && r * self.sigma < self.stationary_radius
    }

    fn map_radius(
        &self,
        [x, y]: [f64; 2],
        invert: bool,
        k1: f64,
        k2: f64,
        k3: f64,
    ) -> Option<[f64; 2]> {
        let r = x.hypot(y);
        if r == 0.0 {
            return Some([0.0, 0.0]);
        }
        let mapped = if invert {
            let upper = self.radial_cap.min(self.stationary_radius / self.sigma);
            let result = invert_radial(r, upper, self.sigma, k1, k2, k3)?;
            if !self.radial_input_valid(result) {
                return None;
            }
            // Check in imager-pixel units, including anisotropic focal lengths.
            let check = radial_value(result, self.sigma, k1, k2, k3);
            let error = check - r;
            let du = self.fx.get() * (x / r) * error;
            let dv = self.fy.get() * (y / r) * error;
            if du.hypot(dv) / self.fx.get() > PIXEL_TOLERANCE || !check.is_finite() {
                return None;
            }
            result
        } else {
            if !self.radial_input_valid(r) {
                return None;
            }
            radial_value(r, self.sigma, k1, k2, k3)
        };
        if mapped < 0.0 {
            return None;
        }
        finite_pair([(x / r) * mapped, (y / r) * mapped])
    }

    // Returns value and symmetric 2x2 Jacobian, packed (xx, xy, yy).
    fn brown(&self, [x, y]: [f64; 2]) -> Option<([f64; 2], [f64; 3])> {
        let Lens::BrownConrady {
            k1, k2, k3, p1, p2, ..
        } = self.lens
        else {
            return None;
        };
        if !x.hypot(y).is_finite() || x.hypot(y) >= self.stationary_radius {
            return None;
        }
        let t = x * x + y * y;
        let radial = ((k3 * t + k2) * t + k1) * t + 1.0;
        let slope = (3.0 * k3 * t + 2.0 * k2) * t + k1;
        let value = finite_pair([
            x * radial + 2.0 * p1 * x * y + p2 * (t + 2.0 * x * x),
            y * radial + p1 * (t + 2.0 * y * y) + 2.0 * p2 * x * y,
        ])?;
        let jacobian = [
            radial + 2.0 * x * x * slope + 2.0 * p1 * y + 6.0 * p2 * x,
            2.0 * x * y * slope + 2.0 * p1 * x + 2.0 * p2 * y,
            radial + 2.0 * y * y * slope + 6.0 * p1 * y + 2.0 * p2 * x,
        ];
        Some((value, jacobian))
    }

    fn invert_brown(&self, target: [f64; 2]) -> Option<[f64; 2]> {
        let [tx, ty] = target;
        let mut xy = [0.0, 0.0];
        for _ in 0..BROWN_STEPS {
            let ([px, py], [a, b, d]) = self.brown(xy)?;
            let [ex, ey] = [px - tx, py - ty];
            let error = ex.hypot(ey);
            if error == 0.0 {
                continue;
            }
            let determinant = a * d - b * b;
            if !determinant.is_finite() || determinant == 0.0 {
                return None;
            }
            let dx = (d * ex - b * ey) / determinant;
            let dy = (a * ey - b * ex) / determinant;
            let [x, y] = xy;
            let mut factor = 1.0;
            let mut accepted = None;
            for _ in 0..BACKTRACK_STEPS {
                let trial = [x - factor * dx, y - factor * dy];
                if accepted.is_none()
                    && let Some(([qx, qy], _)) = self.brown(trial)
                    && (qx - tx).hypot(qy - ty) < error
                {
                    accepted = Some(trial);
                }
                factor *= 0.5;
            }
            // A rounded fixed point is judged by the final pixel check.
            if let Some(trial) = accepted {
                xy = trial;
            }
        }
        Some(xy)
    }
}

fn invalid(parameter: &'static str, source: InvalidValue) -> CameraError {
    CameraError::InvalidParameter { parameter, source }
}

fn finite(parameter: &'static str, value: f64) -> Result<(), CameraError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(invalid(parameter, InvalidValue::NonFinite))
    }
}

fn positive(parameter: &'static str, value: f64) -> Result<PositiveFinite<f64>, CameraError> {
    PositiveFinite::new(value).map_err(|source| invalid(parameter, source))
}

fn validate_radial(k1: f64, k2: f64, k3: f64) -> Result<(), CameraError> {
    for (name, value) in [("k1", k1), ("k2", k2), ("k3", k3)] {
        finite(name, value)?;
    }
    Ok(())
}

fn finite_pair(pair: [f64; 2]) -> Option<[f64; 2]> {
    pair.into_iter().all(f64::is_finite).then_some(pair)
}

fn radial_value(r: f64, sigma: f64, k1: f64, k2: f64, k3: f64) -> f64 {
    let t = (r * sigma).powi(2);
    r * (((k3 * t + k2) * t + k1) * t + 1.0)
}

fn invert_radial(target: f64, upper: f64, sigma: f64, k1: f64, k2: f64, k3: f64) -> Option<f64> {
    if !target.is_finite() || !upper.is_finite() || upper <= 0.0 {
        return None;
    }
    let end = radial_value(upper, sigma, k1, k2, k3);
    if end.is_nan() || target > end {
        return None;
    }
    if target == end {
        return Some(upper);
    }
    let mut lo = 0.0;
    let mut hi = upper;
    for _ in 0..SOLVE_STEPS {
        let mid = lo + (hi - lo) * 0.5;
        let value = radial_value(mid, sigma, k1, k2, k3);
        if value.is_nan() {
            return None;
        }
        if value < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo + (hi - lo) * 0.5)
}

// First positive zero of q(t) = 1 + 3 k1 t + 5 k2 t^2 + 7 k3 t^3,
// t = normalised_radius^2. Partition at q's extrema before bracketing:
// checking only q at an image cap would miss a fold followed by recovery.
fn first_stationary_radius(k1: f64, k2: f64, k3: f64) -> f64 {
    let scale = k1.abs().max(k2.abs()).max(k3.abs()).max(1.0);
    let coefficients = [
        1.0 / scale,
        3.0 * (k1 / scale),
        5.0 * (k2 / scale),
        7.0 * (k3 / scale),
    ];
    let [_, c1, c2, c3] = coefficients;
    let a = 3.0 * c3;
    let b = 2.0 * c2;
    let c = c1;
    let mut extrema = [f64::INFINITY; 2];
    if a == 0.0 {
        if b != 0.0 {
            extrema = [-c / b, f64::INFINITY];
        }
    } else {
        let discriminant = b * b - 4.0 * a * c;
        if discriminant >= 0.0 {
            let q = -0.5 * (b + discriminant.sqrt().copysign(b));
            extrema = if q == 0.0 { [0.0, 0.0] } else { [q / a, c / q] };
        }
    }
    let [mut e1, mut e2] = extrema;
    if e1 > e2 {
        core::mem::swap(&mut e1, &mut e2);
    }
    let mut lo = 0.0;
    for hi in [e1, e2, f64::MAX] {
        if !hi.is_finite() || hi <= lo {
            continue;
        }
        if stationary_polynomial(hi, coefficients) <= 0.0 {
            let mut upper = hi;
            // Construction only: enough halvings for the entire f64 exponent
            // range, including subnormal squared radii. No per-call scan.
            for _ in 0..2200 {
                let mid = lo + (upper - lo) * 0.5;
                if stationary_polynomial(mid, coefficients) > 0.0 {
                    lo = mid;
                } else {
                    upper = mid;
                }
            }
            return (lo + (upper - lo) * 0.5).sqrt();
        }
        lo = hi;
    }
    f64::INFINITY
}

fn stationary_polynomial(t: f64, [c0, c1, c2, c3]: [f64; 4]) -> f64 {
    if t <= 1.0 {
        ((c3 * t + c2) * t + c1) * t + c0
    } else if c3 != 0.0 {
        ((c0 / t + c1) / t + c2) / t + c3
    } else if c2 != 0.0 {
        (c0 / t + c1) / t + c2
    } else if c1 != 0.0 {
        c0 / t + c1
    } else {
        c0
    }
}
