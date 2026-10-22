//! [`RefDiffChangeDetector`]: the reference-image differencing detector and
//! its configuration, degrade-safe rules and diagnostics.

use auga_core::map::Aabb;
use auga_core::seam::ingest::{ImageBuf, Observation, Payload, PixelFormat};
use auga_core::{ChangeDetector, ChangeMask, SourceId};

use super::ChangeError;
use super::camera::FixedCameraModel;
use super::photometric::{self, AffineFit, saturated};
use super::regions::{self, ImageBox};

/// Largest accepted radius for the square residual-averaging window.
pub const MAX_WINDOW_RADIUS: u32 = 16;

/// Tuning of the detector, with the number that justifies each value.
///
/// No default in [`ChangeConfig::spike_defaults`] is fitted against the
/// fixture. Five of the seven are derived from the **imaging arithmetic**
/// (`window_radius`, `residual_threshold`, `min_region_pixels`,
/// `all_fraction`, `min_reference_std`); the remaining two — `max_regions`
/// and `max_saturated_fraction` — are **operational budgets**, not imaging
/// numbers, and are documented as such. See each field.
///
/// There is deliberately no `Default` impl: the values only mean anything
/// together with an 8-bit imager and a stated window, so the constructor is
/// named after what it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChangeConfig {
    /// Radius of the square averaging window, in pixels (`2` ⇒ 5 × 5), at
    /// most 16.
    /// Box-averaging residuals trades localisation for spatial smoothing: the
    /// window must be much smaller than the smallest deformation worth gating
    /// on.
    pub window_radius: u32,
    /// Residual threshold in **reference** grey levels. The effective
    /// threshold is `max(this, ½·(1 + 1/gain))`. The second term is the
    /// worst-case round-off from the two 8-bit encodings when the true affine
    /// transform is known; it does not bound error in the estimated fit. A
    /// dimmed frame automatically raises this encoding floor.
    pub residual_threshold: f64,
    /// Components smaller than this are speckle and are dropped.
    pub min_region_pixels: u32,
    /// Once this fraction of the image is flagged the scene-wide assumption
    /// has failed (moved camera, moved light); the answer becomes
    /// [`ChangeMask::All`].
    pub all_fraction: f64,
    /// More surviving components than this also means a scene-wide
    /// disturbance rather than a localisable change ⇒ [`ChangeMask::All`].
    pub max_regions: usize,
    /// A reference with less intensity spread than this (grey levels) cannot
    /// witness anything ⇒ [`ChangeMask::All`].
    pub min_reference_std: f64,
    /// Once this fraction of pixels is clipped at 0 or 255 the photometric
    /// relation is unrecoverable ⇒ [`ChangeMask::All`].
    pub max_saturated_fraction: f64,
}

impl ChangeConfig {
    /// No value here was chosen by looking at
    /// the fixture; five come from imaging arithmetic and
    /// two are stated operational budgets.
    ///
    /// The cap does not bind on the committed fixture groups; the largest non-degraded row has two regions.
    #[must_use]
    pub const fn spike_defaults() -> Self {
        Self {
            window_radius: 2,
            residual_threshold: 1.0,
            min_region_pixels: 16,
            all_fraction: 0.25,
            max_regions: 16,
            min_reference_std: 2.0,
            max_saturated_fraction: 0.25,
        }
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// [`ChangeError::InvalidParams`] when `window_radius` exceeds 16, for a
    /// non-finite or non-positive threshold, a fraction outside `(0, 1]`, or
    /// a non-finite/negative reference-spread floor.
    pub fn validate(&self) -> Result<(), ChangeError> {
        if self.window_radius > MAX_WINDOW_RADIUS {
            return Err(ChangeError::InvalidParams {
                what: "window_radius must be at most 16",
            });
        }
        if !self.residual_threshold.is_finite() || self.residual_threshold <= 0.0 {
            return Err(ChangeError::InvalidParams {
                what: "residual_threshold must be finite and positive",
            });
        }
        for (value, what) in [
            (self.all_fraction, "all_fraction must lie in (0, 1]"),
            (
                self.max_saturated_fraction,
                "max_saturated_fraction must lie in (0, 1]",
            ),
        ] {
            if !value.is_finite() || value <= 0.0 || value > 1.0 {
                return Err(ChangeError::InvalidParams { what });
            }
        }
        if !self.min_reference_std.is_finite() || self.min_reference_std < 0.0 {
            return Err(ChangeError::InvalidParams {
                what: "min_reference_std must be finite and non-negative",
            });
        }
        Ok(())
    }
}

/// Why an update degraded to [`ChangeMask::All`].
///
/// The exhaustive list of "unsure" cases. Every one is *safe*: `All` is the
/// correct answer that merely forfeits the optimisation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DegradeReason {
    /// The observation carried no scene image — including a
    /// [`Payload::Illumination`], which is a documented **empty stub** and so
    /// cannot key anything (see the module docs). Accepted and ignored.
    NotAnImage,
    /// The observation came from a source this detector does not watch.
    ForeignSource,
    /// The image geometry or pixel format does not match the camera model.
    GeometryMismatch,
    /// No reference frame has been stored yet.
    NoReference,
    /// Too many pixels are clipped at 0 or 255 for a photometric relation to
    /// exist.
    Saturated,
    /// No affine transform is determined (a featureless or degenerate
    /// reference), or the fitted gain is not positive.
    NoPhotometricFit,
    /// The reference has too little intensity spread to witness a change.
    ReferenceTooFlat,
    /// At least [`ChangeConfig::all_fraction`] of the image is flagged: the
    /// camera or the illumination geometry moved.
    ScenewideChange,
    /// More surviving components than [`ChangeConfig::max_regions`].
    TooManyRegions,
    /// The image mask exceeds the region index type's capacity.
    MaskTooLarge,
    /// A region's rays do not meet the configured ground band, so it cannot
    /// be localised in world space.
    UnprojectableRegion,
}

/// Everything the last [`ChangeDetector::update`] observed.
///
/// Diagnostics only — a report never becomes geometry. It exists so the
/// measurement in `tests/change.rs` quotes what the detector actually did,
/// rather than re-deriving it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChangeReport {
    /// The fitted photometric transform, when one was determined.
    pub fit: Option<AffineFit>,
    /// The threshold actually applied, in reference grey levels.
    pub effective_threshold: f64,
    /// Pixels that passed the threshold.
    pub flagged_pixels: u64,
    /// Pixels usable for comparison (neither sample clipped).
    pub usable_pixels: u64,
    /// Pixels clipped at 0 or 255 in either frame.
    pub saturated_pixels: u64,
    /// Total pixels in the frame.
    pub total_pixels: u64,
    /// The surviving image-space components, in raster order.
    pub image_regions: Vec<ImageBox>,
    /// `Some(reason)` when the answer was [`ChangeMask::All`].
    pub degraded: Option<DegradeReason>,
}

impl ChangeReport {
    const fn degraded(reason: DegradeReason) -> Self {
        Self {
            fit: None,
            effective_threshold: 0.0,
            flagged_pixels: 0,
            usable_pixels: 0,
            saturated_pixels: 0,
            total_pixels: 0,
            image_regions: Vec::new(),
            degraded: Some(reason),
        }
    }

    /// Fraction of the frame covered by the union of the reported image
    /// boxes — the "how much of the image did you flag?" number. `1.0` when
    /// the answer degraded to [`ChangeMask::All`].
    #[must_use]
    pub fn boxed_fraction(&self, width: u32, height: u32) -> f64 {
        if self.degraded.is_some() {
            return 1.0;
        }
        let total = u64::from(width) * u64::from(height);
        if total == 0 {
            return 0.0;
        }
        let (w, h) = (width as usize, height as usize);
        let mut covered = Vec::new();
        if covered.try_reserve_exact(w.saturating_mul(h)).is_err() {
            return 1.0;
        }
        covered.resize(w.saturating_mul(h), false);
        for b in &self.image_regions {
            for v in b.min_v..=b.max_v {
                for u in b.min_u..=b.max_u {
                    if let Some(slot) = covered.get_mut(v as usize * w + u as usize) {
                        *slot = true;
                    }
                }
            }
        }
        let n = covered.iter().filter(|&&c| c).count() as u64;
        (n as f64) / (total as f64)
    }
}

/// One stored reference frame: 8-bit monochrome, row major.
#[derive(Debug, Clone, PartialEq)]
struct MonoFrame {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

/// A reference-image differencing change detector for one **fixed** camera.
///
/// See the [module docs](super) for the algorithm, the invariance argument
/// and the disclosed `IlluminationSample` residual. This type is a *hint*
/// source: it holds no map, writes no geometry, and its only output is a
/// [`ChangeMask`].
#[derive(Debug, Clone)]
pub struct RefDiffChangeDetector {
    source: SourceId,
    camera: FixedCameraModel,
    config: ChangeConfig,
    reference: Option<MonoFrame>,
    report: ChangeReport,
}

impl RefDiffChangeDetector {
    /// Builds a detector watching `source` through the fixed `camera`.
    ///
    /// # Errors
    ///
    /// [`ChangeError::InvalidParams`] when `config` fails
    /// [`ChangeConfig::validate`] or when `source` differs from the camera
    /// pose's tagged sensor source.
    pub fn new(
        source: SourceId,
        camera: FixedCameraModel,
        config: ChangeConfig,
    ) -> Result<Self, ChangeError> {
        config.validate()?;
        if camera.source() != source {
            return Err(ChangeError::InvalidParams {
                what: "detector source must match camera pose source",
            });
        }
        Ok(Self {
            source,
            camera,
            config,
            reference: None,
            report: ChangeReport::degraded(DegradeReason::NoReference),
        })
    }

    /// Diagnostics from the most recent [`ChangeDetector::update`].
    #[must_use]
    pub const fn last_report(&self) -> &ChangeReport {
        &self.report
    }

    /// `true` once a reference frame has been stored.
    #[must_use]
    pub const fn has_reference(&self) -> bool {
        self.reference.is_some()
    }

    /// Forgets the reference frame; the next update degrades to
    /// [`ChangeMask::All`] and re-primes.
    pub fn forget_reference(&mut self) {
        self.reference = None;
    }

    fn degrade(&mut self, reason: DegradeReason) -> ChangeMask {
        self.report = ChangeReport::degraded(reason);
        ChangeMask::All
    }

    /// The comparison proper. Returns `Err(reason)` for every degraded path
    /// so `update` has exactly one place that builds `ChangeMask::All`.
    fn compare(
        &self,
        reference: &MonoFrame,
        current: &MonoFrame,
    ) -> Result<(Vec<Aabb>, ChangeReport), DegradeReason> {
        let total = u64::from(current.width) * u64::from(current.height);
        let saturated_pixels = reference
            .pixels
            .iter()
            .zip(current.pixels.iter())
            .filter(|&(&r, &c)| saturated(r, c))
            .count() as u64;
        let usable_pixels = total.saturating_sub(saturated_pixels);
        if total == 0
            || (saturated_pixels as f64) > self.config.max_saturated_fraction * (total as f64)
        {
            return Err(DegradeReason::Saturated);
        }

        let fit = photometric::fit(&reference.pixels, &current.pixels)
            .ok_or(DegradeReason::NoPhotometricFit)?;
        if !(fit.gain.is_finite() && fit.gain > 0.0) {
            return Err(DegradeReason::NoPhotometricFit);
        }
        if fit.reference_std < self.config.min_reference_std {
            return Err(DegradeReason::ReferenceTooFlat);
        }

        // Residual in REFERENCE grey levels: dividing by the gain makes one
        // threshold mean the same thing under any illumination level.
        let mut residual = Vec::new();
        residual
            .try_reserve_exact(reference.pixels.len())
            .map_err(|_| DegradeReason::MaskTooLarge)?;
        residual.resize(reference.pixels.len(), 0.0_f64);
        for (slot, (&r, &c)) in residual
            .iter_mut()
            .zip(reference.pixels.iter().zip(current.pixels.iter()))
        {
            if saturated(r, c) {
                continue;
            }
            *slot = (f64::from(c) - (fit.gain * f64::from(r) + fit.offset)).abs() / fit.gain;
        }

        // Round-off bound of the two 8-bit encodings, in reference levels.
        let quantisation_floor = 0.5 * (1.0 + 1.0 / fit.gain);
        let effective_threshold = self.config.residual_threshold.max(quantisation_floor);

        let flagged = box_mean_over_threshold(
            &residual,
            current.width,
            current.height,
            self.config.window_radius,
            effective_threshold,
            &reference.pixels,
            &current.pixels,
        )?;
        let flagged_pixels = flagged.iter().filter(|&&f| f).count() as u64;
        if (flagged_pixels as f64) >= self.config.all_fraction * (total as f64) {
            return Err(DegradeReason::ScenewideChange);
        }

        let image_regions = regions::components(
            &flagged,
            current.width,
            current.height,
            self.config.min_region_pixels,
        )
        .map_err(|_| DegradeReason::MaskTooLarge)?;
        if image_regions.len() > self.config.max_regions {
            return Err(DegradeReason::TooManyRegions);
        }

        let mut world = Vec::new();
        world
            .try_reserve_exact(image_regions.len())
            .map_err(|_| DegradeReason::MaskTooLarge)?;
        for &region in &image_regions {
            world.push(
                self.camera
                    .lift(region)
                    .ok_or(DegradeReason::UnprojectableRegion)?,
            );
        }

        Ok((
            world,
            ChangeReport {
                fit: Some(fit),
                effective_threshold,
                flagged_pixels,
                usable_pixels,
                saturated_pixels,
                total_pixels: total,
                image_regions,
                degraded: None,
            },
        ))
    }
}

impl ChangeDetector for RefDiffChangeDetector {
    fn update(&mut self, obs: &Observation) -> ChangeMask {
        if obs.source != self.source {
            return self.degrade(DegradeReason::ForeignSource);
        }
        let Payload::Image(image) = &obs.payload else {
            // Includes `Payload::Illumination`: the sample is a documented
            // empty stub, so it is accepted and ignored, and the honest
            // answer for an observation carrying no scene imagery is `All`.
            return self.degrade(DegradeReason::NotAnImage);
        };
        let current = match to_mono(image) {
            Ok(current) => current,
            Err(reason) => return self.degrade(reason),
        };
        if current.width != self.camera.width() || current.height != self.camera.height() {
            return self.degrade(DegradeReason::GeometryMismatch);
        }

        let outcome = match &self.reference {
            None => Err(DegradeReason::NoReference),
            Some(reference)
                if reference.width != current.width || reference.height != current.height =>
            {
                Err(DegradeReason::GeometryMismatch)
            }
            Some(reference) => self.compare(reference, &current),
        };

        // The reference always advances to the newest valid frame: the seam's
        // contract is "what changed since the last integration".
        self.reference = Some(current);

        match outcome {
            Ok((world, report)) => {
                self.report = report;
                ChangeMask::Regions(world)
            }
            Err(reason) => self.degrade(reason),
        }
    }
}

/// Rec.709 luma weights in 8-bit fixed point (sum = 255): exact integer
/// arithmetic, so the conversion is deterministic and reproducible.
const LUMA_R: u32 = 54;
/// See [`LUMA_R`].
const LUMA_G: u32 = 183;
/// See [`LUMA_R`].
const LUMA_B: u32 = 18;

/// Converts an [`ImageBuf`] to an 8-bit monochrome frame.
///
/// [`PixelFormat::Mono8`] is copied; [`PixelFormat::Rgb8`] is reduced with the
/// fixed-point Rec.709 luma above. That reduction happens in the *encoded*
/// domain, which is an approximation of luminance for a gamma-encoded source.
///
/// **Disclosed: no committed fixture exercises the `Rgb8`
/// path.** Both fixture groups are `Mono8`, so every measured number in this
/// evaluation uses the Mono8 copy branch; `Rgb8` is covered only by the unit
/// test below, not by any end-to-end measurement. No fixture was added for it
/// — the prototype evaluates temporal differencing, not colour
/// conversion — but nothing here should be read as measured for `Rgb8` input.
fn to_mono(image: &ImageBuf) -> Result<MonoFrame, DegradeReason> {
    let (w, h) = (image.width(), image.height());
    let expected = (w as usize)
        .checked_mul(h as usize)
        .ok_or(DegradeReason::GeometryMismatch)?;
    let data = image.data();
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(expected)
        .map_err(|_| DegradeReason::MaskTooLarge)?;
    match image.format() {
        PixelFormat::Mono8 => {
            if data.len() != expected {
                return Err(DegradeReason::GeometryMismatch);
            }
            pixels.extend_from_slice(data);
        }
        PixelFormat::Rgb8 => {
            if data.len()
                != expected
                    .checked_mul(3)
                    .ok_or(DegradeReason::GeometryMismatch)?
            {
                return Err(DegradeReason::GeometryMismatch);
            }
            pixels.extend(data.chunks_exact(3).map(|px| {
                let r = u32::from(px.first().copied().unwrap_or(0));
                let g = u32::from(px.get(1).copied().unwrap_or(0));
                let b = u32::from(px.get(2).copied().unwrap_or(0));
                let y = (LUMA_R * r + LUMA_G * g + LUMA_B * b + 127) / 255;
                u8::try_from(y.min(255)).unwrap_or(255)
            }));
        }
        // `PixelFormat` is `#[non_exhaustive]`: an unknown format is not
        // silently reinterpreted.
        _ => return Err(DegradeReason::GeometryMismatch),
    }
    Ok(MonoFrame {
        width: w,
        height: h,
        pixels,
    })
}

/// Flags pixels whose box-mean residual exceeds `threshold`.
///
/// The mean is accumulated directly over the window (no integral image), in a
/// fixed raster order: the arithmetic is identical on every run and on every
/// machine with IEEE-754 doubles. Edges clamp to the nearest in-image pixel,
/// so the window always averages exactly `(2r+1)²` samples.
fn box_mean_over_threshold(
    residual: &[f64],
    width: u32,
    height: u32,
    radius: u32,
    threshold: f64,
    reference: &[u8],
    current: &[u8],
) -> Result<Vec<bool>, DegradeReason> {
    let (w, h) = (width as usize, height as usize);
    let r = radius as usize;
    let side = 2 * r + 1;
    let count = (side * side) as f64;
    let mut out = Vec::new();
    out.try_reserve_exact(residual.len())
        .map_err(|_| DegradeReason::MaskTooLarge)?;
    out.resize(residual.len(), false);
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            // A clipped pixel is not evidence either way, so it is never
            // flagged on its own account. **Measured, so the reader knows how
            // much this line is doing:** on the committed fixture it is not
            // load-bearing — letting a clipped centre pixel be flagged changes
            // no reported number, because its box mean never crosses the
            // threshold anyway. It is a correctness statement about what a
            // saturated sample means, not a tuning knob, and its *other* half
            // — the dilution of a window that straddles a highlight — is a
            // measured false-negative channel (see
            // `clipped_pixels_are_a_measured_false_negative_channel`).
            let clipped = match (reference.get(i), current.get(i)) {
                (Some(&a), Some(&b)) => saturated(a, b),
                _ => true,
            };
            if clipped {
                continue;
            }
            let mut sum = 0.0_f64;
            for dv in 0..side {
                let vv = v.saturating_add(dv).saturating_sub(r).min(h - 1);
                for du in 0..side {
                    let uu = u.saturating_add(du).saturating_sub(r).min(w - 1);
                    sum += residual.get(vv * w + uu).copied().unwrap_or(0.0);
                }
            }
            if sum / count > threshold
                && let Some(slot) = out.get_mut(i)
            {
                *slot = true;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::seam::ingest::IlluminationSample;
    use auga_core::{Buf, Pose, Rotation, Sensor, Timestamp, World};

    use crate::change::GroundBand;

    const W: u32 = 32;
    const H: u32 = 24;

    fn camera() -> FixedCameraModel {
        let rot = Rotation::from_quaternion(0.0, 1.0, 0.0, 0.0).expect("rotation");
        let pose = Pose::<Sensor, World>::from_parts(SourceId::new(7), (), [0.0, 0.0, 2.0], rot)
            .expect("finite pose");
        let intr = auga_core::Intrinsics::new(
            W,
            H,
            auga_core::PositiveFinite::new(100.0).expect("fx"),
            auga_core::PositiveFinite::new(100.0).expect("fy"),
            f64::from(W) / 2.0,
            f64::from(H) / 2.0,
        )
        .expect("intrinsics");
        FixedCameraModel::new(intr, pose, GroundBand::new(-0.05, 0.05).expect("band"))
            .expect("camera")
    }

    fn detector() -> RefDiffChangeDetector {
        RefDiffChangeDetector::new(SourceId::new(7), camera(), ChangeConfig::spike_defaults())
            .expect("detector")
    }

    #[test]
    fn boxed_fraction_falls_back_when_image_scratch_cannot_be_reserved() {
        let report = ChangeReport {
            fit: None,
            effective_threshold: 0.0,
            flagged_pixels: 0,
            usable_pixels: 0,
            saturated_pixels: 0,
            total_pixels: 0,
            image_regions: Vec::new(),
            degraded: None,
        };
        assert_eq!(report.boxed_fraction(u32::MAX, u32::MAX), 1.0);
    }

    #[test]
    fn detector_rejects_camera_pose_for_another_source() {
        let result = RefDiffChangeDetector::new(
            SourceId::new(7),
            {
                let pose = Pose::<Sensor, World>::from_parts(
                    SourceId::new(9),
                    (),
                    [0.0, 0.0, 2.0],
                    Rotation::from_quaternion(0.0, 1.0, 0.0, 0.0).expect("rotation"),
                )
                .expect("finite pose");
                let intr = auga_core::Intrinsics::new(
                    W,
                    H,
                    auga_core::PositiveFinite::new(100.0).expect("fx"),
                    auga_core::PositiveFinite::new(100.0).expect("fy"),
                    f64::from(W) / 2.0,
                    f64::from(H) / 2.0,
                )
                .expect("intrinsics");
                FixedCameraModel::new(intr, pose, GroundBand::new(-0.05, 0.05).expect("band"))
                    .expect("camera")
            },
            ChangeConfig::spike_defaults(),
        );
        assert!(matches!(
            result,
            Err(ChangeError::InvalidParams {
                what: "detector source must match camera pose source"
            })
        ));
    }

    /// A deterministic textured frame: a coarse checker plus a ramp, so the
    /// reference has real intensity spread (a flat frame would make every
    /// assertion below vacuous).
    fn textured() -> Vec<u8> {
        (0..W * H)
            .map(|i| {
                let (u, v) = (i % W, i / W);
                let base = 90 + (u * 3 + v * 2) % 60;
                let checker = if (u / 4 + v / 4) % 2 == 0 { 18 } else { 0 };
                u8::try_from((base + checker).min(250)).unwrap_or(250)
            })
            .collect()
    }

    fn observation(source: u32, seq: u64, pixels: Vec<u8>, format: PixelFormat) -> Observation {
        let image = ImageBuf::new(W, H, format, Buf::from_vec(pixels)).expect("image");
        Observation {
            source: SourceId::new(source),
            seq,
            stamp: Timestamp::from_nanos(seq as i64),
            payload: Payload::Image(image),
        }
    }

    #[test]
    fn first_frame_has_no_reference_and_reports_all() {
        let mut d = detector();
        assert!(!d.has_reference());
        let mask = d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        assert_eq!(mask, ChangeMask::All);
        assert_eq!(d.last_report().degraded, Some(DegradeReason::NoReference));
        assert!(d.has_reference());
    }

    #[test]
    fn an_identical_frame_reports_no_regions() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let mask = d.update(&observation(7, 1, textured(), PixelFormat::Mono8));
        assert_eq!(mask, ChangeMask::Regions(Vec::new()));
        assert_eq!(d.last_report().flagged_pixels, 0);
    }

    /// The invariance claim, in miniature: a global affine intensity change
    /// applied to every pixel produces no region at all.
    #[test]
    fn a_global_affine_intensity_change_reports_no_regions() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let dimmed: Vec<u8> = textured()
            .iter()
            .map(|&p| ((f64::from(p) * 0.55 + 18.0).round() as u32).min(254) as u8)
            .collect();
        let mask = d.update(&observation(7, 1, dimmed, PixelFormat::Mono8));
        assert_eq!(
            mask,
            ChangeMask::Regions(Vec::new()),
            "{:?}",
            d.last_report()
        );
        let fit = d.last_report().fit.expect("fit");
        assert!((fit.gain - 0.55).abs() < 0.03, "gain {}", fit.gain);
    }

    /// A bounded patch that is brightened well past the quantisation floor
    /// is localised, and only it.
    #[test]
    fn a_bounded_patch_is_localised() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let mut changed = textured();
        for v in 8..16_u32 {
            for u in 10..20_u32 {
                if let Some(slot) = changed.get_mut((v * W + u) as usize) {
                    *slot = slot.saturating_add(25);
                }
            }
        }
        let mask = d.update(&observation(7, 1, changed, PixelFormat::Mono8));
        let ChangeMask::Regions(regions) = mask else {
            panic!("expected regions, got All: {:?}", d.last_report());
        };
        assert_eq!(regions.len(), 1);
        let boxes = &d.last_report().image_regions;
        assert_eq!(boxes.len(), 1);
        let b = boxes.first().copied().expect("box");
        assert!(b.min_u <= 10 && b.max_u >= 19, "{b:?}");
        assert!(b.min_v <= 8 && b.max_v >= 15, "{b:?}");
        // "not grossly larger": the 5x5 window can only bleed 2 px per side.
        assert!(b.area() <= 14 * 12, "{b:?}");
    }

    /// Rewriting the whole frame is a scene-wide change, not a region.
    #[test]
    fn a_scenewide_change_degrades_to_all() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let scrambled: Vec<u8> = textured()
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                if i % 2 == 0 {
                    p / 2
                } else {
                    p.saturating_add(40)
                }
            })
            .collect();
        assert_eq!(
            d.update(&observation(7, 1, scrambled, PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(
            d.last_report().degraded,
            Some(DegradeReason::ScenewideChange)
        );
    }

    /// Once more than [`ChangeConfig::max_saturated_fraction`] of the pairs
    /// are clipped there is no photometric relation left to fit.
    #[test]
    fn too_much_clipping_degrades_to_all() {
        let mut d = detector();
        let mut clipped = textured();
        // Clip 40 % of the frame — comfortably past the 25 % bound.
        for (i, slot) in clipped.iter_mut().enumerate() {
            if i % 5 < 2 {
                *slot = 255;
            }
        }
        d.update(&observation(7, 0, clipped, PixelFormat::Mono8));
        assert_eq!(
            d.update(&observation(7, 1, textured(), PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(d.last_report().degraded, Some(DegradeReason::Saturated));
    }

    /// More components than [`ChangeConfig::max_regions`] is a scattered
    /// disturbance, not a localisable change. `all_fraction` is lifted to 1.0
    /// here so the *region-count* guard is the one under test rather than the
    /// flagged-area guard that would otherwise fire first on this small frame.
    #[test]
    fn too_many_regions_degrades_to_all() {
        let config = ChangeConfig {
            max_regions: 1,
            all_fraction: 1.0,
            ..ChangeConfig::spike_defaults()
        };
        let mut d =
            RefDiffChangeDetector::new(SourceId::new(7), camera(), config).expect("detector");
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let mut changed = textured();
        for (u0, v0) in [(3_u32, 3_u32), (22, 15)] {
            for v in v0..v0 + 5 {
                for u in u0..u0 + 5 {
                    if let Some(slot) = changed.get_mut((v * W + u) as usize) {
                        *slot = slot.saturating_add(30);
                    }
                }
            }
        }
        assert_eq!(
            d.update(&observation(7, 1, changed, PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(
            d.last_report().degraded,
            Some(DegradeReason::TooManyRegions)
        );
    }

    /// A region that cannot be put in world space is never reported as a box
    /// the caller cannot justify. Here the station's optical axis points along
    /// world **+z** while the ground band sits below it, so no corner ray ever
    /// crosses either plane in front of the camera.
    #[test]
    fn an_unprojectable_region_degrades_to_all() {
        let up = Rotation::from_quaternion(1.0, 0.0, 0.0, 0.0).expect("rotation");
        let pose = Pose::<Sensor, World>::from_parts(SourceId::new(7), (), [0.0, 0.0, 2.0], up)
            .expect("finite pose");
        let intr = auga_core::Intrinsics::new(
            W,
            H,
            auga_core::PositiveFinite::new(100.0).expect("fx"),
            auga_core::PositiveFinite::new(100.0).expect("fy"),
            f64::from(W) / 2.0,
            f64::from(H) / 2.0,
        )
        .expect("intrinsics");
        let cam = FixedCameraModel::new(intr, pose, GroundBand::new(-0.05, 0.05).expect("band"))
            .expect("camera");
        let mut d =
            RefDiffChangeDetector::new(SourceId::new(7), cam, ChangeConfig::spike_defaults())
                .expect("detector");
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let mut changed = textured();
        for v in 8..16_u32 {
            for u in 10..20_u32 {
                if let Some(slot) = changed.get_mut((v * W + u) as usize) {
                    *slot = slot.saturating_add(25);
                }
            }
        }
        assert_eq!(
            d.update(&observation(7, 1, changed, PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(
            d.last_report().degraded,
            Some(DegradeReason::UnprojectableRegion)
        );
    }

    #[test]
    fn a_flat_reference_cannot_witness_anything() {
        let mut d = detector();
        d.update(&observation(
            7,
            0,
            vec![120; (W * H) as usize],
            PixelFormat::Mono8,
        ));
        let mut changed = vec![120_u8; (W * H) as usize];
        for slot in changed.iter_mut().take(200) {
            *slot = 200;
        }
        assert_eq!(
            d.update(&observation(7, 1, changed, PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert!(matches!(
            d.last_report().degraded,
            Some(DegradeReason::ReferenceTooFlat | DegradeReason::NoPhotometricFit)
        ));
    }

    #[test]
    fn a_foreign_source_is_never_compared() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        assert_eq!(
            d.update(&observation(9, 1, textured(), PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(d.last_report().degraded, Some(DegradeReason::ForeignSource));
    }

    /// A contentless `Payload::Illumination` is accepted and ignored; the
    /// honest answer for an observation with no scene imagery is `All`.
    #[test]
    fn an_illumination_sample_is_accepted_and_ignored() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let obs = Observation {
            source: SourceId::new(7),
            seq: 1,
            stamp: Timestamp::from_nanos(1),
            payload: Payload::Illumination(IlluminationSample::new()),
        };
        assert_eq!(d.update(&obs), ChangeMask::All);
        assert_eq!(d.last_report().degraded, Some(DegradeReason::NotAnImage));
        // The reference survives: the sample was ignored, not consumed.
        assert!(d.has_reference());
    }

    #[test]
    fn a_resolution_change_degrades_to_all() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let small = ImageBuf::new(
            W / 2,
            H,
            PixelFormat::Mono8,
            Buf::from_vec(vec![100; (W / 2 * H) as usize]),
        )
        .expect("image");
        let obs = Observation {
            source: SourceId::new(7),
            seq: 1,
            stamp: Timestamp::from_nanos(1),
            payload: Payload::Image(small),
        };
        assert_eq!(d.update(&obs), ChangeMask::All);
        assert_eq!(
            d.last_report().degraded,
            Some(DegradeReason::GeometryMismatch)
        );
    }

    #[test]
    fn forgetting_the_reference_degrades_the_next_update() {
        let mut d = detector();
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        d.update(&observation(7, 1, textured(), PixelFormat::Mono8));
        d.forget_reference();
        assert_eq!(
            d.update(&observation(7, 2, textured(), PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(d.last_report().degraded, Some(DegradeReason::NoReference));
    }

    /// An RGB frame reduces to the same luma as the equivalent mono frame.
    #[test]
    fn rgb_reduces_to_luma() {
        let mono = textured();
        let rgb: Vec<u8> = mono.iter().flat_map(|&p| [p, p, p]).collect();
        let a = to_mono(&ImageBuf::new(W, H, PixelFormat::Mono8, Buf::from_vec(mono)).expect("m"))
            .expect("mono");
        let b = to_mono(&ImageBuf::new(W, H, PixelFormat::Rgb8, Buf::from_vec(rgb)).expect("rgb"))
            .expect("rgb");
        assert_eq!(a, b);
    }

    /// Both fractions must lie in `(0, 1]`: zero, a negative value and NaN
    /// are outside it however the other comparisons fall, while the closed
    /// upper end and a tiny positive value are inside.
    #[test]
    fn each_fraction_bound_is_enforced_on_its_own() {
        let with = |value: f64, saturated_field: bool| {
            let mut config = ChangeConfig::spike_defaults();
            if saturated_field {
                config.max_saturated_fraction = value;
            } else {
                config.all_fraction = value;
            }
            config.validate()
        };
        for saturated_field in [false, true] {
            for bad in [0.0, -0.25, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.5] {
                assert!(
                    matches!(
                        with(bad, saturated_field),
                        Err(ChangeError::InvalidParams { .. })
                    ),
                    "{bad} accepted (max_saturated_fraction: {saturated_field})"
                );
            }
            for good in [1.0, 0.5, 1e-9] {
                assert_eq!(
                    with(good, saturated_field),
                    Ok(()),
                    "{good} rejected (max_saturated_fraction: {saturated_field})"
                );
            }
        }
    }

    /// The reference-spread floor must be finite and non-negative; zero is
    /// a legal floor (it disables the check) and is not the same as negative.
    #[test]
    fn the_reference_spread_floor_admits_zero_and_rejects_negative_or_non_finite() {
        let with = |min_reference_std: f64| {
            ChangeConfig {
                min_reference_std,
                ..ChangeConfig::spike_defaults()
            }
            .validate()
        };
        for bad in [
            -1.0,
            -f64::MIN_POSITIVE,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                matches!(with(bad), Err(ChangeError::InvalidParams { .. })),
                "{bad} accepted"
            );
        }
        for good in [0.0, 2.0] {
            assert_eq!(with(good), Ok(()), "{good} rejected");
        }
    }

    /// `max_saturated_fraction` is a strict bound: exactly a quarter of the
    /// 32 × 24 = 768 pairs (192) clipped is still compared; one more (193)
    /// is `Saturated`.
    #[test]
    fn exactly_the_saturation_budget_is_still_compared() {
        let clipped = |extra: bool| {
            let mut frame = textured();
            for (i, slot) in frame.iter_mut().enumerate() {
                if i % 4 == 0 || (extra && i == 1) {
                    *slot = 255;
                }
            }
            frame
        };
        assert_eq!(0.25 * f64::from(W * H), 192.0);

        let mut d = detector();
        d.update(&observation(7, 0, clipped(false), PixelFormat::Mono8));
        let mask = d.update(&observation(7, 1, clipped(false), PixelFormat::Mono8));
        assert_eq!(
            mask,
            ChangeMask::Regions(Vec::new()),
            "{:?}",
            d.last_report()
        );
        assert_eq!(d.last_report().saturated_pixels, 192);
        assert_eq!(d.last_report().usable_pixels, 768 - 192);

        let mut d = detector();
        d.update(&observation(7, 0, clipped(true), PixelFormat::Mono8));
        assert_eq!(
            d.update(&observation(7, 1, clipped(true), PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(d.last_report().degraded, Some(DegradeReason::Saturated));
    }

    /// A current frame that is one flat grey over a textured reference is
    /// explained by `cur = 0·ref + 128` exactly: the least-squares numerator
    /// `n·Σxy − Σx·Σy = n·128·Σx − Σx·128·n` is zero, so the gain is exactly
    /// `0`, which is not a usable (strictly positive) gain.
    #[test]
    fn a_zero_gain_fit_is_not_a_photometric_fit() {
        let reference = textured();
        let flat = vec![128_u8; (W * H) as usize];
        let fit = photometric::fit(&reference, &flat).expect("fit");
        assert_eq!(
            fit.gain.to_bits(),
            0.0_f64.to_bits(),
            "precondition: {fit:?}"
        );

        let mut d = detector();
        d.update(&observation(7, 0, reference, PixelFormat::Mono8));
        assert_eq!(
            d.update(&observation(7, 1, flat, PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(
            d.last_report().degraded,
            Some(DegradeReason::NoPhotometricFit)
        );
    }

    /// `min_reference_std` is a strict floor. Columns alternating 100 / 104
    /// have mean 102 and population σ exactly 2 (every deviation is ±2), equal to the
    /// default floor: that reference is compared. A floor one ulp
    /// above 2 rejects the same reference as too flat.
    #[test]
    fn a_reference_exactly_at_the_spread_floor_is_compared() {
        let striped: Vec<u8> = (0..W * H)
            .map(|i| if i % 2 == 0 { 100 } else { 104 })
            .collect();

        let mut d = detector();
        d.update(&observation(7, 0, striped.clone(), PixelFormat::Mono8));
        let mask = d.update(&observation(7, 1, striped.clone(), PixelFormat::Mono8));
        assert_eq!(
            mask,
            ChangeMask::Regions(Vec::new()),
            "{:?}",
            d.last_report()
        );
        let fit = d.last_report().fit.expect("fit");
        assert_eq!(fit.reference_std, 2.0);

        let config = ChangeConfig {
            min_reference_std: 2.0_f64.next_up(),
            ..ChangeConfig::spike_defaults()
        };
        let mut d =
            RefDiffChangeDetector::new(SourceId::new(7), camera(), config).expect("detector");
        d.update(&observation(7, 0, striped.clone(), PixelFormat::Mono8));
        assert_eq!(
            d.update(&observation(7, 1, striped, PixelFormat::Mono8)),
            ChangeMask::All
        );
        assert_eq!(
            d.last_report().degraded,
            Some(DegradeReason::ReferenceTooFlat)
        );
    }

    /// `max_regions` is a strict bound: the single patch of
    /// `a_bounded_patch_is_localised` is still reported when the budget is
    /// exactly one region.
    #[test]
    fn exactly_max_regions_components_are_still_reported() {
        let config = ChangeConfig {
            max_regions: 1,
            ..ChangeConfig::spike_defaults()
        };
        let mut d =
            RefDiffChangeDetector::new(SourceId::new(7), camera(), config).expect("detector");
        d.update(&observation(7, 0, textured(), PixelFormat::Mono8));
        let mut changed = textured();
        for v in 8..16_u32 {
            for u in 10..20_u32 {
                if let Some(slot) = changed.get_mut((v * W + u) as usize) {
                    *slot = slot.saturating_add(25);
                }
            }
        }
        let mask = d.update(&observation(7, 1, changed, PixelFormat::Mono8));
        let ChangeMask::Regions(regions) = mask else {
            panic!("expected one region, got All: {:?}", d.last_report());
        };
        assert_eq!(regions.len(), 1);
    }

    /// Radius 1 is a 3 × 3 window. A single residual of 9 at the centre of
    /// a 5 × 5 frame gives a box mean of exactly 1 to the nine pixels whose
    /// window holds it (u, v ∈ 1..=3) and 0 to the sixteen border pixels.
    #[test]
    fn a_radius_one_window_spans_three_pixels() {
        let mut residual = vec![0.0_f64; 25];
        residual[2 * 5 + 2] = 9.0;
        let grey = vec![128_u8; 25];
        let flagged =
            box_mean_over_threshold(&residual, 5, 5, 1, 0.5, &grey, &grey).expect("flags");
        let expected: Vec<bool> = (0..25)
            .map(|i| (1..=3).contains(&(i % 5)) && (1..=3).contains(&(i / 5)))
            .collect();
        assert_eq!(flagged, expected);
    }

    /// The bottom edge clamps to the last row rather than reading past it.
    /// On a 3 × 3 frame whose bottom row has residual 1, a bottom-row pixel's
    /// 3 × 3 window covers rows {1, 2, 2} — six residual-1 samples, mean 2/3 —
    /// while a middle-row pixel's covers rows {0, 1, 2} — mean 1/3. With a
    /// threshold of ½ exactly the bottom row is flagged.
    #[test]
    fn the_bottom_edge_clamps_to_the_last_row() {
        let residual = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let grey = [128_u8; 9];
        let flagged =
            box_mean_over_threshold(&residual, 3, 3, 1, 0.5, &grey, &grey).expect("flags");
        assert_eq!(
            flagged,
            [false, false, false, false, false, false, true, true, true]
        );
    }

    /// The box mean must *exceed* the threshold: a uniform residual of 1
    /// averages to exactly 1 over every 5 × 5 window, which a threshold of 1
    /// does not flag and a threshold just below 1 flags everywhere.
    #[test]
    fn a_box_mean_equal_to_the_threshold_is_not_flagged() {
        let residual = vec![1.0_f64; 25];
        let grey = vec![128_u8; 25];
        let at = box_mean_over_threshold(&residual, 5, 5, 2, 1.0, &grey, &grey).expect("flags");
        assert_eq!(at, vec![false; 25]);
        let below =
            box_mean_over_threshold(&residual, 5, 5, 2, 0.999, &grey, &grey).expect("flags");
        assert_eq!(below, vec![true; 25]);
    }

    #[test]
    fn invalid_config_is_rejected() {
        let bad = ChangeConfig {
            residual_threshold: 0.0,
            ..ChangeConfig::spike_defaults()
        };
        assert!(RefDiffChangeDetector::new(SourceId::new(7), camera(), bad).is_err());
        let bad = ChangeConfig {
            all_fraction: 1.5,
            ..ChangeConfig::spike_defaults()
        };
        assert!(bad.validate().is_err());
    }
}
