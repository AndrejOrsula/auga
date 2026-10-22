//! synthetic fixture — measurements of the change detector.
//!
//! Every number below comes from running [`RefDiffChangeDetector`] over the
//! committed `fixtures/change_scene` fixture, rendered offline by Blender
//! 5.2.0 LTS from fixed nadir cameras over the generated scene arena bed
//! (`assets/render_change_scene.py`; provenance in each group's
//! `session.manifest`). There are **two groups**, and the difference between
//! them is itself one of the measured results.
//!
//! # Group `bed` (`fixtures/change_scene/`) — 20 frames, bed-only framing
//!
//! the four fixture states are frames 0–3 (reference, deformation-only, illumination-only, both); frame 4 is the degrade-safe camera-moved case; frames 5–19 are four sweeps that measure the detector's limits:
//!
//! * A — deformation amplitude, 1 mm … 40 mm, at fixed light;
//! * B — illumination *gain*, the 600 W spot dimmed to 90 / 75 / 50 / 25 /
//!   10 % at fixed geometry;
//! * C — illumination *geometry*, the spot translated 0.05 … 1.80 m at fixed
//!   terrain (this is the axis that breaks it);
//! * D — how far the "fixed" camera must move before the detector notices.
//!
//! # Group `rover` (`fixtures/change_scene/rover/`) — 6 frames, rover in frame
//!
//! Sweep B again, byte-for-byte the same illumination states and optics, from
//! a centred station so the metallic rover (`Rover_Proxy` and the four
//! `Rover_Wheel_*` meshes, all carrying `Rover_Mat`) enters frame. Geometry is
//! identical in every frame, so **every region reported over this group is a
//! false positive**. Sweep B's zero is a property of a bed-only, clip-free
//! frame — not of the affine model alone — and
//! `specular_scene_content_breaks_the_gain_invariance` pins the non-zero
//! numbers that prove it, together with **where** those false positives sit:
//! entirely on the metal down to ×0.50, 31 % / 59 % of the flagged area off it
//! (on bed) at ×0.25 / ×0.10.
//!
//! Run with `--nocapture` to see the full tables; the assertions below encode
//! the behavior, and `detector_output_is_bit_stable` /
//! `rover_group_output_is_bit_stable` pin each sequence with a BLAKE3 digest.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use auga_core::map::Aabb;
use auga_core::seam::ingest::{ImageBuf, Observation, Payload, PixelFormat};
use auga_core::{
    Buf, ChangeDetector, ChangeMask, Intrinsics, Pose, PositiveFinite, Rotation, Sensor, SourceId,
    Timestamp, World,
};
use auga_fusion::change::{
    ChangeConfig, ChangeError, DegradeReason, FixedCameraModel, GroundBand, ImageBox,
    RefDiffChangeDetector,
};

/// The camera this fixture was rendered from.
const CAMERA_SOURCE: SourceId = SourceId::new(1);

#[test]
fn window_radius_is_bounded_without_rejecting_the_limit() {
    let base = ChangeConfig::spike_defaults();
    for radius in [17, u32::MAX] {
        assert_eq!(
            ChangeConfig {
                window_radius: radius,
                ..base
            }
            .validate(),
            Err(ChangeError::InvalidParams {
                what: "window_radius must be at most 16",
            }),
            "radius {radius} must be rejected with the documented error"
        );
    }
    assert!(
        ChangeConfig {
            window_radius: 16,
            ..base
        }
        .validate()
        .is_ok()
    );
}

/// Elevation band the detector cuts region rays against, world metres. The
/// generated scene relief is `±0.5 · DISPLACE_STRENGTH = ±0.09 m`; ±0.15 m is a
/// deliberately conservative operator bound, not a measurement.
const GROUND_MIN_Z: f64 = -0.15;
/// See [`GROUND_MIN_Z`].
const GROUND_MAX_Z: f64 = 0.15;

// Fixture loading

struct FrameSpec {
    index: usize,
    name: String,
    fields: BTreeMap<String, String>,
}

impl FrameSpec {
    fn num(&self, key: &str) -> f64 {
        self.fields
            .get(key)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or_else(|| panic!("frame {} has no numeric `{key}`", self.index))
    }
}

struct Fixture {
    /// Which committed group this is: `"bed"` or `"rover"`.
    label: &'static str,
    dir: PathBuf,
    width: u32,
    height: u32,
    frames: Vec<FrameSpec>,
    /// The group's renderer-derived reference mask, row major.
    ///
    /// * `bed` — `truth.mask_u8`, the crater disc, from the Cycles **Position**
    ///   pass: the deformation that is to be localised, so coverage of it is
    ///   **recall of a real change**.
    /// * `rover` — `specular.mask_u8`, every pixel showing the metallic
    ///   `Rover_Mat`, from the Cycles **Material Index** pass. That is a
    ///   *material* criterion: it covers `Rover_Proxy` **and** the four
    ///   `Rover_Wheel_*` meshes, whose lower halves an elevation criterion
    ///   would miss. Nothing in that group changes, so this mask is not a truth
    ///   region at all — it is the reference against which "how much of the
    ///   flagged area is on the metal" is measured.
    ///
    /// Both come from a data pass of the group's reference frame; the detector
    /// consumes only the `Mono8` plane, so neither is circular.
    mask: Vec<bool>,
    mask_pixels: u64,
    crater_x: f64,
    crater_y: f64,
    crater_r: f64,
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/change_scene")
}

/// Parses `key value key value …` tail tokens into a map.
fn pairs(tokens: &[&str]) -> BTreeMap<String, String> {
    tokens
        .chunks_exact(2)
        .map(|kv| (kv[0].to_owned(), kv[1].to_owned()))
        .collect()
}

/// Loads one committed group. `mask_key` is the manifest line that declares
/// the group's mask (`truth_mask` for `bed`, `specular_mask` for `rover`) and
/// `mask_file` the plane it names.
fn load_group(
    label: &'static str,
    dir: PathBuf,
    expected_frames: usize,
    mask_key: &str,
    mask_file: &str,
) -> Fixture {
    let manifest = fs::read_to_string(dir.join("session.manifest")).expect("session.manifest");

    let (mut width, mut height) = (0_u32, 0_u32);
    let (mut cx, mut cy, mut cr) = (f64::NAN, f64::NAN, f64::NAN);
    let mut mask_pixels = u64::MAX;
    let mut frames = Vec::new();

    for line in manifest.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("resolution") => {
                width = t[1].parse().expect("width");
                height = t[2].parse().expect("height");
            }
            Some("deform_center_x") => {
                let m = pairs(&t);
                cx = m["deform_center_x"].parse().expect("cx");
                cy = m["deform_center_y"].parse().expect("cy");
                cr = m["deform_radius"].parse().expect("r");
            }
            Some(key) if key == mask_key => {
                mask_pixels = pairs(&t[2..])["pixels"].parse().expect("mask pixels");
            }
            Some("frame") => {
                let index: usize = t[1].parse().expect("frame index");
                let m = pairs(&t[2..]);
                frames.push(FrameSpec {
                    index,
                    name: m["name"].clone(),
                    fields: m,
                });
            }
            _ => {}
        }
    }
    assert!(width > 0 && height > 0, "manifest declares no resolution");
    assert_eq!(
        frames.len(),
        expected_frames,
        "group `{label}` should carry {expected_frames} frames"
    );
    assert_ne!(mask_pixels, u64::MAX, "manifest declares no `{mask_key}`");

    let mask_bytes = fs::read(dir.join(mask_file)).expect("mask plane");
    assert_eq!(mask_bytes.len(), (width * height) as usize);
    let mask: Vec<bool> = mask_bytes.iter().map(|&b| b != 0).collect();
    assert_eq!(
        mask.iter().filter(|&&t| t).count() as u64,
        mask_pixels,
        "manifest `{mask_key}` pixel count disagrees with the plane"
    );

    Fixture {
        label,
        dir,
        width,
        height,
        frames,
        mask,
        mask_pixels,
        crater_x: cx,
        crater_y: cy,
        crater_r: cr,
    }
}

/// The main 20-frame, bed-only group.
fn load_fixture() -> Fixture {
    load_group("bed", fixture_root(), 20, "truth_mask", "truth.mask_u8")
}

/// The 6-frame pure-gain group with the specular rover in frame.
fn load_rover_fixture() -> Fixture {
    let fx = load_group(
        "rover",
        fixture_root().join("rover"),
        6,
        "specular_mask",
        "specular.mask_u8",
    );
    // What the mask IS, checked rather than assumed: the pixels showing the
    // metallic material, from a renderer data pass the detector never sees.
    // Both halves matter — "material" is what makes the spill statistic mean
    // "off the metal", and "Material Index pass" is what makes it non-circular.
    let manifest =
        fs::read_to_string(fx.dir.join("session.manifest")).expect("rover session.manifest");
    for declared in [
        "specular_material Rover_Mat metallic 0.69999998807907104 roughness 0.40000000596046448",
        "specular_mask_source cycles_material_index_pass pass_index 1",
        "specular_material_objects Rover_Proxy,Rover_Wheel_0,Rover_Wheel_1,\
         Rover_Wheel_2,Rover_Wheel_3",
    ] {
        assert!(
            manifest.contains(declared),
            "the rover manifest must declare `{declared}`"
        );
    }

    // The whole point of this group is that ONLY the light level differs, so
    // that every reported region is unambiguously a false positive. Assert it
    // from the manifest rather than trusting the render script.
    for spec in &fx.frames {
        assert_eq!(spec.num("deform_amplitude"), 0.0, "{} deformed", spec.name);
        assert_eq!(spec.num("light_dx"), 0.0, "{} moved the light", spec.name);
        assert_eq!(spec.num("cam_dx"), 0.0, "{} moved the camera", spec.name);
        assert_eq!(spec.num("cam_dy"), 0.0, "{} moved the camera", spec.name);
    }
    fx
}

impl Fixture {
    fn image(&self, spec: &FrameSpec) -> ImageBuf {
        let path = self.dir.join(&spec.fields["file"]);
        let bytes = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        ImageBuf::new(
            self.width,
            self.height,
            PixelFormat::Mono8,
            Buf::from_vec(bytes),
        )
        .expect("image buffer")
    }

    fn observation(&self, spec: &FrameSpec) -> Observation {
        Observation {
            source: CAMERA_SOURCE,
            seq: spec.index as u64,
            stamp: Timestamp::from_nanos(spec.index as i64 * 1_000_000),
            payload: Payload::Image(self.image(spec)),
        }
    }

    fn by_name(&self, name: &str) -> &FrameSpec {
        self.frames
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no frame named {name}"))
    }

    /// The detector, configured from the manifest's own camera parameters —
    /// the test never hard-codes an intrinsic or a pose.
    fn detector(&self, config: ChangeConfig) -> RefDiffChangeDetector {
        let r = self.by_name("reference");
        let intrinsics = Intrinsics::new(
            self.width,
            self.height,
            PositiveFinite::new(r.num("fx")).expect("fx"),
            PositiveFinite::new(r.num("fy")).expect("fy"),
            r.num("cx"),
            r.num("cy"),
        )
        .expect("intrinsics");
        let rotation =
            Rotation::from_quaternion(r.num("qw"), r.num("qx"), r.num("qy"), r.num("qz"))
                .expect("rotation");
        let pose = Pose::<Sensor, World>::from_parts(
            CAMERA_SOURCE,
            (),
            [r.num("tx"), r.num("ty"), r.num("tz")],
            rotation,
        )
        .expect("finite pose");
        let camera = FixedCameraModel::new(
            intrinsics,
            pose,
            GroundBand::new(GROUND_MIN_Z, GROUND_MAX_Z).expect("band"),
        )
        .expect("camera");
        RefDiffChangeDetector::new(CAMERA_SOURCE, camera, config).expect("detector")
    }
}

// One measurement

#[derive(Debug, Clone)]
struct Measurement {
    name: String,
    degraded: bool,
    regions: Vec<Aabb>,
    /// Fraction of the image covered by the union of the reported boxes.
    boxed_fraction: f64,
    /// Pixels covered by the union of the reported boxes (the exact integer
    /// behind [`Self::boxed_fraction`]).
    boxed_pixels: u64,
    /// `|boxes ∩ mask| / |mask|` — **how much of the group's mask the boxes
    /// cover**.
    ///
    /// On `bed` the mask is the crater, so this is *recall of a real change*.
    /// On `rover` there is no change to recall: it says how much of the metal
    /// got flagged, and it **rises as the boxes spill off the metal**, because
    /// a box that grows in every direction covers more of the body *and* more
    /// of the bed. It is therefore **not** a localisation statistic — see
    /// [`Self::flagged_on_mask`], which is.
    mask_coverage: f64,
    /// `|boxes ∩ mask| / |boxes|` — **how much of the flagged area is on the
    /// group's mask**. `1 − flagged_on_mask` is the *spill* off it.
    ///
    /// This is the statistic that answers "are the false positives confined to
    /// the rover?", and it moves the right way: it *falls* as the boxes spill.
    /// `0.0` when nothing is flagged.
    flagged_on_mask: f64,
    /// The exact integer numerator of both fractions above, `|boxes ∩ mask|`,
    /// so either can be pinned without a tolerance.
    on_mask_pixels: u64,
    /// Intersection-over-union of the reported boxes with the group's mask.
    iou: f64,
    /// Fitted photometric gain (`1.0` means "no intensity change").
    gain: f64,
    /// Threshold actually applied, reference grey levels.
    threshold: f64,
    /// The reported image-space boxes (empty when degraded).
    image_regions: Vec<ImageBox>,
    /// Pixels the comparison had to discard because one of the two samples
    /// was clipped at 0 or 255.
    saturated_pixels: u64,
}

/// Runs one frame against a detector freshly primed on the reference frame,
/// so every measurement is independent of the order the sweeps are read in.
fn measure(fx: &Fixture, spec: &FrameSpec, config: ChangeConfig) -> Measurement {
    let mut detector = fx.detector(config);
    let reference = fx.by_name("reference");
    assert_eq!(
        detector.update(&fx.observation(reference)),
        ChangeMask::All,
        "priming an empty detector must report All"
    );
    let mask = detector.update(&fx.observation(spec));
    let report = detector.last_report();

    let (w, h) = (fx.width as usize, fx.height as usize);
    let mut covered = vec![false; w * h];
    for b in &report.image_regions {
        for v in b.min_v..=b.max_v {
            for u in b.min_u..=b.max_u {
                covered[v as usize * w + u as usize] = true;
            }
        }
    }
    let inter = covered
        .iter()
        .zip(fx.mask.iter())
        .filter(|&(&c, &t)| c && t)
        .count() as f64;
    let union = covered
        .iter()
        .zip(fx.mask.iter())
        .filter(|&(&c, &t)| c || t)
        .count() as f64;

    let regions = match &mask {
        ChangeMask::Regions(r) => r.clone(),
        _ => Vec::new(),
    };
    let boxed_pixels = covered.iter().filter(|&&c| c).count() as u64;
    Measurement {
        name: spec.name.clone(),
        degraded: mask == ChangeMask::All,
        regions,
        boxed_fraction: report.boxed_fraction(fx.width, fx.height),
        boxed_pixels,
        mask_coverage: inter / (fx.mask_pixels as f64),
        flagged_on_mask: if boxed_pixels > 0 {
            inter / (boxed_pixels as f64)
        } else {
            0.0
        },
        on_mask_pixels: inter as u64,
        iou: if union > 0.0 { inter / union } else { 0.0 },
        gain: report.fit.map_or(f64::NAN, |f| f.gain),
        threshold: report.effective_threshold,
        image_regions: report.image_regions.clone(),
        saturated_pixels: report.saturated_pixels,
    }
}

/// Independent f64 ray/plane oracle for the camera lift. It uses the manifest
/// quaternion directly and applies the quaternion vector formula, rather than
/// calling the production camera or rounding helpers.
fn oracle_lift(fx: &Fixture, region: ImageBox) -> ([f64; 3], [f64; 3]) {
    let reference = fx.by_name("reference");
    let mut q = [
        reference.num("qw"),
        reference.num("qx"),
        reference.num("qy"),
        reference.num("qz"),
    ];
    let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut q {
        *v /= norm;
    }
    let rotate = |v: [f64; 3]| {
        let u = [q[1], q[2], q[3]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let uv = cross(u, v);
        let uuv = cross(u, uv);
        [
            v[0] + 2.0 * (q[0] * uv[0] + uuv[0]),
            v[1] + 2.0 * (q[0] * uv[1] + uuv[1]),
            v[2] + 2.0 * (q[0] * uv[2] + uuv[2]),
        ]
    };
    let origin = [
        reference.num("tx"),
        reference.num("ty"),
        reference.num("tz"),
    ];
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for plane in [GROUND_MIN_Z, GROUND_MAX_Z] {
        for (u, v) in [
            (f64::from(region.min_u), f64::from(region.min_v)),
            (f64::from(region.max_u) + 1.0, f64::from(region.min_v)),
            (f64::from(region.min_u), f64::from(region.max_v) + 1.0),
            (f64::from(region.max_u) + 1.0, f64::from(region.max_v) + 1.0),
        ] {
            let sensor = [
                (u - reference.num("cx")) / reference.num("fx"),
                (v - reference.num("cy")) / reference.num("fy"),
                1.0,
            ];
            let direction = rotate(sensor);
            let t = (plane - origin[2]) / direction[2];
            assert!(t > 0.0 && t.is_finite());
            for axis in 0..3 {
                let point = origin[axis] + t * direction[axis];
                lo[axis] = lo[axis].min(point);
                hi[axis] = hi[axis].max(point);
            }
        }
    }
    lo[2] = GROUND_MIN_Z;
    hi[2] = GROUND_MAX_Z;
    (lo, hi)
}

fn oracle_lower(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) > value {
        if rounded == 0.0 {
            f32::from_bits(0x8000_0001)
        } else if rounded.is_sign_positive() {
            f32::from_bits(rounded.to_bits() - 1)
        } else {
            f32::from_bits(rounded.to_bits() + 1)
        }
    } else {
        rounded
    }
}

fn oracle_upper(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) < value {
        if rounded == 0.0 {
            f32::from_bits(1)
        } else if rounded.is_sign_positive() {
            f32::from_bits(rounded.to_bits() + 1)
        } else {
            f32::from_bits(rounded.to_bits() - 1)
        }
    } else {
        rounded
    }
}

#[test]
fn lifted_boxes_match_independent_f64_oracle_and_contain_its_bounds() {
    for fx in [load_fixture(), load_rover_fixture()] {
        let config = ChangeConfig::spike_defaults();
        for spec in &fx.frames {
            let measurement = measure(&fx, spec, config);
            assert_eq!(
                measurement.regions.len(),
                measurement.image_regions.len(),
                "{}",
                spec.name
            );
            for (aabb, image_box) in measurement.regions.iter().zip(&measurement.image_regions) {
                let (lo, hi) = oracle_lift(&fx, *image_box);
                for axis in 0..3 {
                    assert_eq!(
                        aabb.min()[axis].to_bits(),
                        oracle_lower(lo[axis]).to_bits(),
                        "{} lower axis {axis}",
                        spec.name
                    );
                    assert_eq!(
                        aabb.max()[axis].to_bits(),
                        oracle_upper(hi[axis]).to_bits(),
                        "{} upper axis {axis}",
                        spec.name
                    );
                    assert!(
                        f64::from(aabb.min()[axis]) <= lo[axis],
                        "{} lower axis {axis}",
                        spec.name
                    );
                    assert!(
                        f64::from(aabb.max()[axis]) >= hi[axis],
                        "{} upper axis {axis}",
                        spec.name
                    );
                }
            }
        }
    }
}

/// The union of the reported world boxes, or `None` when there are none.
fn world_union(regions: &[Aabb]) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for r in regions {
        for a in 0..3 {
            lo[a] = lo[a].min(f64::from(r.min()[a]));
            hi[a] = hi[a].max(f64::from(r.max()[a]));
        }
    }
    (!regions.is_empty()).then_some((lo, hi))
}

fn table(fx: &Fixture, config: ChangeConfig) -> Vec<Measurement> {
    let rows: Vec<Measurement> = fx.frames.iter().map(|s| measure(fx, s, config)).collect();
    println!(
        "\n{:<16} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}  answer",
        "frame", "amp[mm]", "gain", "tau", "flag%", "recall", "IoU"
    );
    for (row, spec) in rows.iter().zip(fx.frames.iter()) {
        println!(
            "{:<16} {:>7.2} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3}  {}",
            row.name,
            spec.num("deform_amplitude") * 1000.0,
            row.gain,
            row.threshold,
            100.0 * row.boxed_fraction,
            row.mask_coverage,
            row.iou,
            if row.degraded {
                "All".to_owned()
            } else {
                format!("Regions({})", row.regions.len())
            }
        );
    }
    rows
}

// Known deformation is localised

/// The headline case: a 20 mm raised-cosine pit of radius 0.25 m at a known
/// world position, same light as the reference.
#[test]
fn a_known_deformation_is_localised() {
    let fx = load_fixture();
    let m = measure(&fx, fx.by_name("deform"), ChangeConfig::spike_defaults());
    println!(
        "deform: regions={} flagged={:.3}% recall={:.3} IoU={:.3} truth={:.3}%",
        m.regions.len(),
        100.0 * m.boxed_fraction,
        m.mask_coverage,
        m.iou,
        100.0 * (fx.mask_pixels as f64) / f64::from(fx.width * fx.height),
    );
    assert!(!m.degraded, "must localise, not degrade");
    assert_eq!(m.regions.len(), 1, "one deformation, one region");

    // Contains the truth region…
    assert!(m.mask_coverage > 0.90, "recall {}", m.mask_coverage);
    // …and is not grossly larger than it.
    assert!(m.iou > 0.75, "IoU {}", m.iou);
    let truth_fraction = (fx.mask_pixels as f64) / f64::from(fx.width * fx.height);
    assert!(
        m.boxed_fraction < 2.0 * truth_fraction,
        "flagged {} vs truth {truth_fraction}",
        m.boxed_fraction
    );

    // World-space localisation against the analytically known footprint.
    let (lo, hi) = world_union(&m.regions).expect("a world region");
    let centre = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    let centroid_error =
        ((centre[0] - fx.crater_x).powi(2) + (centre[1] - fx.crater_y).powi(2)).sqrt();
    let extent_x = hi[0] - lo[0];
    let extent_y = hi[1] - lo[1];
    println!(
        "deform world: centre=({:.4}, {:.4}) truth=({:.4}, {:.4}) err={:.4} m  \
         extent=({:.4}, {:.4}) truth diameter={:.4} m",
        centre[0],
        centre[1],
        fx.crater_x,
        fx.crater_y,
        centroid_error,
        extent_x,
        extent_y,
        2.0 * fx.crater_r
    );
    assert!(centroid_error < 0.05, "centroid error {centroid_error} m");
    for extent in [extent_x, extent_y] {
        assert!(
            extent > 1.5 * fx.crater_r && extent < 3.0 * fx.crater_r,
            "extent {extent} m against a {} m diameter truth",
            2.0 * fx.crater_r
        );
    }
    assert!((lo[2] - GROUND_MIN_Z).abs() < 1e-5 && (hi[2] - GROUND_MAX_Z).abs() < 1e-5);
}

/// Sweep A: the deformation amplitude at which localisation appears. Reported,
/// not tuned — the assertions only require monotone behaviour plus the two
/// endpoints (nothing at 1 mm, essentially everything at 40 mm).
#[test]
fn deformation_amplitude_operating_envelope() {
    let fx = load_fixture();
    let config = ChangeConfig::spike_defaults();
    let names = [
        "amp_0001", "amp_0025", "amp_0050", "amp_0100", "deform", "amp_0400",
    ];
    let mut recalls = Vec::new();
    println!("\nsweep A — deformation amplitude (light unchanged)");
    for name in names {
        let spec = fx.by_name(name);
        let m = measure(&fx, spec, config);
        println!(
            "  amp {:>6.2} mm -> regions={:<4} flagged={:>6.3}% recall={:.3} IoU={:.3}",
            spec.num("deform_amplitude") * 1000.0,
            if m.degraded {
                "All".to_owned()
            } else {
                m.regions.len().to_string()
            },
            100.0 * m.boxed_fraction,
            m.mask_coverage,
            m.iou
        );
        recalls.push(m.mask_coverage);
    }
    // Below the 8-bit quantisation floor there is nothing to see: a 1 mm pit
    // over a 0.25 m radius tilts the surface by 0.0126 rad, well under one
    // grey level after the sRGB encode.
    assert_eq!(recalls[0], 0.0, "1 mm must be invisible, not guessed at");
    // Well above it, the footprint is recovered essentially completely.
    assert!(recalls[5] > 0.95, "40 mm recall {}", recalls[5]);
    // Sensitivity increases with amplitude.
    for pair in recalls.windows(2) {
        assert!(
            pair[1] >= pair[0],
            "recall must not fall with amplitude: {recalls:?}"
        );
    }
}

// Pure illumination change is not terrain change

/// The headline illumination case: identical geometry, the 600 W spot dimmed
/// to 50 % — a 25 % drop in mean image level (155.6 → 113.7 of 255).
///
/// **The zero asserted here is conditional on the frame.** It holds *on a
/// bed-only, clip-free frame*: the `bed` group images terrain only, and no
/// pixel of its reference is clipped. The identical dimming with the metallic
/// rover in frame reports **1 region covering 1.497 % of the image**, and
/// **every one of those 414 pixels is on the metal** — see
/// `specular_scene_content_breaks_the_gain_invariance`, which pins both
/// numbers. `regions.is_empty()` below is therefore a statement about this
/// scene, not about the affine model.
#[test]
fn a_pure_illumination_change_reports_no_terrain_change() {
    let fx = load_fixture();
    let m = measure(&fx, fx.by_name("illum_dim"), ChangeConfig::spike_defaults());
    println!(
        "illum_dim: gain={:.3} tau={:.3} regions={} flagged={:.4}%",
        m.gain,
        m.threshold,
        m.regions.len(),
        100.0 * m.boxed_fraction
    );
    assert!(!m.degraded, "a dimming must not even cost the optimisation");
    assert!(
        m.regions.is_empty(),
        "false-positive regions {:?}",
        m.regions
    );
    assert_eq!(m.boxed_fraction, 0.0, "false-positive area must be zero");
    assert!(
        m.gain < 0.8,
        "the dimming must actually be in the frame: gain {}",
        m.gain
    );
}

/// Sweep B: the whole dimming range, 90 % down to 10 % of the authored 600 W.
/// Zero false positives across a 10× gain range **on a bed-only, clip-free
/// frame**.
///
/// The qualification is load-bearing and measured, not hedging: the affine
/// model is exact for a global intensity transform *in the encoded domain*,
/// and neither a specular body nor a clipped pixel obeys one.
/// `specular_scene_content_breaks_the_gain_invariance` runs this same sweep
/// with the metallic rover in frame and gets 0.000 / 0.825 / 1.497 / 5.046 /
/// 8.749 % flagged, of which 100 / 100 / 68.6 / 41.1 % is on the metal at
/// ×0.75 / ×0.50 / ×0.25 / ×0.10. Both results are true; only together are
/// they the operating envelope.
#[test]
fn illumination_gain_sweep_has_zero_false_positives() {
    let fx = load_fixture();
    let config = ChangeConfig::spike_defaults();
    println!("\nsweep B — illumination gain (geometry unchanged)");
    for name in ["gain_090", "gain_075", "illum_dim", "gain_025", "gain_010"] {
        let spec = fx.by_name(name);
        let m = measure(&fx, spec, config);
        println!(
            "  light x{:.2} -> gain={:.3} tau={:.3} regions={:<4} flagged={:.4}%",
            spec.num("light_scale"),
            m.gain,
            m.threshold,
            if m.degraded {
                "All".to_owned()
            } else {
                m.regions.len().to_string()
            },
            100.0 * m.boxed_fraction
        );
        assert!(!m.degraded, "{name} degraded");
        assert!(m.regions.is_empty(), "{name} produced {:?}", m.regions);
    }
}

// Scene content is a failure axis

/// The rover-in-frame pure-gain sweep, pinned:
/// `(frame, light scale, regions, pixels covered by the reported boxes, of
/// those the pixels that are ON the metal)`.
///
/// These are **false positives**: the group's geometry is byte-identically the
/// same in every frame (asserted in `load_rover_fixture`), so there is no
/// change to find. The numbers are a measurement of the detector's scene-
/// content sensitivity, not a target — if they move in **either** direction
/// the envelope changed and must be re-reported.
///
/// The fifth column is the numerator of the **localisation** statistic. The
/// two it produces answer different questions and move in opposite directions,
/// so both are pinned and neither may stand in for the other:
///
/// * `on_mask / box_area` — **how much of the flagged area is on the metal.**
///   This is the spill measurement; `1 −` it is the fraction that landed on
///   bed. It *falls* as the false positives spread.
/// * `on_mask / mask_area` — how much of the metal got flagged
///   ([`Measurement::mask_coverage`]). It *rises* as they spread, because a
///   box growing in every direction covers more metal *and* more bed, so it
///   differs from the spill measure above.
const ROVER_GAIN_SWEEP: [(&str, f64, usize, u64, u64); 5] = [
    ("gain_090", 0.90, 0, 0, 0),
    ("gain_075", 0.75, 1, 228, 228),
    ("illum_dim", 0.50, 1, 414, 414),
    ("gain_025", 0.25, 1, 1395, 957),
    ("gain_010", 0.10, 1, 2419, 995),
];

/// **The scene-content axis of the operating envelope.**
///
/// `illumination_gain_sweep_has_zero_false_positives` is true on a bed-only,
/// clip-free frame. Change nothing but the camera station — same optics, same
/// height, same spp, same seed, same 600 W spot, same detector configuration —
/// so that the metallic rover (`Rover_Mat`) enters frame, and the same sweep
/// produces false regions whose area grows monotonically as the light drops. A
/// specular body's shading does not follow the global affine intensity law, so
/// the residual it leaves is real, not noise.
///
/// **The result has two regimes.** Down to ×0.50 —
/// which includes the ×0.50 gain case — every flagged pixel is on the
/// metal: the false positives are *entirely* confined to the rover and a
/// known-rover mask would suppress all of them. Below that they are not: at
/// ×0.25 and ×0.10, 31.4 % and 58.9 % of the flagged area is bed (438 of 1395
/// and 1424 of 2419 pixels). Both halves are pinned below.
#[test]
fn specular_scene_content_breaks_the_gain_invariance() {
    let fx = load_rover_fixture();
    let config = ChangeConfig::spike_defaults();

    // The metal's image bounding box, printed as context for the per-row box
    // extents below. It is NOT a bound on the reported boxes: they are not
    // contained in it, and at ×0.10 the box overruns it by 5 px in u and 21 px
    // in v (printed per row).
    //
    // The bounding box is diagnostic context, not a bound on reported regions.
    // Per-row overrun is printed; the spill and region coverage are pinned.
    // No fixed per-side overrun limit applies to this fixture.
    let (mut su0, mut sv0, mut su1, mut sv1) = (u32::MAX, u32::MAX, 0_u32, 0_u32);
    for (i, &on) in fx.mask.iter().enumerate() {
        if on {
            let (u, v) = ((i as u32) % fx.width, (i as u32) / fx.width);
            su0 = su0.min(u);
            sv0 = sv0.min(v);
            su1 = su1.max(u);
            sv1 = sv1.max(v);
        }
    }
    println!(
        "\nrover group — specular body (every pixel showing `Rover_Mat`): {} px \
         ({:.3} % of frame), image bbox u∈[{su0},{su1}] v∈[{sv0},{sv1}]",
        fx.mask_pixels,
        100.0 * (fx.mask_pixels as f64) / f64::from(fx.width * fx.height),
    );
    println!(
        "sweep B, rover in frame (geometry identical in every frame — every \
         region below is a FALSE POSITIVE)"
    );
    println!(
        "  `on_metal` = on_mask/box_area, the SPILL statistic (1−it is bed); \
         `metal_cov` = on_mask/mask_area, coverage of the body"
    );

    // Measure every row first, then assert: a failing pin must not hide the
    // rest of the table from the reader who has to re-report the envelope.
    let rows: Vec<Measurement> = ROVER_GAIN_SWEEP
        .iter()
        .map(|&(name, ..)| measure(&fx, fx.by_name(name), config))
        .collect();

    for (m, &(_, light_scale, ..)) in rows.iter().zip(ROVER_GAIN_SWEEP.iter()) {
        let boxes: Vec<String> = m
            .image_regions
            .iter()
            .map(|b| format!("u[{},{}] v[{},{}]", b.min_u, b.max_u, b.min_v, b.max_v))
            .collect();
        println!(
            "  light ×{light_scale:.2} -> gain={:.4} tau={:.3} regions={:<4} \
             flagged={:>6.3}% ({:>4} px)  on_metal={:.3} ({:>4} px on, {:>4} off)  \
             metal_cov={:.3}  clipped_pairs={}  box {}",
            m.gain,
            m.threshold,
            if m.degraded {
                "All".to_owned()
            } else {
                m.regions.len().to_string()
            },
            100.0 * m.boxed_fraction,
            m.boxed_pixels,
            m.flagged_on_mask,
            m.on_mask_pixels,
            m.boxed_pixels - m.on_mask_pixels,
            m.mask_coverage,
            m.saturated_pixels,
            if boxes.is_empty() {
                "—".to_owned()
            } else {
                boxes.join(" ")
            },
        );
    }

    let mut previous = 0_u64;
    for (m, &(name, light_scale, want_regions, want_pixels, want_on_mask)) in
        rows.iter().zip(ROVER_GAIN_SWEEP.iter())
    {
        let spec = fx.by_name(name);
        assert_eq!(spec.num("light_scale"), light_scale, "{name} light scale");
        // Never degrades: this is the quiet failure, not the safe one.
        assert!(!m.degraded, "{name} degraded — envelope changed");
        // The pin, in both directions.
        assert_eq!(m.regions.len(), want_regions, "{name} region count");
        assert_eq!(m.boxed_pixels, want_pixels, "{name} flagged pixels");
        assert!(
            (m.boxed_fraction - (want_pixels as f64) / f64::from(fx.width * fx.height)).abs()
                < 1e-12,
            "{name} flagged fraction"
        );
        // The localisation pin, also in both directions: the exact integer
        // `|boxes ∩ metal|`, and the spill fraction it implies.
        assert_eq!(m.on_mask_pixels, want_on_mask, "{name} pixels on the metal");
        let want_on_metal = if want_pixels > 0 {
            (want_on_mask as f64) / (want_pixels as f64)
        } else {
            0.0
        };
        assert!(
            (m.flagged_on_mask - want_on_metal).abs() < 1e-12,
            "{name}: on_metal {} vs pinned {want_on_metal}",
            m.flagged_on_mask
        );
        // Monotone in the dimming: less light, more specular residual.
        assert!(
            m.boxed_pixels >= previous,
            "{name}: false-positive area must not fall as the light drops"
        );
        previous = m.boxed_pixels;

        // Every false region sits ON the metal — the failure is scene content,
        // not a global artefact of the photometric fit. `touches` is the whole
        // localisation assertion and it is load-bearing (see the note above);
        // *containment* is not asserted because it is false in general, and
        // exactly how false is the pinned `on_metal` number, not a comment.
        for b in &m.image_regions {
            let touches = (b.min_v..=b.max_v)
                .any(|v| (b.min_u..=b.max_u).any(|u| fx.mask[(v * fx.width + u) as usize]));
            assert!(
                touches,
                "{name}: region {b:?} does not touch the specular body \
                 (metal bbox u∈[{su0},{su1}] v∈[{sv0},{sv1}])"
            );
        }
    }

    // The two regimes, asserted as such rather than left for a reader to spot
    // in the table: fully contained down to ×0.50, majority-bed at ×0.10.
    let by = |name: &str| {
        rows.iter()
            .zip(ROVER_GAIN_SWEEP.iter())
            .find(|(_, r)| r.0 == name)
            .map(|(m, _)| m)
            .expect("row")
    };
    for name in ["gain_075", "illum_dim"] {
        let m = by(name);
        assert_eq!(
            m.boxed_pixels, m.on_mask_pixels,
            "{name}: down to ×0.50 the false positives are ENTIRELY on the \
             metal — a known-rover mask suppresses all of them"
        );
    }
    assert!(
        by("gain_025").flagged_on_mask < 0.75 && by("gain_010").flagged_on_mask < 0.50,
        "below ×0.50 the spill is the point: on_metal must stay measured, not \
         drift back toward containment"
    );

    // The reference grey levels of the false region are measured here. The reason it
    // matters is that it separates two explanations — the sRGB toe / 8-bit
    // clipping versus genuine non-affine shading. Clipped pairs are excluded
    // from the residual, so clipping is not the *cause*; the range is reported
    // so nobody has to take that on trust.
    let reference: Vec<u8> =
        fs::read(fx.dir.join(&fx.by_name("reference").fields["file"])).expect("reference plane");
    let span = |sel: &dyn Fn(usize) -> bool| -> (u8, u8, u64) {
        let mut lo = u8::MAX;
        let mut hi = u8::MIN;
        let mut clipped = 0_u64;
        for (i, &g) in reference.iter().enumerate() {
            if sel(i) {
                lo = lo.min(g);
                hi = hi.max(g);
                clipped += u64::from(g == 0 || g == 255);
            }
        }
        (lo, hi, clipped)
    };
    let dim = by("illum_dim");
    let mut in_box = vec![false; reference.len()];
    for b in &dim.image_regions {
        for v in b.min_v..=b.max_v {
            for u in b.min_u..=b.max_u {
                in_box[(v * fx.width + u) as usize] = true;
            }
        }
    }
    let (fl, fh, fc) = span(&|i| in_box[i]);
    let (bl, bh, bc) = span(&|i| fx.mask[i]);
    println!(
        "  reference greys — inside the ×0.50 false region: [{fl},{fh}], {fc} clipped; \
         over the whole metal: [{bl},{bh}], {bc} clipped"
    );
    assert_eq!(
        (fl, fh, fc),
        (136, 255, 4),
        "×0.50 false-region grey span moved"
    );
    assert_eq!((bl, bh, bc), (114, 255, 51), "whole-body grey span moved");

    // And the world boxes land on `Rover_Pose`, not on terrain.
    let m = measure(&fx, fx.by_name("illum_dim"), config);
    let (lo, hi) = world_union(&m.regions).expect("a world region");
    println!(
        "  ×0.50 false region, world: x∈[{:.4},{:.4}] y∈[{:.4},{:.4}] \
         (Rover_Pose is at (−1.50, +0.80))",
        lo[0], hi[0], lo[1], hi[1]
    );
    assert!(
        lo[0] > -1.75 && hi[0] < -0.75,
        "world x {:?}",
        (lo[0], hi[0])
    );
    assert!(lo[1] > 0.45 && hi[1] < 1.35, "world y {:?}", (lo[1], hi[1]));
    // It contains none of the crater — there is no crater in this group.
    assert!(
        hi[0] < fx.crater_x - fx.crater_r,
        "the false region must not even reach the deformation site"
    );
}

/// Clipped pixels are a second, *silent* channel on the same axis, and it runs
/// the other way: `box_mean_over_threshold` leaves the residual at 0.0 for a
/// saturated pair, so a window straddling a specular highlight is **diluted
/// toward "no change"**.
#[test]
fn clipped_pixels_are_a_measured_false_negative_channel() {
    let bed = load_fixture();
    let rover = load_rover_fixture();
    println!("\nclipped (0 or 255) pixels per reference frame");
    for fx in [&bed, &rover] {
        let bytes = fs::read(fx.dir.join(&fx.by_name("reference").fields["file"])).expect("plane");
        let clipped = bytes.iter().filter(|&&b| b == 0 || b == 255).count() as u64;
        let on_body = bytes
            .iter()
            .zip(fx.mask.iter())
            .filter(|&(&b, &m)| m && (b == 0 || b == 255))
            .count() as u64;
        println!(
            "  group {:<6}: {clipped:>4} clipped px ({:.3} % of frame), {on_body} of them \
             inside the group's mask",
            fx.label,
            100.0 * (clipped as f64) / f64::from(fx.width * fx.height),
        );
        if fx.label == "bed" {
            assert_eq!(
                clipped, 0,
                "the bed reference is clip-free — that is why \
                sweep B's zero holds there"
            );
        } else {
            assert!(clipped > 0, "the rover reference is expected to clip");
            assert_eq!(clipped, on_body, "all clipping is on the specular body");
        }
    }
}

/// Sweep C: the axis that BREAKS the method. Translating the spot is not an
/// intensity transform — shading directions move — so a global affine model
/// cannot absorb it. This test records where it stops working; it is a
/// negative result and it is the point.
#[test]
fn illumination_geometry_sweep_is_the_failure_mode() {
    let fx = load_fixture();
    let config = ChangeConfig::spike_defaults();
    println!("\nsweep C — illumination GEOMETRY (the spot translates; 7.18 m stand-off)");
    let mut rows = Vec::new();
    for name in ["move_005", "move_020", "move_060", "move_180"] {
        let spec = fx.by_name(name);
        let m = measure(&fx, spec, config);
        println!(
            "  light moved {:>5.2} m -> {:<12} flagged={:>7.3}%  (all false positives)",
            spec.num("light_dx"),
            if m.degraded {
                "All".to_owned()
            } else {
                format!("Regions({})", m.regions.len())
            },
            100.0 * m.boxed_fraction
        );
        rows.push((spec.num("light_dx"), m));
    }
    // 0.05 m: still absorbed — no false region.
    assert!(
        rows[0].1.regions.is_empty() && !rows[0].1.degraded,
        "0.05 m must stay clean"
    );
    // 0.20 m: false regions appear. The detector is WRONG here, and says so
    // only by reporting regions that contain none of the truth footprint.
    assert!(
        !rows[1].1.degraded && !rows[1].1.regions.is_empty(),
        "0.20 m is expected to produce false regions — if this now passes \
         cleanly the algorithm changed and the envelope must be re-measured"
    );
    assert_eq!(
        rows[1].1.mask_coverage, 0.0,
        "and they overlap no real change"
    );
    // 0.60 m and beyond: the flagged area crosses `all_fraction` and the
    // answer degrades to All, which is safe though it forfeits the
    // optimisation entirely.
    assert!(rows[2].1.degraded, "0.60 m must degrade to All");
    assert!(rows[3].1.degraded, "1.80 m must degrade to All");
}

/// Both at once: the 20 mm pit is still localised through a 50 % dimming.
#[test]
fn a_deformation_is_still_localised_under_a_changed_light() {
    let fx = load_fixture();
    let m = measure(
        &fx,
        fx.by_name("deform_and_dim"),
        ChangeConfig::spike_defaults(),
    );
    println!(
        "deform_and_dim: gain={:.3} regions={} recall={:.3} IoU={:.3}",
        m.gain,
        m.regions.len(),
        m.mask_coverage,
        m.iou
    );
    assert!(!m.degraded);
    assert_eq!(m.regions.len(), 1);
    assert!(m.mask_coverage > 0.90, "recall {}", m.mask_coverage);
    assert!(m.iou > 0.75, "IoU {}", m.iou);
}

// Safe degradation

#[test]
fn a_moved_camera_degrades_to_all() {
    let fx = load_fixture();
    let m = measure(
        &fx,
        fx.by_name("camera_moved"),
        ChangeConfig::spike_defaults(),
    );
    assert!(m.degraded, "a 0.20 m camera translation must yield All");
    assert_eq!(m.boxed_fraction, 1.0);
}

/// Sweep D: how far the "fixed" camera must move before the detector notices.
/// The honest answer includes a gap — a 0.05 m translation (3.2 px at the
/// 15.6 mm/px ground sample distance) is NOT caught and leaks a small false
/// region. The fixed-camera assumption has to be held by the mount, not by
/// this algorithm.
#[test]
fn camera_motion_operating_envelope() {
    let fx = load_fixture();
    let config = ChangeConfig::spike_defaults();
    println!("\nsweep D — camera translation (nominally a FIXED station)");
    let mut rows = Vec::new();
    for name in ["cam_005", "camera_moved", "cam_050"] {
        let spec = fx.by_name(name);
        let m = measure(&fx, spec, config);
        let shift_px = spec.num("cam_dx") * spec.num("fx") / spec.num("tz");
        println!(
            "  camera moved {:>5.2} m ({:>5.1} px) -> {:<12} flagged={:>7.3}%",
            spec.num("cam_dx"),
            shift_px,
            if m.degraded {
                "All".to_owned()
            } else {
                format!("Regions({})", m.regions.len())
            },
            100.0 * m.boxed_fraction
        );
        rows.push(m);
    }
    // The documented gap: below ~0.1 m the shift is invisible in this
    // low-gradient scene and leaks false regions instead of degrading.
    assert!(!rows[0].degraded, "0.05 m is below the detector's reach");
    assert_eq!(
        rows[0].mask_coverage, 0.0,
        "and its regions are pure false positives"
    );
    // From 0.20 m up, the degrade-safe rule fires.
    assert!(rows[1].degraded && rows[2].degraded);
}

/// No reference, a foreign source and a resolution change are all `All`.
#[test]
fn the_no_reference_and_mismatch_paths_report_all() {
    let fx = load_fixture();
    let mut d = fx.detector(ChangeConfig::spike_defaults());
    let reference = fx.by_name("reference");

    assert!(!d.has_reference());
    assert_eq!(d.update(&fx.observation(reference)), ChangeMask::All);
    assert!(d.has_reference());

    let foreign = Observation {
        source: SourceId::new(99),
        ..fx.observation(reference)
    };
    assert_eq!(d.update(&foreign), ChangeMask::All);

    let half = ImageBuf::new(
        fx.width / 2,
        fx.height,
        PixelFormat::Mono8,
        Buf::from_vec(vec![128; (fx.width / 2 * fx.height) as usize]),
    )
    .expect("image");
    let resized = Observation {
        payload: Payload::Image(half),
        ..fx.observation(reference)
    };
    assert_eq!(d.update(&resized), ChangeMask::All);

    d.forget_reference();
    assert_eq!(d.update(&fx.observation(reference)), ChangeMask::All);
}

/// Mismatched observations must not make the detector forget its comparison
/// frame. A foreign source leaves the reference untouched; a valid image with
/// incompatible geometry reports that mismatch, then the next valid frame
/// restores a usable reference.
#[test]
fn mismatches_preserve_or_recover_the_reference_for_the_next_valid_update() {
    let fx = load_fixture();
    let reference = fx.by_name("reference");

    let mut foreign_detector = fx.detector(ChangeConfig::spike_defaults());
    assert_eq!(
        foreign_detector.update(&fx.observation(reference)),
        ChangeMask::All
    );
    let foreign = Observation {
        source: SourceId::new(99),
        ..fx.observation(reference)
    };
    assert_eq!(foreign_detector.update(&foreign), ChangeMask::All);
    assert_eq!(
        foreign_detector.last_report().degraded,
        Some(DegradeReason::ForeignSource)
    );
    assert_eq!(
        foreign_detector.update(&fx.observation(reference)),
        ChangeMask::Regions(Vec::new()),
        "the original reference must still be used after a foreign source"
    );

    let mut geometry_detector = fx.detector(ChangeConfig::spike_defaults());
    assert_eq!(
        geometry_detector.update(&fx.observation(reference)),
        ChangeMask::All
    );
    let half = ImageBuf::new(
        fx.width / 2,
        fx.height,
        PixelFormat::Mono8,
        Buf::from_vec(vec![128; (fx.width / 2 * fx.height) as usize]),
    )
    .expect("image");
    let resized = Observation {
        payload: Payload::Image(half),
        ..fx.observation(reference)
    };
    assert_eq!(geometry_detector.update(&resized), ChangeMask::All);
    assert_eq!(
        geometry_detector.last_report().degraded,
        Some(DegradeReason::GeometryMismatch)
    );
    assert_eq!(
        geometry_detector.update(&fx.observation(reference)),
        ChangeMask::Regions(Vec::new()),
        "the original reference must still be used after a geometry mismatch"
    );
    assert_eq!(
        geometry_detector.last_report().degraded,
        None,
        "the valid update must compare against the retained reference"
    );
}

// Determinism with a pinned hash

/// Canonical, lossless serialisation of one run over a fixture group.
fn digest_with(context: &[u8], rows: &[Measurement]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(context);
    for m in rows {
        hasher.update(m.name.as_bytes());
        hasher.update(if m.degraded { b"|All|" } else { b"|Regions|" });
        hasher.update(&(m.regions.len() as u64).to_le_bytes());
        for r in &m.regions {
            for a in 0..3 {
                hasher.update(&r.min()[a].to_bits().to_le_bytes());
                hasher.update(&r.max()[a].to_bits().to_le_bytes());
            }
        }
        hasher.update(&m.boxed_fraction.to_bits().to_le_bytes());
        hasher.update(&m.mask_coverage.to_bits().to_le_bytes());
        hasher.update(&m.iou.to_bits().to_le_bytes());
        hasher.update(&m.threshold.to_bits().to_le_bytes());
        hasher.update(b"\n");
    }
    hasher.finalize().to_hex().to_string()
}

/// The determinism pin for the `bed` group. Changing the algorithm,
/// the configuration or the fixture changes this digest; nothing else may.
///
/// The `rover` group is pinned separately by
/// [`rover_group_output_is_bit_stable`], so adding it left this value
/// untouched.
#[test]
fn detector_output_is_bit_stable() {
    let fx = load_fixture();
    let config = ChangeConfig::spike_defaults();
    let first = table(&fx, config);
    let second: Vec<Measurement> = fx.frames.iter().map(|s| measure(&fx, s, config)).collect();

    let a = digest_with(b"auga change_scene v1\n", &first);
    let b = digest_with(b"auga change_scene v1\n", &second);
    println!("\nsynthetic change-detection digest (group bed): {a}");
    assert_eq!(a, b, "two runs of the same inputs must agree");
    assert_eq!(
        a, "ef3eaaab0dcdf2550c9af4c2ae509808483d591d753f4235b587442486e0d2b3",
        "the pinned synthetic fixture detector digest changed — re-measure before repinning"
    );
}

/// The same pin for the `rover` group: the *false-positive* sequence is as
/// much a committed measurement as the true-positive one.
///
/// [`digest_with`] hashes [`Measurement::mask_coverage`] and
/// [`Measurement::iou`] against the group mask. The `rover` mask uses the
/// material pass (`Rover_Mat`, 929 → 995 px), which includes the metal wheels.
/// Repeated evaluation preserves every detector output — region count, flagged
/// pixel count, box, gain, and threshold — and leaves the `bed` digest unchanged.
#[test]
fn rover_group_output_is_bit_stable() {
    let fx = load_rover_fixture();
    let config = ChangeConfig::spike_defaults();
    let rows: Vec<Measurement> = fx.frames.iter().map(|s| measure(&fx, s, config)).collect();
    let again: Vec<Measurement> = fx.frames.iter().map(|s| measure(&fx, s, config)).collect();

    let a = digest_with(b"auga change_scene rover v1\n", &rows);
    assert_eq!(
        a,
        digest_with(b"auga change_scene rover v1\n", &again),
        "two runs of the same inputs must agree"
    );
    println!("\nsynthetic change-detection digest (group rover): {a}");
    assert_eq!(
        a, "d27cb2a73199e16759b0fa0a3baba54fc8b59e882dcef61849283746cbcb29a9",
        "the pinned synthetic specular-group digest changed — re-measure before repinning"
    );
}

/// A detector's answer must depend on its **reference frame only**, never on
/// what it saw before that: one reused detector, re-primed on `reference`
/// between rows and driven through the matrix backwards, must reproduce the
/// fresh-detector-per-row answers exactly.
///
/// Exact integer accumulation in the joint histogram and the union–find
/// tie-break keep fit and region ordering deterministic. This test checks for
/// state that survives `forget_reference()`, which clears both the reference
/// and its report before the next row.
#[test]
fn a_reused_detector_carries_no_state_between_rows() {
    let fx = load_fixture();
    let config = ChangeConfig::spike_defaults();
    let fresh: Vec<Measurement> = fx.frames.iter().map(|s| measure(&fx, s, config)).collect();

    let mut detector = fx.detector(config);
    let reference = fx.by_name("reference");
    let mut reused: Vec<(String, ChangeMask)> = Vec::new();
    for spec in fx.frames.iter().rev() {
        detector.forget_reference();
        assert_eq!(
            detector.update(&fx.observation(reference)),
            ChangeMask::All,
            "re-priming must report All"
        );
        reused.push((spec.name.clone(), detector.update(&fx.observation(spec))));
    }
    reused.reverse();

    for (f, (name, mask)) in fresh.iter().zip(reused.iter()) {
        assert_eq!(&f.name, name);
        assert_eq!(f.degraded, *mask == ChangeMask::All, "{name}");
        if let ChangeMask::Regions(r) = mask {
            assert_eq!(&f.regions, r, "{name}");
        }
    }
}
