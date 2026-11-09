//! # Two cleanly separated stages (Blender never enters the build)
//!
//! 1. **Offline render** (`assets/render_synthetic_session.py`, host Blender
//!    5.2.0): a short deterministic session of `assets/arena.blend` is
//!    rendered to exact Cycles data passes — RGB, planar metric depth (Z,
//!    metres), world normals, world position — plus the exact analytic DEM
//!    from `assets/heightfield.py`. 2. **This module** (pure Rust, no `bpy`/PyO3/native dep): reads the
//!    committed fixture and emits it through the frozen
//!    [`auga_core::StreamSource`] seam — RGB → [`Payload::Image`], depth →
//!    [`Payload::Depth`] with an explicit [`ValidityMask`]. The
//!    reprojection correctness check runs here, in Rust.
//!
//! # Honesty
//!
//! The twin's depth/normals/DEM are **exact** truth for the *pipeline's*
//! geometry, never a claim about real-world accuracy: synthetic imagery is
//! not real imagery. Background/sky pixels are carried as *invalid* in the mask,
//! never read as zero range.
//!
//! # What is proven
//!
//! - **Reprojection.** [`FrameData::reproject`] back-projects a rendered
//!   depth pixel through the camera intrinsics + extrinsics into a `World`
//!   point; it lands on the exact rendered surface (the Position pass) with
//!   the planar-depth convention closing to `f32` precision. See the
//!   `tests/synthetic.rs` acceptance tests.

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

use auga_core::{
    Buf, DepthBuf, ImageBuf, Intrinsics, Observation, Payload, PixelFormat, Poll, Pose,
    PositiveFinite, Rotation, Sensor, SourceDescriptor, SourceHealth, SourceId, StreamSource,
    Timestamp, ValidityMask, World, seed_for,
};
use auga_core::{Capability, CapabilitySet, DeviceProvenance, HealthState, SourceError};

use crate::capture::sha256::Sha256;

/// A failure loading or parsing the committed synthetic fixture.
#[derive(Debug)]
#[non_exhaustive]
pub enum SyntheticError {
    /// A fixture file could not be read.
    Io(std::io::Error),
    /// The manifest or a binary payload did not match the declared shape.
    Parse(String),
    /// A support-type/camera constructor rejected fixture-derived input.
    Invalid(auga_core::InvalidValue),
    /// A core error (camera rotation construction).
    Core(auga_core::Error),
    /// A pose translation was non-finite.
    Pose(auga_core::PoseBuildError),
    /// A synthetic frame timestamp could not be represented in nanoseconds.
    TimestampOverflow {
        /// Zero-based frame whose timestamp cannot be represented.
        frame_index: usize,
    },
    /// Synthetic frame cadence must be strictly positive.
    InvalidFramePeriod,
}

impl core::fmt::Display for SyntheticError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "fixture I/O error: {e}"),
            Self::Parse(m) => write!(f, "fixture parse error: {m}"),
            Self::Invalid(e) => write!(f, "invalid fixture value: {e}"),
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::Pose(e) => write!(f, "pose error: {e}"),
            Self::TimestampOverflow { frame_index } => {
                write!(f, "timestamp overflow at synthetic frame {frame_index}")
            }
            Self::InvalidFramePeriod => write!(f, "synthetic frame period must be positive"),
        }
    }
}

impl core::error::Error for SyntheticError {}

impl From<auga_core::PoseBuildError> for SyntheticError {
    fn from(error: auga_core::PoseBuildError) -> Self {
        Self::Pose(error)
    }
}

impl From<std::io::Error> for SyntheticError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<auga_core::InvalidValue> for SyntheticError {
    fn from(e: auga_core::InvalidValue) -> Self {
        Self::Invalid(e)
    }
}
impl From<auga_core::Error> for SyntheticError {
    fn from(e: auga_core::Error) -> Self {
        Self::Core(e)
    }
}

/// The exact analytic DEM (metres) sampled directly from
/// `heightfield.dem_from_heightmap` — the ground-truth heightfield the bed was
/// displaced from.
///
/// Row-major `rows × cols`; row `0` is world `y = −arena_y/2`, column `0` is
/// world `x = −arena_x/2` (the authoring UV convention of
/// `author_arena.py`). Heights are bed-surface elevations in metres.
#[derive(Debug, Clone)]
pub struct Dem {
    rows: usize,
    cols: usize,
    arena_x: f64,
    arena_y: f64,
    data: Vec<f64>,
}

impl Dem {
    /// Bilinearly sampled bed elevation at world `(x, y)`, or `None` outside
    /// the bed footprint `[−arena_x/2, arena_x/2] × [−arena_y/2, arena_y/2]`.
    ///
    /// Also `None`, never a panic, where floating-point rounding of the grid
    /// mapping lands past the stored grid: with more than 2⁵³ rows or columns
    /// the bound `cols − 1` is not exact in `f64`.
    #[must_use]
    pub fn height_at(&self, x: f64, y: f64) -> Option<f64> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let u = (x / self.arena_x + 0.5) * (self.cols as f64 - 1.0);
        let v = (y / self.arena_y + 0.5) * (self.rows as f64 - 1.0);
        if u < 0.0 || v < 0.0 || u > self.cols as f64 - 1.0 || v > self.rows as f64 - 1.0 {
            return None;
        }
        let x0 = u.floor() as usize;
        let y0 = v.floor() as usize;
        let x1 = x0.saturating_add(1).min(self.cols.saturating_sub(1));
        let y1 = y0.saturating_add(1).min(self.rows.saturating_sub(1));
        let fx = u - x0 as f64;
        let fy = v - y0 as f64;
        let at = |r: usize, c: usize| {
            r.checked_mul(self.cols)
                .and_then(|i| i.checked_add(c))
                .and_then(|i| self.data.get(i))
                .copied()
        };
        let top = at(y0, x0)? * (1.0 - fx) + at(y0, x1)? * fx;
        let bot = at(y1, x0)? * (1.0 - fx) + at(y1, x1)? * fx;
        Some(top * (1.0 - fy) + bot * fy)
    }

    /// DEM dimensions `(rows, cols)`.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// The bed footprint half-extents `(arena_x/2, arena_y/2)`, metres — the
    /// `(x, y)` range over which [`Dem::height_at`] is defined.
    #[must_use]
    pub fn footprint(&self) -> (f64, f64) {
        (self.arena_x / 2.0, self.arena_y / 2.0)
    }

    /// Loads the exact analytic DEM committed under `dir` (`dem.f64` +
    /// `dem.meta`).
    ///
    /// # Errors
    ///
    /// [`SyntheticError`] on any I/O or parse failure.
    pub fn load(dir: &Path) -> Result<Self, SyntheticError> {
        load_dem(dir)
    }
}

/// One rendered frame of the session: the camera model plus the four decoded
/// passes, all row-major with `v` (row) growing downward.
#[derive(Debug, Clone)]
pub struct FrameData {
    /// Frame index within the session (0-based, monotone).
    pub index: usize,
    /// The projecting pinhole camera model (from Blender, exact).
    pub intrinsics: Intrinsics,
    /// The acquisition-time viewpoint `Pose<Sensor, World>` (metres, rad).
    pub view: Pose<Sensor, World>,
    /// Image width, pixels.
    pub width: u32,
    /// Image height, pixels.
    pub height: u32,
    /// Row-major RGB8 pixels (`3 · width · height` bytes).
    pub rgb: Vec<u8>,
    /// Row-major planar metric depth, metres. `0.0` at invalid pixels — the
    /// mask is authoritative, never the value.
    pub depth: Vec<f32>,
    /// Row-major per-pixel validity: a primary ray that hit scene geometry.
    pub valid: Vec<bool>,
    /// Row-major exact world-frame hit point (the Position pass) — the exact
    /// rendered surface point, ground truth for the reprojection test.
    pub position: Vec<[f32; 3]>,
}

impl FrameData {
    /// Back-projects the rendered depth at pixel `(u, v)` into a `World`
    /// point (metres).
    ///
    /// Convention (matches `assets/render_synthetic_session.py` and
    /// `analytic::generate`): the optical/sensor frame is `+x` right, `+y`
    /// down, `+z` forward; pixel centre `(u+½, v+½)`; the stored depth is the
    /// **planar** optical `z` (perpendicular), so the back-projected point is
    /// `origin + depth · Rᵂₛ·((u+½−cx)/fx, (v+½−cy)/fy, 1)`.
    /// Returns `None` when `(u, v)` is outside the frame, masked invalid, or
    /// the backing depth/mask data does not contain that pixel.
    #[must_use]
    pub fn reproject(&self, u: u32, v: u32) -> Option<[f64; 3]> {
        let px = usize::try_from(u).ok()?;
        let py = usize::try_from(v).ok()?;
        let width = usize::try_from(self.width).ok()?;
        let height = usize::try_from(self.height).ok()?;
        if px >= width || py >= height {
            return None;
        }
        let idx = py.checked_mul(width)?.checked_add(px)?;
        if !self.valid.get(idx).copied()? {
            return None;
        }
        let d = f64::from(*self.depth.get(idx)?);
        let dir_sensor = [
            (f64::from(u) + 0.5 - self.intrinsics.cx()) / self.intrinsics.fx(),
            (f64::from(v) + 0.5 - self.intrinsics.cy()) / self.intrinsics.fy(),
            1.0,
        ];
        let origin = self.view.transform_point([0.0, 0.0, 0.0]);
        let dir_world = self.view.transform_vector(dir_sensor);
        Some([
            origin[0] + d * dir_world[0],
            origin[1] + d * dir_world[1],
            origin[2] + d * dir_world[2],
        ])
    }

    /// The exact rendered world-surface point at pixel `(u, v)` (Position
    /// pass), as `f64`, or `None` when the pixel is outside the frame or the
    /// backing position data does not contain it.
    #[must_use]
    pub fn position_at(&self, u: u32, v: u32) -> Option<[f64; 3]> {
        let px = usize::try_from(u).ok()?;
        let py = usize::try_from(v).ok()?;
        let width = usize::try_from(self.width).ok()?;
        let height = usize::try_from(self.height).ok()?;
        if px >= width || py >= height {
            return None;
        }
        let idx = py.checked_mul(width)?.checked_add(px)?;
        let p = self.position.get(idx)?;
        Some([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
    }

    fn image_payload(&self) -> Result<Payload, SyntheticError> {
        let buf = ImageBuf::new(
            self.width,
            self.height,
            PixelFormat::Rgb8,
            Buf::from_vec(fallible_copy(&self.rgb, "RGB payload")?),
        )?;
        Ok(Payload::Image(buf))
    }

    fn depth_payload(&self) -> Result<Payload, SyntheticError> {
        let mask = ValidityMask::try_from_fn(self.valid.len(), |index| {
            self.valid.get(index).copied().unwrap_or(false)
        })?;
        let buf = DepthBuf::new(
            self.width,
            self.height,
            Buf::from_vec(fallible_copy(&self.depth, "depth payload")?),
            mask,
        )?;
        Ok(Payload::Depth(buf))
    }
}

/// A loaded synthetic session: every rendered frame plus the exact DEM.
#[derive(Debug, Clone)]
pub struct SessionFixture {
    /// Image resolution `(width, height)`.
    pub resolution: (u32, u32),
    /// The rendered frames, in session order.
    pub frames: Vec<FrameData>,
    /// The exact analytic DEM ground truth.
    pub dem: Dem,
}

impl SessionFixture {
    /// The committed fixture directory (`crates/auga_bench/fixtures/…`).
    #[must_use]
    pub fn committed_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/synthetic_session")
    }

    /// Loads the committed fixture from the crate's `fixtures` tree.
    ///
    /// # Errors
    ///
    /// [`SyntheticError`] if any fixture file is missing, malformed, or fails
    /// a support-type invariant.
    pub fn load_committed() -> Result<Self, SyntheticError> {
        Self::load(&Self::committed_dir())
    }

    /// Loads a synthetic session from `dir`.
    ///
    /// # Errors
    ///
    /// [`SyntheticError`] on any I/O, parse, or validation failure.
    pub fn load(dir: &Path) -> Result<Self, SyntheticError> {
        let manifest = read_fixture_text(&dir.join("session.manifest"))?;
        let (resolution, frame_lines) = parse_manifest(&manifest)?;
        let (w, h) = resolution;
        let n = checked_image_pixels(w, h)?;
        let rgb_len = checked_fixture_product(n, 3, "RGB byte size")?;
        let _position_len = checked_fixture_product(n, 3, "position element count")?;

        let dem = load_dem(dir)?;
        let mut frames = fallible_vec(frame_lines.len(), "frame list")?;
        for fl in frame_lines {
            let rgb = read_bounded(&dir.join(format!("frame_{}.rgb_u8", fl.index)), rgb_len)?;
            if rgb.len() != rgb_len {
                return Err(SyntheticError::Parse(format!(
                    "frame {} rgb: expected {rgb_len} bytes, found {}",
                    fl.index,
                    rgb.len()
                )));
            }
            let depth = read_f32(&dir.join(format!("frame_{}.depth_f32", fl.index)), n)?;
            let valid_bytes = read_bounded(&dir.join(format!("frame_{}.valid_u8", fl.index)), n)?;
            if valid_bytes.len() != n {
                return Err(SyntheticError::Parse(format!(
                    "frame {} validity: expected {n} bytes, found {}",
                    fl.index,
                    valid_bytes.len()
                )));
            }
            let valid = validity_flags(&valid_bytes)?;
            let position = read_vec3(&dir.join(format!("frame_{}.position_f32", fl.index)), n)?;

            let f = PositiveFinite::new(fl.fx)?;
            let fy = PositiveFinite::new(fl.fy)?;
            let intrinsics = Intrinsics::new(w, h, f, fy, fl.cx, fl.cy)?;
            let rot = Rotation::from_quaternion(fl.qw, fl.qx, fl.qy, fl.qz)?;
            let view = Pose::<Sensor, World>::from_parts(
                SourceId::new(1),
                (),
                [fl.tx, fl.ty, fl.tz],
                rot,
            )?;
            frames.push(FrameData {
                index: fl.index,
                intrinsics,
                view,
                width: w,
                height: h,
                rgb,
                depth,
                valid,
                position,
            });
        }
        Ok(Self {
            resolution,
            frames,
            dem,
        })
    }
}

/// Session timing/identity parameters — every value stated, none defaulted.
#[derive(Debug, Clone, Copy)]
pub struct SessionParams {
    /// The source's session identity.
    pub source: SourceId,
    /// The first frame's mid-exposure stamp.
    pub first_stamp: Timestamp,
    /// Session time between successive frames (nanoseconds).
    pub frame_period_nanos: i64,
}

impl SessionParams {
    /// Same seed ⇒ same parameters ⇒ byte-identical [`Observation`] stream.
    #[must_use]
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        // A stable, non-zero source id and base stamp, both pure functions of
        // the seed. The frame period is fixed session cadence (10 Hz).
        let sid = (seed_for(seed, "bench/synthetic/source") as u32) | 1;
        let base = (seed_for(seed, "bench/synthetic/first_stamp") % 1_000_000_000) as i64;
        Self {
            source: SourceId::new(sid),
            first_stamp: Timestamp::from_nanos(base),
            frame_period_nanos: 100_000_000,
        }
    }
}

/// A pure-Rust [`StreamSource`] replaying a [`SessionFixture`].
///
/// Each frame emits two observations under one monotone `seq` counter: the
/// RGB image ([`Payload::Image`]) then the metric depth ([`Payload::Depth`]),
/// sharing the frame's mid-exposure [`Timestamp`]. When the session is
/// exhausted, [`poll`](StreamSource::poll) returns [`Poll::Pending`].
#[derive(Debug)]
pub struct SyntheticSource {
    fixture: SessionFixture,
    params: SessionParams,
    cursor: usize,
    seq: u64,
    health: SourceHealth,
}

impl SyntheticSource {
    /// Builds a source over `fixture` with stated session `params`.
    ///
    /// Cadence must be positive and every frame timestamp must fit in `i64`.
    /// A decode error degrades health until a later emission decodes
    /// cleanly, which restores it (as mocap health recovers on a clean
    /// frame); a frame whose timestamp overflows degrades it too.
    #[must_use = "the synthetic source result must be handled"]
    pub fn new(fixture: SessionFixture, params: SessionParams) -> Result<Self, SyntheticError> {
        if params.frame_period_nanos <= 0 {
            return Err(SyntheticError::InvalidFramePeriod);
        }
        if let Some(index) = fixture.frames.len().checked_sub(1) {
            checked_stamp(params, index)?;
        }
        Ok(Self {
            fixture,
            params,
            cursor: 0,
            seq: 0,
            health: SourceHealth {
                state: HealthState::Ok,
                since: params.first_stamp,
            },
        })
    }

    /// Builds a source over `fixture` with parameters derived from `seed`.
    #[must_use = "the synthetic source result must be handled"]
    pub fn from_seed(fixture: SessionFixture, seed: &[u8; 32]) -> Result<Self, SyntheticError> {
        Self::new(fixture, SessionParams::from_seed(seed))
    }

    /// The fixture under replay.
    #[must_use]
    pub const fn fixture(&self) -> &SessionFixture {
        &self.fixture
    }

    /// The stamp of frame `index`.
    fn stamp_of(&self, index: usize) -> Result<Timestamp, SyntheticError> {
        checked_stamp(self.params, index)
    }

    /// The number of observations a full replay emits (two per frame).
    #[must_use]
    pub fn observation_count(&self) -> usize {
        self.fixture.frames.len() * 2
    }
}

fn checked_stamp(params: SessionParams, index: usize) -> Result<Timestamp, SyntheticError> {
    let frame_index = index;
    let index =
        i64::try_from(index).map_err(|_| SyntheticError::TimestampOverflow { frame_index })?;
    let offset = index
        .checked_mul(params.frame_period_nanos)
        .ok_or(SyntheticError::TimestampOverflow { frame_index })?;
    let stamp = params
        .first_stamp
        .as_nanos()
        .checked_add(offset)
        .ok_or(SyntheticError::TimestampOverflow { frame_index })?;
    Ok(Timestamp::from_nanos(stamp))
}

impl StreamSource for SyntheticSource {
    fn id(&self) -> SourceId {
        self.params.source
    }

    fn descriptor(&self) -> SourceDescriptor {
        SourceDescriptor {
            source: self.params.source,
            provenance: DeviceProvenance {
                deployment: Some("synthetic arena twin (offline Blender render)".to_owned()),
                ..DeviceProvenance::default()
            },
            // An RGB-D scene imager: RGB + metric depth. Both geometry-bearing
            // ⇒ the SceneImage ingest path. No tracking role.
            capabilities: CapabilitySet::from_slice(&[
                Capability::SceneRgb,
                Capability::MetricDepth,
            ]),
            nominal_rate_hz: PositiveFinite::new(10.0).ok(),
            shutter: None,
            calibration: None,
        }
    }

    fn poll(&mut self) -> Poll<Result<Observation, SourceError>> {
        // Two emissions per frame: image (even seq) then depth (odd seq).
        let frame_idx = self.cursor / 2;
        if frame_idx >= self.fixture.frames.len() {
            return Poll::Pending;
        }
        let is_depth = self.cursor % 2 == 1;
        let frame = &self.fixture.frames[frame_idx];
        let stamp = match self.stamp_of(frame_idx) {
            Ok(stamp) => stamp,
            Err(error) => {
                self.health = SourceHealth {
                    state: HealthState::Degraded,
                    since: self.params.first_stamp,
                };
                self.cursor += 1;
                self.seq += 1;
                return Poll::Ready(Err(SourceError::Decode(error.to_string())));
            }
        };
        let payload = if is_depth {
            frame.depth_payload()
        } else {
            frame.image_payload()
        };
        let result = match payload {
            Ok(payload) => {
                if self.health.state == HealthState::Degraded {
                    self.health = SourceHealth {
                        state: HealthState::Ok,
                        since: stamp,
                    };
                }
                Ok(Observation {
                    source: self.params.source,
                    seq: self.seq,
                    stamp,
                    payload,
                })
            }
            Err(e) => {
                if self.health.state == HealthState::Ok {
                    self.health = SourceHealth {
                        state: HealthState::Degraded,
                        since: stamp,
                    };
                }
                Err(SourceError::Decode(e.to_string()))
            }
        };
        self.cursor += 1;
        self.seq += 1;
        Poll::Ready(result)
    }

    fn health(&self) -> SourceHealth {
        self.health
    }
}

/// The digest absorbs, per emitted observation in order: source id, seq,
/// stamp, a payload-kind tag, and the payload's own bytes (dimensions +
/// pixels for an image; dimensions + `f32` depth bits + validity words for
/// depth). Nothing reads a clock; the stream is a pure function of the
/// fixture and [`SessionParams`].
///
/// # Errors
///
/// Returns a source error if any observation fails to decode.
pub fn hash_stream(source: &mut SyntheticSource) -> Result<[u8; 32], SourceError> {
    let mut h = Sha256::new();
    loop {
        match source.poll() {
            Poll::Ready(Ok(obs)) => absorb_observation(&mut h, &obs),
            Poll::Ready(Err(error)) => return Err(error),
            Poll::Pending => break,
        }
    }
    Ok(h.finalize())
}

fn absorb_observation(h: &mut Sha256, obs: &Observation) {
    h.update(&obs.source.get().to_le_bytes());
    h.update(&obs.seq.to_le_bytes());
    h.update(&obs.stamp.as_nanos().to_le_bytes());
    match &obs.payload {
        Payload::Image(img) => {
            h.update(&[0x01]);
            h.update(&img.width().to_le_bytes());
            h.update(&img.height().to_le_bytes());
            h.update(&[img.format().bytes_per_pixel() as u8]);
            h.update(img.data());
        }
        Payload::Depth(depth) => {
            h.update(&[0x02]);
            h.update(&depth.width().to_le_bytes());
            h.update(&depth.height().to_le_bytes());
            for &d in depth.depth() {
                h.update(&d.to_bits().to_le_bytes());
            }
            let mask = depth.validity();
            h.update(&(mask.len() as u64).to_le_bytes());
            for i in 0..mask.len() {
                h.update(&[u8::from(mask.get(i).unwrap_or(false))]);
            }
        }
        // The synthetic source emits only image + depth payloads.
        _ => h.update(&[0xff]),
    }
}

// --- fixture parsing ------------------------------------------------------

struct FrameLine {
    index: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    tx: f64,
    ty: f64,
    tz: f64,
    qw: f64,
    qx: f64,
    qy: f64,
    qz: f64,
}

fn parse_manifest(text: &str) -> Result<((u32, u32), Vec<FrameLine>), SyntheticError> {
    let mut resolution: Option<(u32, u32)> = None;
    let mut declared_frames: Option<usize> = None;
    let mut frames = Vec::new();
    let mut frame_indexes = HashSet::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok = line_tokens(line)?;
        match tok.first().copied() {
            Some("resolution") => {
                let w = parse_at::<u32>(&tok, 1)?;
                let h = parse_at::<u32>(&tok, 2)?;
                resolution = Some((w, h));
            }
            Some("frames") => {
                let count = parse_at::<usize>(&tok, 1)?;
                check_frame_count(count)?;
                if declared_frames.replace(count).is_some() {
                    return Err(SyntheticError::Parse(
                        "duplicate frames declaration".to_owned(),
                    ));
                }
            }
            Some("frame") => {
                let index = parse_at::<usize>(&tok, 1)?;
                check_frame_count(frames.len().saturating_add(1))?;
                reserve_frame_line(&mut frames, &mut frame_indexes)?;
                if !frame_indexes.insert(index) {
                    return Err(SyntheticError::Parse(format!(
                        "duplicate frame index {index}"
                    )));
                }
                let get = |key: &str| -> Result<f64, SyntheticError> {
                    let p = tok
                        .iter()
                        .position(|&t| t == key)
                        .ok_or_else(|| SyntheticError::Parse(format!("missing key {key}")))?;
                    parse_at::<f64>(&tok, p + 1)
                };
                frames.push(FrameLine {
                    index,
                    fx: get("fx")?,
                    fy: get("fy")?,
                    cx: get("cx")?,
                    cy: get("cy")?,
                    tx: get("tx")?,
                    ty: get("ty")?,
                    tz: get("tz")?,
                    qw: get("qw")?,
                    qx: get("qx")?,
                    qy: get("qy")?,
                    qz: get("qz")?,
                });
            }
            _ => {}
        }
    }
    let resolution =
        resolution.ok_or_else(|| SyntheticError::Parse("manifest has no resolution".to_owned()))?;
    let declared_frames = declared_frames
        .ok_or_else(|| SyntheticError::Parse("manifest has no frames declaration".to_owned()))?;
    if declared_frames != frames.len() {
        return Err(SyntheticError::Parse(format!(
            "manifest declares {declared_frames} frames but contains {}",
            frames.len()
        )));
    }
    if frames.is_empty() {
        return Err(SyntheticError::Parse("manifest lists no frame".to_owned()));
    }
    Ok((resolution, frames))
}

pub(crate) fn parse_at<T: core::str::FromStr>(tok: &[&str], i: usize) -> Result<T, SyntheticError> {
    tok.get(i)
        .ok_or_else(|| SyntheticError::Parse(format!("missing token at index {i}")))?
        .parse::<T>()
        .map_err(|_| SyntheticError::Parse(format!("unparseable token at index {i}")))
}

/// Largest `session.manifest` or `dem.meta` the fixture loaders read. The
/// committed fixtures' text files are under 1 KiB.
pub(crate) const MAX_FIXTURE_TEXT_BYTES: usize = 1 << 20;

/// Most frames a fixture manifest may declare or list. The committed
/// fixtures hold 3.
pub(crate) const MAX_FIXTURE_FRAMES: usize = 4096;

/// Most whitespace-separated tokens a manifest or metadata line may hold;
/// a committed frame line holds 26.
pub(crate) const MAX_LINE_TOKENS: usize = 64;

/// The whitespace-separated tokens of one fixture text line, refused past
/// [`MAX_LINE_TOKENS`]. The buffer is reserved once, fallibly, so no push
/// reallocates.
pub(crate) fn line_tokens(line: &str) -> Result<Vec<&str>, SyntheticError> {
    let mut tokens = fallible_vec(MAX_LINE_TOKENS, "line tokens")?;
    for token in line.split_whitespace() {
        if tokens.len() == MAX_LINE_TOKENS {
            return Err(SyntheticError::Parse(format!(
                "a fixture line holds more than {MAX_LINE_TOKENS} tokens"
            )));
        }
        tokens.push(token);
    }
    Ok(tokens)
}

/// Reserves room for one more manifest frame line and its index, or a named
/// refusal when the allocator cannot provide it.
pub(crate) fn reserve_frame_line<T>(
    frames: &mut Vec<T>,
    indexes: &mut HashSet<usize>,
) -> Result<(), SyntheticError> {
    frames
        .try_reserve(1)
        .map_err(|_| SyntheticError::Parse("manifest frame list allocation failed".to_owned()))?;
    indexes
        .try_reserve(1)
        .map_err(|_| SyntheticError::Parse("manifest frame index allocation failed".to_owned()))
}

/// A copy of `values` in a fallibly reserved buffer.
pub(crate) fn fallible_copy<T: Copy>(values: &[T], what: &str) -> Result<Vec<T>, SyntheticError> {
    let mut copy = fallible_vec(values.len(), what)?;
    copy.extend_from_slice(values);
    Ok(copy)
}

/// Refuses a declared or listed frame count above [`MAX_FIXTURE_FRAMES`].
pub(crate) fn check_frame_count(count: usize) -> Result<(), SyntheticError> {
    if count > MAX_FIXTURE_FRAMES {
        return Err(SyntheticError::Parse(format!(
            "manifest frame count exceeds the {MAX_FIXTURE_FRAMES}-frame limit"
        )));
    }
    Ok(())
}

/// Reads at most `expected + 1` bytes of `path` into a fallibly reserved
/// buffer. A caller comparing the length with `expected` therefore refuses
/// an oversized file without reading or allocating past one extra byte.
pub(crate) fn read_bounded(path: &Path, expected: usize) -> Result<Vec<u8>, SyntheticError> {
    let capacity = expected
        .checked_add(1)
        .ok_or_else(|| SyntheticError::Parse(format!("{}: read limit overflow", path.display())))?;
    let limit = u64::try_from(capacity)
        .map_err(|_| SyntheticError::Parse(format!("{}: read limit overflow", path.display())))?;
    let mut bytes = fallible_vec(capacity, "fixture read buffer")?;
    std::fs::File::open(path)?
        .take(limit)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Reads a fixture text file, refusing one longer than
/// [`MAX_FIXTURE_TEXT_BYTES`] after reading at most one byte past the limit.
pub(crate) fn read_fixture_text(path: &Path) -> Result<String, SyntheticError> {
    let bytes = read_bounded(path, MAX_FIXTURE_TEXT_BYTES)?;
    if bytes.len() > MAX_FIXTURE_TEXT_BYTES {
        return Err(SyntheticError::Parse(format!(
            "{}: exceeds the {MAX_FIXTURE_TEXT_BYTES}-byte limit",
            path.display()
        )));
    }
    String::from_utf8(bytes)
        .map_err(|_| SyntheticError::Parse(format!("{}: not UTF-8", path.display())))
}

/// An empty vector with room for `len` elements, or a named refusal when
/// the allocator cannot provide it.
pub(crate) fn fallible_vec<T>(len: usize, what: &str) -> Result<Vec<T>, SyntheticError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| SyntheticError::Parse(format!("{what} allocation failed")))?;
    Ok(out)
}

/// The per-pixel validity flags of a `valid_u8` payload (nonzero = valid).
pub(crate) fn validity_flags(bytes: &[u8]) -> Result<Vec<bool>, SyntheticError> {
    let mut valid = fallible_vec(bytes.len(), "validity mask")?;
    valid.extend(bytes.iter().map(|&b| b != 0));
    Ok(valid)
}

pub(crate) fn read_f32(path: &Path, n: usize) -> Result<Vec<f32>, SyntheticError> {
    let expected_bytes = checked_fixture_product(n, 4, "f32 byte size")?;
    let bytes = read_bounded(path, expected_bytes)?;
    if bytes.len() != expected_bytes {
        return Err(SyntheticError::Parse(format!(
            "{}: expected {} f32 ({} bytes), found {} bytes",
            path.display(),
            n,
            expected_bytes,
            bytes.len()
        )));
    }
    let mut values = fallible_vec(n, "f32 payload")?;
    values.extend(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
    Ok(values)
}

fn read_vec3(path: &Path, n: usize) -> Result<Vec<[f32; 3]>, SyntheticError> {
    let count = checked_fixture_product(n, 3, "position element count")?;
    let flat = read_f32(path, count)?;
    let mut positions = fallible_vec(n, "position payload")?;
    positions.extend(flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
    Ok(positions)
}

fn load_dem(dir: &Path) -> Result<Dem, SyntheticError> {
    let meta = read_fixture_text(&dir.join("dem.meta"))?;
    let mut rows = 0usize;
    let mut cols = 0usize;
    let mut arena_x = 0.0f64;
    let mut arena_y = 0.0f64;
    for line in meta.lines() {
        if line.trim_start().starts_with('#') {
            continue;
        }
        let tok = line_tokens(line)?;
        match tok.first().copied() {
            Some("rows") => rows = parse_at::<usize>(&tok, 1)?,
            Some("cols") => cols = parse_at::<usize>(&tok, 1)?,
            Some("arena_x") => arena_x = parse_at::<f64>(&tok, 1)?,
            Some("arena_y") => arena_y = parse_at::<f64>(&tok, 1)?,
            _ => {}
        }
    }
    if rows == 0 || cols == 0 || !(arena_x > 0.0 && arena_y > 0.0) {
        return Err(SyntheticError::Parse("dem.meta incomplete".to_owned()));
    }
    let elements = rows
        .checked_mul(cols)
        .ok_or_else(|| SyntheticError::Parse("DEM element count overflow".to_owned()))?;
    let expected_bytes = checked_fixture_product(elements, 8, "DEM byte size")?;
    let bytes = read_bounded(&dir.join("dem.f64"), expected_bytes)?;
    if bytes.len() != expected_bytes {
        return Err(SyntheticError::Parse(format!(
            "dem.f64: expected {expected_bytes} bytes, found {}",
            bytes.len()
        )));
    }
    let mut data = fallible_vec(elements, "DEM payload")?;
    data.extend(
        bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])),
    );
    Ok(Dem {
        rows,
        cols,
        arena_x,
        arena_y,
        data,
    })
}

pub(crate) fn checked_image_pixels(width: u32, height: u32) -> Result<usize, SyntheticError> {
    if width == 0 || height == 0 {
        return Err(SyntheticError::Parse(
            "fixture dimensions must be nonzero".to_owned(),
        ));
    }
    let width = usize::try_from(width)
        .map_err(|_| SyntheticError::Parse("fixture width exceeds platform size".to_owned()))?;
    let height = usize::try_from(height)
        .map_err(|_| SyntheticError::Parse("fixture height exceeds platform size".to_owned()))?;
    width
        .checked_mul(height)
        .ok_or_else(|| SyntheticError::Parse("fixture dimension product overflow".to_owned()))
}

pub(crate) fn checked_fixture_product(
    value: usize,
    factor: usize,
    label: &str,
) -> Result<usize, SyntheticError> {
    value
        .checked_mul(factor)
        .ok_or_else(|| SyntheticError::Parse(format!("fixture {label} overflow")))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempFixture(PathBuf);

    impl TempFixture {
        fn copy_committed(label: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("auga-synthetic-{label}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temporary fixture directory");
            for entry in std::fs::read_dir(SessionFixture::committed_dir()).expect("read fixture") {
                let entry = entry.expect("read fixture entry");
                std::fs::copy(entry.path(), path.join(entry.file_name()))
                    .expect("copy fixture file");
            }
            Self(path)
        }
    }

    impl Drop for TempFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn loader_rejects_non_finite_pose_translation() {
        let fixture = TempFixture::copy_committed("non-finite-pose");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        for (axis, key) in [(0_u8, "tx"), (1, "ty"), (2, "tz")] {
            for value in ["NaN", "inf", "-inf"] {
                let malformed = manifest
                    .lines()
                    .map(|line| {
                        if !line.starts_with("frame 0 ") {
                            return line.to_owned();
                        }
                        let mut tokens: Vec<_> = line.split_whitespace().collect();
                        let at = tokens
                            .iter()
                            .position(|token| *token == key)
                            .expect("translation key");
                        tokens[at + 1] = value;
                        tokens.join(" ")
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                assert_ne!(malformed, manifest);
                std::fs::write(&manifest_path, malformed).expect("write malformed pose");
                let error = SessionFixture::load(&fixture.0).err();
                assert!(
                    matches!(error, Some(SyntheticError::Pose(auga_core::PoseBuildError::NonFiniteTranslation { axis: found })) if found == axis),
                    "{error:?}"
                );
            }
        }
        std::fs::write(&manifest_path, manifest).expect("restore manifest");
        assert!(SessionFixture::load(&fixture.0).is_ok());
    }

    #[test]
    fn loader_rejects_duplicate_frame_indexes() {
        let fixture = TempFixture::copy_committed("duplicate-index");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        let first_frame = manifest.find("frame 0 ").expect("frame 0 entry");
        let manifest = format!(
            "{}{}",
            &manifest[..first_frame],
            manifest[first_frame..].replacen("frame 0 ", "frame 1 ", 1)
        );
        std::fs::write(&manifest_path, manifest).expect("write duplicate manifest");

        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("duplicate frame index 1")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_declared_frame_count_mismatch() {
        let fixture = TempFixture::copy_committed("frame-count-mismatch");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        let manifest = manifest
            .lines()
            .filter(|line| !line.starts_with("frame 2 "))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&manifest_path, manifest).expect("write short manifest");

        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("declares 3 frames but contains 2")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_reads_only_expected_frame_bytes_plus_one() {
        let fixture = TempFixture::copy_committed("frame-bound");
        // 128 x 72 RGB = 27_648 bytes; the oversized blob must be refused
        // having read one byte past that, not its full 1 MB.
        std::fs::write(fixture.0.join("frame_0.rgb_u8"), vec![0_u8; 1_000_000])
            .expect("write oversized RGB");
        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("expected 27648 bytes, found 27649")),
            "got {result:?}"
        );

        let fixture = TempFixture::copy_committed("depth-bound");
        std::fs::write(fixture.0.join("frame_0.depth_f32"), vec![0_u8; 1_000_000])
            .expect("write oversized depth");
        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("(36864 bytes), found 36865 bytes")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_a_manifest_over_the_text_limit() {
        let fixture = TempFixture::copy_committed("manifest-bound");
        let manifest_path = fixture.0.join("session.manifest");
        let mut manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        manifest.push('#');
        manifest.push_str(&" ".repeat(MAX_FIXTURE_TEXT_BYTES));
        std::fs::write(&manifest_path, manifest).expect("write oversized manifest");

        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("exceeds the 1048576-byte limit")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_a_line_over_the_token_limit() {
        let fixture = TempFixture::copy_committed("line-tokens");
        let manifest_path = fixture.0.join("session.manifest");
        let mut manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        manifest.push_str(&"x ".repeat(MAX_LINE_TOKENS + 1));
        manifest.push('\n');
        std::fs::write(&manifest_path, manifest).expect("write long line");
        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("more than 64 tokens")),
            "got {result:?}"
        );
        assert!(line_tokens(&"x ".repeat(MAX_LINE_TOKENS)).is_ok());
    }

    #[test]
    fn loader_rejects_frame_counts_over_the_limit() {
        let fixture = TempFixture::copy_committed("declared-frames-bound");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        std::fs::write(&manifest_path, manifest.replace("frames 3", "frames 4097"))
            .expect("write oversized frame declaration");
        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("exceeds the 4096-frame limit")),
            "got {result:?}"
        );

        let mut listed = String::from("resolution 128 72\n");
        for index in 0..=MAX_FIXTURE_FRAMES {
            listed.push_str(&format!(
                "frame {index} fx 1 fy 1 cx 0 cy 0 tx 0 ty 0 tz 0 qw 1 qx 0 qy 0 qz 0\n"
            ));
        }
        let error = parse_manifest(&listed).err();
        assert!(
            matches!(error, Some(SyntheticError::Parse(ref message)) if message.contains("exceeds the 4096-frame limit")),
            "got {error:?}"
        );
    }

    #[test]
    fn loader_rejects_fixture_product_overflow() {
        let fixture = TempFixture::copy_committed("product-overflow");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        std::fs::write(
            &manifest_path,
            manifest.replace("resolution 128 72", "resolution 4294967295 4294967295"),
        )
        .expect("write oversized dimensions");

        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("RGB byte size overflow")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_zero_dimensions() {
        let fixture = TempFixture::copy_committed("zero-dimensions");
        let manifest_path = fixture.0.join("session.manifest");
        let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
        std::fs::write(
            &manifest_path,
            manifest.replace("resolution 128 72", "resolution 0 72"),
        )
        .expect("write zero dimensions");

        let result = SessionFixture::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("dimensions must be nonzero")),
            "got {result:?}"
        );
    }

    #[test]
    fn loader_rejects_dem_byte_size_overflow() {
        let fixture = TempFixture::copy_committed("dem-size-overflow");
        let meta_path = fixture.0.join("dem.meta");
        let meta = std::fs::read_to_string(&meta_path).expect("read DEM metadata");
        let rows = (usize::MAX / 8 + 1).to_string();
        let lines = meta
            .lines()
            .map(|line| {
                if line.starts_with("rows ") {
                    format!("rows {rows}")
                } else if line.starts_with("cols ") {
                    "cols 1".to_owned()
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>();
        std::fs::write(&meta_path, lines.join("\n")).expect("write overflowing DEM dimensions");

        let result = Dem::load(&fixture.0);
        assert!(
            matches!(result, Err(SyntheticError::Parse(ref message)) if message.contains("DEM byte size overflow")),
            "got {result:?}"
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn dem_height_past_the_stored_grid_is_none_not_a_panic() {
        // 2^53 + 3 columns: `cols - 1` rounds up to 2^53 + 4 in f64, so the
        // edge passes the range check with a column index past the grid. The
        // payload is deliberately short; no real file of this size exists.
        let dem = Dem {
            rows: 1,
            cols: (1usize << 53) + 3,
            arena_x: 1.0,
            arena_y: 1.0,
            data: vec![0.0; 2],
        };
        assert_eq!(dem.height_at(0.5, 0.0), None);
        assert_eq!(dem.height_at(0.0, 0.0), None);
        assert_eq!(dem.height_at(-0.5, 0.0), Some(0.0));
    }

    #[test]
    fn dem_height_rejects_nonfinite_coordinates() {
        let dem = Dem::load(&SessionFixture::committed_dir()).expect("load DEM");
        for coordinate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(dem.height_at(coordinate, 0.0), None);
            assert_eq!(dem.height_at(0.0, coordinate), None);
        }
    }

    #[test]
    fn committed_fixture_loads_with_expected_shape() {
        let fx = SessionFixture::load_committed().expect("committed fixture loads");
        assert_eq!(fx.resolution, (128, 72));
        assert_eq!(fx.frames.len(), 3);
        assert_eq!(fx.dem.shape(), (140, 220));
        for (i, f) in fx.frames.iter().enumerate() {
            assert_eq!(f.index, i);
            assert_eq!(f.rgb.len(), 3 * 128 * 72);
            assert_eq!(f.depth.len(), 128 * 72);
            assert_eq!(f.position.len(), 128 * 72);
            let expected_valid = [8658, 8779, 8806][i];
            assert_eq!(
                f.valid.iter().filter(|&&valid| valid).count(),
                expected_valid,
                "frame {i} valid-pixel count"
            );
        }
    }

    #[test]
    fn source_preserves_rendered_rgb_depth_and_validity() {
        let fx = SessionFixture::load_committed().expect("committed fixture loads");
        let expected_rgb = fx.frames[0].rgb.clone();
        let expected_depth = fx.frames[0].depth.clone();
        let mut src = SyntheticSource::from_seed(fx, &[0x5A; 32]).expect("valid source");

        let image = match src.poll() {
            Poll::Ready(Ok(Observation {
                payload: Payload::Image(image),
                ..
            })) => image,
            other => panic!("expected image observation, got {other:?}"),
        };
        assert_eq!(image.data(), expected_rgb);
        let sample = 36 * 128;
        assert_eq!(&image.data()[3 * sample..3 * sample + 3], &[18, 17, 15]);

        let depth = match src.poll() {
            Poll::Ready(Ok(Observation {
                payload: Payload::Depth(depth),
                ..
            })) => depth,
            other => panic!("expected depth observation, got {other:?}"),
        };
        assert_eq!(depth.depth(), expected_depth);
        let validity = depth.validity();
        assert_eq!(validity.len(), 128 * 72);
        assert!(!validity.get(0).expect("corner validity exists"));
        assert!(validity.get(sample).expect("sample validity exists"));
        assert_eq!(depth.depth()[0], 0.0);
        assert_eq!(depth.depth()[sample], 9.840743);
    }

    #[test]
    fn source_emits_two_payloads_per_frame_with_monotone_seq() {
        let fx = SessionFixture::load_committed().expect("load");
        let mut src = SyntheticSource::from_seed(fx, &[0x5A; 32]).expect("valid source");
        let mut seqs = Vec::new();
        let mut kinds = Vec::new();
        loop {
            match src.poll() {
                Poll::Ready(Ok(o)) => {
                    seqs.push(o.seq);
                    kinds.push(matches!(o.payload, Payload::Depth(_)));
                }
                Poll::Ready(Err(e)) => panic!("decode failure: {e}"),
                Poll::Pending => break,
            }
        }
        assert_eq!(seqs.len(), 6, "3 frames x (image + depth)");
        assert!(seqs.windows(2).all(|w| w[1] == w[0] + 1), "monotone seq");
        assert_eq!(kinds, vec![false, true, false, true, false, true]);
    }

    #[test]
    fn hash_stream_returns_decode_errors_for_malformed_constructible_fixture() {
        let mut fixture = SessionFixture::load_committed().expect("load");
        fixture.frames[0].rgb.pop();

        let mut poll_source =
            SyntheticSource::from_seed(fixture.clone(), &[0x5A; 32]).expect("valid source");
        assert!(matches!(
            poll_source.poll(),
            Poll::Ready(Err(SourceError::Decode(_)))
        ));

        let mut hash_source =
            SyntheticSource::from_seed(fixture, &[0x5A; 32]).expect("valid source");
        assert!(matches!(
            hash_stream(&mut hash_source),
            Err(SourceError::Decode(_))
        ));
    }
}
