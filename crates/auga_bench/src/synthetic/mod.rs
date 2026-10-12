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
}

impl core::fmt::Display for SyntheticError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "fixture I/O error: {e}"),
            Self::Parse(m) => write!(f, "fixture parse error: {m}"),
            Self::Invalid(e) => write!(f, "invalid fixture value: {e}"),
            Self::Core(e) => write!(f, "core error: {e}"),
        }
    }
}

impl core::error::Error for SyntheticError {}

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
    #[must_use]
    pub fn height_at(&self, x: f64, y: f64) -> Option<f64> {
        let u = (x / self.arena_x + 0.5) * (self.cols as f64 - 1.0);
        let v = (y / self.arena_y + 0.5) * (self.rows as f64 - 1.0);
        if u < 0.0 || v < 0.0 || u > self.cols as f64 - 1.0 || v > self.rows as f64 - 1.0 {
            return None;
        }
        let x0 = u.floor() as usize;
        let y0 = v.floor() as usize;
        let x1 = (x0 + 1).min(self.cols - 1);
        let y1 = (y0 + 1).min(self.rows - 1);
        let fx = u - x0 as f64;
        let fy = v - y0 as f64;
        let at = |r: usize, c: usize| self.data[r * self.cols + c];
        let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
        let bot = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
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
    #[must_use]
    pub fn reproject(&self, u: u32, v: u32) -> [f64; 3] {
        let idx = (v as usize) * (self.width as usize) + u as usize;
        let d = f64::from(self.depth[idx]);
        let dir_sensor = [
            (f64::from(u) + 0.5 - self.intrinsics.cx()) / self.intrinsics.fx(),
            (f64::from(v) + 0.5 - self.intrinsics.cy()) / self.intrinsics.fy(),
            1.0,
        ];
        let origin = self.view.transform_point([0.0, 0.0, 0.0]);
        let dir_world = self.view.transform_vector(dir_sensor);
        [
            origin[0] + d * dir_world[0],
            origin[1] + d * dir_world[1],
            origin[2] + d * dir_world[2],
        ]
    }

    /// The exact rendered world-surface point at pixel `(u, v)` (Position
    /// pass), as `f64`.
    #[must_use]
    pub fn position_at(&self, u: u32, v: u32) -> [f64; 3] {
        let idx = (v as usize) * (self.width as usize) + u as usize;
        let p = self.position[idx];
        [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
    }

    fn image_payload(&self) -> Result<Payload, SyntheticError> {
        let buf = ImageBuf::new(
            self.width,
            self.height,
            PixelFormat::Rgb8,
            Buf::from_vec(self.rgb.clone()),
        )?;
        Ok(Payload::Image(buf))
    }

    fn depth_payload(&self) -> Result<Payload, SyntheticError> {
        let mask = ValidityMask::from_bools(&self.valid);
        let buf = DepthBuf::new(
            self.width,
            self.height,
            Buf::from_vec(self.depth.clone()),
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
        let manifest = std::fs::read_to_string(dir.join("session.manifest"))?;
        let (resolution, frame_lines) = parse_manifest(&manifest)?;
        let (w, h) = resolution;
        let n = (w as usize) * (h as usize);

        let dem = load_dem(dir)?;
        let mut frames = Vec::with_capacity(frame_lines.len());
        for fl in frame_lines {
            let rgb = read_bytes(&dir.join(format!("frame_{}.rgb_u8", fl.index)))?;
            if rgb.len() != 3 * n {
                return Err(SyntheticError::Parse(format!(
                    "frame {} rgb: expected {} bytes, found {}",
                    fl.index,
                    3 * n,
                    rgb.len()
                )));
            }
            let depth = read_f32(&dir.join(format!("frame_{}.depth_f32", fl.index)), n)?;
            let valid_bytes = read_bytes(&dir.join(format!("frame_{}.valid_u8", fl.index)))?;
            if valid_bytes.len() != n {
                return Err(SyntheticError::Parse(format!(
                    "frame {} validity: expected {n} bytes, found {}",
                    fl.index,
                    valid_bytes.len()
                )));
            }
            let valid: Vec<bool> = valid_bytes.iter().map(|&b| b != 0).collect();
            let position = read_vec3(&dir.join(format!("frame_{}.position_f32", fl.index)), n)?;

            let f = PositiveFinite::new(fl.fx)?;
            let fy = PositiveFinite::new(fl.fy)?;
            let intrinsics = Intrinsics::new(w, h, f, fy, fl.cx, fl.cy)?;
            let rot = Rotation::from_quaternion(fl.qw, fl.qx, fl.qy, fl.qz)?;
            let view =
                Pose::<Sensor, World>::from_parts(SourceId::new(1), (), [fl.tx, fl.ty, fl.tz], rot);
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
    #[must_use]
    pub fn new(fixture: SessionFixture, params: SessionParams) -> Self {
        Self {
            fixture,
            params,
            cursor: 0,
            seq: 0,
            health: SourceHealth {
                state: HealthState::Ok,
                since: params.first_stamp,
            },
        }
    }

    /// Builds a source over `fixture` with parameters derived from `seed`.
    #[must_use]
    pub fn from_seed(fixture: SessionFixture, seed: &[u8; 32]) -> Self {
        Self::new(fixture, SessionParams::from_seed(seed))
    }

    /// The fixture under replay.
    #[must_use]
    pub const fn fixture(&self) -> &SessionFixture {
        &self.fixture
    }

    /// The stamp of frame `index`.
    fn stamp_of(&self, index: usize) -> Timestamp {
        Timestamp::from_nanos(
            self.params
                .first_stamp
                .as_nanos()
                .saturating_add((index as i64).saturating_mul(self.params.frame_period_nanos)),
        )
    }

    /// The number of observations a full replay emits (two per frame).
    #[must_use]
    pub fn observation_count(&self) -> usize {
        self.fixture.frames.len() * 2
    }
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
        let stamp = self.stamp_of(frame_idx);
        let payload = if is_depth {
            frame.depth_payload()
        } else {
            frame.image_payload()
        };
        let result = match payload {
            Ok(payload) => Ok(Observation {
                source: self.params.source,
                seq: self.seq,
                stamp,
                payload,
            }),
            Err(e) => Err(SourceError::Decode(e.to_string())),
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
#[must_use]
pub fn hash_stream(source: &mut SyntheticSource) -> [u8; 32] {
    let mut h = Sha256::new();
    loop {
        match source.poll() {
            Poll::Ready(Ok(obs)) => absorb_observation(&mut h, &obs),
            Poll::Ready(Err(_)) => unreachable!("committed fixture never fails to decode"),
            Poll::Pending => break,
        }
    }
    h.finalize()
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
    let mut frames = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok: Vec<&str> = line.split_whitespace().collect();
        match tok.first().copied() {
            Some("resolution") => {
                let w = parse_at::<u32>(&tok, 1)?;
                let h = parse_at::<u32>(&tok, 2)?;
                resolution = Some((w, h));
            }
            Some("frames") => {}
            Some("frame") => {
                let get = |key: &str| -> Result<f64, SyntheticError> {
                    let p = tok
                        .iter()
                        .position(|&t| t == key)
                        .ok_or_else(|| SyntheticError::Parse(format!("missing key {key}")))?;
                    parse_at::<f64>(&tok, p + 1)
                };
                frames.push(FrameLine {
                    index: parse_at::<usize>(&tok, 1)?,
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

pub(crate) fn read_bytes(path: &Path) -> Result<Vec<u8>, SyntheticError> {
    Ok(std::fs::read(path)?)
}

pub(crate) fn read_f32(path: &Path, n: usize) -> Result<Vec<f32>, SyntheticError> {
    let bytes = read_bytes(path)?;
    if bytes.len() != 4 * n {
        return Err(SyntheticError::Parse(format!(
            "{}: expected {} f32 ({} bytes), found {} bytes",
            path.display(),
            n,
            4 * n,
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_vec3(path: &Path, n: usize) -> Result<Vec<[f32; 3]>, SyntheticError> {
    let flat = read_f32(path, n * 3)?;
    Ok(flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

fn load_dem(dir: &Path) -> Result<Dem, SyntheticError> {
    let meta = std::fs::read_to_string(dir.join("dem.meta"))?;
    let mut rows = 0usize;
    let mut cols = 0usize;
    let mut arena_x = 0.0f64;
    let mut arena_y = 0.0f64;
    for line in meta.lines() {
        let tok: Vec<&str> = line.split_whitespace().collect();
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
    let bytes = read_bytes(&dir.join("dem.f64"))?;
    if bytes.len() != 8 * rows * cols {
        return Err(SyntheticError::Parse(format!(
            "dem.f64: expected {} bytes, found {}",
            8 * rows * cols,
            bytes.len()
        )));
    }
    let data: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect();
    Ok(Dem {
        rows,
        cols,
        arena_x,
        arena_y,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
            assert!(f.valid.iter().any(|&v| v), "some pixels hit geometry");
        }
    }

    #[test]
    fn source_emits_two_payloads_per_frame_with_monotone_seq() {
        let fx = SessionFixture::load_committed().expect("load");
        let mut src = SyntheticSource::from_seed(fx, &[0x5A; 32]);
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
}
