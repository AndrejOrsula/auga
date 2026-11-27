//! # Layout
//!
//! All fields are little-endian at these fixed offsets:
//!
//! | offset | type | field |
//! |---|---|---|
//! | 0 | 8 ASCII bytes | magic `AUGADEP1` |
//! | 8 | `u32` | version, `1` |
//! | 12 | `u32` | camera serial |
//! | 16 | `u64` | sequence number |
//! | 24 | `i64` | capture time, ns |
//! | 32 | 2 × `u32` | width, height |
//! | 40 | 4 × `f64` | `fx`, `fy`, `cx`, `cy` |
//! | 72 | 9 × `f64` | `R_world_from_opt`, row-major |
//! | 144 | 3 × `f64` | camera centre `C` |
//! | 168 | `f32` | `sigma_m` |
//! | 172 | `u32` | provenance length `n` ≤ [`MAX_PROVENANCE`] |
//! | 176 | `n` bytes | UTF-8 provenance, logged verbatim |
//! | 176 + `n` | `width × height` × `f32` | row-major axial depth, metres |
//!
//! The world is Motive's Y-up metre frame; the optical frame is x right,
//! y down, z forward, so `p_world = R · p_opt + C`. A depth that is not
//! finite or not positive is an invalid pixel, never a measurement.
//!
//! **Pixel convention.** `cx`, `cy` use `auga`'s convention: the centre of
//! pixel `(u, v)` is at `(u + 0.5, v + 0.5)`, so the pixel's ray is
//! `((u + 0.5 − cx) / fx, (v + 0.5 − cy) / fy, 1)`. A producer whose
//! principal point follows the OpenCV convention (pixel centres at
//! integers) sends `cx + 0.5`, `cy + 0.5`; omitting the shift moves every
//! ray by half a pixel.

/// The 8-byte magic that opens every frame.
pub const MAGIC: [u8; 8] = *b"AUGADEP1";
/// The only wire version this decoder accepts.
pub const VERSION: u32 = 1;
/// Bytes before the provenance text.
pub const HEADER_LEN: usize = 176;
/// Longest accepted provenance text, bytes.
pub const MAX_PROVENANCE: usize = 4096;
/// Largest accepted depth raster, pixels.
pub const MAX_PIXELS: usize = 4096 * 4096;
/// Longest payload [`decode`] can accept: the header, the longest
/// provenance and the largest raster. `session_config` (feature `ros`)
/// caps zenoh's receive reassembly at this size, so a subscriber queue of
/// `capacity` payloads holds at most `capacity × MAX_FRAME_BYTES` bytes.
pub const MAX_FRAME_BYTES: usize = HEADER_LEN + MAX_PROVENANCE + 4 * MAX_PIXELS;
/// The key expression the live subscriber declares.
pub const KEY_EXPR: &str = "auga/ext/depth/**";
/// Largest deviation of `RᵀR` from the identity, and of `det R` from one,
/// accepted as a rotation. Producers write `f32`-derived matrices, whose
/// orthonormality error is near `1e-7`.
pub const ROTATION_TOLERANCE: f64 = 1e-4;

/// One validated `auga.ext.depth/1` frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtDepthFrame {
    /// The camera whose pose and raster this frame uses.
    pub serial: u32,
    /// The producer's frame sequence number.
    pub seq: u64,
    /// Capture time of the underlying images, nanoseconds on the
    /// producer's stated timeline.
    pub stamp_ns: i64,
    /// Raster width, pixels.
    pub width: u32,
    /// Raster height, pixels.
    pub height: u32,
    /// Focal length x, pixels.
    pub fx: f64,
    /// Focal length y, pixels.
    pub fy: f64,
    /// Principal point x, pixels, pixel centres at `u + 0.5` (module docs).
    pub cx: f64,
    /// Principal point y, pixels, pixel centres at `v + 0.5` (module docs).
    pub cy: f64,
    /// Optical-to-world rotation, row-major, Motive Y-up world.
    pub r_world_from_opt: [f64; 9],
    /// Camera centre in the Motive world, metres.
    pub centre: [f64; 3],
    /// One-σ range error applied to every valid pixel, metres.
    pub sigma_m: f32,
    /// The producer's provenance text (service, version, hashes, health).
    pub provenance: String,
    /// Row-major axial depth, metres; `width × height` values.
    pub depth: Vec<f32>,
}

/// Why a payload was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ExtDepthError {
    /// The payload ends before the fixed header does.
    #[error("payload of {len} bytes is shorter than the {HEADER_LEN}-byte header")]
    Truncated {
        /// Payload length, bytes.
        len: usize,
    },
    /// The first 8 bytes are not [`MAGIC`].
    #[error("payload does not start with the AUGADEP1 magic")]
    BadMagic,
    /// The version field is not [`VERSION`].
    #[error("unsupported auga.ext.depth version {0}")]
    Version(u32),
    /// The provenance length exceeds [`MAX_PROVENANCE`].
    #[error("provenance length {0} exceeds {MAX_PROVENANCE} bytes")]
    ProvenanceTooLong(u32),
    /// The provenance bytes are not UTF-8.
    #[error("provenance is not UTF-8")]
    ProvenanceUtf8,
    /// Width or height is zero.
    #[error("depth raster has a zero dimension")]
    ZeroDimension,
    /// The raster exceeds [`MAX_PIXELS`].
    #[error("depth raster {width}x{height} exceeds {MAX_PIXELS} pixels")]
    TooLarge {
        /// Raster width.
        width: u32,
        /// Raster height.
        height: u32,
    },
    /// The payload length does not match the header.
    #[error("payload is {actual} bytes; the header describes {expected}")]
    LengthMismatch {
        /// Length the header implies.
        expected: usize,
        /// Length received.
        actual: usize,
    },
    /// A focal length is not finite and positive, or the principal point
    /// is not finite.
    #[error("intrinsics are not finite with positive focal lengths")]
    Intrinsics,
    /// A camera-centre component is not finite.
    #[error("camera centre is not finite")]
    Centre,
    /// The rotation is not a proper orthonormal matrix within
    /// [`ROTATION_TOLERANCE`].
    #[error("rotation is not a proper orthonormal matrix")]
    Rotation,
    /// `sigma_m` is not finite and positive.
    #[error("sigma_m is not finite and positive")]
    Sigma,
    /// Storage for the frame's provenance or depth could not be reserved.
    #[error("cannot reserve {0} bytes for the frame")]
    Allocation(usize),
}

impl ExtDepthError {
    /// A stable label for counting refusals by reason.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::Truncated { .. } => "truncated",
            Self::BadMagic => "bad_magic",
            Self::Version(_) => "version",
            Self::ProvenanceTooLong(_) => "provenance_too_long",
            Self::ProvenanceUtf8 => "provenance_utf8",
            Self::ZeroDimension => "zero_dimension",
            Self::TooLarge { .. } => "too_large",
            Self::LengthMismatch { .. } => "length_mismatch",
            Self::Intrinsics => "intrinsics",
            Self::Centre => "centre",
            Self::Rotation => "rotation",
            Self::Sigma => "sigma",
            Self::Allocation(_) => "allocation",
        }
    }
}

/// Reads `N` bytes at `offset`, or `None` past the end.
fn bytes_at<const N: usize>(payload: &[u8], offset: usize) -> Option<[u8; N]> {
    let end = offset.checked_add(N)?;
    payload.get(offset..end)?.try_into().ok()
}

/// Little-endian readers over the fixed header. The caller has checked
/// `payload.len() >= HEADER_LEN`, so `None` cannot occur for offsets below
/// it; the readers still return a refusal rather than panic.
struct Reader<'a> {
    payload: &'a [u8],
}

impl Reader<'_> {
    fn u32(&self, offset: usize) -> Result<u32, ExtDepthError> {
        bytes_at::<4>(self.payload, offset)
            .map(u32::from_le_bytes)
            .ok_or(ExtDepthError::Truncated {
                len: self.payload.len(),
            })
    }

    fn u64(&self, offset: usize) -> Result<u64, ExtDepthError> {
        bytes_at::<8>(self.payload, offset)
            .map(u64::from_le_bytes)
            .ok_or(ExtDepthError::Truncated {
                len: self.payload.len(),
            })
    }

    fn i64(&self, offset: usize) -> Result<i64, ExtDepthError> {
        bytes_at::<8>(self.payload, offset)
            .map(i64::from_le_bytes)
            .ok_or(ExtDepthError::Truncated {
                len: self.payload.len(),
            })
    }

    fn f64(&self, offset: usize) -> Result<f64, ExtDepthError> {
        bytes_at::<8>(self.payload, offset)
            .map(f64::from_le_bytes)
            .ok_or(ExtDepthError::Truncated {
                len: self.payload.len(),
            })
    }

    fn f32(&self, offset: usize) -> Result<f32, ExtDepthError> {
        bytes_at::<4>(self.payload, offset)
            .map(f32::from_le_bytes)
            .ok_or(ExtDepthError::Truncated {
                len: self.payload.len(),
            })
    }

    fn f64s<const N: usize>(&self, offset: usize) -> Result<[f64; N], ExtDepthError> {
        let mut out = [0.0; N];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.f64(offset + 8 * i)?;
        }
        Ok(out)
    }
}

/// Checks `R` against the orthonormality and handedness tolerance.
fn proper_rotation(r: &[f64; 9]) -> bool {
    if r.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let [a, b, c, d, e, f, g, h, i] = *r;
    let columns = [[a, d, g], [b, e, h], [c, f, i]];
    let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    for (n, p) in columns.iter().enumerate() {
        for (k, q) in columns.iter().enumerate() {
            let expected = if n == k { 1.0 } else { 0.0 };
            if (dot(*p, *q) - expected).abs() > ROTATION_TOLERANCE {
                return false;
            }
        }
    }
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    (det - 1.0).abs() <= ROTATION_TOLERANCE
}

/// Pixel count of a `width × height` raster, refused when zero or above
/// [`MAX_PIXELS`].
fn pixel_count(width: u32, height: u32) -> Result<usize, ExtDepthError> {
    if width == 0 || height == 0 {
        return Err(ExtDepthError::ZeroDimension);
    }
    usize::try_from(u64::from(width) * u64::from(height))
        .ok()
        .filter(|&n| n <= MAX_PIXELS)
        .ok_or(ExtDepthError::TooLarge { width, height })
}

/// Validates the metric fields shared by [`decode`] and [`encode`].
fn check_metric(frame: &ExtDepthFrame) -> Result<(), ExtDepthError> {
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !(positive(frame.fx) && positive(frame.fy) && frame.cx.is_finite() && frame.cy.is_finite()) {
        return Err(ExtDepthError::Intrinsics);
    }
    if frame.centre.iter().any(|v| !v.is_finite()) {
        return Err(ExtDepthError::Centre);
    }
    if !proper_rotation(&frame.r_world_from_opt) {
        return Err(ExtDepthError::Rotation);
    }
    if !(frame.sigma_m.is_finite() && frame.sigma_m > 0.0) {
        return Err(ExtDepthError::Sigma);
    }
    Ok(())
}

/// Decodes and validates one `auga.ext.depth/1` payload.
///
/// # Errors
///
/// Every [`ExtDepthError`] variant names one refusal; nothing is clamped,
/// defaulted or repaired.
pub fn decode(payload: &[u8]) -> Result<ExtDepthFrame, ExtDepthError> {
    if payload.len() < HEADER_LEN {
        return Err(ExtDepthError::Truncated { len: payload.len() });
    }
    if bytes_at::<8>(payload, 0) != Some(MAGIC) {
        return Err(ExtDepthError::BadMagic);
    }
    let reader = Reader { payload };
    let version = reader.u32(8)?;
    if version != VERSION {
        return Err(ExtDepthError::Version(version));
    }
    let width = reader.u32(32)?;
    let height = reader.u32(36)?;
    let pixels = pixel_count(width, height)?;
    let provenance_len_raw = reader.u32(172)?;
    let provenance_len = usize::try_from(provenance_len_raw)
        .ok()
        .filter(|&n| n <= MAX_PROVENANCE)
        .ok_or(ExtDepthError::ProvenanceTooLong(provenance_len_raw))?;
    // Bounded by MAX_PIXELS and MAX_PROVENANCE: no overflow on 64-bit, and
    // checked anyway.
    let expected = pixels
        .checked_mul(4)
        .and_then(|d| d.checked_add(HEADER_LEN + provenance_len))
        .ok_or(ExtDepthError::TooLarge { width, height })?;
    if payload.len() != expected {
        return Err(ExtDepthError::LengthMismatch {
            expected,
            actual: payload.len(),
        });
    }
    let provenance_bytes = payload
        .get(HEADER_LEN..HEADER_LEN + provenance_len)
        .ok_or(ExtDepthError::Truncated { len: payload.len() })?;
    let provenance_str =
        core::str::from_utf8(provenance_bytes).map_err(|_| ExtDepthError::ProvenanceUtf8)?;
    let mut provenance = String::new();
    provenance
        .try_reserve_exact(provenance_len)
        .map_err(|_| ExtDepthError::Allocation(provenance_len))?;
    provenance.push_str(provenance_str);
    let depth_bytes = payload
        .get(HEADER_LEN + provenance_len..)
        .ok_or(ExtDepthError::Truncated { len: payload.len() })?;
    let mut depth = Vec::new();
    depth
        .try_reserve_exact(pixels)
        .map_err(|_| ExtDepthError::Allocation(pixels.saturating_mul(4)))?;
    depth.extend(
        depth_bytes
            .chunks_exact(4)
            .filter_map(|chunk| <[u8; 4]>::try_from(chunk).ok().map(f32::from_le_bytes)),
    );
    let frame = ExtDepthFrame {
        serial: reader.u32(12)?,
        seq: reader.u64(16)?,
        stamp_ns: reader.i64(24)?,
        width,
        height,
        fx: reader.f64(40)?,
        fy: reader.f64(48)?,
        cx: reader.f64(56)?,
        cy: reader.f64(64)?,
        r_world_from_opt: reader.f64s::<9>(72)?,
        centre: reader.f64s::<3>(144)?,
        sigma_m: reader.f32(168)?,
        provenance,
        depth,
    };
    check_metric(&frame)?;
    Ok(frame)
}

/// Encodes a frame as `auga.ext.depth/1`, validating it exactly as
/// [`decode`] would.
///
/// # Errors
///
/// The [`ExtDepthError`] that [`decode`] would return for the same frame,
/// plus [`ExtDepthError::LengthMismatch`] when `depth` does not hold
/// `width × height` values.
pub fn encode(frame: &ExtDepthFrame) -> Result<Vec<u8>, ExtDepthError> {
    let pixels = pixel_count(frame.width, frame.height)?;
    if frame.depth.len() != pixels {
        return Err(ExtDepthError::LengthMismatch {
            expected: pixels,
            actual: frame.depth.len(),
        });
    }
    let provenance = frame.provenance.as_bytes();
    let provenance_len = u32::try_from(provenance.len())
        .ok()
        .filter(|&n| usize::try_from(n).is_ok_and(|n| n <= MAX_PROVENANCE))
        .ok_or(ExtDepthError::ProvenanceTooLong(u32::MAX))?;
    check_metric(frame)?;
    let total = HEADER_LEN + provenance.len() + 4 * pixels;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| ExtDepthError::Allocation(total))?;
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&frame.serial.to_le_bytes());
    out.extend_from_slice(&frame.seq.to_le_bytes());
    out.extend_from_slice(&frame.stamp_ns.to_le_bytes());
    out.extend_from_slice(&frame.width.to_le_bytes());
    out.extend_from_slice(&frame.height.to_le_bytes());
    for v in [frame.fx, frame.fy, frame.cx, frame.cy] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in frame.r_world_from_opt.iter().chain(&frame.centre) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&frame.sigma_m.to_le_bytes());
    out.extend_from_slice(&provenance_len.to_le_bytes());
    out.extend_from_slice(provenance);
    for v in &frame.depth {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

#[cfg(feature = "ros")]
pub use subscriber::{
    ExtDepthPublisher, ExtDepthSubscriber, MAX_ENDPOINT_LEN, MAX_ENDPOINTS, MAX_KEY_LEN, MAX_QUEUE,
    SubscribeError, cap_receive, env_session_config, session_config,
};

#[cfg(feature = "ros")]
mod subscriber {
    use std::time::Duration;

    use zenoh::Wait;
    use zenoh::handlers::{RingChannel, RingChannelHandler};
    use zenoh::pubsub::{Publisher, Subscriber};
    use zenoh::sample::Sample;

    /// The subscriber could not be declared or its channel failed.
    #[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
    #[non_exhaustive]
    pub enum SubscribeError {
        /// `declare_subscriber` failed.
        #[error("declare subscriber on {key}: {source_text}")]
        Declare {
            /// The key expression.
            key: String,
            /// zenoh's message.
            source_text: String,
        },
        /// Storage for a received key or payload could not be reserved;
        /// the sample was dropped and the subscriber stays usable.
        #[error("cannot reserve {len} bytes for a received sample")]
        Allocation {
            /// Bytes requested.
            len: usize,
        },
        /// The receive channel is closed (the session ended).
        #[error("receive channel closed: {0}")]
        Closed(String),
        /// A put was refused.
        #[error("put on {key}: {source_text}")]
        Put {
            /// The key expression.
            key: String,
            /// zenoh's message.
            source_text: String,
        },
        /// A session configuration value was refused.
        #[error("session configuration: {0}")]
        Config(String),
        /// A received payload exceeds [`MAX_FRAME_BYTES`](super::MAX_FRAME_BYTES);
        /// it was dropped without being copied. Only a session whose
        /// configuration was not capped by [`cap_receive`] can deliver
        /// one.
        #[error("payload of {len} bytes on {key} exceeds the payload cap")]
        Oversize {
            /// The key expression.
            key: String,
            /// Payload length, bytes.
            len: usize,
        },
    }

    /// Largest receive ring [`ExtDepthSubscriber::declare`] accepts, frames.
    pub const MAX_QUEUE: usize = 4096;
    /// Longest key expression [`ExtDepthSubscriber::declare`] accepts, bytes.
    pub const MAX_KEY_LEN: usize = 1024;
    /// Most endpoints [`session_config`] accepts per list.
    pub const MAX_ENDPOINTS: usize = 64;
    /// Longest endpoint [`session_config`] accepts, bytes.
    pub const MAX_ENDPOINT_LEN: usize = 256;

    /// A zenoh configuration with explicit endpoints and multicast scouting
    /// off: `mode` is `"peer"` or `"client"`, `connect` and `listen` are
    /// zenoh endpoints such as `tcp/127.0.0.1:7447`. Nothing is read from
    /// the environment or a file. Received messages larger than
    /// [`MAX_FRAME_BYTES`](super::MAX_FRAME_BYTES) are dropped by zenoh's
    /// reassembly (`transport/link/rx/max_message_size`).
    ///
    /// # Errors
    ///
    /// [`SubscribeError::Config`] for another mode, more than
    /// [`MAX_ENDPOINTS`] endpoints in a list, an endpoint longer than
    /// [`MAX_ENDPOINT_LEN`] bytes or containing a quote, backslash or
    /// control character, or a value zenoh refuses.
    pub fn session_config(
        mode: &str,
        connect: &[String],
        listen: &[String],
    ) -> Result<zenoh::Config, SubscribeError> {
        if mode != "peer" && mode != "client" {
            return Err(SubscribeError::Config(format!(
                "mode {mode:?} is neither \"peer\" nor \"client\""
            )));
        }
        let list = |endpoints: &[String]| -> Result<String, SubscribeError> {
            if endpoints.len() > MAX_ENDPOINTS {
                return Err(SubscribeError::Config(format!(
                    "{} endpoints exceed {MAX_ENDPOINTS}",
                    endpoints.len()
                )));
            }
            // Brackets, plus quotes and a comma per endpoint; each endpoint
            // is at most MAX_ENDPOINT_LEN bytes (checked below).
            let mut out = String::new();
            out.try_reserve_exact(2 + endpoints.len() * (MAX_ENDPOINT_LEN + 3))
                .map_err(|_| SubscribeError::Config("cannot reserve the endpoint list".into()))?;
            out.push('[');
            for (i, endpoint) in endpoints.iter().enumerate() {
                if endpoint.len() > MAX_ENDPOINT_LEN {
                    return Err(SubscribeError::Config(format!(
                        "endpoint {i} is {} bytes; the limit is {MAX_ENDPOINT_LEN}",
                        endpoint.len()
                    )));
                }
                if endpoint
                    .chars()
                    .any(|c| c == '"' || c == '\\' || c.is_control())
                {
                    return Err(SubscribeError::Config(format!(
                        "endpoint {endpoint:?} contains a quote, backslash or control character"
                    )));
                }
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                out.push_str(endpoint);
                out.push('"');
            }
            out.push(']');
            Ok(out)
        };
        let mut config = zenoh::Config::default();
        for (path, value) in [
            ("mode", format!("\"{mode}\"")),
            ("connect/endpoints", list(connect)?),
            ("listen/endpoints", list(listen)?),
            ("scouting/multicast/enabled", "false".to_owned()),
            (
                "transport/link/rx/max_message_size",
                super::MAX_FRAME_BYTES.to_string(),
            ),
        ] {
            config
                .insert_json5(path, &value)
                .map_err(|e| SubscribeError::Config(format!("{path} = {value}: {e}")))?;
        }
        Ok(config)
    }

    /// Caps `config`'s received-message size
    /// (`transport/link/rx/max_message_size`) at
    /// [`MAX_FRAME_BYTES`](super::MAX_FRAME_BYTES), keeping a tighter value
    /// already set. Zenoh drops larger messages during reassembly, before
    /// they reach a subscriber's queue.
    ///
    /// # Errors
    ///
    /// [`SubscribeError::Config`] if the existing value is not a byte count
    /// or zenoh refuses the cap.
    pub fn cap_receive(config: &mut zenoh::Config) -> Result<(), SubscribeError> {
        const PATH: &str = "transport/link/rx/max_message_size";
        let current = config
            .get_json(PATH)
            .map_err(|e| SubscribeError::Config(format!("{PATH}: {e}")))?;
        let current: usize = current
            .trim()
            .parse()
            .map_err(|e| SubscribeError::Config(format!("{PATH} = {current}: {e}")))?;
        if current > super::MAX_FRAME_BYTES {
            config
                .insert_json5(PATH, &super::MAX_FRAME_BYTES.to_string())
                .map_err(|e| SubscribeError::Config(format!("{PATH}: {e}")))?;
        }
        Ok(())
    }

    /// The configuration named by `ZENOH_CONFIG` (see
    /// [`zenoh::Config::from_env`]) with [`cap_receive`] applied, so an
    /// environment-configured session gets the same frame cap as
    /// [`session_config`].
    ///
    /// # Errors
    ///
    /// [`SubscribeError::Config`] if the environment names no readable
    /// configuration, or as [`cap_receive`].
    pub fn env_session_config() -> Result<zenoh::Config, SubscribeError> {
        let mut config =
            zenoh::Config::from_env().map_err(|e| SubscribeError::Config(e.to_string()))?;
        cap_receive(&mut config)?;
        Ok(config)
    }

    /// A bounded, lossy subscriber on [`KEY_EXPR`](super::KEY_EXPR)-style
    /// keys. When the consumer falls behind, the **oldest** queued payload
    /// is dropped (zenoh `RingChannel`); the consumer detects that through
    /// sequence gaps, since the channel reports no count of its own.
    ///
    /// The queue holds at most `capacity` zenoh samples. With a
    /// [`session_config`], [`env_session_config`] or [`cap_receive`]
    /// session each is at most
    /// [`MAX_FRAME_BYTES`](super::MAX_FRAME_BYTES); a session configured
    /// elsewhere is bounded only by its own `max_message_size`, and
    /// [`recv_timeout`](Self::recv_timeout) refuses larger payloads before
    /// copying them.
    #[derive(Debug)]
    pub struct ExtDepthSubscriber {
        subscriber: Subscriber<RingChannelHandler<Sample>>,
        max_bytes: usize,
    }

    impl ExtDepthSubscriber {
        /// Declares the subscriber on `key` with a ring of `capacity`
        /// payloads (at least 1, at most [`MAX_QUEUE`]).
        ///
        /// # Errors
        ///
        /// [`SubscribeError::Config`] for a `capacity` above [`MAX_QUEUE`]
        /// or a `key` longer than [`MAX_KEY_LEN`] bytes, checked before any
        /// allocation; [`SubscribeError::Declare`] when zenoh refuses the
        /// declaration.
        pub fn declare(
            session: &zenoh::Session,
            key: &str,
            capacity: usize,
        ) -> Result<Self, SubscribeError> {
            Self::declare_capped(session, key, capacity, super::MAX_FRAME_BYTES)
        }

        pub(crate) fn declare_capped(
            session: &zenoh::Session,
            key: &str,
            capacity: usize,
            max_bytes: usize,
        ) -> Result<Self, SubscribeError> {
            // zenoh sizes the ring with an infallible `with_capacity`.
            if capacity > MAX_QUEUE {
                return Err(SubscribeError::Config(format!(
                    "queue of {capacity} exceeds {MAX_QUEUE}"
                )));
            }
            if key.len() > MAX_KEY_LEN {
                return Err(SubscribeError::Config(format!(
                    "key of {} bytes exceeds {MAX_KEY_LEN}",
                    key.len()
                )));
            }
            let subscriber = session
                .declare_subscriber(key.to_owned())
                .with(RingChannel::new(capacity.max(1)))
                .wait()
                .map_err(|e| SubscribeError::Declare {
                    key: key.to_owned(),
                    source_text: e.to_string(),
                })?;
            Ok(Self {
                subscriber,
                max_bytes,
            })
        }

        /// The next payload with its key, or `None` when `timeout` elapses.
        ///
        /// # Errors
        ///
        /// [`SubscribeError::Closed`] when the channel is closed;
        /// [`SubscribeError::Oversize`] for a payload above
        /// [`MAX_FRAME_BYTES`](super::MAX_FRAME_BYTES), which is dropped
        /// uncopied and leaves the subscriber usable;
        /// [`SubscribeError::Allocation`] when the copy cannot be reserved,
        /// which also leaves the subscriber usable.
        pub fn recv_timeout(
            &self,
            timeout: Duration,
        ) -> Result<Option<(String, Vec<u8>)>, SubscribeError> {
            match self.subscriber.recv_timeout(timeout) {
                Ok(Some(sample)) => {
                    let len = sample.payload().len();
                    // Copy fallibly: the sizes come from the network.
                    let key_str = sample.key_expr().as_str();
                    let mut key = String::new();
                    key.try_reserve_exact(key_str.len())
                        .map_err(|_| SubscribeError::Allocation { len: key_str.len() })?;
                    key.push_str(key_str);
                    if len > self.max_bytes {
                        return Err(SubscribeError::Oversize { key, len });
                    }
                    let mut payload = Vec::new();
                    payload
                        .try_reserve_exact(len)
                        .map_err(|_| SubscribeError::Allocation { len })?;
                    for slice in sample.payload().slices() {
                        payload.extend_from_slice(slice);
                    }
                    Ok(Some((key, payload)))
                }
                Ok(None) => Ok(None),
                Err(e) => Err(SubscribeError::Closed(e.to_string())),
            }
        }
    }

    /// The producer side for Rust producers and tests: puts already
    /// [`encode`](super::encode)d payloads on one key, for example
    /// `auga/ext/depth/<provider>/<serial>`.
    #[derive(Debug)]
    pub struct ExtDepthPublisher {
        publisher: Publisher<'static>,
        key: String,
    }

    impl ExtDepthPublisher {
        /// Declares a publisher on `key`.
        ///
        /// # Errors
        ///
        /// [`SubscribeError::Config`] for a `key` longer than
        /// [`MAX_KEY_LEN`] bytes, checked before the key is copied;
        /// [`SubscribeError::Declare`] when zenoh refuses the declaration.
        pub fn declare(session: &zenoh::Session, key: &str) -> Result<Self, SubscribeError> {
            if key.len() > MAX_KEY_LEN {
                return Err(SubscribeError::Config(format!(
                    "key of {} bytes exceeds {MAX_KEY_LEN}",
                    key.len()
                )));
            }
            let publisher = session
                .declare_publisher(key.to_owned())
                .wait()
                .map_err(|e| SubscribeError::Declare {
                    key: key.to_owned(),
                    source_text: e.to_string(),
                })?;
            Ok(Self {
                publisher,
                key: key.to_owned(),
            })
        }

        /// Puts one payload.
        ///
        /// # Errors
        ///
        /// [`SubscribeError::Put`] when zenoh refuses the put.
        pub fn put(&self, payload: Vec<u8>) -> Result<(), SubscribeError> {
            self.publisher
                .put(payload)
                .wait()
                .map_err(|e| SubscribeError::Put {
                    key: self.key.clone(),
                    source_text: e.to_string(),
                })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ExtDepthError, ExtDepthFrame, HEADER_LEN, MAX_PROVENANCE, decode, encode};

    fn frame() -> ExtDepthFrame {
        ExtDepthFrame {
            serial: 70,
            seq: 3,
            stamp_ns: 1_700_000_000_123_456_789,
            width: 3,
            height: 2,
            fx: 600.0,
            fy: 601.0,
            cx: 1.5,
            cy: 0.5,
            r_world_from_opt: [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            centre: [0.1, 2.0, -0.3],
            sigma_m: 0.004,
            provenance: "gpu_mvs test".to_owned(),
            depth: vec![1.0, f32::NAN, 0.0, -1.0, 2.5, f32::INFINITY],
        }
    }

    fn bytes() -> Vec<u8> {
        encode(&frame()).unwrap()
    }

    fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_f64(bytes: &mut [u8], offset: usize, value: f64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn round_trip_preserves_every_field_and_invalid_pixels() {
        let encoded = bytes();
        assert_eq!(encoded.len(), HEADER_LEN + 12 + 6 * 4);
        assert_eq!(&encoded[..8], b"AUGADEP1");
        let decoded = decode(&encoded).unwrap();
        let expected = frame();
        assert_eq!(decoded.serial, expected.serial);
        assert_eq!(decoded.seq, expected.seq);
        assert_eq!(decoded.stamp_ns, expected.stamp_ns);
        assert_eq!(decoded.r_world_from_opt, expected.r_world_from_opt);
        assert_eq!(decoded.centre, expected.centre);
        assert_eq!(decoded.provenance, expected.provenance);
        let bits = |d: &[f32]| d.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&decoded.depth), bits(&expected.depth));
    }

    #[test]
    fn header_offsets_match_the_pinned_layout() {
        let encoded = bytes();
        assert_eq!(encoded[8..12], 1_u32.to_le_bytes());
        assert_eq!(encoded[12..16], 70_u32.to_le_bytes());
        assert_eq!(encoded[16..24], 3_u64.to_le_bytes());
        assert_eq!(encoded[32..36], 3_u32.to_le_bytes());
        assert_eq!(encoded[36..40], 2_u32.to_le_bytes());
        assert_eq!(encoded[40..48], 600.0_f64.to_le_bytes());
        assert_eq!(encoded[144..152], 0.1_f64.to_le_bytes());
        assert_eq!(encoded[168..172], 0.004_f32.to_le_bytes());
        assert_eq!(encoded[172..176], 12_u32.to_le_bytes());
    }

    #[test]
    fn every_refusal_has_its_reason() {
        let ok = bytes();
        let cases: Vec<(Vec<u8>, &str)> = vec![
            (ok[..HEADER_LEN - 1].to_vec(), "truncated"),
            (
                {
                    let mut b = ok.clone();
                    b[0] = b'X';
                    b
                },
                "bad_magic",
            ),
            (
                {
                    let mut b = ok.clone();
                    put_u32(&mut b, 8, 2);
                    b
                },
                "version",
            ),
            (
                {
                    let mut b = ok.clone();
                    put_u32(&mut b, 172, MAX_PROVENANCE as u32 + 1);
                    b
                },
                "provenance_too_long",
            ),
            (
                {
                    let mut b = ok.clone();
                    b[HEADER_LEN] = 0xff;
                    b
                },
                "provenance_utf8",
            ),
            (
                {
                    let mut b = ok.clone();
                    put_u32(&mut b, 32, 0);
                    b
                },
                "zero_dimension",
            ),
            (
                {
                    let mut b = ok.clone();
                    put_u32(&mut b, 32, 4097);
                    put_u32(&mut b, 36, 4096);
                    b
                },
                "too_large",
            ),
            (
                {
                    let mut b = ok.clone();
                    b.push(0);
                    b
                },
                "length_mismatch",
            ),
            (ok[..ok.len() - 1].to_vec(), "length_mismatch"),
            (
                {
                    let mut b = ok.clone();
                    put_f64(&mut b, 40, 0.0);
                    b
                },
                "intrinsics",
            ),
            (
                {
                    let mut b = ok.clone();
                    put_f64(&mut b, 64, f64::NAN);
                    b
                },
                "intrinsics",
            ),
            (
                {
                    let mut b = ok.clone();
                    put_f64(&mut b, 152, f64::INFINITY);
                    b
                },
                "centre",
            ),
            (
                {
                    // A reflection: orthonormal, determinant −1.
                    let mut b = ok.clone();
                    put_f64(&mut b, 72, -1.0);
                    b
                },
                "rotation",
            ),
            (
                {
                    let mut b = ok.clone();
                    put_f64(&mut b, 72, 1.001);
                    b
                },
                "rotation",
            ),
            (
                {
                    let mut b = ok.clone();
                    b[168..172].copy_from_slice(&0.0_f32.to_le_bytes());
                    b
                },
                "sigma",
            ),
            (
                {
                    let mut b = ok.clone();
                    b[168..172].copy_from_slice(&f32::NAN.to_le_bytes());
                    b
                },
                "sigma",
            ),
        ];
        for (payload, reason) in cases {
            let error = decode(&payload).unwrap_err();
            assert_eq!(error.reason(), reason, "{error}");
        }
    }

    #[test]
    fn encode_refuses_what_decode_refuses() {
        let mut f = frame();
        f.depth.pop();
        assert!(matches!(
            encode(&f),
            Err(ExtDepthError::LengthMismatch { .. })
        ));
        let mut f = frame();
        f.sigma_m = -1.0;
        assert_eq!(encode(&f), Err(ExtDepthError::Sigma));
        let mut f = frame();
        f.provenance = "x".repeat(MAX_PROVENANCE + 1);
        assert!(matches!(
            encode(&f),
            Err(ExtDepthError::ProvenanceTooLong(_))
        ));
        let mut f = frame();
        f.width = 4097;
        f.height = 4096;
        assert!(matches!(encode(&f), Err(ExtDepthError::TooLarge { .. })));
    }

    #[test]
    fn max_frame_bytes_is_the_largest_decodable_payload() {
        assert_eq!(
            super::MAX_FRAME_BYTES,
            HEADER_LEN + MAX_PROVENANCE + 4 * super::MAX_PIXELS
        );
    }

    #[cfg(feature = "ros")]
    #[test]
    fn session_config_caps_receive_reassembly_and_refuses_bad_input() {
        let config =
            super::session_config("client", &["tcp/127.0.0.1:7447".to_owned()], &[]).unwrap();
        assert_eq!(
            config
                .get_json("transport/link/rx/max_message_size")
                .unwrap(),
            super::MAX_FRAME_BYTES.to_string()
        );
        assert_eq!(
            config.get_json("scouting/multicast/enabled").unwrap(),
            "false"
        );
        assert!(super::session_config("router", &[], &[]).is_err());
        assert!(super::session_config("peer", &["tcp/\"1".to_owned()], &[]).is_err());
        let long = format!("tcp/{}", "a".repeat(super::MAX_ENDPOINT_LEN));
        assert!(super::session_config("peer", &[long], &[]).is_err());
        let many = vec!["tcp/127.0.0.1:7447".to_owned(); super::MAX_ENDPOINTS + 1];
        assert!(super::session_config("peer", &many, &[]).is_err());
        let most = vec!["tcp/127.0.0.1:7447".to_owned(); super::MAX_ENDPOINTS];
        assert!(super::session_config("peer", &most, &[]).is_ok());
    }

    #[cfg(feature = "ros")]
    #[test]
    fn declare_refuses_an_oversized_queue_or_key_before_allocating() {
        use zenoh::Wait as _;
        let config = super::session_config("peer", &[], &[]).unwrap();
        let session = zenoh::open(config).wait().unwrap();
        let refused = super::ExtDepthSubscriber::declare(&session, "auga/ext/depth/**", usize::MAX);
        assert!(matches!(refused, Err(super::SubscribeError::Config(_))));
        let long = "a".repeat(super::MAX_KEY_LEN + 1);
        let refused = super::ExtDepthSubscriber::declare(&session, &long, 1);
        assert!(matches!(refused, Err(super::SubscribeError::Config(_))));
        let ok =
            super::ExtDepthSubscriber::declare(&session, "auga/ext/depth/**", super::MAX_QUEUE);
        assert!(ok.is_ok());
        drop(ok);
        let refused = super::ExtDepthPublisher::declare(&session, &long);
        assert!(matches!(refused, Err(super::SubscribeError::Config(_))));
        session.close().wait().unwrap();
    }

    #[cfg(feature = "ros")]
    #[test]
    fn cap_receive_lowers_a_larger_limit_and_keeps_a_tighter_one() {
        let get = |config: &zenoh::Config| {
            config
                .get_json("transport/link/rx/max_message_size")
                .unwrap()
        };
        let mut config = zenoh::Config::default();
        super::cap_receive(&mut config).unwrap();
        assert_eq!(get(&config), super::MAX_FRAME_BYTES.to_string());
        let mut config = zenoh::Config::default();
        config
            .insert_json5("transport/link/rx/max_message_size", "4096")
            .unwrap();
        super::cap_receive(&mut config).unwrap();
        assert_eq!(get(&config), "4096");
    }
}
