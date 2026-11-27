//! The ingest seam: [`StreamSource`] and the raw observation currency.

use crate::descriptor::SourceDescriptor;
use crate::id::SourceId;
use crate::seam::pose::RigidBodySample;
use crate::support::{Buf, InvalidValue, ValidityMask};
use crate::time::Timestamp;

/// A raw, timestamped payload from one source.
#[derive(Debug, Clone)]
pub struct Observation {
    /// The emitting source.
    pub source: SourceId,
    /// Per-source monotone sequence number; gaps mean drops, which are
    /// counted, never hidden.
    pub seq: u64,
    /// Mid-exposure instant on the session timeline, clock-corrected.
    pub stamp: Timestamp,
    /// The payload.
    pub payload: Payload,
}

/// The kinds of raw payload entering the system.
///
/// `#[non_exhaustive]` allows additional payload kinds without breaking
/// downstream matches.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Payload {
    /// A decoded scene or reference image.
    /// Source capabilities determine whether it may provide geometry.
    Image(ImageBuf),
    /// Metric depth with per-pixel validity.
    Depth(DepthBuf),
    /// Rigid-body pose samples from a tracking source. Tracking-invalid
    /// frames are *absent* here — occlusion is a gap, never a stale repeat.
    Poses(Vec<RigidBodySample>),
    /// Labelled/unlabelled marker samples — tracking diagnostics, never
    /// terrain geometry.
    Markers(Vec<MarkerSample>),
    /// An observed illumination state.
    Illumination(IlluminationSample),
}

/// Pixel layout of an [`ImageBuf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// 8-bit monochrome, one byte per pixel.
    Mono8,
    /// 8-bit RGB, three bytes per pixel, R first.
    Rgb8,
}

impl PixelFormat {
    /// Bytes per pixel for this format.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Mono8 => 1,
            Self::Rgb8 => 3,
        }
    }
}

/// A decoded image: dimensions, pixel format and row-major pixel data.
///
/// The constructor validates that the data length matches the declared
/// dimensions — a short buffer is rejected, never zero-padded.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageBuf {
    width: u32,
    height: u32,
    format: PixelFormat,
    data: Buf<u8>,
}

impl ImageBuf {
    /// Validates dimensions against the data length and wraps the image.
    ///
    /// # Errors
    ///
    /// [`InvalidValue::ZeroDimension`] for a zero width/height;
    /// [`InvalidValue::LengthMismatch`] when
    /// `data.len() != width · height · bytes_per_pixel` (including the
    /// overflow case, reported as a mismatch against the supplied length).
    pub fn new(
        width: u32,
        height: u32,
        format: PixelFormat,
        data: Buf<u8>,
    ) -> Result<Self, InvalidValue> {
        if width == 0 || height == 0 {
            return Err(InvalidValue::ZeroDimension);
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(format.bytes_per_pixel()))
            .ok_or(InvalidValue::LengthMismatch {
                expected: usize::MAX,
                found: data.len(),
            })?;
        if data.len() != expected {
            return Err(InvalidValue::LengthMismatch {
                expected,
                found: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            format,
            data,
        })
    }

    /// Image width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Pixel format.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    /// Row-major pixel data; length equals
    /// `width · height · bytes_per_pixel`.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        self.data.as_slice()
    }
}

/// Metric depth with per-pixel validity.
///
/// Depth is in metres, row-major. Values at invalid pixels are
/// meaningless and must never be read as range — the mask is the truth,
/// and it is supplied explicitly.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthBuf {
    width: u32,
    height: u32,
    depth: Buf<f32>,
    validity: ValidityMask,
}

impl DepthBuf {
    /// Validates dimensions against buffer/mask lengths and wraps them.
    ///
    /// # Errors
    ///
    /// [`InvalidValue::ZeroDimension`] for a zero width/height;
    /// [`InvalidValue::LengthMismatch`] when the depth buffer or the
    /// validity mask does not cover exactly `width · height` samples.
    pub fn new(
        width: u32,
        height: u32,
        depth: Buf<f32>,
        validity: ValidityMask,
    ) -> Result<Self, InvalidValue> {
        if width == 0 || height == 0 {
            return Err(InvalidValue::ZeroDimension);
        }
        let expected =
            (width as usize)
                .checked_mul(height as usize)
                .ok_or(InvalidValue::LengthMismatch {
                    expected: usize::MAX,
                    found: depth.len(),
                })?;
        if depth.len() != expected {
            return Err(InvalidValue::LengthMismatch {
                expected,
                found: depth.len(),
            });
        }
        if validity.len() != expected {
            return Err(InvalidValue::LengthMismatch {
                expected,
                found: validity.len(),
            });
        }
        Ok(Self {
            width,
            height,
            depth,
            validity,
        })
    }

    /// Depth-map width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Depth-map height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row-major range samples in metres; read only where valid.
    #[must_use]
    pub fn depth(&self) -> &[f32] {
        self.depth.as_slice()
    }

    /// Per-pixel validity.
    #[must_use]
    pub fn validity(&self) -> &ValidityMask {
        &self.validity
    }
}

/// One reconstructed marker position.
///
/// Marker centroids support tracking diagnostics; they are never terrain
/// geometry and never reach fusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerSample {
    /// Position in the `World` frame, metres.
    pub position: [f64; 3],
    /// Adapter-assigned label for a labelled marker, `None` for an
    /// unlabelled one. Wire-level id mapping is owned by the adapter.
    pub label: Option<u32>,
}

/// An observed illumination state.
///
/// **Stub:** this type has no fields yet. Declaring the variant now keeps [`Payload`] stable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct IlluminationSample {}

impl IlluminationSample {
    /// Creates the (still contentless) sample. **Stub** — see the type
    /// docs.
    #[must_use]
    pub const fn new() -> Self {
        Self {}
    }
}

impl Default for IlluminationSample {
    fn default() -> Self {
        Self::new()
    }
}

/// The result of a non-blocking pull on a [`StreamSource`].
///
/// Result of a synchronous source poll. `Pending` means no item is available
/// yet; it is normal operation, not an error. The core has no async
/// runtime or waker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum Poll<T> {
    /// An item is available.
    Ready(T),
    /// Nothing available right now; poll again later.
    Pending,
}

/// A source-side failure.
///
/// `#[non_exhaustive]` allows adapters to add variants without breaking
/// downstream matches.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SourceError {
    /// The transport failed (socket, subscription, file).
    #[error("transport failure: {0}")]
    Transport(String),
    /// A payload could not be decoded/validated.
    #[error("decode failure: {0}")]
    Decode(String),
}

/// Health of a source: a state and since when it has held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceHealth {
    /// The current state.
    pub state: HealthState,
    /// The session instant the current state was entered.
    pub since: Timestamp,
}

/// The health states a source reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HealthState {
    /// Operating normally.
    Ok,
    /// Producing, but impaired (drops, clock divergence, partial data);
    /// contributions may be down-weighted or suspended.
    Degraded,
    /// Not producing. Downstream coverage changes from `Stale` to
    /// `Unobserved`; fusion continues without this source.
    Down,
}

/// Synchronous, non-blocking source contract.
///
/// Sources stamp observations at mid-exposure using the adapter's clock
/// model. [`descriptor`](Self::descriptor) declares capabilities for dispatch;
/// dropped observations appear as `seq` gaps and source-health changes.
///
/// The trait is runtime-agnostic. `auga_io` owns transport threads and sockets;
/// no ROS types enter the core; ROS 2 sources map messages
/// into [`Observation`].
///
/// `auga_bench::synthetic::SyntheticSource` implements this trait. The NatNet
/// adapter, `auga_io::mocap::NatNetDecoder`, instead converts caller-supplied
/// datagrams to observations through `decode_frame` or `decode_markers`; it
/// does not implement polling or health reporting.
pub trait StreamSource: Send {
    /// The stable identity of this source within the session.
    fn id(&self) -> SourceId;

    /// What this source is and what it may be used for.
    fn descriptor(&self) -> SourceDescriptor;

    /// Non-blocking pull of the next observation. [`Poll::Pending`] is
    /// normal and not an error.
    ///
    /// # Errors
    ///
    /// A ready [`SourceError`] reports a transport or decode failure; the
    /// source stays pollable and reports its state via
    /// [`health`](Self::health).
    fn poll(&mut self) -> Poll<Result<Observation, SourceError>>;

    /// Current health, with the instant the state was entered.
    fn health(&self) -> SourceHealth;
}

#[cfg(test)]
mod tests {
    use super::{DepthBuf, ImageBuf, PixelFormat};
    use crate::support::{Buf, ValidityMask};

    #[test]
    fn pixel_formats_report_their_bytes_per_pixel() {
        assert_eq!(PixelFormat::Mono8.bytes_per_pixel(), 1);
        assert_eq!(PixelFormat::Rgb8.bytes_per_pixel(), 3);
    }

    #[test]
    fn image_buffer_preserves_declared_shape_format_and_pixels() {
        let pixels = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let image = ImageBuf::new(2, 2, PixelFormat::Rgb8, Buf::from_vec(pixels.clone()))
            .expect("valid RGB image");

        assert_eq!(image.width(), 2);
        assert_eq!(image.height(), 2);
        assert_eq!(image.format(), PixelFormat::Rgb8);
        assert_eq!(image.data(), pixels);
    }

    #[test]
    fn depth_buffer_preserves_shape_ranges_and_validity() {
        let ranges = vec![0.25, 1.5, 2.75, 4.0];
        let validity = ValidityMask::from_bools(&[true, false, true, true]);
        let depth = DepthBuf::new(2, 2, Buf::from_vec(ranges.clone()), validity)
            .expect("valid depth buffer");

        assert_eq!(depth.width(), 2);
        assert_eq!(depth.height(), 2);
        assert_eq!(depth.depth(), ranges);
        assert_eq!(depth.validity().get(0), Some(true));
        assert_eq!(depth.validity().get(1), Some(false));
        assert_eq!(depth.validity().get(2), Some(true));
        assert_eq!(depth.validity().get(3), Some(true));
    }
}
