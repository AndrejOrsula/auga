//! The output seam: [`Sink`] and the product currency.

use crate::seam::dem::DemProduct;
use crate::support::{InvalidValue, PositiveFinite};
use crate::time::Timestamp;

/// The kinds of derived product a sink can accept.
///
/// `#[non_exhaustive]`: product kinds are added as their views land.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProductKind {
    /// The digital elevation model — the primary product.
    Dem,
    /// A zero-crossing point cloud.
    PointCloud,
    /// A marching-cubes mesh.
    Mesh,
    /// An occupancy view for planning consumers.
    Occupancy,
    /// The health report.
    Health,
}

/// A concrete derived product handed to [`Sink::emit`].
///
/// [`Product::Dem`]
/// landed with the DEM view; **cloud, mesh, occupancy and health are still
/// missing**, so a sink for one of those kinds cannot yet be driven
/// through this seam.
///
/// The DEM arm carries [`DemProduct`] — the [`DemCell`](crate::DemCell)
/// sum type, held in a container that checks its own ordering — and
/// *not* a grid of heights: a consumer must still match
/// [`DemCell`](crate::DemCell) before it can read a height, σ or
/// provenance.
///
/// `#[non_exhaustive]`, so each new variant is a non-breaking addition and
/// every downstream `match` already carries the arm that will absorb it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Product {
    /// The digital elevation model — the primary product.
    Dem(DemProduct),
}

impl Product {
    /// Which [`ProductKind`] this value is.
    ///
    /// A sink declares one kind through [`Sink::accepts`] but `emit`
    /// receives the open [`Product`] type; without this, a sink handed a
    /// product it does not accept could refuse it but never name it.
    ///
    /// ```
    /// use auga_core::{DemProduct, Product, ProductKind};
    ///
    /// let dem = Product::Dem(DemProduct::new(Vec::new()).unwrap());
    /// assert_eq!(dem.kind(), ProductKind::Dem);
    /// ```
    #[must_use]
    pub const fn kind(&self) -> ProductKind {
        match self {
            Self::Dem(_) => ProductKind::Dem,
        }
    }
}

/// A sink's own emission rate in Hz, independent of the fusion rate. Strictly positive and finite by construction.
///
/// ```
/// use auga_core::Rate;
/// assert!(Rate::from_hz(10.0).is_ok());
/// assert!(Rate::from_hz(0.0).is_err());
/// assert!(Rate::from_hz(-1.0).is_err());
/// assert!(Rate::from_hz(f64::NAN).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Rate(PositiveFinite<f64>);

impl Rate {
    /// Validates and wraps a rate in Hz.
    ///
    /// # Errors
    ///
    /// [`InvalidValue`] for a zero, negative or non-finite rate.
    pub fn from_hz(hz: f64) -> Result<Self, InvalidValue> {
        PositiveFinite::new(hz).map(Self)
    }

    /// The rate in Hz. Guaranteed finite and `> 0`.
    #[must_use]
    pub fn hz(self) -> f64 {
        self.0.get()
    }
}

/// A sink-side failure.
///
/// `#[non_exhaustive]`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SinkError {
    /// The sink could not keep up and dropped its own update; the drop is
    /// reported, never hidden.
    #[error("sink dropped its update: {dropped} drop(s) so far")]
    Dropped {
        /// Total updates this sink has dropped so far.
        dropped: u64,
    },
    /// The output transport failed (topic, log, file).
    #[error("sink transport failure: {0}")]
    Transport(String),
    /// The sink could not encode the product, timestamp, or a required
    /// representation for its output format.
    #[error("sink encoding failure: {0}")]
    Encode(String),
}

/// The output seam.
///
/// Independent rates and **non-blocking emission** are
/// the contract. Sinks run at their own configured rates and never block
/// the integrator; a slow sink drops its **own** updates and reports the
/// drop ([`SinkError::Dropped`]) — backpressure never propagates into
/// fusion. ROS 2 publication, visual logging and file export are all
/// sinks; wiring one up is configuration, not code. No
/// transport or container type appears in this trait.
///
/// Contract:
///
/// - [`emit`](Self::emit) **must not block** on the transport; buffering,
///   threading and I/O live in the sink's own crate (`auga_io`), behind
///   this synchronous call.
/// - `t` is the product's session timestamp — sinks never read a
///   wall clock.
/// - A sink accepts one [`ProductKind`]; fan-out is composition, not a
///   wider trait. `emit` nevertheless receives the open [`Product`] type,
///   so a sink must decide what to do with a product of a kind it does
///   not accept — [`Product::kind`] lets it name the mismatch.
pub trait Sink: Send {
    /// The product kind this sink consumes.
    fn accepts(&self) -> ProductKind;

    /// The sink's own configured emission rate, independent of the fusion
    /// rate.
    fn rate(&self) -> Rate;

    /// Emits `product` (stamped `t`) without blocking the caller.
    ///
    /// # Errors
    ///
    /// [`SinkError::Dropped`] when the sink sheds its own update under
    /// load; [`SinkError::Encode`] when the product, timestamp, or a required
    /// representation cannot be encoded by the sink's output format;
    /// [`SinkError::Transport`] on output failure.
    /// Neither stalls the pipeline.
    fn emit(&mut self, product: &Product, t: Timestamp) -> Result<(), SinkError>;
}
