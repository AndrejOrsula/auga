//! Core interfaces between pipeline stages.
//!
//! Interfaces include [`StreamSource`](ingest::StreamSource), [`PoseSource`](pose::PoseSource),
//! [`GeometryProvider`](geometry::GeometryProvider), [`DynamicsPolicy`](dynamics::DynamicsPolicy),
//! [`ChangeDetector`](change::ChangeDetector), [`DerivedView`](derived::DerivedView),
//! [`Recorder`](session::Recorder), [`Replayer`](session::Replayer), and [`Sink`](sink::Sink).
//!
//! Poses carry frame types across public boundaries. Geometry uncertainty and validity
//! stay explicit and conservative. `ChangeDetector` is a hint; it never writes geometry,
//! and a missing measurement never becomes a height.
//!
//! [`dem`] defines [`DemCell`](dem::DemCell), [`SurfaceEstimate`](dem::SurfaceEstimate),
//! and [`DemProduct`](dem::DemProduct), carried by fusion and output APIs.
//! The other four product kinds have no `Product` variant.
//!
//! `auga_core` supplies no async runtime; implementations own I/O and concurrency.

//! The extraction that produces these
//! values lives in `auga_fusion::dem`.
//!
//! [`Product::Dem`](sink::Product::Dem) is the variant that placement was
//! for; it carries [`DemProduct`](dem::DemProduct), and with it
//! [`Sink`](sink::Sink) acquires an implementing type:
//! `auga_io::ros::DemRosSink`, behind that crate's `ros` feature. The other
//! four product kinds ([`ProductKind`](sink::ProductKind) names them) still
//! have no variant.

pub mod change;
pub mod dem;
pub mod derived;
pub mod dynamics;
pub mod geometry;
pub mod ingest;
pub mod odometry;
pub mod pose;
pub mod session;
pub mod sink;
