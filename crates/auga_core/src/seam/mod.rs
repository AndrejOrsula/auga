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
//! `auga_core` supplies no async runtime; implementations own I/O and concurrency.

pub mod change;
pub mod derived;
pub mod dynamics;
pub mod geometry;
pub mod ingest;
pub mod pose;
pub mod session;
pub mod sink;
