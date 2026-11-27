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
//! Persistence is also a concrete API: [`Map::save`](crate::map::Map::save) and
//! [`Map::load`](crate::map::Map::load) are in [`crate::map::persist`].
//!
//! `auga_core` supplies no async runtime; implementations own I/O and concurrency.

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
