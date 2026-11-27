//! I/O adapters for `auga`: NatNet pose ingest, clock estimation, command
//! planning, synthetic sources, external depth and change payloads, ROS output,
//! and session recording and replay. Camera image decoding is not implemented.
//! The pose buffer lives in `auga_core::seam::pose`.
//!
//! The NatNet adapter converts Motive Y-up poses to the core `World` frame. [`clock`] estimates source timing. [`synthetic`] exercises the same
//! encoder and decoder path with scheduled dropouts and clock offsets. The
//! send-free [`command`] API structures Tier-1 writes and refuses Tier-2.
//!
//! [`session`] stores raw observations, clock models, calibration and config
//! in a versioned canonical byte format; replay recomputes derived products.
//! [`mocap::health`] reports tracking evidence. [`mocap::contact`] prevents
//! optical marker centroids from becoming terrain
//! [`GeometryObs`](auga_core::GeometryObs) values. With the `ros` feature,
//! map, cloud and diagnostic products use independent per-sink rates. Emission
//! adds no wait, though Zenoh may wait ([`ros::sink`]); drops are counted.
//! Unobserved elevation is NaN, requires a `state` layer and contributes no
//! cloud point.
//!
//! Peers must use `rmw_zenoh`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod clock;
pub mod command;
pub mod ext_change;
pub mod ext_depth;
mod fnv;
pub mod mocap;
/// ROS 2 views of terrain and tracking health.
#[cfg(feature = "ros")]
pub mod ros;
pub mod session;
pub mod synthetic;

pub use clock::fiducial::{
    AlignmentFailure, FiducialAligner, FiducialEstimate, FiducialObservation, geodesic_angle,
};
pub use clock::{
    ClockDeclaration, ClockError, ClockEstimator, ClockRegistry, ClockTier, DelaySample,
    EnvelopeFit, OffsetBasis, SourceClockReport, StampEvidence, Unestimable, confidence_from_sigma,
    natnet_delay_sample, natnet_stamp_evidence,
};
pub use mocap::contact::{
    CalibratedContactSet, ContactError, ContactProtocol, ContactSample, SurfaceEvidenceProbe,
    SurfaceEvidenceSource,
};
pub use mocap::health::{
    BodyHealth, FrameContinuity, HealthError, HealthPolicy, HealthReasons, MarkerCount,
    MarkerHealth, MocapHealthMonitor, MocapHealthRegistry, Residual, SourceMocapHealth,
    TrackingValidity,
};
pub use mocap::transport::{
    DecodedNatNetFrame, DeliveryMode, NatNetIdentity, NatNetSession, NatNetTransportConfig,
    TransportError,
};
pub use mocap::{
    DecodedNatNetPoses, NatNetDecoder, body_id_for, world_point_from_motive,
    world_pose_from_rigid_body, world_rotation_from_motive,
};
pub use session::{
    SessionFinishError, SessionFormatError, SessionHash, SessionHeader, SessionRecorder,
    SessionReplayer, stream_hash,
};
pub use synthetic::{
    PlannedMarkerSet, PlannedTracking, SyntheticNatNetSource, motive_orientation_from_world,
    motive_point_from_world, wire_id_for,
};
