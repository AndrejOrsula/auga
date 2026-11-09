//! NatNet adapter, mocap health, clock model, command channel, synthetic
//! source, external depth/change ingest, ROS products and session
//! record/replay for `auga`. (Camera decode is not included; the pose
//! buffer lives in `auga_core::seam::pose`.)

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
