//! Adapters for NatNet poses, source clocks, synthetic data, external frames,
//! ROS output, and session recording/replay. Camera image decoding is not
//! implemented; the pose buffer is in `auga_core::seam::pose`.
//!
//! NatNet converts Motive Y-up poses to `World`. [`mocap::health`]
//! reports tracking evidence; [`mocap::contact`] prevents marker centroids
//! from becoming terrain geometry. [`session`] records raw inputs,
//! calibration and config for deterministic replay. The send-free
//! [`command`] API structures Tier-1 writes and refuses Tier-2.
//!
//! With `ros`, each sink has an independent rate limit. Emission does not
//! wait, though Zenoh may ([`ros::sink`]); refusals are counted. Unobserved DEM
//! cells encode as NaN, require a `state` layer and produce no cloud point.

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
