//! Native-frame wheel odometry contract. Samples stay in their source frame
//! and cannot enter the world-frame [`crate::RigidBodySample`] pose seam.

use crate::{Covariance6, Rotation, Timestamp};

/// Opaque identity of a wheel odometry coordinate frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OdometryFrameId(pub u32);

/// Opaque identity of the clock that produced an odometry stamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClockDomainId(pub u32);

/// A timestamp tagged with its source clock domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OdometryStamp {
    /// Timestamp value on the named clock domain.
    pub timestamp: Timestamp,
    /// Clock that defines the timestamp epoch and rate.
    pub clock_domain: ClockDomainId,
}

/// Linear and angular velocity in the odometry frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdometryTwist {
    /// Linear velocity, metres per second.
    pub linear_m_s: [f64; 3],
    /// Angular velocity, radians per second.
    pub angular_rad_s: [f64; 3],
}

/// Pose estimate in a wheel-odometry frame, with its clock and covariance.
///
/// Wheel odometry carries no world registration and cannot be converted directly
/// to [`crate::RigidBodySample`].
///
/// Passing wheel odometry to the world-frame pose seam is a compile error:
///
/// ```compile_fail
/// use auga_core::{RigidBodySample, WheelOdometrySample};
/// fn ingest_world(_: RigidBodySample) {}
/// fn candidate(sample: WheelOdometrySample) { ingest_world(sample); }
/// ```
///
/// The separate source trait also cannot be implemented by passing
/// its sample to the tracked-pose buffer:
///
/// ```compile_fail
/// use auga_core::{PoseBuffer, PoseSource, WheelOdometrySample};
/// fn candidate(buffer: &mut PoseBuffer, sample: WheelOdometrySample) {
///     PoseSource::ingest(buffer, sample);
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelOdometrySample {
    /// Native frame of this estimate.
    pub frame: OdometryFrameId,
    /// Source clock and timestamp.
    pub stamp: OdometryStamp,
    /// Translation in the native frame, metres.
    pub translation_m: [f64; 3],
    /// Orientation in the native frame.
    pub rotation: Rotation,
    /// Velocity in the native frame, when supplied.
    pub twist: Option<OdometryTwist>,
    /// Pose covariance, translation-first, m² / rad².
    pub covariance: Covariance6,
}

/// Consumer interface for wheel-odometry samples.
///
/// This trait is deliberately separate from [`crate::PoseSource`].
pub trait CandidatePoseSource: Send {
    /// Ingests one sample without claiming world registration.
    fn ingest_candidate(&mut self, sample: WheelOdometrySample);
}
