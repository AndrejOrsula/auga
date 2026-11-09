//! ROS 2 standard-message encoders and sinks behind the `ros` feature.
//! Sinks use independent rate limits and non-blocking emission with drop
//! accounting.

pub mod cdr;
pub mod cloud;
pub mod diagnostics;
pub mod grid_map;
pub mod msg;
pub mod sink;
pub mod transport;

pub use cdr::{CDR_LE_ENCAPSULATION, CdrError, CdrWriter, ENCAPSULATION_LEN, encode};
pub use cloud::{CLOUD_FIELDS, CLOUD_POINT_STEP, point_cloud2};
pub use diagnostics::{
    PROVENANCE_ABSENCE_KEY, PROVENANCE_ABSENCE_NOTE, dem_status, diagnostic_array, sink_status,
};
pub use grid_map::{
    CellState, DemCensus, DemWindow, LAYER_AGE, LAYER_ELEVATION, LAYER_STATE, LAYER_VARIANCE,
    LAYERS, census, grid_map,
};
pub use msg::{
    DiagnosticArray, DiagnosticStatus, Float32MultiArray, GridMap, Header, KeyValue, PointCloud2,
    PointField, Time,
};
pub use sink::{
    BoundedQueuePublisher, DemRosSink, EmitOutcome, PublishError, RosMessage, RosPublisher,
    RosSink, SinkStats,
};
pub use transport::{
    ATTACHMENT_LEN, DIAGNOSTIC_ARRAY, GRAPH_QOS, GRID_MAP, MAX_NODE_NAME_LEN, POINT_CLOUD2,
    RosNode, RosSession, RosTopic, RosTypeSupport, SourceTimestamp, TransportError,
    ZenohRosPublisher, node_liveliness_key, publisher_liveliness_key, rmw_attachment,
    type_support_for, validate_node_name,
};

use auga_core::Timestamp;

/// A refusal to encode a compatibility message.
///
/// Every variant is a *refusal to fabricate*: the encoder returns an error
/// rather than substituting a plausible value.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RosEncodeError {
    /// A window dimension was zero, or its extent overflows the global
    /// voxel lattice.
    #[error("invalid DEM window: {what}")]
    InvalidWindow {
        /// What was wrong.
        what: &'static str,
    },
    /// The grid resolution (voxel size) was not finite and strictly
    /// positive.
    #[error("invalid grid resolution: must be finite and > 0")]
    InvalidResolution,
    /// `frame_id` was empty. A frame-less header is not a usable TF frame,
    /// and guessing one would be fabrication.
    #[error("empty frame_id: a compatibility topic must name its TF frame")]
    EmptyFrameId,
    /// `frame_id` contains a NUL byte, which cannot be represented in CDR.
    #[error("frame_id contains a NUL byte and cannot be encoded as CDR")]
    NulFrameId,
    /// The session instant does not fit `builtin_interfaces/msg/Time`
    /// (whole seconds must fit `i32`).
    #[error("session timestamp {nanos} ns does not fit builtin_interfaces/msg/Time")]
    TimestampOutOfRange {
        /// The offending session time, nanoseconds.
        nanos: i64,
    },
    /// The window or point cloud is too large to encode: a
    /// `Float32MultiArray` or `PointCloud2` size or stride would not fit
    /// `u32`, or a `GridMap` layer would exceed `MAX_GRID_MAP_DATA_BYTES`.
    #[error("too large for ROS message layout: {cells} grid cells or cloud points")]
    WindowTooLarge {
        /// Grid cells or cloud points requested.
        cells: usize,
    },
    /// A **measured** cell carried a non-finite height or variance. This
    /// cannot arise from `auga_fusion`'s extraction (σ is
    /// [`PositiveFinite`](auga_core::PositiveFinite) and the height is a
    /// finite interpolation), so it means the caller supplied a cell from
    /// somewhere else. The encoder refuses rather than putting a NaN in a
    /// cloud it declares dense, or a NaN elevation under a `state` that
    /// says "measured".
    #[error("measured cell at ({x}, {y}) carries a non-finite {what}")]
    NonFiniteMeasurement {
        /// Column x.
        x: i64,
        /// Column y.
        y: i64,
        /// Which quantity.
        what: &'static str,
    },
}

/// Builds a `std_msgs/msg/Header` from a **session** timestamp and a TF
/// frame name.
///
/// The stamp is the product's session time, never a wall-clock read: `sec` is the floor of the session instant in seconds and
/// `nanosec` is the non-negative remainder, so a negative session instant
/// stays exactly representable.
///
/// # Errors
///
/// [`RosEncodeError::EmptyFrameId`] when `frame_id` is empty;
/// [`RosEncodeError::NulFrameId`] when `frame_id` contains a NUL byte;
/// [`RosEncodeError::TimestampOutOfRange`] when the whole-second part does
/// not fit `i32`.
///
/// ```
/// use auga_core::Timestamp;
/// use auga_io::ros::header;
///
/// let h = header(Timestamp::from_nanos(1_500_000_000), "map").unwrap();
/// assert_eq!((h.stamp.sec, h.stamp.nanosec), (1, 500_000_000));
/// // Negative session instants floor, they do not truncate toward zero.
/// let h = header(Timestamp::from_nanos(-1_500_000_000), "map").unwrap();
/// assert_eq!((h.stamp.sec, h.stamp.nanosec), (-2, 500_000_000));
/// assert!(header(Timestamp::ORIGIN, "").is_err());
/// ```
pub fn header(stamp: Timestamp, frame_id: &str) -> Result<msg::Header, RosEncodeError> {
    if frame_id.is_empty() {
        return Err(RosEncodeError::EmptyFrameId);
    }
    if frame_id.contains('\0') {
        return Err(RosEncodeError::NulFrameId);
    }
    let nanos = stamp.as_nanos();
    let sec_i64 = nanos.div_euclid(1_000_000_000);
    let rem = nanos.rem_euclid(1_000_000_000);
    let sec = i32::try_from(sec_i64).map_err(|_| RosEncodeError::TimestampOutOfRange { nanos })?;
    let nanosec = u32::try_from(rem).map_err(|_| RosEncodeError::TimestampOutOfRange { nanos })?;
    Ok(msg::Header {
        stamp: msg::Time { sec, nanosec },
        frame_id: frame_id.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_refuses_seconds_outside_i32_instead_of_truncating() {
        for seconds in [i64::from(i32::MAX) + 1, i64::from(i32::MIN) - 1] {
            let nanos = seconds * 1_000_000_000;
            assert_eq!(
                header(Timestamp::from_nanos(nanos), "map"),
                Err(RosEncodeError::TimestampOutOfRange { nanos }),
                "whole seconds {seconds} must not wrap when converted to i32"
            );
        }
    }

    #[test]
    fn header_refuses_nul_in_frame_id_before_cdr_encoding() {
        assert_eq!(
            header(Timestamp::ORIGIN, "map\0frame"),
            Err(RosEncodeError::NulFrameId)
        );
    }
}
