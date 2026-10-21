//! Every type here corresponds to a message that ships with a stock ROS 2
//! installation (`builtin_interfaces`, `std_msgs`, `geometry_msgs`,
//! `sensor_msgs`, `diagnostic_msgs`, `grid_map_msgs`).
//!
//! # What these types are, and what they are not
//!
//! These Rust structs mirror upstream ROS `.msg` definitions; they are not a wire format. This module provides no CDR serializer, type-support hash, or topic name. No automated check compares the definitions with upstream message files.
//!
//! The one exception is [`PointCloud2`], whose `data` field *is* a raw byte
//! buffer by definition: its layout is self-describing through
//! [`PointField`], so [`cloud`](super::cloud) writes the real bytes and
//! [`tests/ros_encoding.rs`](../../../tests/ros_encoding.rs) reads them back.

use std::vec::Vec;

/// `builtin_interfaces/msg/Time`.
///
/// Valid values have `nanosec` in `0..1_000_000_000`; CDR encoding rejects
/// values outside that range. A negative session instant is carried as a
/// negative `sec` with a non-negative `nanosec`, which is the upstream
/// convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Time {
    /// Whole seconds.
    pub sec: i32,
    /// Nanoseconds within the second, `0..1_000_000_000`.
    pub nanosec: u32,
}

/// `std_msgs/msg/Header`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// The product's **session** timestamp.
    pub stamp: Time,
    /// The TF frame the payload's coordinates are expressed in.
    pub frame_id: String,
}

/// `std_msgs/msg/MultiArrayDimension`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiArrayDimension {
    /// Dimension label (`"column_index"` / `"row_index"` for a grid map).
    pub label: String,
    /// Number of elements along this dimension.
    pub size: u32,
    /// Number of elements spanned by one step along this dimension.
    pub stride: u32,
}

/// `std_msgs/msg/MultiArrayLayout`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiArrayLayout {
    /// Outermost dimension first.
    pub dim: Vec<MultiArrayDimension>,
    /// Index of the first element; always `0` here.
    pub data_offset: u32,
}

/// `std_msgs/msg/Float32MultiArray` — one `grid_map` layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Float32MultiArray {
    /// Dimension description.
    pub layout: MultiArrayLayout,
    /// The layer's samples, **column-major** (see
    /// [`grid_map`](mod@super::grid_map) for the exact index rule).
    pub data: Vec<f32>,
}

/// `geometry_msgs/msg/Point`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    /// x, metres.
    pub x: f64,
    /// y, metres.
    pub y: f64,
    /// z, metres.
    pub z: f64,
}

/// `geometry_msgs/msg/Quaternion`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quaternion {
    /// x component.
    pub x: f64,
    /// y component.
    pub y: f64,
    /// z component.
    pub z: f64,
    /// w component.
    pub w: f64,
}

impl Quaternion {
    /// The identity rotation.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        }
    }
}

/// `geometry_msgs/msg/Pose`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    /// Translation.
    pub position: Point,
    /// Rotation.
    pub orientation: Quaternion,
}

/// `grid_map_msgs/msg/GridMapInfo`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridMapInfo {
    /// Cell edge length, metres — the map's voxel size.
    pub resolution: f64,
    /// Extent along the map frame's x axis, metres.
    pub length_x: f64,
    /// Extent along the map frame's y axis, metres.
    pub length_y: f64,
    /// Pose of the grid map's **centre** in the header frame.
    pub pose: Pose,
}

/// A standard grid-map message used to publish elevation layers.
#[derive(Debug, Clone, PartialEq)]
pub struct GridMap {
    /// Stamp and frame.
    pub header: Header,
    /// Geometry of the rectangle.
    pub info: GridMapInfo,
    /// Layer names, parallel to [`data`](Self::data).
    pub layers: Vec<String>,
    /// Layers a cell must have a finite value in to count as valid.
    pub basic_layers: Vec<String>,
    /// One `Float32MultiArray` per entry of [`layers`](Self::layers).
    pub data: Vec<Float32MultiArray>,
    /// Circular-buffer start index; always `0` here (no wrapping buffer).
    pub outer_start_index: u16,
    /// Circular-buffer start index; always `0` here (no wrapping buffer).
    pub inner_start_index: u16,
}

/// `sensor_msgs/msg/PointField::FLOAT32`.
pub const POINT_FIELD_FLOAT32: u8 = 7;

/// `sensor_msgs/msg/PointField`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointField {
    /// Field name.
    pub name: String,
    /// Byte offset of the field within a point.
    pub offset: u32,
    /// Datatype code ([`POINT_FIELD_FLOAT32`] is the only one used here).
    pub datatype: u8,
    /// Number of elements; always `1` here.
    pub count: u32,
}

/// `sensor_msgs/msg/PointCloud2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointCloud2 {
    /// Stamp and frame.
    pub header: Header,
    /// `1` for an unordered cloud.
    pub height: u32,
    /// Number of points (unordered cloud).
    pub width: u32,
    /// Field layout of one point.
    pub fields: Vec<PointField>,
    /// `false` — the encoder writes little-endian.
    pub is_bigendian: bool,
    /// Bytes per point.
    pub point_step: u32,
    /// Bytes per row (`point_step * width`).
    pub row_step: u32,
    /// `width * height * point_step` bytes, little-endian.
    pub data: Vec<u8>,
    /// `true` — the encoder never emits a non-finite point.
    pub is_dense: bool,
}

/// `diagnostic_msgs/msg/KeyValue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyValue {
    /// Key.
    pub key: String,
    /// Value.
    pub value: String,
}

impl KeyValue {
    /// A key/value pair from anything displayable.
    pub fn new(key: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            value: value.into(),
        }
    }
}

/// `diagnostic_msgs/msg/DiagnosticStatus::OK`.
pub const DIAGNOSTIC_OK: u8 = 0;
/// `diagnostic_msgs/msg/DiagnosticStatus::WARN`.
pub const DIAGNOSTIC_WARN: u8 = 1;
/// `diagnostic_msgs/msg/DiagnosticStatus::ERROR`.
pub const DIAGNOSTIC_ERROR: u8 = 2;
/// `diagnostic_msgs/msg/DiagnosticStatus::STALE`.
pub const DIAGNOSTIC_STALE: u8 = 3;

/// `diagnostic_msgs/msg/DiagnosticStatus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticStatus {
    /// One of [`DIAGNOSTIC_OK`], [`DIAGNOSTIC_WARN`],
    /// [`DIAGNOSTIC_ERROR`], [`DIAGNOSTIC_STALE`].
    pub level: u8,
    /// Status name.
    pub name: String,
    /// Human-readable summary.
    pub message: String,
    /// Always empty: these statuses report software state and claim no measured hardware identity.
    pub hardware_id: String,
    /// Machine-readable detail.
    pub values: Vec<KeyValue>,
}

/// A standard diagnostic message containing component health statuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticArray {
    /// Stamp and frame.
    pub header: Header,
    /// One entry per reported component.
    pub status: Vec<DiagnosticStatus>,
}
