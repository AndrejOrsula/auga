//! Deterministic replay and facade-owned `AUGAEXP/1` products.
//!
//! Replay consumes only the corrected timestamps and raw observations in an
//! `AUGASES` stream. It never reruns the live clock estimator and never trusts
//! a derived result from the input bytes.

use std::{collections::BTreeMap, fmt, num::NonZeroUsize};

use auga_core::config::{ConfigHash, from_toml_str};
use auga_core::hull::{BoxShape, GeometryProvenance, Hull, HullPart, InflationPolicy, Primitive};
use auga_core::{
    Body, BodyId, Capability, CapabilitySet, DeviceProvenance, Duration, PoseBuffer, PoseSource,
    PositiveFinite, SessionEvent, SourceDescriptor, SourceId, Timestamp, World,
};
use auga_fusion::dynamics::{GapPolicy, HullMask, HullPolicyParams, MocapHull};
use auga_io::clock::confidence_from_sigma;
use auga_io::mocap::health::{
    BodyHealth, FrameContinuity, HealthReasons, MarkerCount, MocapHealthMonitor, Residual,
    SourceMocapHealth, TrackingValidity,
};
use auga_io::session::{SessionHash, SessionReplayer, stream_hash};

use crate::config::DeploymentConfig;

#[cfg(feature = "ros")]
use auga_core::HealthState;
#[cfg(feature = "ros")]
use auga_core::UnobservedReason;
#[cfg(feature = "ros")]
use auga_core::{DemCell, DemColumn};
#[cfg(feature = "ros")]
use auga_io::ros::{
    DemWindow, cdr, cloud::point_cloud2, diagnostics, grid_map, header, msg::DiagnosticStatus,
    sink::RosMessage,
};

/// Replay/product failure. Invalid provenance and empty positive-oracle
/// products are refused rather than replaced with fabricated defaults.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExportError {
    /// Session container failed integrity/format validation.
    #[error("session input refused: {0}")]
    Session(String),
    /// Config parse, canonicalization or hash mismatch.
    #[error("recorded deployment config refused: {0}")]
    Config(String),
    /// Raw event stream does not prove the required replay products.
    #[error("replay evidence refused: {0}")]
    Evidence(&'static str),
    /// Pipeline assembly failed.
    #[error("pipeline assembly failed: {0}")]
    Pipeline(String),
    /// ROS output could not be represented.
    #[cfg(feature = "ros")]
    #[error("ROS compatibility encoding failed: {0}")]
    Ros(String),
    /// A bounded export exceeds the configured byte limit.
    #[error("export exceeds configured byte limit {limit} bytes")]
    ExportLimit {
        /// Configured maximum export bytes.
        limit: usize,
    },
    /// Retained ROS snapshots exceed the configured aggregate CDR byte limit.
    #[cfg(feature = "ros")]
    #[error("ROS snapshots exceed configured byte limit {limit} bytes")]
    SnapshotLimit {
        /// Configured maximum export bytes.
        limit: usize,
    },
}

/// One deterministic family of materialized records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductFamily {
    /// Family tag in `AUGAEXP/1`.
    pub tag: u8,
    /// Canonical materialized records.
    pub records: Vec<u8>,
    /// Domain-separated BLAKE3 digest of `records`.
    pub hash: [u8; 32],
    /// Number of logical records.
    pub count: u64,
}

impl ProductFamily {
    fn new(
        tag: u8,
        domain: &'static [u8],
        records: Vec<u8>,
        count: usize,
    ) -> Result<Self, ExportError> {
        let mut h = blake3::Hasher::new();
        h.update(domain);
        h.update(&[0]);
        h.update(&records);
        Ok(Self {
            tag,
            records,
            hash: *h.finalize().as_bytes(),
            count: u64::try_from(count)
                .map_err(|_| ExportError::Pipeline("record count overflow".to_owned()))?,
        })
    }
}

const POSE_RECORD_LEN: usize = 76;
const EXCLUSION_VOLUME_RECORD_LEN: usize = 61;
const UNCOVERED_RECORD_LEN: usize = 22;
const MIN_HEALTH_BODY_LEN: usize = 87;
const ROS_FAMILY_TYPES: [&str; 3] = [
    "grid_map_msgs/msg/GridMap",
    "sensor_msgs/msg/PointCloud2",
    "diagnostic_msgs/msg/DiagnosticArray",
];

fn family_domain(tag: u8) -> Option<&'static [u8]> {
    match tag {
        1 => Some(b"AUGAEXP/1/poses"),
        2 => Some(b"AUGAEXP/1/exclusions"),
        3 => Some(b"AUGAEXP/1/health"),
        4 => Some(b"AUGAEXP/1/ros-cdr"),
        _ => None,
    }
}

fn family_digest(tag: u8, records: &[u8]) -> Option<[u8; 32]> {
    let domain = family_domain(tag)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(&[0]);
    hasher.update(records);
    Some(*hasher.finalize().as_bytes())
}

fn pipeline_error(message: impl Into<String>) -> ExportError {
    ExportError::Pipeline(message.into())
}

fn checked_add_export_size(total: &mut usize, amount: usize) -> Result<(), ExportError> {
    *total = total
        .checked_add(amount)
        .ok_or_else(|| pipeline_error("export size arithmetic overflow"))?;
    Ok(())
}

fn check_family_count(family: &ProductFamily, actual: usize) -> Result<(), ExportError> {
    let expected =
        u64::try_from(actual).map_err(|_| pipeline_error("family logical count overflow"))?;
    if family.count != expected {
        return Err(pipeline_error(format!(
            "family {} count {} does not match {expected} records",
            family.tag, family.count
        )));
    }
    Ok(())
}

fn validate_canonical_f64(
    value: f64,
    field: &str,
    allow_nonfinite: bool,
    allow_nan: bool,
) -> Result<(), ExportError> {
    if value.is_nan() {
        if allow_nan && value.to_bits() == f64::NAN.to_bits() {
            return Ok(());
        }
        return Err(pipeline_error(format!("{field} has a non-canonical NaN")));
    }
    if !allow_nonfinite && !value.is_finite() {
        return Err(pipeline_error(format!("{field} is not finite")));
    }
    if value == 0.0 && value.to_bits() != 0 {
        return Err(pipeline_error(format!("{field} has a non-canonical zero")));
    }
    Ok(())
}

fn validate_canonical_f32(
    value: f32,
    field: &str,
    allow_nonfinite: bool,
    allow_nan: bool,
) -> Result<(), ExportError> {
    if value.is_nan() {
        if allow_nan && value.to_bits() == f32::NAN.to_bits() {
            return Ok(());
        }
        return Err(pipeline_error(format!("{field} has a non-canonical NaN")));
    }
    if !allow_nonfinite && !value.is_finite() {
        return Err(pipeline_error(format!("{field} is not finite")));
    }
    if value == 0.0 && value.to_bits() != 0 {
        return Err(pipeline_error(format!("{field} has a non-canonical zero")));
    }
    Ok(())
}

/// Validates a ROS CDR float while preserving the producer's wire bits.
///
/// The generic ROS writer emits finite signed zero unchanged.  Facade scalar
/// families use `validate_canonical_*`; embedded ROS families must accept the
/// producer's valid `-0.0` bits while retaining the non-finite restrictions.
fn validate_ros_f64(value: f64, field: &str, allow_nan: bool) -> Result<(), ExportError> {
    if value.is_nan() {
        if allow_nan && value.to_bits() == f64::NAN.to_bits() {
            return Ok(());
        }
        return Err(pipeline_error(format!("{field} has a non-canonical NaN")));
    }
    if !value.is_finite() {
        return Err(pipeline_error(format!("{field} is not finite")));
    }
    Ok(())
}

/// f32 counterpart to [`validate_ros_f64`].
fn validate_ros_f32(value: f32, field: &str, allow_nan: bool) -> Result<(), ExportError> {
    if value.is_nan() {
        if allow_nan && value.to_bits() == f32::NAN.to_bits() {
            return Ok(());
        }
        return Err(pipeline_error(format!("{field} has a non-canonical NaN")));
    }
    if !value.is_finite() {
        return Err(pipeline_error(format!("{field} is not finite")));
    }
    Ok(())
}

fn validate_pose_family(family: &ProductFamily, expected_body: u32) -> Result<(), ExportError> {
    if family.records.is_empty() || !family.records.len().is_multiple_of(POSE_RECORD_LEN) {
        return Err(pipeline_error(
            "pose family is not a complete sequence of 76-byte records",
        ));
    }
    let count = family.records.len() / POSE_RECORD_LEN;
    check_family_count(family, count)?;
    let mut previous_key = None;
    for record in family.records.chunks_exact(POSE_RECORD_LEN) {
        let body = u32::from_le_bytes(
            record[..4]
                .try_into()
                .map_err(|_| pipeline_error("pose body id framing"))?,
        );
        if body != expected_body {
            return Err(pipeline_error(
                "pose family contains a body other than the recorded identity",
            ));
        }
        let stamp = i64::from_le_bytes(
            record[4..12]
                .try_into()
                .map_err(|_| pipeline_error("pose timestamp framing"))?,
        );
        let key = (body, stamp);
        if previous_key.is_some_and(|previous| key < previous) {
            return Err(pipeline_error(
                "pose family records are not nondecreasing by body and stamp",
            ));
        }
        previous_key = Some(key);
        for offset in [12, 20, 28] {
            let value = f64::from_bits(u64::from_le_bytes(
                record[offset..offset + 8]
                    .try_into()
                    .map_err(|_| pipeline_error("pose translation framing"))?,
            ));
            validate_canonical_f64(value, "pose translation", false, false)?;
        }
        let mut norm_squared = 0.0_f64;
        for offset in [36, 44, 52, 60] {
            let value = f64::from_bits(u64::from_le_bytes(
                record[offset..offset + 8]
                    .try_into()
                    .map_err(|_| pipeline_error("pose quaternion framing"))?,
            ));
            validate_canonical_f64(value, "pose quaternion", false, false)?;
            norm_squared += value * value;
        }
        // Core `Rotation` normalises the recorded quaternion.  The 1e-12
        // bound leaves room for f64 accumulation while rejecting malformed
        // unit-looking payloads; q and -q remain equally valid.
        if !norm_squared.is_finite() || (norm_squared - 1.0).abs() > 1.0e-12 {
            return Err(pipeline_error("pose family contains a non-unit quaternion"));
        }
        let residual = f64::from_bits(u64::from_le_bytes(
            record[68..76]
                .try_into()
                .map_err(|_| pipeline_error("pose residual framing"))?,
        ));
        validate_canonical_f64(residual, "pose residual", true, true)?;
    }
    Ok(())
}

fn validate_exclusion_family(
    family: &ProductFamily,
    expected_body: u32,
) -> Result<(), ExportError> {
    if family.records.is_empty() {
        return Err(pipeline_error("exclusion family is empty"));
    }
    let mut cursor = 0_usize;
    let mut count = 0_usize;
    let mut uncovered_seen = false;
    let mut previous_volume = None;
    let mut previous_uncovered = None;
    while cursor < family.records.len() {
        let kind = family.records[cursor];
        let record_len = match kind {
            1 => EXCLUSION_VOLUME_RECORD_LEN,
            2 => UNCOVERED_RECORD_LEN,
            other => {
                return Err(pipeline_error(format!(
                    "exclusion family has unknown record tag {other}"
                )));
            }
        };
        let end = cursor
            .checked_add(record_len)
            .ok_or_else(|| pipeline_error("exclusion record length overflow"))?;
        if end > family.records.len() {
            return Err(pipeline_error(
                "exclusion family contains a truncated record",
            ));
        }
        let record = &family.records[cursor..end];
        let body = u32::from_le_bytes(
            record[1..5]
                .try_into()
                .map_err(|_| pipeline_error("exclusion body id framing"))?,
        );
        if body != expected_body {
            return Err(pipeline_error(
                "exclusion family contains a body other than the recorded identity",
            ));
        }
        let from = i64::from_le_bytes(
            record[5..13]
                .try_into()
                .map_err(|_| pipeline_error("exclusion start framing"))?,
        );
        let until = i64::from_le_bytes(
            record[13..21]
                .try_into()
                .map_err(|_| pipeline_error("exclusion end framing"))?,
        );
        if from >= until {
            return Err(pipeline_error(
                "exclusion family contains a non-positive interval",
            ));
        }
        if kind == 1 {
            if uncovered_seen {
                return Err(pipeline_error(
                    "exclusion volume record follows an uncovered record",
                ));
            }
            let key = (from, until);
            if previous_volume.is_some_and(|previous| key < previous) {
                return Err(pipeline_error(
                    "exclusion volume records are not nondecreasing by interval",
                ));
            }
            previous_volume = Some(key);
            for offset in [21, 25, 29, 33, 37, 41] {
                let value = f32::from_bits(u32::from_le_bytes(
                    record[offset..offset + 4]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                ));
                validate_canonical_f32(value, "exclusion volume", false, false)?;
            }
            let min = [
                f32::from_bits(u32::from_le_bytes(
                    record[21..25]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                )),
                f32::from_bits(u32::from_le_bytes(
                    record[25..29]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                )),
                f32::from_bits(u32::from_le_bytes(
                    record[29..33]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                )),
            ];
            let max = [
                f32::from_bits(u32::from_le_bytes(
                    record[33..37]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                )),
                f32::from_bits(u32::from_le_bytes(
                    record[37..41]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                )),
                f32::from_bits(u32::from_le_bytes(
                    record[41..45]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                )),
            ];
            if min.iter().zip(max.iter()).any(|(min, max)| min > max) {
                return Err(pipeline_error("exclusion family contains an inverted AABB"));
            }
            for (offset, field) in [(45, "exclusion bridge"), (53, "exclusion inflation")] {
                let value = f64::from_bits(u64::from_le_bytes(
                    record[offset..offset + 8]
                        .try_into()
                        .map_err(|_| pipeline_error("exclusion volume framing"))?,
                ));
                validate_canonical_f64(value, field, false, false)?;
                if value < 0.0 {
                    return Err(pipeline_error(
                        "exclusion family contains a negative dilation",
                    ));
                }
            }
        } else {
            uncovered_seen = true;
            let key = (from, until);
            if previous_uncovered.is_some_and(|previous| key < previous) {
                return Err(pipeline_error(
                    "uncovered records are not nondecreasing by interval",
                ));
            }
            previous_uncovered = Some(key);
            if !matches!(record[21], 1..=10 | 255) {
                return Err(pipeline_error("uncovered exclusion has an unknown reason"));
            }
        }
        cursor = end;
        count = count
            .checked_add(1)
            .ok_or_else(|| pipeline_error("exclusion record count overflow"))?;
    }
    check_family_count(family, count)
}

struct FamilyCursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> FamilyCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.position)
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], ExportError> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| pipeline_error("family framing arithmetic overflow"))?;
        if end > self.bytes.len() {
            return Err(pipeline_error("family record is truncated"));
        }
        let bytes = &self.bytes[self.position..end];
        self.position = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8, ExportError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, ExportError> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| pipeline_error("u32 framing"))?,
        ))
    }

    fn u64(&mut self) -> Result<u64, ExportError> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| pipeline_error("u64 framing"))?,
        ))
    }

    fn i64(&mut self) -> Result<i64, ExportError> {
        Ok(i64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| pipeline_error("i64 framing"))?,
        ))
    }

    fn f64(&mut self) -> Result<f64, ExportError> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn option_u64(&mut self) -> Result<(), ExportError> {
        self.option_u64_value().map(|_| ())
    }

    fn option_u64_value(&mut self) -> Result<Option<u64>, ExportError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u64()?)),
            found => Err(pipeline_error(format!("invalid optional u64 flag {found}"))),
        }
    }

    fn option_i64(&mut self) -> Result<(), ExportError> {
        self.option_i64_value().map(|_| ())
    }

    fn option_i64_value(&mut self) -> Result<Option<i64>, ExportError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.i64()?)),
            found => Err(pipeline_error(format!("invalid optional i64 flag {found}"))),
        }
    }

    fn marker_count(&mut self) -> Result<MarkerCountRecord, ExportError> {
        match self.u8()? {
            0 => Ok(MarkerCountRecord::NeverReported),
            1 => Ok(MarkerCountRecord::Reported {
                latest: self.u64()?,
                min: self.u64()?,
                max: self.u64()?,
                frames: self.u64()?,
                empty_frames: self.u64()?,
            }),
            found => Err(pipeline_error(format!("invalid marker count flag {found}"))),
        }
    }

    fn residual(&mut self, field: &str) -> Result<(), ExportError> {
        match self.u8()? {
            1 => {
                let value = self.f64()?;
                validate_canonical_f64(value, field, false, false)?;
                if value < 0.0 {
                    return Err(pipeline_error(format!("{field} reported a negative value")));
                }
                Ok(())
            }
            2 => {
                let value = self.f64()?;
                validate_canonical_f64(value, field, true, true)?;
                if value.is_finite() && value >= 0.0 {
                    return Err(pipeline_error(format!(
                        "{field} malformed value is not malformed"
                    )));
                }
                Ok(())
            }
            3 => Ok(()),
            found => Err(pipeline_error(format!("invalid residual flag {found}"))),
        }
    }

    fn boolean(&mut self, field: &str) -> Result<(), ExportError> {
        match self.u8()? {
            0 | 1 => Ok(()),
            found => Err(pipeline_error(format!("invalid {field} flag {found}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerCountRecord {
    NeverReported,
    Reported {
        latest: u64,
        min: u64,
        max: u64,
        frames: u64,
        empty_frames: u64,
    },
}

fn validate_marker_counts(
    total: MarkerCountRecord,
    labelled: MarkerCountRecord,
    unlabelled: MarkerCountRecord,
    distinct_labels_latest: Option<u64>,
    latest_stamp: Option<i64>,
) -> Result<(), ExportError> {
    let records = [total, labelled, unlabelled];
    if records
        .iter()
        .all(|record| *record == MarkerCountRecord::NeverReported)
    {
        if distinct_labels_latest.is_some() || latest_stamp.is_some() {
            return Err(pipeline_error(
                "unreported marker counts have marker metadata",
            ));
        }
        return Ok(());
    }
    let parsed = records.map(|record| match record {
        MarkerCountRecord::Reported {
            latest,
            min,
            max,
            frames,
            empty_frames,
        } => Some((latest, min, max, frames, empty_frames)),
        MarkerCountRecord::NeverReported => None,
    });
    let [Some(total), Some(labelled), Some(unlabelled)] = parsed else {
        return Err(pipeline_error(
            "marker count categories were not reported together",
        ));
    };
    for (latest, min, max, frames, empty_frames) in parsed.into_iter().flatten() {
        if frames == 0
            || min > latest
            || latest > max
            || empty_frames > frames
            || (min == 0) != (empty_frames > 0)
        {
            return Err(pipeline_error(
                "marker count statistics violate producer bounds",
            ));
        }
        if frames != total.3 {
            return Err(pipeline_error("marker count frame totals disagree"));
        }
    }
    if labelled.0.checked_add(unlabelled.0) != Some(total.0)
        || distinct_labels_latest.is_none_or(|count| count > labelled.0)
        || latest_stamp.is_none()
    {
        return Err(pipeline_error("marker counts violate producer partition"));
    }
    Ok(())
}

/// The producer sets a body's validity stamp and `last_valid` together, so
/// they agree. `first_valid` is not ordered against `last_valid`: the
/// producer records both in sequence order, and a later sequence number may
/// carry an earlier stamp.
fn validate_body_stamps(validity_last_valid: i64, last_valid: i64) -> Result<(), ExportError> {
    if validity_last_valid != last_valid {
        return Err(pipeline_error(
            "health body validity stamp differs from its last valid stamp",
        ));
    }
    Ok(())
}

fn validate_health_family(
    family: &ProductFamily,
    expected_source: u32,
    expected_body: u32,
    expected_tier: u8,
    expected_basis: &str,
    expected_sigma: f64,
) -> Result<(), ExportError> {
    if family.records.is_empty() || family.count != 1 {
        return Err(pipeline_error(
            "health family must contain one structured report",
        ));
    }
    let mut cursor = FamilyCursor::new(&family.records);
    if cursor.take(4)? != b"CLK1" {
        return Err(pipeline_error("health family clock framing is invalid"));
    }
    let tier = cursor.u8()?;
    if tier != expected_tier || !(1..=3).contains(&tier) {
        return Err(pipeline_error("health family clock tier is invalid"));
    }
    let basis_len = usize::try_from(cursor.u32()?)
        .map_err(|_| pipeline_error("health clock basis length overflow"))?;
    let basis = cursor.take(basis_len)?;
    if std::str::from_utf8(basis).ok() != Some(expected_basis) {
        return Err(pipeline_error("health clock basis is not UTF-8"));
    }
    let sigma = cursor.f64()?;
    if !sigma.is_finite() || sigma <= 0.0 || sigma.to_bits() != expected_sigma.to_bits() {
        return Err(pipeline_error(
            "health clock uncertainty does not match config",
        ));
    }
    if cursor.u32()? != expected_source {
        return Err(pipeline_error(
            "health family source differs from the recorded identity",
        ));
    }
    for _ in 0..9 {
        cursor.u64()?;
    }
    cursor.option_u64()?;
    cursor.option_u64()?;
    cursor.option_i64()?;
    let total_markers = cursor.marker_count()?;
    let labelled_markers = cursor.marker_count()?;
    let unlabelled_markers = cursor.marker_count()?;
    let distinct_labels_latest = cursor.option_u64_value()?;
    let latest_marker_stamp = cursor.option_i64_value()?;
    validate_marker_counts(
        total_markers,
        labelled_markers,
        unlabelled_markers,
        distinct_labels_latest,
        latest_marker_stamp,
    )?;
    let body_count = cursor.u64()?;
    let max_body_count = u64::try_from(cursor.remaining() / MIN_HEALTH_BODY_LEN)
        .map_err(|_| pipeline_error("health body count bound overflow"))?;
    if body_count > max_body_count {
        return Err(pipeline_error(
            "health body count exceeds the remaining family bytes",
        ));
    }
    let mut selected_body_seen = false;
    let mut previous_body = None;
    for _ in 0..body_count {
        let body = cursor.u32()?;
        if previous_body.is_some_and(|previous| body <= previous) {
            return Err(pipeline_error(
                "health body rows are not strictly ascending by body id",
            ));
        }
        previous_body = Some(body);
        selected_body_seen |= body == expected_body;
        let (current_gap_frames, validity_last_valid) = match cursor.u8()? {
            1 => {
                let stamp = cursor.i64()?;
                cursor.u64()?;
                (0, stamp)
            }
            2 => {
                let frames = cursor.u64()?;
                let last_valid = cursor.i64()?;
                (frames, last_valid)
            }
            found => {
                return Err(pipeline_error(format!(
                    "invalid body validity flag {found}"
                )));
            }
        };
        let pose_frames = cursor.u64()?;
        let valid_frames = cursor.u64()?;
        let gap_frames = cursor.u64()?;
        let longest_gap_frames = cursor.u64()?;
        cursor.u64()?;
        cursor.u64()?;
        if valid_frames > pose_frames
            || gap_frames > pose_frames
            || valid_frames.saturating_add(gap_frames) != pose_frames
            || longest_gap_frames > gap_frames
            || current_gap_frames > longest_gap_frames
        {
            return Err(pipeline_error(
                "health body frame counters violate the producer partition",
            ));
        }
        cursor.residual("health residual")?;
        cursor.residual("health maximum residual")?;
        cursor.i64()?;
        let last_valid = cursor.i64()?;
        validate_body_stamps(validity_last_valid, last_valid)?;
    }
    if !selected_body_seen {
        return Err(pipeline_error(
            "health family has no row for the recorded body",
        ));
    }
    let state_flag = cursor.u8()?;
    match state_flag {
        0 => {
            if body_count != 0 {
                return Err(pipeline_error(
                    "health body evidence cannot have an absent source state",
                ));
            }
        }
        1..=3 => {
            cursor.i64()?;
        }
        found => return Err(pipeline_error(format!("invalid health state flag {found}"))),
    }
    for _ in 0..10 {
        cursor.boolean("health reason")?;
    }
    if cursor.position != family.records.len() {
        return Err(pipeline_error("health family has trailing bytes"));
    }
    Ok(())
}

struct CdrCursor<'a> {
    body: &'a [u8],
    position: usize,
}

impl<'a> CdrCursor<'a> {
    fn new(payload: &'a [u8]) -> Result<Self, ExportError> {
        if payload.len() < 4 || payload[..4] != [0, 1, 0, 0] {
            return Err(pipeline_error(
                "ROS frame is not a little-endian CDR envelope",
            ));
        }
        Ok(Self {
            body: &payload[4..],
            position: 0,
        })
    }

    fn raw(&mut self, length: usize) -> Result<&'a [u8], ExportError> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| pipeline_error("CDR body length arithmetic overflow"))?;
        if end > self.body.len() {
            return Err(pipeline_error("CDR body is truncated"));
        }
        let bytes = &self.body[self.position..end];
        self.position = end;
        Ok(bytes)
    }

    fn align(&mut self, alignment: usize) -> Result<(), ExportError> {
        let padding = (alignment - (self.position % alignment)) % alignment;
        self.raw(padding)?;
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, ExportError> {
        Ok(self.raw(1)?[0])
    }

    fn bool(&mut self, field: &str) -> Result<bool, ExportError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            found => Err(pipeline_error(format!(
                "CDR {field} has invalid boolean value {found}"
            ))),
        }
    }

    fn u16(&mut self) -> Result<u16, ExportError> {
        self.align(2)?;
        Ok(u16::from_le_bytes(
            self.raw(2)?
                .try_into()
                .map_err(|_| pipeline_error("CDR uint16 framing"))?,
        ))
    }

    fn u32(&mut self) -> Result<u32, ExportError> {
        self.align(4)?;
        Ok(u32::from_le_bytes(
            self.raw(4)?
                .try_into()
                .map_err(|_| pipeline_error("CDR uint32 framing"))?,
        ))
    }

    fn i32(&mut self) -> Result<i32, ExportError> {
        self.align(4)?;
        Ok(i32::from_le_bytes(
            self.raw(4)?
                .try_into()
                .map_err(|_| pipeline_error("CDR int32 framing"))?,
        ))
    }

    fn f32(&mut self) -> Result<f32, ExportError> {
        self.align(4)?;
        Ok(f32::from_bits(u32::from_le_bytes(
            self.raw(4)?
                .try_into()
                .map_err(|_| pipeline_error("CDR float32 framing"))?,
        )))
    }

    fn f32_at(&self, position: usize) -> Result<f32, ExportError> {
        let end = position
            .checked_add(4)
            .ok_or_else(|| pipeline_error("CDR float32 position overflow"))?;
        if end > self.body.len() {
            return Err(pipeline_error("CDR float32 position is out of bounds"));
        }
        Ok(f32::from_bits(u32::from_le_bytes(
            self.body[position..end]
                .try_into()
                .map_err(|_| pipeline_error("CDR float32 framing"))?,
        )))
    }

    fn f64(&mut self) -> Result<f64, ExportError> {
        self.align(8)?;
        Ok(f64::from_bits(u64::from_le_bytes(
            self.raw(8)?
                .try_into()
                .map_err(|_| pipeline_error("CDR float64 framing"))?,
        )))
    }

    fn string(&mut self, field: &str) -> Result<&'a [u8], ExportError> {
        let length = usize::try_from(self.u32()?)
            .map_err(|_| pipeline_error(format!("CDR {field} string length overflow")))?;
        if length == 0 {
            return Err(pipeline_error(format!(
                "CDR {field} string omits its NUL terminator"
            )));
        }
        let bytes = self.raw(length)?;
        if bytes[length - 1] != 0 {
            return Err(pipeline_error(format!(
                "CDR {field} string has no trailing NUL"
            )));
        }
        if bytes[..length - 1].contains(&0) {
            return Err(pipeline_error(format!(
                "CDR {field} string contains an interior NUL"
            )));
        }
        std::str::from_utf8(&bytes[..length - 1])
            .map_err(|_| pipeline_error(format!("CDR {field} string is not UTF-8")))?;
        Ok(&bytes[..length - 1])
    }

    fn sequence_len(&mut self, field: &str) -> Result<usize, ExportError> {
        usize::try_from(self.u32()?)
            .map_err(|_| pipeline_error(format!("CDR {field} sequence length overflow")))
    }

    fn finish(&self) -> Result<(), ExportError> {
        if self.position != self.body.len() {
            return Err(pipeline_error("CDR payload has trailing bytes"));
        }
        Ok(())
    }
}

fn validate_cdr_header(
    cursor: &mut CdrCursor<'_>,
    expected_frame_id: &str,
) -> Result<(), ExportError> {
    cursor.i32()?;
    let nanosecond = cursor.u32()?;
    if nanosecond >= 1_000_000_000 {
        return Err(pipeline_error("CDR header nanosecond is out of range"));
    }
    if cursor.string("header.frame_id")? != expected_frame_id.as_bytes() {
        return Err(pipeline_error("ROS header frame id differs from config"));
    }
    Ok(())
}

fn validate_cdr_unit_quaternion(values: [f64; 4], field: &str) -> Result<(), ExportError> {
    let mut norm_squared = 0.0_f64;
    for value in values {
        validate_ros_f64(value, field, false)?;
        norm_squared += value * value;
    }
    if !norm_squared.is_finite() || (norm_squared - 1.0).abs() > 1.0e-12 {
        return Err(pipeline_error(format!("{field} is not a unit quaternion")));
    }
    Ok(())
}

fn validate_cdr_grid_map(payload: &[u8], expected_frame_id: &str) -> Result<(), ExportError> {
    let mut cursor = CdrCursor::new(payload)?;
    validate_cdr_header(&mut cursor, expected_frame_id)?;
    let resolution = cursor.f64()?;
    let length_x = cursor.f64()?;
    let length_y = cursor.f64()?;
    for (field, value) in [
        ("GridMap resolution", resolution),
        ("GridMap length_x", length_x),
        ("GridMap length_y", length_y),
    ] {
        validate_ros_f64(value, field, false)?;
        if value <= 0.0 {
            return Err(pipeline_error(format!("{field} is not positive")));
        }
    }
    let position = [cursor.f64()?, cursor.f64()?, cursor.f64()?];
    for value in position {
        validate_ros_f64(value, "GridMap pose position", false)?;
    }
    let orientation = [cursor.f64()?, cursor.f64()?, cursor.f64()?, cursor.f64()?];
    validate_cdr_unit_quaternion(orientation, "GridMap pose orientation")?;

    let layers = cursor.sequence_len("GridMap layers")?;
    if layers != 4 {
        return Err(pipeline_error(
            "GridMap does not contain four canonical layers",
        ));
    }
    for expected in ["elevation", "variance", "state", "age"] {
        if cursor.string("GridMap layer")? != expected.as_bytes() {
            return Err(pipeline_error("GridMap layer order is not canonical"));
        }
    }
    if cursor.sequence_len("GridMap basic_layers")? != 1
        || cursor.string("GridMap basic_layer")? != b"elevation"
    {
        return Err(pipeline_error(
            "GridMap basic layer is not the canonical elevation layer",
        ));
    }

    let data_layers = cursor.sequence_len("GridMap data")?;
    if data_layers != 4 {
        return Err(pipeline_error(
            "GridMap data does not match its layer count",
        ));
    }
    let mut shape = None;
    let mut layer_starts = [None; 4];
    for (layer_index, layer_start) in layer_starts.iter_mut().enumerate() {
        if cursor.sequence_len("GridMap layout.dim")? != 2 {
            return Err(pipeline_error(
                "GridMap layer layout must have two dimensions",
            ));
        }
        if cursor.string("GridMap layout first label")? != b"column_index" {
            return Err(pipeline_error("GridMap first dimension label is invalid"));
        }
        let columns = cursor.u32()?;
        let column_stride = cursor.u32()?;
        if cursor.string("GridMap layout second label")? != b"row_index" {
            return Err(pipeline_error("GridMap second dimension label is invalid"));
        }
        let rows = cursor.u32()?;
        let row_stride = cursor.u32()?;
        let total = u64::from(columns)
            .checked_mul(u64::from(rows))
            .ok_or_else(|| pipeline_error("GridMap layout cell count overflow"))?;
        if columns == 0
            || rows == 0
            || u64::from(column_stride) != total
            || u64::from(row_stride) != u64::from(rows)
        {
            return Err(pipeline_error("GridMap layout strides are inconsistent"));
        }
        if cursor.u32()? != 0 {
            return Err(pipeline_error("GridMap layout has a nonzero data offset"));
        }
        let cell_count = cursor.sequence_len("GridMap layer data")?;
        let expected_cells = usize::try_from(total)
            .map_err(|_| pipeline_error("GridMap layer cell count overflow"))?;
        if cell_count != expected_cells {
            return Err(pipeline_error("GridMap layer data length is inconsistent"));
        }
        if shape
            .replace((columns, rows, cell_count))
            .is_some_and(|old| old != (columns, rows, cell_count))
        {
            return Err(pipeline_error("GridMap layer layouts do not agree"));
        }
        let values_start = cursor.position;
        for _ in 0..cell_count {
            let value = cursor.f32()?;
            if layer_index == 2 {
                validate_ros_f32(value, "GridMap state", false)?;
                if !matches!(value, -1.0 | 0.0 | 1.0 | 2.0) {
                    return Err(pipeline_error("GridMap state has an unknown code"));
                }
            } else {
                validate_ros_f32(value, "GridMap layer", true)?;
                if layer_index == 1 && value.is_finite() && value < 0.0 {
                    return Err(pipeline_error("GridMap variance is negative"));
                }
                if layer_index == 3 && value.is_finite() && value < 0.0 {
                    return Err(pipeline_error("GridMap age is negative"));
                }
            }
        }
        *layer_start = Some(values_start);
    }
    let (_, _, cell_count) = shape.ok_or_else(|| pipeline_error("GridMap has no data layers"))?;
    let layer_starts = [
        layer_starts[0].ok_or_else(|| pipeline_error("GridMap elevation layer data is missing"))?,
        layer_starts[1].ok_or_else(|| pipeline_error("GridMap variance layer data is missing"))?,
        layer_starts[2].ok_or_else(|| pipeline_error("GridMap state layer data is missing"))?,
        layer_starts[3].ok_or_else(|| pipeline_error("GridMap age layer data is missing"))?,
    ];
    for cell in 0..cell_count {
        let cell_offset = |start: usize| -> Result<usize, ExportError> {
            start
                .checked_add(
                    cell.checked_mul(4)
                        .ok_or_else(|| pipeline_error("GridMap cell offset overflow"))?,
                )
                .ok_or_else(|| pipeline_error("GridMap cell offset overflow"))
        };
        let elevation = cursor.f32_at(cell_offset(layer_starts[0])?)?;
        let variance = cursor.f32_at(cell_offset(layer_starts[1])?)?;
        let state = cursor.f32_at(cell_offset(layer_starts[2])?)?;
        let age = cursor.f32_at(cell_offset(layer_starts[3])?)?;
        if matches!(state, 1.0 | 2.0) {
            if !elevation.is_finite() || !variance.is_finite() || !age.is_finite() {
                return Err(pipeline_error(
                    "GridMap measured state has an absent numerical measurement",
                ));
            }
            if variance < 0.0 || age < 0.0 {
                return Err(pipeline_error(
                    "GridMap measured state has a negative variance or age",
                ));
            }
        } else if [elevation, variance, age]
            .iter()
            .any(|value| value.to_bits() != f32::NAN.to_bits())
        {
            return Err(pipeline_error(
                "GridMap unmeasured state has a numerical measurement",
            ));
        }
    }
    if cursor.u16()? != 0 || cursor.u16()? != 0 {
        return Err(pipeline_error(
            "GridMap circular-buffer indices are not canonical",
        ));
    }
    cursor.finish()
}

fn validate_cdr_point_cloud(payload: &[u8], expected_frame_id: &str) -> Result<(), ExportError> {
    let mut cursor = CdrCursor::new(payload)?;
    validate_cdr_header(&mut cursor, expected_frame_id)?;
    let height = cursor.u32()?;
    let width = cursor.u32()?;
    if height != 1 {
        return Err(pipeline_error("PointCloud2 height is not canonical"));
    }
    if width != 0 {
        return Err(pipeline_error(
            "mocap replay export cannot contain measured terrain points",
        ));
    }
    let fields = cursor.sequence_len("PointCloud2 fields")?;
    let expected_fields = [
        ("x", 0_u32),
        ("y", 4),
        ("z", 8),
        ("variance", 12),
        ("state", 16),
    ];
    if fields != expected_fields.len() {
        return Err(pipeline_error("PointCloud2 field count is not canonical"));
    }
    for (expected_name, expected_offset) in expected_fields {
        if cursor.string("PointCloud2 field name")? != expected_name.as_bytes()
            || cursor.u32()? != expected_offset
            || cursor.u8()? != 7
            || cursor.u32()? != 1
        {
            return Err(pipeline_error("PointCloud2 field layout is not canonical"));
        }
    }
    if cursor.bool("PointCloud2 is_bigendian")? {
        return Err(pipeline_error("PointCloud2 is_bigendian is not canonical"));
    }
    if cursor.u32()? != 20 {
        return Err(pipeline_error("PointCloud2 point_step is not canonical"));
    }
    let expected_row_step = width
        .checked_mul(20)
        .ok_or_else(|| pipeline_error("PointCloud2 row_step arithmetic overflow"))?;
    if cursor.u32()? != expected_row_step {
        return Err(pipeline_error("PointCloud2 row_step is inconsistent"));
    }
    let data_len = cursor.sequence_len("PointCloud2 data")?;
    let expected_data_len = usize::try_from(expected_row_step)
        .map_err(|_| pipeline_error("PointCloud2 data length overflow"))?;
    if data_len != expected_data_len {
        return Err(pipeline_error("PointCloud2 data length is inconsistent"));
    }
    let data = cursor.raw(data_len)?;
    for point in data.chunks_exact(20) {
        for offset in [0, 4, 8] {
            let value = f32::from_bits(u32::from_le_bytes(
                point[offset..offset + 4]
                    .try_into()
                    .map_err(|_| pipeline_error("PointCloud2 point framing"))?,
            ));
            validate_ros_f32(value, "PointCloud2 point", false)?;
        }
        let variance = f32::from_bits(u32::from_le_bytes(
            point[12..16]
                .try_into()
                .map_err(|_| pipeline_error("PointCloud2 variance framing"))?,
        ));
        validate_ros_f32(variance, "PointCloud2 variance", false)?;
        if variance < 0.0 {
            return Err(pipeline_error("PointCloud2 variance is negative"));
        }
        let state = f32::from_bits(u32::from_le_bytes(
            point[16..20]
                .try_into()
                .map_err(|_| pipeline_error("PointCloud2 state framing"))?,
        ));
        validate_ros_f32(state, "PointCloud2 state", false)?;
        if !matches!(state, 1.0 | 2.0) {
            return Err(pipeline_error("PointCloud2 state is not measured"));
        }
    }
    if !cursor.bool("PointCloud2 is_dense")? {
        return Err(pipeline_error("PointCloud2 is_dense is not canonical"));
    }
    cursor.finish()
}

fn validate_cdr_diagnostics(payload: &[u8], expected_frame_id: &str) -> Result<(), ExportError> {
    let mut cursor = CdrCursor::new(payload)?;
    validate_cdr_header(&mut cursor, expected_frame_id)?;
    if cursor.sequence_len("DiagnosticArray status")? != 2 {
        return Err(pipeline_error(
            "DiagnosticArray does not contain two statuses",
        ));
    }
    for expected_name in ["DEM window", "mocap health"] {
        let level = cursor.u8()?;
        if level > 3 {
            return Err(pipeline_error("DiagnosticStatus level is invalid"));
        }
        if cursor.string("DiagnosticStatus name")? != expected_name.as_bytes() {
            return Err(pipeline_error("DiagnosticStatus order is not canonical"));
        }
        cursor.string("DiagnosticStatus message")?;
        if !cursor.string("DiagnosticStatus hardware_id")?.is_empty() {
            return Err(pipeline_error(
                "DiagnosticStatus hardware_id is not canonical",
            ));
        }
        let values = cursor.sequence_len("DiagnosticStatus values")?;
        for _ in 0..values {
            cursor.string("DiagnosticStatus value key")?;
            cursor.string("DiagnosticStatus value")?;
        }
    }
    cursor.finish()
}

fn validate_ros_family(family: &ProductFamily, expected_frame_id: &str) -> Result<(), ExportError> {
    if family.records.is_empty() || family.count != ROS_FAMILY_TYPES.len() as u64 {
        return Err(pipeline_error(
            "ROS family must contain three framed CDR envelopes",
        ));
    }
    let mut cursor = FamilyCursor::new(&family.records);
    for (index, expected_name) in ROS_FAMILY_TYPES.into_iter().enumerate() {
        let name_len = usize::try_from(cursor.u32()?)
            .map_err(|_| pipeline_error("ROS type-name length overflow"))?;
        if name_len == 0 {
            return Err(pipeline_error("ROS frame has an empty type name"));
        }
        let name = cursor.take(name_len)?;
        if name != expected_name.as_bytes() {
            return Err(pipeline_error(
                "ROS frame type does not match the canonical product order",
            ));
        }
        let payload_len = usize::try_from(cursor.u64()?)
            .map_err(|_| pipeline_error("ROS payload length overflow"))?;
        let payload = cursor.take(payload_len)?;
        match index {
            0 => validate_cdr_grid_map(payload, expected_frame_id)?,
            1 => validate_cdr_point_cloud(payload, expected_frame_id)?,
            2 => validate_cdr_diagnostics(payload, expected_frame_id)?,
            _ => unreachable!("ROS family type list is fixed at three entries"),
        }
    }
    if cursor.position != family.records.len() {
        return Err(pipeline_error("ROS family has trailing bytes"));
    }
    Ok(())
}

fn validate_product_family(
    family: &ProductFamily,
    config: &DeploymentConfig,
) -> Result<(), ExportError> {
    let expected_hash = family_digest(family.tag, &family.records)
        .ok_or_else(|| pipeline_error(format!("unknown export family tag {}", family.tag)))?;
    if family.hash != expected_hash {
        return Err(pipeline_error(format!(
            "family {} hash is not domain-separated over its records",
            family.tag
        )));
    }
    match family.tag {
        1 => validate_pose_family(family, config.body.id),
        2 => validate_exclusion_family(family, config.body.id),
        3 => validate_health_family(
            family,
            config.source.source_id,
            config.body.id,
            config.clock.observed_tier,
            &config.clock.observed_basis,
            config.clock.observed_sigma_secs,
        ),
        4 => validate_ros_family(family, &config.ros.frame_id),
        _ => Err(pipeline_error("unknown export family tag")),
    }
}

/// Facade-owned ROS artifacts. The typed messages remain available for tests;
/// the export hashes and writes the existing CDR envelopes.
#[cfg(feature = "ros")]
#[derive(Debug, Clone, PartialEq)]
pub struct RosProducts {
    /// Unobserved grid-map message.
    pub grid_map: RosMessage,
    /// Empty terrain point cloud.
    pub point_cloud: RosMessage,
    /// Nonempty diagnostic array.
    pub diagnostics: RosMessage,
    /// Serialized CDR envelopes in stable family order.
    pub serialized: Vec<Vec<u8>>,
}

/// One corrected observation stamp and its prefix-local ROS products.
#[cfg(feature = "ros")]
#[derive(Debug, Clone, PartialEq)]
pub struct ReplaySnapshot {
    /// Corrected timestamp represented by this snapshot.
    pub stamp: Timestamp,
    /// ROS products after folding the complete observation group at `stamp`.
    pub ros_products: RosProducts,
}

/// Deterministic ROS publication timeline for a recorded session.
#[cfg(feature = "ros")]
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayTimeline {
    /// Ordered, strictly increasing snapshots.
    pub snapshots: Vec<ReplaySnapshot>,
    /// Fully validated products from the unchanged complete replay.
    pub final_products: ReplayProducts,
    /// Cadence-selected snapshots, including the first observation.
    pub scheduled_samples: usize,
    /// Cadence deadlines coalesced at later observation groups.
    pub skipped_deadlines: u64,
    /// `Payload::Poses` observation records without a sample for the selected body,
    /// including records with an empty sample list.
    pub gap_observations: usize,
}

/// All recomputed replay products and their deterministic export image.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayProducts {
    /// Recorded config hash.
    pub config_hash: ConfigHash,
    /// Canonical raw event stream hash.
    pub session_hash: SessionHash,
    /// Materialized pose records.
    pub poses: ProductFamily,
    /// Materialized exclusion/gap records.
    pub exclusions: ProductFamily,
    /// Materialized health report records.
    pub health: ProductFamily,
    /// Facade-owned clock tier/basis/uncertainty evidence carried in the
    /// health family. This avoids extending AUGASES v1 events.
    pub clock: ClockEvidence,
    /// Materialized ROS envelope records.
    pub ros: ProductFamily,
    /// Export package bytes.
    pub export: ExportBundle,
    /// Typed ROS outputs for oracle checks.
    #[cfg(feature = "ros")]
    pub ros_products: RosProducts,
}

/// Clock fallback/uncertainty evidence materialized by the facade.
#[derive(Debug, Clone, PartialEq)]
pub struct ClockEvidence {
    /// Observed tier number.
    pub tier: u8,
    /// Stable basis or `unestimated:<reason>` label.
    pub basis: String,
    /// Observed stamp uncertainty in seconds.
    pub stamp_std_dev_secs: f64,
}

impl ClockEvidence {
    fn from_config(config: &DeploymentConfig) -> Self {
        Self {
            tier: config.clock.observed_tier,
            basis: config.clock.observed_basis.clone(),
            stamp_std_dev_secs: config.clock.observed_sigma_secs,
        }
    }
}

/// Identity fields copied into the deterministic export header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportIdentity {
    /// Recorded source id.
    pub source_id: u32,
    /// Resolved rigid-body id.
    pub body_id: u32,
    /// Resolved rigid-body name.
    pub body_name: String,
    /// Negotiated NatNet protocol version.
    pub protocol_version: String,
    /// Negotiated server application name.
    pub application_name: String,
    /// Negotiated server version.
    pub server_version: String,
    /// Negotiated server high-resolution clock frequency.
    pub high_res_clock_frequency: u64,
    /// MODELDEF digest as canonical lower-case hexadecimal.
    pub modeldef_digest: String,
    /// Validated command endpoint.
    pub server_endpoint: String,
}

impl ExportIdentity {
    fn from_config(config: &DeploymentConfig) -> Self {
        Self {
            source_id: config.source.source_id,
            body_id: config.body.id,
            body_name: config.body.name.clone(),
            protocol_version: config.identity.protocol_version.clone(),
            application_name: config.identity.application_name.clone(),
            server_version: config.identity.server_version.clone(),
            high_res_clock_frequency: config.identity.high_res_clock_frequency,
            modeldef_digest: config.identity.modeldef_digest.clone(),
            server_endpoint: config.identity.server_endpoint.clone(),
        }
    }
}

/// Deterministic `AUGAEXP/1` package. The package contains identity and all
/// four materialized families, never a fabricated terrain surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportBundle {
    /// Export magic/version prefix.
    pub magic: [u8; 9],
    /// Config identity.
    pub config_hash: [u8; 32],
    /// Calibration/session identity.
    pub calibration_hash: [u8; 32],
    /// Canonical identity of the source AUGASES session.
    pub session_hash: [u8; 32],
    /// Resolved deployment identity.
    pub identity: ExportIdentity,
    /// Product families in fixed tag order.
    pub families: Vec<ProductFamily>,
    /// Full bounded package bytes.
    pub bytes: Vec<u8>,
}

impl ExportBundle {
    /// Builds the canonical package from four ordered families.
    pub fn new(
        config_hash: ConfigHash,
        calibration_hash: SessionHash,
        session_hash: SessionHash,
        config: &DeploymentConfig,
        mut families: Vec<ProductFamily>,
        max_bytes: usize,
    ) -> Result<Self, ExportError> {
        config
            .canonical_toml()
            .map_err(|error| ExportError::Config(error.to_string()))?;
        let expected_config_hash =
            ConfigHash::of(config).map_err(|error| ExportError::Config(error.to_string()))?;
        if config_hash != expected_config_hash {
            return Err(ExportError::Config(
                "export config hash does not match canonical deployment config".to_owned(),
            ));
        }
        config
            .validate_recorded_identity()
            .map_err(|error| ExportError::Config(error.to_string()))?;
        config
            .validate_recorded_calibration(&calibration_hash)
            .map_err(|error| ExportError::Config(error.to_string()))?;
        let effective_limit = config.limits.max_export_bytes.min(max_bytes);
        families.sort_by_key(|f| f.tag);
        if families.len() != 4
            || families.iter().map(|family| family.tag).collect::<Vec<_>>() != [1, 2, 3, 4]
        {
            return Err(ExportError::Pipeline(
                "export requires exactly one family for each tag 1, 2, 3, and 4".to_owned(),
            ));
        }
        let identity = ExportIdentity::from_config(config);
        for family in &families {
            validate_product_family(family, config)?;
        }

        let mut total = 0_usize;
        for fixed_length in [9_usize, 4, 32, 32, 32, 4, 4, 8] {
            checked_add_export_size(&mut total, fixed_length)?;
        }
        for value in [
            &identity.body_name,
            &identity.protocol_version,
            &identity.application_name,
            &identity.server_version,
            &identity.modeldef_digest,
            &identity.server_endpoint,
        ] {
            let len = u32::try_from(value.len())
                .map_err(|_| ExportError::Pipeline("identity field is too long".to_owned()))?;
            checked_add_export_size(&mut total, 4)?;
            checked_add_export_size(
                &mut total,
                usize::try_from(len)
                    .map_err(|_| pipeline_error("identity field length overflow"))?,
            )?;
        }
        checked_add_export_size(&mut total, 4)?;
        for family in &families {
            checked_add_export_size(&mut total, 1)?;
            checked_add_export_size(&mut total, 8)?;
            checked_add_export_size(&mut total, 32)?;
            checked_add_export_size(&mut total, 8)?;
            checked_add_export_size(&mut total, family.records.len())?;
        }
        if total > effective_limit {
            return Err(ExportError::ExportLimit {
                limit: effective_limit,
            });
        }
        let mut bytes = Vec::with_capacity(total);
        bytes.extend_from_slice(b"AUGAEXP/1");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(config_hash.as_bytes());
        bytes.extend_from_slice(calibration_hash.as_bytes());
        bytes.extend_from_slice(session_hash.as_bytes());
        bytes.extend_from_slice(&identity.source_id.to_le_bytes());
        bytes.extend_from_slice(&identity.body_id.to_le_bytes());
        bytes.extend_from_slice(&identity.high_res_clock_frequency.to_le_bytes());
        for value in [
            &identity.body_name,
            &identity.protocol_version,
            &identity.application_name,
            &identity.server_version,
            &identity.modeldef_digest,
            &identity.server_endpoint,
        ] {
            let len = u32::try_from(value.len())
                .map_err(|_| ExportError::Pipeline("identity field is too long".to_owned()))?;
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let family_count = u32::try_from(families.len())
            .map_err(|_| ExportError::Pipeline("family count overflow".to_owned()))?;
        bytes.extend_from_slice(&family_count.to_le_bytes());
        for family in &families {
            bytes.push(family.tag);
            bytes.extend_from_slice(&family.count.to_le_bytes());
            bytes.extend_from_slice(&family.hash);
            let len = u64::try_from(family.records.len())
                .map_err(|_| ExportError::Pipeline("family byte length overflow".to_owned()))?;
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(&family.records);
            if bytes.len() > effective_limit {
                return Err(ExportError::ExportLimit {
                    limit: effective_limit,
                });
            }
        }
        Ok(Self {
            magic: *b"AUGAEXP/1",
            config_hash: *config_hash.as_bytes(),
            calibration_hash: *calibration_hash.as_bytes(),
            session_hash: *session_hash.as_bytes(),
            identity,
            families,
            bytes,
        })
    }
}

/// The health monitor replay folds a recorded session into: the recorded
/// source's descriptor and the recorded [`HealthPolicy`](auga_io::HealthPolicy).
/// Shared with [`crate::inspect`] so both fold the same way.
pub(crate) fn replay_health_monitor(
    config: &DeploymentConfig,
) -> Result<MocapHealthMonitor, ExportError> {
    let source = SourceId::new(config.source.source_id);
    let descriptor = SourceDescriptor {
        source,
        provenance: DeviceProvenance {
            vendor: Some(config.identity.application_name.clone()),
            model: Some(config.identity.protocol_version.clone()),
            serial: None,
            firmware: Some(config.identity.server_version.clone()),
            deployment: Some(config.source.deployment.clone()),
        },
        capabilities: CapabilitySet::from_slice(&[
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
        ]),
        nominal_rate_hz: Some(
            PositiveFinite::new(config.source.nominal_rate_hz)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
        ),
        calibration: Some(auga_core::CalibrationRef::new(
            config.calibration.reference.clone(),
        )),
        shutter: None,
    };
    let down_after_ms = i64::try_from(config.health.down_after_ms)
        .map_err(|_| pipeline_error("health.down_after_ms exceeds signed millisecond range"))?;
    let max_frame_interval_ms =
        i64::try_from(config.health.max_frame_interval_ms).map_err(|_| {
            pipeline_error("health.max_frame_interval_ms exceeds signed millisecond range")
        })?;
    let policy = auga_io::HealthPolicy::new(
        config.health.residual_spike_m,
        config.health.degraded_gap_frames,
        Duration::from_millis(down_after_ms),
        Duration::from_millis(max_frame_interval_ms),
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    MocapHealthMonitor::new(&descriptor, policy).map_err(|e| ExportError::Pipeline(e.to_string()))
}

/// Replays a complete `AUGASES` byte image and recomputes all products.
#[cfg(feature = "ros")]
pub fn replay_session(bytes: &[u8]) -> Result<ReplayProducts, ExportError> {
    replay_fold(bytes, None)
}

/// Replays a complete `AUGASES` byte image and recomputes all products.
#[cfg(not(feature = "ros"))]
pub fn replay_session(bytes: &[u8]) -> Result<ReplayProducts, ExportError> {
    replay_fold(bytes)
}

#[cfg(feature = "ros")]
/// Replays a session and selects its deterministic ROS publication timeline.
pub fn replay_timeline(bytes: &[u8]) -> Result<ReplayTimeline, ExportError> {
    let mut timeline = ReplayTimelineBuilder::new();
    let final_products = replay_fold(bytes, Some(&mut timeline))?;
    Ok(ReplayTimeline {
        snapshots: timeline.snapshots,
        final_products,
        scheduled_samples: timeline.scheduled_samples,
        skipped_deadlines: timeline.skipped_deadlines,
        gap_observations: timeline.gap_observations,
    })
}

#[cfg(feature = "ros")]
struct ReplayTimelineBuilder {
    rate: Option<CadenceRate>,
    byte_limit: usize,
    retained_bytes: usize,
    anchor: Option<Timestamp>,
    next_index: u64,
    last_stamp: Option<Timestamp>,
    snapshots: Vec<ReplaySnapshot>,
    scheduled_samples: usize,
    skipped_deadlines: u64,
    gap_observations: usize,
}

#[cfg(feature = "ros")]
impl ReplayTimelineBuilder {
    fn new() -> Self {
        Self {
            rate: None,
            byte_limit: 0,
            retained_bytes: 0,
            anchor: None,
            next_index: 1,
            last_stamp: None,
            snapshots: Vec::new(),
            scheduled_samples: 0,
            skipped_deadlines: 0,
            gap_observations: 0,
        }
    }

    fn configure(&mut self, config: &DeploymentConfig) -> Result<(), ExportError> {
        self.rate = Some(CadenceRate::new(config.ros.rate_hz)?);
        self.byte_limit = config.limits.max_export_bytes;
        Ok(())
    }

    fn observe_gap(&mut self) -> Result<(), ExportError> {
        self.gap_observations = self
            .gap_observations
            .checked_add(1)
            .ok_or_else(|| pipeline_error("gap observation counter overflow"))?;
        Ok(())
    }

    fn finish_group(
        &mut self,
        config: &DeploymentConfig,
        stamp: Timestamp,
        report: &SourceMocapHealth,
        final_group: bool,
    ) -> Result<(), ExportError> {
        if self.last_stamp.is_some_and(|last| stamp <= last) {
            return Err(ExportError::Evidence(
                "replay observation groups are not strictly increasing",
            ));
        }
        self.last_stamp = Some(stamp);

        let scheduled = if let Some(anchor) = self.anchor {
            let due = self
                .rate
                .as_ref()
                .ok_or_else(|| pipeline_error("timeline cadence is not configured"))?
                .latest_due_index(anchor, stamp)?;
            if due >= u128::from(self.next_index) {
                let due =
                    u64::try_from(due).map_err(|_| pipeline_error("cadence index exceeds u64"))?;
                let skipped = due
                    .checked_sub(self.next_index)
                    .ok_or_else(|| pipeline_error("cadence index moved backwards"))?;
                self.skipped_deadlines = self
                    .skipped_deadlines
                    .checked_add(skipped)
                    .ok_or_else(|| pipeline_error("skipped deadline counter overflow"))?;
                self.next_index = due
                    .checked_add(1)
                    .ok_or_else(|| pipeline_error("cadence index overflow"))?;
                true
            } else {
                false
            }
        } else {
            self.anchor = Some(stamp);
            true
        };

        if scheduled {
            self.scheduled_samples = self
                .scheduled_samples
                .checked_add(1)
                .ok_or_else(|| pipeline_error("scheduled sample counter overflow"))?;
        }
        if !scheduled && !final_group {
            return Ok(());
        }

        let (ros_products, _) = build_ros_products(config, stamp, report)?;
        let snapshot_bytes = ros_products
            .serialized
            .iter()
            .try_fold(0_usize, |total, payload| total.checked_add(payload.len()))
            .ok_or(ExportError::SnapshotLimit {
                limit: self.byte_limit,
            })?;
        let retained =
            self.retained_bytes
                .checked_add(snapshot_bytes)
                .ok_or(ExportError::SnapshotLimit {
                    limit: self.byte_limit,
                })?;
        if retained > self.byte_limit {
            return Err(ExportError::SnapshotLimit {
                limit: self.byte_limit,
            });
        }
        self.retained_bytes = retained;
        self.snapshots.push(ReplaySnapshot {
            stamp,
            ros_products,
        });
        Ok(())
    }
}

#[cfg(feature = "ros")]
struct CadenceRate {
    significand: u128,
    denominator: u128,
}

#[cfg(feature = "ros")]
impl CadenceRate {
    fn new(rate_hz: f64) -> Result<Self, ExportError> {
        if !(0.000_001..=10_000.0).contains(&rate_hz) {
            return Err(pipeline_error(
                "ROS cadence rate is outside the validated range",
            ));
        }
        let bits = rate_hz.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1_u64 << 52) - 1);
        let shift = 1075_i32
            .checked_sub(exponent)
            .ok_or_else(|| pipeline_error("invalid ROS cadence exponent"))?;
        if bits >> 63 != 0 || exponent == 0x7ff || !(39..=72).contains(&shift) {
            return Err(pipeline_error("invalid ROS cadence encoding"));
        }
        let significand = u128::from((1_u64 << 52) | fraction);
        let scale = 1_u128
            .checked_shl(
                u32::try_from(shift).map_err(|_| pipeline_error("invalid ROS cadence exponent"))?,
            )
            .ok_or_else(|| pipeline_error("ROS cadence denominator overflow"))?;
        let denominator = 1_000_000_000_u128
            .checked_mul(scale)
            .ok_or_else(|| pipeline_error("ROS cadence denominator overflow"))?;
        Ok(Self {
            significand,
            denominator,
        })
    }

    fn latest_due_index(&self, anchor: Timestamp, stamp: Timestamp) -> Result<u128, ExportError> {
        let elapsed = i128::from(stamp.as_nanos())
            .checked_sub(i128::from(anchor.as_nanos()))
            .ok_or_else(|| pipeline_error("timestamp span arithmetic overflow"))?;
        let elapsed = u128::try_from(elapsed)
            .map_err(|_| pipeline_error("observation timestamp precedes cadence anchor"))?;
        let numerator = elapsed
            .checked_mul(self.significand)
            .ok_or_else(|| pipeline_error("ROS cadence numerator overflow"))?;
        Ok(numerator / self.denominator)
    }
}

/// The pose-retention bound under which replay keeps every pose
/// sample of `body` that the session carries.
///
/// Replay plans exclusions over the whole session after ingesting all of it,
/// so it queries instants anywhere in the session; the live default (10 s
/// before the newest sample, at most 65,536 samples) would evict history the
/// export still asks for. The bound is sized from the session itself: the window is the
/// span from the first to the last pose stamp of `body` (the window is
/// inclusive, so the first sample is kept), and the count is the number of
/// `body`'s pose samples — the largest per-body count of the buffer, which
/// ingests no other body. A repeated stamp replaces its sample, so the count
/// may exceed what is stored; that only loosens the bound. A session without
/// such a sample gets the tightest legal bound and is refused later for
/// having no valid pose.
fn replay_pose_retention(events: &[SessionEvent], body: BodyId) -> (Duration, NonZeroUsize) {
    let mut span: Option<(Timestamp, Timestamp)> = None;
    let mut count = 0_usize;
    for event in events {
        let SessionEvent::Observation(obs) = event else {
            continue;
        };
        let auga_core::Payload::Poses(samples) = &obs.payload else {
            continue;
        };
        for sample in samples.iter().filter(|sample| sample.body == body) {
            count = count.saturating_add(1);
            span = Some(match span {
                Some((first, last)) => (first.min(sample.stamp), last.max(sample.stamp)),
                None => (sample.stamp, sample.stamp),
            });
        }
    }
    let window = span.map_or(Duration::ZERO, |(first, last)| last - first);
    (
        window,
        NonZeroUsize::new(count).unwrap_or(NonZeroUsize::MIN),
    )
}

fn replay_fold(
    bytes: &[u8],
    #[cfg(feature = "ros")] mut timeline: Option<&mut ReplayTimelineBuilder>,
) -> Result<ReplayProducts, ExportError> {
    let replayer = SessionReplayer::open(bytes).map_err(|e| ExportError::Session(e.to_string()))?;
    if !replayer.config_hash_matches_config() {
        return Err(ExportError::Config(
            "recorded config hash does not match recorded TOML".to_owned(),
        ));
    }
    let config = from_toml_str::<DeploymentConfig>(&replayer.header().config_toml)
        .map_err(|e| ExportError::Config(e.to_string()))?;
    config
        .validate_recorded_identity()
        .map_err(|e| ExportError::Config(e.to_string()))?;
    config
        .validate_recorded_calibration(&replayer.calibration_hash())
        .map_err(|e| ExportError::Config(e.to_string()))?;
    let canonical = config
        .canonical_toml()
        .map_err(|e| ExportError::Config(e.to_string()))?;
    if canonical != replayer.header().config_toml {
        return Err(ExportError::Config(
            "recorded config is not canonical TOML".to_owned(),
        ));
    }
    let config_hash = ConfigHash::of(&config).map_err(|e| ExportError::Config(e.to_string()))?;
    if config_hash != replayer.config_hash() {
        return Err(ExportError::Config(
            "recorded config hash mismatch".to_owned(),
        ));
    }
    #[cfg(feature = "ros")]
    if let Some(builder) = timeline.as_deref_mut() {
        builder.configure(&config)?;
    }

    let session_hash =
        stream_hash(replayer.events()).map_err(|e| ExportError::Session(e.to_string()))?;
    let source = SourceId::new(config.source.source_id);
    let body = BodyId::new(config.body.id);
    let mut health_monitor = replay_health_monitor(&config)?;
    let (retention_window, retention_count) = replay_pose_retention(replayer.events(), body);
    let mut poses = PoseBuffer::new()
        .with_retention(retention_window, retention_count)
        .with_max_extrapolation(Duration::from_millis(
            config.pose.max_extrapolation_ms as i64,
        ))
        .with_motion_envelope(
            PositiveFinite::new(config.pose.max_speed_m_s)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
            PositiveFinite::new(config.pose.max_angular_rate_rad_s)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
            PositiveFinite::new(config.pose.max_acceleration_m_s2)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
            PositiveFinite::new(config.pose.max_angular_acceleration_rad_s2)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
        );
    let mut pose_values: Vec<(BodyId, Timestamp, auga_core::Pose<Body, World>, f64)> = Vec::new();
    let mut first_stamp: Option<Timestamp> = None;
    let mut last_stamp: Option<Timestamp> = None;
    let mut clock_events = 0_usize;
    let mut first_clock_model: Option<auga_core::ClockModel> = None;
    let mut selected_valid = 0_usize;
    let mut pose_observations = 0_usize;
    let mut pose_record_indices = BTreeMap::new();
    #[cfg(feature = "ros")]
    let mut group_stamp: Option<Timestamp> = None;
    for event in replayer.events() {
        match event {
            SessionEvent::Clock {
                source: clock_source,
                model,
            } => {
                if *clock_source != source {
                    return Err(ExportError::Evidence(
                        "clock snapshot source does not match recorded config",
                    ));
                }
                clock_events = clock_events.saturating_add(1);
                if first_clock_model.is_none() {
                    first_clock_model = Some(*model);
                }
            }
            SessionEvent::Observation(obs) => {
                if obs.source != source {
                    return Err(ExportError::Evidence(
                        "observation source does not match recorded config",
                    ));
                }
                if first_stamp.is_none_or(|stamp| obs.stamp < stamp) {
                    first_stamp = Some(obs.stamp);
                }
                if last_stamp.is_none_or(|stamp| obs.stamp > stamp) {
                    last_stamp = Some(obs.stamp);
                }
                #[cfg(feature = "ros")]
                if let Some(builder) = timeline.as_deref_mut() {
                    if group_stamp.is_some_and(|stamp| stamp != obs.stamp) {
                        let previous = group_stamp
                            .ok_or(ExportError::Evidence("missing replay group stamp"))?;
                        builder.finish_group(&config, previous, &health_monitor.report(), false)?;
                    }
                    group_stamp = Some(obs.stamp);
                }
                health_monitor
                    .observe(obs)
                    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
                if let auga_core::Payload::Poses(samples) = &obs.payload {
                    pose_observations = pose_observations.saturating_add(1);
                    if pose_observations > config.limits.max_frames {
                        return Err(ExportError::Evidence(
                            "replay pose frames exceed configured frame bound",
                        ));
                    }
                    #[cfg(feature = "ros")]
                    if let Some(builder) = timeline.as_deref_mut()
                        && samples.iter().all(|sample| sample.body != body)
                    {
                        builder.observe_gap()?;
                    }
                    for sample in samples {
                        if sample
                            .pose
                            .translation()
                            .iter()
                            .any(|value| !value.is_finite())
                        {
                            return Err(ExportError::Evidence(
                                "recorded tracked position is not finite",
                            ));
                        }
                        if sample.stamp != obs.stamp {
                            return Err(ExportError::Evidence(
                                "pose sample stamp differs from containing corrected observation",
                            ));
                        }
                        if sample.body == body {
                            poses
                                .ingest(*sample)
                                .map_err(|error| ExportError::Pipeline(error.to_string()))?;
                            selected_valid = selected_valid.saturating_add(1);
                            let value = (
                                sample.body,
                                sample.stamp,
                                sample.pose,
                                sample.mean_marker_error,
                            );
                            // One record per body and stamp, the last one
                            // ingested: the pose buffer above stores exactly
                            // that (`PoseBuffer` replaces a sample at an
                            // existing stamp), so the export holds the poses
                            // replay used, not superseded ones.
                            let key = (sample.body.get(), sample.stamp.as_nanos());
                            if let Some(index) = pose_record_indices.get(&key).copied() {
                                pose_values[index] = value;
                            } else {
                                pose_record_indices.insert(key, pose_values.len());
                                pose_values.push(value);
                            }
                        }
                        if pose_values.len() > config.limits.max_events {
                            return Err(ExportError::Evidence(
                                "replay pose records exceed configured event bound",
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    #[cfg(feature = "ros")]
    if let Some(builder) = timeline
        && let Some(stamp) = group_stamp
    {
        builder.finish_group(&config, stamp, &health_monitor.report(), true)?;
    }
    if clock_events == 0 {
        return Err(ExportError::Evidence(
            "session has no recorded clock snapshot",
        ));
    }
    let clock_model =
        first_clock_model.ok_or(ExportError::Evidence("session has no usable clock model"))?;
    let expected_confidence = confidence_from_sigma(config.clock.observed_sigma_secs);
    if (clock_model.confidence.get() - expected_confidence.get()).abs() > 1.0e-12 {
        return Err(ExportError::Evidence(
            "clock uncertainty evidence disagrees with recorded clock model",
        ));
    }
    if config.clock.observed_basis.starts_with("unestimated:")
        && (clock_model.offset != Duration::ZERO || clock_model.drift_ppm != 0.0)
    {
        return Err(ExportError::Evidence(
            "fallback clock evidence carries an estimated offset",
        ));
    }
    if config.clock.observed_basis == "hardware_sync"
        && (clock_model.offset != Duration::ZERO || clock_model.drift_ppm != 0.0)
    {
        return Err(ExportError::Evidence(
            "hardware-sync evidence carries a non-identity clock correction",
        ));
    }
    if config.clock.observed_basis == "fiducial_alignment" && clock_model.drift_ppm != 0.0 {
        return Err(ExportError::Evidence(
            "fiducial clock evidence carries an unsupported drift correction",
        ));
    }
    if selected_valid == 0 {
        return Err(ExportError::Evidence(
            "session has no valid pose for the resolved body",
        ));
    }
    if pose_values.len() < 2 {
        return Err(ExportError::Evidence(
            "session has fewer than two valid pose records",
        ));
    }
    pose_values.sort_by_key(|(body, stamp, _, _)| (body.get(), stamp.as_nanos()));
    let pose_records = encode_pose_records(&pose_values);
    let poses_family = ProductFamily::new(1, b"AUGAEXP/1/poses", pose_records, pose_values.len())?;

    let hull_part = HullPart::new(
        config.body.hull_label.clone(),
        Primitive::Box(
            BoxShape::new(config.hull.half_extents)
                .map_err(|e| ExportError::Pipeline(e.to_string()))?,
        ),
        [0.0; 3],
        auga_core::Rotation::identity(),
        GeometryProvenance::Assumed,
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let hull = Hull::new(
        body,
        config.body.hull_label.clone(),
        vec![hull_part],
        InflationPolicy::new(
            config.hull.margin_m,
            config.hull.hull_error_m,
            config.hull.k_sigma,
        )
        .map_err(|e| ExportError::Pipeline(e.to_string()))?,
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let hulls = [hull];
    let params = HullPolicyParams::new(
        Duration::from_millis(config.hull.max_substep_ms as i64),
        config.hull.max_substeps,
        GapPolicy::DropCoverage,
        config.hull.occupied_weight_q16,
    )
    .map_err(|e| ExportError::Pipeline(e.to_string()))?;
    let (from, until) = match (first_stamp, last_stamp) {
        (Some(from), Some(until)) if until > from => (from, until),
        _ => {
            return Err(ExportError::Evidence(
                "session has no positive replay time window",
            ));
        }
    };
    let mut policy = MocapHull::new(&hulls, &poses, params);
    let mask = policy.plan(from, until);
    if !has_exclusion_records(&mask) {
        return Err(ExportError::Evidence(
            "replay produced no time-indexed exclusion record",
        ));
    }
    let exclusion_records = encode_exclusion_records(&mask);
    let exclusion_count = mask.exclusions().len() + mask.uncovered().len();
    let exclusions_family = ProductFamily::new(
        2,
        b"AUGAEXP/1/exclusions",
        exclusion_records,
        exclusion_count,
    )?;

    let health_report = health_monitor.report();
    let clock = ClockEvidence::from_config(&config);
    let health_records = encode_health_records(&clock, &health_report)?;
    let health_family = ProductFamily::new(3, b"AUGAEXP/1/health", health_records, 1)?;

    finish_replay(
        &config,
        ReplayFinishInput {
            config_hash,
            session_hash,
            calibration_hash: replayer.calibration_hash(),
            clock,
            poses: poses_family,
            exclusions: exclusions_family,
            health: health_family,
        },
        until,
        &health_report,
    )
}

struct ReplayFinishInput {
    config_hash: ConfigHash,
    session_hash: SessionHash,
    calibration_hash: SessionHash,
    clock: ClockEvidence,
    poses: ProductFamily,
    exclusions: ProductFamily,
    health: ProductFamily,
}

#[cfg(feature = "ros")]
fn finish_replay(
    config: &DeploymentConfig,
    input: ReplayFinishInput,
    stamp: Timestamp,
    report: &SourceMocapHealth,
) -> Result<ReplayProducts, ExportError> {
    let ros_records_estimate = estimate_ros_records_size(config)?;
    let (ros_products, ros_records) = build_after_export_size_preflight(
        config,
        [&input.poses, &input.exclusions, &input.health],
        ros_records_estimate,
        || build_ros_products(config, stamp, report),
    )?;
    let ros = ProductFamily::new(
        4,
        b"AUGAEXP/1/ros-cdr",
        ros_records,
        ros_products.serialized.len(),
    )?;
    if ros.records.is_empty() {
        return Err(ExportError::Evidence("ROS product serialization is empty"));
    }
    let export = ExportBundle::new(
        input.config_hash,
        input.calibration_hash,
        input.session_hash,
        config,
        vec![
            input.poses.clone(),
            input.exclusions.clone(),
            input.health.clone(),
            ros.clone(),
        ],
        config.limits.max_export_bytes,
    )?;
    Ok(ReplayProducts {
        config_hash: input.config_hash,
        session_hash: input.session_hash,
        poses: input.poses,
        exclusions: input.exclusions,
        health: input.health,
        clock: input.clock,
        ros,
        export,
        ros_products,
    })
}

/// Upper-bound the three fixed ROS products before allocating their messages.
/// `GridMap` contains exactly four float32 arrays, so its variable data is
/// 16 bytes per cell. The frame string occurs in each of the three headers;
/// the remaining 1600 bytes cover all fixed CDR fields, string metadata and
/// terminators, alignment, diagnostic counters (up to `usize::MAX`), and the
/// three record type/length prefixes. For every legal ROS window the measured
/// slack is at most 256 bytes; keep that limit exercised by the size test.
#[cfg(feature = "ros")]
fn estimate_ros_records_size(config: &DeploymentConfig) -> Result<usize, ExportError> {
    let cells = config
        .ros
        .size_x
        .checked_mul(config.ros.size_y)
        .ok_or_else(|| pipeline_error("ROS grid cell count overflow"))?;
    let cell_bytes = cells
        .checked_mul(4 * std::mem::size_of::<f32>())
        .ok_or_else(|| pipeline_error("ROS export size estimate overflow"))?;
    let frame_bytes = config
        .ros
        .frame_id
        .len()
        .checked_mul(3)
        .ok_or_else(|| pipeline_error("ROS export size estimate overflow"))?;
    1600_usize
        .checked_add(cell_bytes)
        .and_then(|size| size.checked_add(frame_bytes))
        .ok_or_else(|| pipeline_error("ROS export size estimate overflow"))
}

#[cfg(feature = "ros")]
fn build_after_export_size_preflight<T>(
    config: &DeploymentConfig,
    existing_families: [&ProductFamily; 3],
    ros_records_estimate: usize,
    build: impl FnOnce() -> Result<T, ExportError>,
) -> Result<T, ExportError> {
    let identity = ExportIdentity::from_config(config);
    let mut estimate = 9_usize + 4 + 3 * 32 + 4 + 4 + 8;
    for value in [
        &identity.body_name,
        &identity.protocol_version,
        &identity.application_name,
        &identity.server_version,
        &identity.modeldef_digest,
        &identity.server_endpoint,
    ] {
        checked_add_export_size(&mut estimate, 4)?;
        checked_add_export_size(&mut estimate, value.len())?;
    }
    checked_add_export_size(&mut estimate, 4)?;
    for family in existing_families {
        checked_add_export_size(&mut estimate, 1 + 8 + 32 + 8)?;
        checked_add_export_size(&mut estimate, family.records.len())?;
    }
    checked_add_export_size(&mut estimate, 1 + 8 + 32 + 8)?;
    checked_add_export_size(&mut estimate, ros_records_estimate)?;
    if estimate > config.limits.max_export_bytes {
        return Err(ExportError::ExportLimit {
            limit: config.limits.max_export_bytes,
        });
    }
    build()
}

#[cfg(not(feature = "ros"))]
fn finish_replay(
    config: &DeploymentConfig,
    input: ReplayFinishInput,
    stamp: Timestamp,
    report: &SourceMocapHealth,
) -> Result<ReplayProducts, ExportError> {
    let _ = (
        input.config_hash,
        input.session_hash,
        input.calibration_hash,
        input.clock,
        input.poses,
        input.exclusions,
        input.health,
        config,
        stamp,
        report,
    );
    Err(ExportError::Evidence("ROS feature is required for export"))
}

fn encode_pose_records(
    values: &[(BodyId, Timestamp, auga_core::Pose<Body, World>, f64)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 76);
    for (body, stamp, pose, residual) in values {
        out.extend_from_slice(&body.get().to_le_bytes());
        out.extend_from_slice(&stamp.as_nanos().to_le_bytes());
        for value in pose.translation() {
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        for value in pose.rotation().quaternion() {
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        out.extend_from_slice(&canonical_f64_bits(*residual).to_le_bytes());
    }
    out
}

/// Whether a plan produced any record of the exclusions family. Volumes and
/// reported uncovered windows are both time-indexed records: a window whose
/// motion falsified its declaration exports as reported coverage loss, not
/// as a refusal, while a plan with neither kind of record refuses the export.
fn has_exclusion_records(mask: &HullMask) -> bool {
    !mask.exclusions().is_empty() || !mask.uncovered().is_empty()
}

fn encode_exclusion_records(mask: &HullMask) -> Vec<u8> {
    let mut out = Vec::new();
    for exclusion in mask.exclusions() {
        out.push(1);
        out.extend_from_slice(&exclusion.body.get().to_le_bytes());
        out.extend_from_slice(&exclusion.volume.from.as_nanos().to_le_bytes());
        out.extend_from_slice(&exclusion.volume.until.as_nanos().to_le_bytes());
        for value in exclusion.volume.volume.min() {
            out.extend_from_slice(&canonical_f32_bits(value).to_le_bytes());
        }
        for value in exclusion.volume.volume.max() {
            out.extend_from_slice(&canonical_f32_bits(value).to_le_bytes());
        }
        out.extend_from_slice(&canonical_f64_bits(exclusion.bridge_m).to_le_bytes());
        out.extend_from_slice(&canonical_f64_bits(exclusion.max_inflation_m).to_le_bytes());
    }
    for uncovered in mask.uncovered() {
        out.push(2);
        out.extend_from_slice(&uncovered.body.get().to_le_bytes());
        out.extend_from_slice(&uncovered.from.as_nanos().to_le_bytes());
        out.extend_from_slice(&uncovered.until.as_nanos().to_le_bytes());
        out.push(match uncovered.reason {
            auga_fusion::dynamics::UncoveredReason::PoseGap => 1,
            auga_fusion::dynamics::UncoveredReason::PoseExtrapolation => 2,
            auga_fusion::dynamics::UncoveredReason::UnknownBody => 3,
            auga_fusion::dynamics::UncoveredReason::PoseOther => 4,
            auga_fusion::dynamics::UncoveredReason::Bounds => 5,
            auga_fusion::dynamics::UncoveredReason::EvictedHistory => 6,
            auga_fusion::dynamics::UncoveredReason::Interval(auga_core::GapReason::Dropout) => 7,
            auga_fusion::dynamics::UncoveredReason::Interval(auga_core::GapReason::Falsified) => 8,
            auga_fusion::dynamics::UncoveredReason::Interval(
                auga_core::GapReason::Unassessable,
            ) => 9,
            auga_fusion::dynamics::UncoveredReason::PlanBudgetExceeded => 10,
            _ => 255,
        });
    }
    out
}

fn encode_health_records(
    clock: &ClockEvidence,
    report: &SourceMocapHealth,
) -> Result<Vec<u8>, ExportError> {
    let mut out = Vec::new();
    // Facade-owned clock evidence. `SessionEvent::Clock` stays AUGASES v1;
    // this materialized record preserves the tier, fallback basis and σ.
    out.extend_from_slice(b"CLK1");
    out.push(clock.tier);
    let basis_len = u32::try_from(clock.basis.len())
        .map_err(|_| ExportError::Pipeline("clock basis is too long".to_owned()))?;
    out.extend_from_slice(&basis_len.to_le_bytes());
    out.extend_from_slice(clock.basis.as_bytes());
    out.extend_from_slice(&canonical_f64_bits(clock.stamp_std_dev_secs).to_le_bytes());
    out.extend_from_slice(&report.source.get().to_le_bytes());
    encode_continuity(&mut out, report.continuity);
    encode_marker_count(&mut out, report.markers.total);
    encode_marker_count(&mut out, report.markers.labelled);
    encode_marker_count(&mut out, report.markers.unlabelled);
    put_opt_u64(
        &mut out,
        report
            .markers
            .distinct_labels_latest
            .map(|value| value as u64),
    );
    put_opt_i64(
        &mut out,
        report.markers.latest_stamp.map(Timestamp::as_nanos),
    );
    let body_count = u64::try_from(report.bodies.len())
        .map_err(|_| ExportError::Pipeline("health body count overflow".to_owned()))?;
    out.extend_from_slice(&body_count.to_le_bytes());
    for body in &report.bodies {
        encode_body_health(&mut out, body);
    }
    match report.state {
        None => out.push(0),
        Some(state) => {
            out.push(match state.state {
                auga_core::HealthState::Ok => 1,
                auga_core::HealthState::Degraded => 2,
                auga_core::HealthState::Down => 3,
            });
            out.extend_from_slice(&state.since.as_nanos().to_le_bytes());
        }
    }
    encode_reasons(&mut out, report.reasons);
    Ok(out)
}

fn encode_continuity(out: &mut Vec<u8>, c: FrameContinuity) {
    for value in [
        c.observations,
        c.frames,
        c.dropped,
        c.longest_drop_run,
        c.out_of_order,
        c.repeated,
        c.late_frames,
        c.foreign_payloads,
        c.duplicate_bodies,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    put_opt_u64(out, c.first_seq);
    put_opt_u64(out, c.last_seq);
    put_opt_i64(out, c.longest_interval.map(|d| d.as_nanos()));
}

fn encode_marker_count(out: &mut Vec<u8>, c: MarkerCount) {
    match c {
        MarkerCount::NeverReported => out.push(0),
        MarkerCount::Reported {
            latest,
            min,
            max,
            frames,
            empty_frames,
        } => {
            out.push(1);
            for value in [latest as u64, min as u64, max as u64, frames, empty_frames] {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
}

fn encode_body_health(out: &mut Vec<u8>, body: &BodyHealth) {
    out.extend_from_slice(&body.body.get().to_le_bytes());
    match body.validity {
        TrackingValidity::Valid { stamp, seq } => {
            out.push(1);
            out.extend_from_slice(&stamp.as_nanos().to_le_bytes());
            out.extend_from_slice(&seq.to_le_bytes());
        }
        TrackingValidity::Gap { frames, last_valid } => {
            out.push(2);
            out.extend_from_slice(&frames.to_le_bytes());
            out.extend_from_slice(&last_valid.as_nanos().to_le_bytes());
        }
    }
    for value in [
        body.pose_frames,
        body.valid_frames,
        body.gap_frames,
        body.longest_gap_frames,
        body.residual_spikes,
        body.malformed_residuals,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    encode_residual(out, body.residual);
    encode_residual(out, body.max_residual);
    out.extend_from_slice(&body.first_valid.as_nanos().to_le_bytes());
    out.extend_from_slice(&body.last_valid.as_nanos().to_le_bytes());
}

fn encode_residual(out: &mut Vec<u8>, residual: Residual) {
    match residual {
        Residual::Reported(value) => {
            out.push(1);
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        Residual::Malformed(value) => {
            out.push(2);
            out.extend_from_slice(&canonical_f64_bits(value).to_le_bytes());
        }
        Residual::Absent => out.push(3),
    }
}

fn canonical_f64_bits(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value.is_nan() {
        f32::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn encode_reasons(out: &mut Vec<u8>, reasons: HealthReasons) {
    for value in [
        reasons.no_evidence,
        reasons.frame_drops,
        reasons.late_frame,
        reasons.out_of_order,
        reasons.tracking_gap,
        reasons.residual_spike,
        reasons.malformed_residual,
        reasons.pose_evidence_stale,
        reasons.marker_evidence_stale,
        reasons.foreign_payload,
    ] {
        out.push(u8::from(value));
    }
}

fn put_opt_u64(out: &mut Vec<u8>, value: Option<u64>) {
    match value {
        Some(value) => {
            out.push(1);
            out.extend_from_slice(&value.to_le_bytes());
        }
        None => out.push(0),
    }
}

fn put_opt_i64(out: &mut Vec<u8>, value: Option<i64>) {
    match value {
        Some(value) => {
            out.push(1);
            out.extend_from_slice(&value.to_le_bytes());
        }
        None => out.push(0),
    }
}

#[cfg(feature = "ros")]
fn build_ros_products(
    config: &DeploymentConfig,
    stamp: Timestamp,
    report: &SourceMocapHealth,
) -> Result<(RosProducts, Vec<u8>), ExportError> {
    let window = DemWindow::new(
        DemColumn::new(config.ros.window_x, config.ros.window_y),
        config.ros.size_x,
        config.ros.size_y,
        config.ros.resolution_m,
    )
    .map_err(|e| ExportError::Ros(e.to_string()))?;
    let mut cells = Vec::with_capacity(window.cells());
    for x in 0..config.ros.size_x {
        for y in 0..config.ros.size_y {
            cells.push((
                DemColumn::new(
                    config.ros.window_x + x as i64,
                    config.ros.window_y + y as i64,
                ),
                DemCell::Unobserved {
                    reason: UnobservedReason::NeverObserved,
                },
            ));
        }
    }
    let ros_header =
        header(stamp, &config.ros.frame_id).map_err(|e| ExportError::Ros(e.to_string()))?;
    let grid = grid_map(&window, &cells, ros_header.clone())
        .map_err(|e| ExportError::Ros(e.to_string()))?;
    let cloud = point_cloud2(&window, &cells, ros_header.clone())
        .map_err(|e| ExportError::Ros(e.to_string()))?;
    let census = auga_io::ros::census(&window, &cells);
    let health_status = DiagnosticStatus {
        level: ros_mocap_severity(report.state.as_ref().map(|state| state.state)),
        name: "mocap health".to_owned(),
        message: format!(
            "{} body health row(s), {} tracking frame(s)",
            report.bodies.len(),
            report.continuity.frames
        ),
        hardware_id: String::new(),
        values: vec![
            auga_io::ros::msg::KeyValue::new("body_rows", report.bodies.len().to_string()),
            auga_io::ros::msg::KeyValue::new(
                "tracking_frames",
                report.continuity.frames.to_string(),
            ),
        ],
    };
    let diagnostics = diagnostics::diagnostic_array(
        ros_header,
        vec![
            diagnostics::dem_status("DEM window", census).ok_or_else(|| {
                ExportError::Ros("DEM window diagnostic count overflow".to_owned())
            })?,
            health_status,
        ],
    );
    let grid_message = RosMessage::GridMap(grid);
    let cloud_message = RosMessage::PointCloud2(cloud);
    let diagnostics_message = RosMessage::DiagnosticArray(diagnostics);
    let serialized = vec![
        cdr::encode(&grid_message).map_err(|e| ExportError::Ros(e.to_string()))?,
        cdr::encode(&cloud_message).map_err(|e| ExportError::Ros(e.to_string()))?,
        cdr::encode(&diagnostics_message).map_err(|e| ExportError::Ros(e.to_string()))?,
    ];
    let mut records = Vec::new();
    for (message, bytes) in [
        (&grid_message, &serialized[0]),
        (&cloud_message, &serialized[1]),
        (&diagnostics_message, &serialized[2]),
    ] {
        let name = message.type_name().as_bytes();
        records.extend_from_slice(&(name.len() as u32).to_le_bytes());
        records.extend_from_slice(name);
        records.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        records.extend_from_slice(bytes);
    }
    Ok((
        RosProducts {
            grid_map: grid_message,
            point_cloud: cloud_message,
            diagnostics: diagnostics_message,
            serialized,
        },
        records,
    ))
}

#[cfg(feature = "ros")]
fn ros_mocap_severity(state: Option<HealthState>) -> u8 {
    match state {
        Some(HealthState::Ok) => auga_io::ros::msg::DIAGNOSTIC_OK,
        Some(HealthState::Degraded) => auga_io::ros::msg::DIAGNOSTIC_WARN,
        Some(HealthState::Down) => auga_io::ros::msg::DIAGNOSTIC_ERROR,
        None => auga_io::ros::msg::DIAGNOSTIC_STALE,
    }
}

impl fmt::Display for ProductFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tag={} count={} hash={}",
            self.tag,
            self.count,
            hex(&self.hash)
        )
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::PositiveFinite;
    #[cfg(feature = "ros")]
    use auga_core::SourceHealth;
    use auga_core::{Body, Observation, Payload, Pose, Probability, Recorder, Rotation};
    #[cfg(feature = "ros")]
    use auga_core::{DemCell, DemColumn, NonEmptySourceMask, SurfaceEstimate};
    #[cfg(feature = "ros")]
    use auga_io::mocap::health::MarkerHealth;
    use auga_io::session::SessionHash;
    use auga_io::session::{SessionHeader, SessionRecorder};

    fn fixture(all_valid: bool) -> Vec<u8> {
        fixture_with(all_valid, crate::config::CORRECTED_STAMP_PROVENANCE, "none")
    }

    fn fixture_with(all_valid: bool, provenance: &str, calibration_content: &str) -> Vec<u8> {
        fixture_with_options(all_valid, provenance, calibration_content, false, None)
    }

    fn fixture_config() -> DeploymentConfig {
        let mut config = DeploymentConfig::example();
        config.body.id = 7;
        config.identity = crate::config::IdentityConfig {
            application_name: "loopback".to_owned(),
            server_version: "1.0.0.0".to_owned(),
            protocol_version: "4.1.0.0".to_owned(),
            high_res_clock_frequency: 1_000_000,
            modeldef_digest: "00".repeat(32),
            server_endpoint: "127.0.0.1:1510".to_owned(),
        };
        config.clock.observed_tier = 2;
        config.clock.observed_basis = "unestimated:insufficient_samples".to_owned();
        config.clock.observed_sigma_secs = 0.005;
        config.clock.stamp_provenance = crate::config::CORRECTED_STAMP_PROVENANCE.to_owned();
        config
    }

    #[test]
    fn marker_count_validation_enforces_producer_partitions() {
        let count = |latest, min, max, frames, empty_frames| MarkerCountRecord::Reported {
            latest,
            min,
            max,
            frames,
            empty_frames,
        };
        assert!(
            validate_marker_counts(
                count(3, 0, 3, 2, 1),
                count(2, 0, 2, 2, 1),
                count(1, 0, 1, 2, 1),
                Some(2),
                Some(12),
            )
            .is_ok()
        );
        assert!(
            validate_marker_counts(
                count(4, 0, 4, 2, 1),
                count(2, 0, 2, 2, 1),
                count(1, 0, 1, 2, 1),
                Some(2),
                Some(12),
            )
            .is_err()
        );
        assert!(
            validate_marker_counts(
                count(3, 1, 3, 2, 1),
                count(2, 0, 2, 2, 1),
                count(1, 0, 1, 2, 1),
                Some(2),
                Some(12),
            )
            .is_err()
        );
    }

    #[test]
    fn valid_and_gap_stamps_must_match_last_valid() {
        assert!(validate_body_stamps(10, 10).is_ok());
        assert!(validate_body_stamps(9, 10).is_err());
    }

    #[test]
    fn replay_health_monitor_rejects_millisecond_values_outside_signed_range() {
        let mut config = fixture_config();
        config.health.down_after_ms = i64::MAX as u64 + 1;
        let error = replay_health_monitor(&config).expect_err("down_after_ms overflow");
        assert!(
            error.to_string().contains("health.down_after_ms"),
            "{error}"
        );

        let mut config = fixture_config();
        config.health.max_frame_interval_ms = i64::MAX as u64 + 1;
        let error = replay_health_monitor(&config).expect_err("max_frame_interval_ms overflow");
        assert!(
            error.to_string().contains("health.max_frame_interval_ms"),
            "{error}"
        );
    }

    #[cfg(feature = "ros")]
    fn ros_size_fixture_report(config: &DeploymentConfig) -> SourceMocapHealth {
        SourceMocapHealth {
            source: SourceId::new(config.source.source_id),
            capabilities: CapabilitySet::from_slice(&[Capability::Pose]),
            continuity: FrameContinuity::default(),
            markers: MarkerHealth::NONE,
            bodies: Vec::new(),
            state: None,
            reasons: HealthReasons::default(),
        }
    }

    #[cfg(feature = "ros")]
    #[test]
    fn ros_record_size_estimate_tracks_encoded_records_with_bounded_slack() {
        for (size_x, size_y) in [(1, 1), (7, 3), (1024, 1024)] {
            let mut config = fixture_config();
            config.ros.size_x = size_x;
            config.ros.size_y = size_y;
            let mut report = ros_size_fixture_report(&config);
            // The widest tracking-frame counter the diagnostics can print.
            report.continuity.frames = u64::MAX;
            let (_, records) =
                build_ros_products(&config, Timestamp::ORIGIN, &report).expect("ROS products");
            let estimate = estimate_ros_records_size(&config).expect("size estimate");
            assert!(
                estimate >= records.len(),
                "estimate {estimate} must cover encoded records {} for {size_x}x{size_y}",
                records.len()
            );
            assert!(
                estimate - records.len() <= 256,
                "estimate {estimate} exceeds encoded records {} by more than 256 bytes for {size_x}x{size_y}",
                records.len()
            );
        }
    }

    #[cfg(feature = "ros")]
    #[test]
    fn tight_ros_size_estimate_allows_limit_between_actual_and_old_bound() {
        let config = fixture_config();
        let report = ros_size_fixture_report(&config);
        let (_, records) =
            build_ros_products(&config, Timestamp::ORIGIN, &report).expect("ROS products");
        let actual_export_bytes = records.len() + 1024;
        let mut limited = config.clone();
        limited.limits.max_export_bytes = actual_export_bytes;
        let existing = ProductFamily::new(1, b"existing-1", vec![0], 1).expect("family");
        let exclusions = ProductFamily::new(2, b"existing-2", vec![0], 1).expect("family");
        let health = ProductFamily::new(3, b"existing-3", vec![0], 1).expect("family");
        let mut built = false;
        let result = build_after_export_size_preflight(
            &limited,
            [&existing, &exclusions, &health],
            estimate_ros_records_size(&limited).expect("size estimate"),
            || {
                built = true;
                Ok(())
            },
        );
        assert!(
            result.is_ok(),
            "actual-size limit should pass preflight: {result:?}"
        );
        assert!(built, "preflight must reach ROS product construction");
        assert!(
            actual_export_bytes
                < records.len() + 4096 + 64 * limited.ros.size_x * limited.ros.size_y,
            "limit must remain below the former 64-byte-per-cell estimate"
        );
    }

    #[cfg(feature = "ros")]
    #[test]
    fn oversized_export_is_rejected_before_ros_product_construction() {
        let mut config = fixture_config();
        config.limits.max_export_bytes = 0;
        let poses =
            ProductFamily::new(1, b"AUGAEXP/1/poses", Vec::new(), 0).expect("pose family fixture");
        let exclusions = ProductFamily::new(2, b"AUGAEXP/1/exclusions", Vec::new(), 0)
            .expect("exclusion family fixture");
        let health = ProductFamily::new(3, b"AUGAEXP/1/health", Vec::new(), 0)
            .expect("health family fixture");
        let mut constructed = false;

        let error =
            build_after_export_size_preflight(&config, [&poses, &exclusions, &health], 1, || {
                constructed = true;
                Ok(())
            })
            .expect_err("oversized export must fail its preflight");

        assert!(matches!(error, ExportError::ExportLimit { limit: 0 }));
        assert!(!constructed, "ROS construction closure must not run");
    }

    #[cfg(feature = "ros")]
    fn fixture_with_final_gap() -> Vec<u8> {
        fixture_with_options(
            true,
            crate::config::CORRECTED_STAMP_PROVENANCE,
            "none",
            true,
            None,
        )
    }

    fn fixture_with_nonfinite_position(value: f64) -> Vec<u8> {
        fixture_with_options(
            true,
            crate::config::CORRECTED_STAMP_PROVENANCE,
            "none",
            false,
            Some(value),
        )
    }

    fn fixture_with_options(
        all_valid: bool,
        provenance: &str,
        calibration_content: &str,
        final_gap: bool,
        nonfinite_position: Option<f64>,
    ) -> Vec<u8> {
        let mut config = fixture_config();
        config.clock.stamp_provenance = provenance.to_owned();
        config.calibration.content = calibration_content.to_owned();
        let canonical = config.canonical_toml().expect("fixture config");
        let hash = ConfigHash::of(&config).expect("fixture hash");
        let header = SessionHeader::new(hash, canonical).with_calibration(Vec::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        let clock = SessionEvent::Clock {
            source: SourceId::new(1),
            model: auga_core::ClockModel {
                offset: Duration::ZERO,
                drift_ppm: 0.0,
                confidence: Probability::new(0.5).expect("confidence"),
                updated: Timestamp::ORIGIN,
            },
        };
        recorder.record(&clock).expect("clock");
        let stamps = [0_i64, 10_000_000, 20_000_000, 50_000_000];
        for (seq, nanos) in stamps.into_iter().enumerate() {
            let include_pose = seq != 2 && !(final_gap && seq == 3);
            let payload = if include_pose {
                // Malformed stored poses must be built at the byte boundary;
                // the public pose constructor refuses non-finite components.
                let x = if nonfinite_position.is_some() && seq == 0 {
                    123.456
                } else {
                    seq as f64 * 0.01
                };
                Payload::Poses(vec![auga_core::RigidBodySample {
                    body: BodyId::new(if all_valid { 7 } else { 8 }),
                    stamp: Timestamp::from_nanos(nanos),
                    pose: Pose::<Body, World>::from_parts(
                        BodyId::new(if all_valid { 7 } else { 8 }),
                        (),
                        [x, 0.0, 0.0],
                        Rotation::identity(),
                    )
                    .expect("finite pose"),
                    mean_marker_error: 0.001,
                }])
            } else {
                Payload::Poses(Vec::new())
            };
            let observation = SessionEvent::Observation(Observation {
                source: SourceId::new(1),
                seq: seq as u64,
                stamp: Timestamp::from_nanos(nanos),
                payload,
            });
            recorder.record(&observation).expect("observation");
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: seq as u64,
                    stamp: Timestamp::from_nanos(nanos),
                    payload: Payload::Markers(Vec::new()),
                }))
                .expect("markers");
        }
        let mut bytes = recorder.finish().expect("session");
        if let Some(value) = nonfinite_position {
            let needle: Vec<_> = [123.456_f64, 0.0, 0.0]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect();
            let hits: Vec<_> = bytes
                .windows(needle.len())
                .enumerate()
                .filter(|(_, window)| *window == needle)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(hits.len(), 1, "unique encoded pose translation");
            bytes[hits[0]..hits[0] + 8].copy_from_slice(&value.to_le_bytes());
            let end = bytes.len() - 32;
            let checksum = *blake3::hash(&bytes[..end]).as_bytes();
            bytes[end..].copy_from_slice(&checksum);
        }
        bytes
    }

    // The affine no-double-mapping sentinel is intentionally ROS-scoped: it
    // inspects exported pose bytes, which do not exist in the no-ROS facade.
    #[cfg(feature = "ros")]
    fn affine_sentinel_fixture() -> Vec<u8> {
        let mut config = fixture_config();
        config.clock.observed_basis = "min_delay_envelope".to_owned();
        config.clock.observed_sigma_secs = 0.005;
        let canonical = config.canonical_toml().expect("fixture config");
        let hash = ConfigHash::of(&config).expect("fixture hash");
        let header = SessionHeader::new(hash, canonical).with_calibration(Vec::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        recorder
            .record(&SessionEvent::Clock {
                source: SourceId::new(1),
                model: auga_core::ClockModel {
                    offset: Duration::from_millis(20),
                    drift_ppm: 1_000.0,
                    confidence: Probability::new(0.5).expect("confidence"),
                    updated: Timestamp::ORIGIN,
                },
            })
            .expect("clock");
        for (seq, nanos) in [1_021_000_000_i64, 1_031_000_000].into_iter().enumerate() {
            let stamp = Timestamp::from_nanos(nanos);
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: seq as u64,
                    stamp,
                    payload: Payload::Poses(vec![auga_core::RigidBodySample {
                        body: BodyId::new(7),
                        stamp,
                        pose: Pose::<Body, World>::from_parts(
                            BodyId::new(7),
                            (),
                            [seq as f64 * 0.01, 0.0, 0.0],
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        mean_marker_error: 0.001,
                    }]),
                }))
                .expect("pose observation");
        }
        recorder.finish().expect("session")
    }

    /// Body-7 pose observations `(seq, stamp ns, x)` under the affine
    /// sentinel's clock configuration with an identity clock model.
    #[cfg(feature = "ros")]
    fn pose_fixture(samples: &[(u64, i64, f64)]) -> Vec<u8> {
        let mut config = fixture_config();
        config.clock.observed_basis = "min_delay_envelope".to_owned();
        config.clock.observed_sigma_secs = 0.005;
        let canonical = config.canonical_toml().expect("fixture config");
        let hash = ConfigHash::of(&config).expect("fixture hash");
        let header = SessionHeader::new(hash, canonical).with_calibration(Vec::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        recorder
            .record(&SessionEvent::Clock {
                source: SourceId::new(1),
                model: auga_core::ClockModel {
                    offset: Duration::ZERO,
                    drift_ppm: 0.0,
                    confidence: Probability::new(0.5).expect("confidence"),
                    updated: Timestamp::ORIGIN,
                },
            })
            .expect("clock");
        for &(seq, nanos, x) in samples {
            let stamp = Timestamp::from_nanos(nanos);
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq,
                    stamp,
                    payload: Payload::Poses(vec![auga_core::RigidBodySample {
                        body: BodyId::new(7),
                        stamp,
                        pose: Pose::<Body, World>::from_parts(
                            BodyId::new(7),
                            (),
                            [x, 0.0, 0.0],
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        mean_marker_error: 0.001,
                    }]),
                }))
                .expect("pose observation");
        }
        recorder.finish().expect("session")
    }

    #[cfg(feature = "ros")]
    fn fixture_with_duplicate_residuals() -> Vec<u8> {
        let config = fixture_config();
        let canonical = config.canonical_toml().expect("fixture config");
        let hash = ConfigHash::of(&config).expect("fixture hash");
        let header = SessionHeader::new(hash, canonical).with_calibration(Vec::new());
        let mut recorder = SessionRecorder::new(header).expect("recorder");
        recorder
            .record(&SessionEvent::Clock {
                source: SourceId::new(1),
                model: auga_core::ClockModel {
                    offset: Duration::ZERO,
                    drift_ppm: 0.0,
                    confidence: Probability::new(0.5).expect("confidence"),
                    updated: Timestamp::ORIGIN,
                },
            })
            .expect("clock");
        for (seq, (nanos, residuals)) in [
            (0_i64, vec![0.02_f64, 0.02, 0.02]),
            (10_000_000_i64, vec![0.02]),
        ]
        .into_iter()
        .enumerate()
        {
            let samples = residuals
                .into_iter()
                .enumerate()
                .map(
                    |(sample_index, mean_marker_error)| auga_core::RigidBodySample {
                        body: BodyId::new(7),
                        stamp: Timestamp::from_nanos(nanos),
                        pose: Pose::<Body, World>::from_parts(
                            BodyId::new(7),
                            (),
                            [seq as f64 * 0.01 + sample_index as f64, 0.0, 0.0],
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        mean_marker_error,
                    },
                )
                .collect();
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: seq as u64,
                    stamp: Timestamp::from_nanos(nanos),
                    payload: Payload::Poses(samples),
                }))
                .expect("poses");
        }
        recorder.finish().expect("session")
    }

    fn fixture_monitor(config: &DeploymentConfig) -> MocapHealthMonitor {
        let descriptor = SourceDescriptor {
            source: SourceId::new(config.source.source_id),
            provenance: DeviceProvenance {
                vendor: Some(config.identity.application_name.clone()),
                model: Some(config.identity.protocol_version.clone()),
                serial: None,
                firmware: Some(config.identity.server_version.clone()),
                deployment: Some(config.source.deployment.clone()),
            },
            capabilities: CapabilitySet::from_slice(&[
                Capability::OpticalTracking,
                Capability::Pose,
                Capability::Markers,
            ]),
            nominal_rate_hz: Some(
                PositiveFinite::new(config.source.nominal_rate_hz).expect("rate"),
            ),
            calibration: Some(auga_core::CalibrationRef::new(
                config.calibration.reference.clone(),
            )),
            shutter: None,
        };
        let policy = auga_io::HealthPolicy::new(
            config.health.residual_spike_m,
            config.health.degraded_gap_frames,
            Duration::from_millis(
                i64::try_from(config.health.down_after_ms).expect("down_after_ms range"),
            ),
            Duration::from_millis(
                i64::try_from(config.health.max_frame_interval_ms)
                    .expect("max_frame_interval_ms range"),
            ),
        )
        .expect("health policy");
        MocapHealthMonitor::new(&descriptor, policy).expect("monitor")
    }

    fn monitored_fixture_report(bytes: &[u8], config: &DeploymentConfig) -> SourceMocapHealth {
        let replayer = SessionReplayer::open(bytes).expect("session");
        let mut monitor = fixture_monitor(config);
        for event in replayer.events() {
            monitor.observe_event(event).expect("health fold");
        }
        monitor.report()
    }

    #[cfg(feature = "ros")]
    fn rebuilt_fixture_export(
        products: &ReplayProducts,
        families: Vec<ProductFamily>,
    ) -> Result<ExportBundle, ExportError> {
        let config = fixture_config();
        let config_hash = ConfigHash::of(&config).expect("fixture hash");
        let calibration_hash = SessionHash::from_bytes(products.export.calibration_hash);
        let session_hash = SessionHash::from_bytes(products.export.session_hash);
        ExportBundle::new(
            config_hash,
            calibration_hash,
            session_hash,
            &config,
            families,
            usize::MAX,
        )
    }

    #[cfg(feature = "ros")]
    fn producer_cloud_payload(height: f32, sigma: f32) -> Vec<u8> {
        let config = fixture_config();
        let column = DemColumn::new(config.ros.window_x, config.ros.window_y);
        let window = DemWindow::new(column, 1, 1, config.ros.resolution_m).expect("window");
        let cell = DemCell::Observed {
            estimate: SurfaceEstimate {
                height,
                sigma: PositiveFinite::new(sigma).expect("sigma"),
                sources: NonEmptySourceMask::new(1).expect("source"),
            },
            age: Duration::ZERO,
        };
        let cloud = point_cloud2(
            &window,
            &[(column, cell)],
            header(Timestamp::ORIGIN, &config.ros.frame_id).expect("header"),
        )
        .expect("point cloud");
        let variance = f32::from_le_bytes(cloud.data[12..16].try_into().expect("variance"));
        assert_eq!(
            f32::from_le_bytes(cloud.data[8..12].try_into().expect("height")).to_bits(),
            height.to_bits(),
            "producer height bits before CDR encoding"
        );
        assert_eq!(
            variance.to_bits(),
            (sigma * sigma).to_bits(),
            "producer variance bits before CDR encoding"
        );
        cdr::encode(&RosMessage::PointCloud2(cloud)).expect("CDR")
    }

    #[cfg(feature = "ros")]
    fn producer_negative_zero_cloud_payload() -> Vec<u8> {
        producer_cloud_payload(-0.0, 0.1)
    }

    #[cfg(feature = "ros")]
    fn producer_underflow_cloud_payload() -> Vec<u8> {
        producer_cloud_payload(0.25, 1.0e-30)
    }

    #[cfg(feature = "ros")]
    fn producer_grid_payload() -> Vec<u8> {
        let config = fixture_config();
        let origin = DemColumn::new(config.ros.window_x, config.ros.window_y);
        let window = DemWindow::new(origin, 2, 2, config.ros.resolution_m).expect("window");
        let observed = DemCell::Observed {
            estimate: SurfaceEstimate {
                height: -0.0,
                // A positive f32 sigma can square to finite zero.  This is
                // valid producer output and must remain accepted.
                sigma: PositiveFinite::new(1.0e-30).expect("sigma"),
                sources: NonEmptySourceMask::new(1).expect("source"),
            },
            age: Duration::ZERO,
        };
        let stale = DemCell::Stale {
            estimate: SurfaceEstimate {
                height: 0.5,
                sigma: PositiveFinite::new(0.1).expect("sigma"),
                sources: NonEmptySourceMask::new(1).expect("source"),
            },
            age: Duration::from_secs(2),
        };
        let cells = vec![
            (origin, observed),
            (DemColumn::new(origin.x, origin.y + 1), stale),
            (
                DemColumn::new(origin.x + 1, origin.y),
                DemCell::Unobserved {
                    reason: UnobservedReason::NeverObserved,
                },
            ),
        ];
        let grid = grid_map(
            &window,
            &cells,
            header(Timestamp::ORIGIN, &config.ros.frame_id).expect("header"),
        )
        .expect("GridMap");
        // The observed cell is index 3 for this 2×2 column-major window.
        // Assert producer bits before CDR encoding: signed-zero height and a
        // positive f32 sigma whose square underflows to zero are both valid.
        assert_eq!(grid.data[0].data[3].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(grid.data[1].data[3].to_bits(), 0.0_f32.to_bits());
        assert_eq!(grid.data[2].data, vec![-1.0, 2.0, 0.0, 1.0]);
        assert_eq!(grid.data[3].data[3].to_bits(), 0.0_f32.to_bits());
        cdr::encode(&RosMessage::GridMap(grid)).expect("CDR")
    }

    #[cfg(feature = "ros")]
    fn health_offsets(records: &[u8]) -> (usize, usize) {
        let mut cursor = FamilyCursor::new(records);
        assert_eq!(cursor.take(4).expect("clock tag"), b"CLK1");
        cursor.u8().expect("tier");
        let basis_len = cursor.u32().expect("basis length") as usize;
        cursor.take(basis_len).expect("basis");
        cursor.f64().expect("sigma");
        cursor.u32().expect("source");
        for _ in 0..9 {
            cursor.u64().expect("continuity");
        }
        cursor.option_u64().expect("first sequence");
        cursor.option_u64().expect("last sequence");
        cursor.option_i64().expect("longest interval");
        cursor.marker_count().expect("total markers");
        cursor.marker_count().expect("labelled markers");
        cursor.marker_count().expect("unlabelled markers");
        cursor.option_u64().expect("distinct labels");
        cursor.option_i64().expect("latest marker");
        assert_eq!(cursor.u64().expect("body count"), 1);
        cursor.u32().expect("body id");
        match cursor.u8().expect("validity") {
            1 => {
                cursor.i64().expect("valid stamp");
                cursor.u64().expect("valid sequence");
            }
            2 => {
                cursor.u64().expect("gap frames");
                cursor.i64().expect("last valid");
            }
            flag => panic!("unexpected validity flag {flag}"),
        }
        let counters = cursor.position;
        for _ in 0..6 {
            cursor.u64().expect("body counter");
        }
        cursor.residual("residual").expect("residual");
        cursor
            .residual("maximum residual")
            .expect("maximum residual");
        cursor.i64().expect("first valid");
        cursor.i64().expect("last valid");
        let state = cursor.position;
        (counters, state)
    }

    #[cfg(feature = "ros")]
    fn grid_layer_cell_offset(payload: &[u8], wanted_layer: usize, cell: usize) -> usize {
        let mut cursor = CdrCursor::new(payload).expect("CDR");
        validate_cdr_header(&mut cursor, "map").expect("header");
        for _ in 0..3 {
            cursor.f64().expect("GridMap dimensions");
        }
        for _ in 0..3 {
            cursor.f64().expect("GridMap position");
        }
        for _ in 0..4 {
            cursor.f64().expect("GridMap orientation");
        }
        assert_eq!(cursor.sequence_len("layers").expect("layers"), 4);
        for _ in 0..4 {
            cursor.string("layer").expect("layer");
        }
        assert_eq!(
            cursor.sequence_len("basic layers").expect("basic layers"),
            1
        );
        cursor.string("basic layer").expect("basic layer");
        assert_eq!(cursor.sequence_len("data").expect("data"), 4);
        for layer in 0..4 {
            assert_eq!(cursor.sequence_len("dimensions").expect("dimensions"), 2);
            cursor.string("first dimension").expect("first dimension");
            cursor.u32().expect("columns");
            cursor.u32().expect("column stride");
            cursor.string("second dimension").expect("second dimension");
            cursor.u32().expect("rows");
            cursor.u32().expect("row stride");
            cursor.u32().expect("offset");
            let count = cursor.sequence_len("layer data").expect("layer data");
            if layer == wanted_layer {
                assert!(cell < count);
                return 4 + cursor.position + cell * 4;
            }
            for _ in 0..count {
                cursor.f32().expect("layer value");
            }
        }
        panic!("GridMap layer out of range");
    }

    #[cfg(feature = "ros")]
    fn point_cloud_data_offset(payload: &[u8]) -> usize {
        let mut cursor = CdrCursor::new(payload).expect("CDR");
        validate_cdr_header(&mut cursor, "map").expect("header");
        cursor.u32().expect("height");
        cursor.u32().expect("width");
        let fields = cursor.sequence_len("fields").expect("fields");
        for _ in 0..fields {
            cursor.string("field name").expect("field name");
            cursor.u32().expect("field offset");
            cursor.u8().expect("field datatype");
            cursor.u32().expect("field count");
        }
        cursor.bool("bigendian").expect("bigendian");
        cursor.u32().expect("point step");
        cursor.u32().expect("row step");
        let data_len = cursor.sequence_len("data").expect("data");
        assert!(data_len >= 20);
        4 + cursor.position
    }

    #[test]
    #[cfg(feature = "ros")]
    fn rejects_interior_nul_in_ros_strings() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let mut families = products.export.families.clone();
        assert!(rebuilt_fixture_export(&products, families.clone()).is_ok());
        corrupt_ros_payload(&mut families[3].records, 2, |payload| {
            let length = u32::from_le_bytes(payload[12..16].try_into().expect("length"));
            assert_eq!(length, 4);
            payload[17] = 0;
        });
        families[3].hash = family_hash(4, &families[3].records);
        assert!(
            rebuilt_fixture_export(&products, families).is_err(),
            "interior NUL must be refused"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn every_ros_product_header_must_match_configured_frame_id() {
        let products = replay_session(&fixture(true)).expect("fixture");
        for product_index in 0..3 {
            let mut families = products.export.families.clone();
            corrupt_ros_payload(&mut families[3].records, product_index, |payload| {
                let mut cursor = 0_usize;
                cdr_i32(payload, &mut cursor);
                cdr_u32(payload, &mut cursor);
                let span = cdr_string_span(payload, &mut cursor);
                assert_eq!(&payload[span.clone()], b"map");
                payload[span].copy_from_slice(b"bad");
            });
            families[3].hash = family_hash(4, &families[3].records);
            assert!(
                rebuilt_fixture_export(&products, families).is_err(),
                "ROS product {product_index} must match config frame_id"
            );
        }
    }

    #[test]
    #[cfg(feature = "ros")]
    fn rejects_interior_nul_in_nested_diagnostic_strings() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let baseline = products.export.families.clone();
        let (_, payload_start, payload_len) = ros_payload_location(&baseline[3].records, 2);
        let payload = &baseline[3].records[payload_start..payload_start + payload_len];
        let spans = diagnostic_string_spans(payload);
        for wanted in ["status.name", "status.message", "key", "value"] {
            let (start, end) = spans
                .iter()
                .find(|(kind, range)| *kind == wanted && range.len() > 1)
                .map(|(_, range)| (range.start, range.end))
                .unwrap_or_else(|| panic!("nested diagnostic {wanted} string is absent"));
            let mut families = baseline.clone();
            corrupt_ros_payload(&mut families[3].records, 2, |payload| {
                let bytes = &mut payload[start..end];
                bytes[bytes.len() / 2] = 0;
            });
            families[3].hash = family_hash(4, &families[3].records);
            assert!(
                rebuilt_fixture_export(&products, families).is_err(),
                "nested diagnostic {wanted} interior NUL must be refused"
            );
        }
    }

    #[test]
    fn cdr_reader_accepts_valid_strings_and_refuses_bad_lengths_without_ros() {
        let payload = |length: u32, bytes: &[u8]| {
            let mut out = vec![0, 1, 0, 0];
            out.extend_from_slice(&length.to_le_bytes());
            out.extend_from_slice(bytes);
            out
        };

        let empty_payload = payload(1, &[0]);
        let mut empty = CdrCursor::new(&empty_payload).expect("empty CDR");
        assert_eq!(empty.string("empty").expect("empty string"), b"");
        empty.finish().expect("empty framing");

        let non_ascii_payload = payload(3, "é\0".as_bytes());
        let mut non_ascii = CdrCursor::new(&non_ascii_payload).expect("UTF-8 CDR");
        assert_eq!(
            non_ascii.string("non_ascii").expect("UTF-8 string"),
            "é".as_bytes()
        );
        non_ascii.finish().expect("UTF-8 framing");

        let trailing_nul_payload = payload(4, b"abc\0");
        let mut trailing_nul = CdrCursor::new(&trailing_nul_payload).expect("NUL CDR");
        assert_eq!(
            trailing_nul.string("trailing_nul").expect("trailing NUL"),
            b"abc"
        );

        for (name, malformed) in [
            ("zero_length", payload(0, &[])),
            ("missing_final_nul", payload(3, b"abc")),
            ("interior_nul", payload(4, b"a\0b\0")),
            ("truncated", payload(4, b"a\0")),
        ] {
            let mut cursor = CdrCursor::new(&malformed).expect("malformed CDR envelope");
            assert!(
                cursor.string(name).is_err(),
                "{name} must be refused by the bounded reader"
            );
        }

        assert!(validate_ros_f32(-0.0, "signed_zero", false).is_ok());
        assert!(validate_ros_f64(-0.0, "signed_zero", false).is_ok());
        assert!(validate_ros_f32(f32::INFINITY, "finite", false).is_err());
        assert!(validate_ros_f64(f64::INFINITY, "finite", false).is_err());
        assert!(validate_canonical_f32(-0.0, "canonical_zero", false, false).is_err());
        assert!(validate_canonical_f64(-0.0, "canonical_zero", false, false).is_err());
    }

    #[test]
    fn health_encoder_and_reader_remain_available_without_ros() {
        let config = fixture_config();
        let report = monitored_fixture_report(&fixture(true), &config);
        let records = encode_health_records(&ClockEvidence::from_config(&config), &report)
            .expect("health encoding");
        let family = ProductFamily::new(3, b"AUGAEXP/1/health", records, 1).expect("health family");
        assert!(
            validate_health_family(
                &family,
                config.source.source_id,
                config.body.id,
                config.clock.observed_tier,
                &config.clock.observed_basis,
                config.clock.observed_sigma_secs,
            )
            .is_ok()
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn public_constructor_rejects_measured_point_cloud_even_with_signed_zero() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let mut families = products.export.families.clone();
        assert!(rebuilt_fixture_export(&products, families.clone()).is_ok());
        replace_ros_payload(
            &mut families[3].records,
            1,
            producer_negative_zero_cloud_payload(),
        );
        families[3].hash = family_hash(4, &families[3].records);
        assert!(
            rebuilt_fixture_export(&products, families)
                .expect_err("mocap replay export must reject measured terrain points")
                .to_string()
                .contains("cannot contain measured terrain points"),
            "finite signed zero does not establish terrain provenance"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn public_constructor_rejects_measured_point_cloud_from_any_source() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let mut positive = products.export.families.clone();
        let positive_payload = producer_cloud_payload(0.25, 0.1);
        let positive_offset = point_cloud_data_offset(&positive_payload);
        let positive_variance = f32::from_le_bytes(
            positive_payload[positive_offset + 12..positive_offset + 16]
                .try_into()
                .expect("variance"),
        );
        replace_ros_payload(&mut positive[3].records, 1, positive_payload.clone());
        assert_eq!(positive_variance.to_bits(), (0.1_f32 * 0.1).to_bits());
        positive[3].hash = family_hash(4, &positive[3].records);
        assert!(
            rebuilt_fixture_export(&products, positive.clone()).is_err(),
            "positive-looking measured points lack replay provenance"
        );

        let mut underflow = positive.clone();
        replace_ros_payload(
            &mut underflow[3].records,
            1,
            producer_underflow_cloud_payload(),
        );
        let mut underflow_bits = None;
        corrupt_ros_payload(&mut underflow[3].records, 1, |payload| {
            let offset = point_cloud_data_offset(payload);
            underflow_bits = Some(u32::from_le_bytes(
                payload[offset + 12..offset + 16]
                    .try_into()
                    .expect("underflow variance"),
            ));
        });
        assert_eq!(underflow_bits, Some(0.0_f32.to_bits()));
        underflow[3].hash = family_hash(4, &underflow[3].records);
        assert!(
            rebuilt_fixture_export(&products, underflow).is_err(),
            "variance encoding cannot establish replay provenance"
        );

        let mut negative = positive;
        corrupt_ros_payload(&mut negative[3].records, 1, |payload| {
            let offset = point_cloud_data_offset(payload);
            payload[offset + 12..offset + 16].copy_from_slice(&(-1.0_f32).to_le_bytes());
        });
        negative[3].hash = family_hash(4, &negative[3].records);
        assert!(
            rebuilt_fixture_export(&products, negative).is_err(),
            "negative finite PointCloud2 variance must be refused"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn rejects_grid_map_state_measurement_mismatch() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let mut families = products.export.families.clone();
        assert!(rebuilt_fixture_export(&products, families.clone()).is_ok());
        corrupt_ros_payload(&mut families[3].records, 0, |payload| {
            let offset = grid_layer_cell_offset(payload, 2, 0);
            payload[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
        });
        families[3].hash = family_hash(4, &families[3].records);
        assert!(
            rebuilt_fixture_export(&products, families).is_err(),
            "measured state with unobserved numerical layers must be refused"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn accepts_all_grid_map_states_and_underflowed_variance() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let mut families = products.export.families.clone();
        replace_ros_payload(&mut families[3].records, 0, producer_grid_payload());
        families[3].hash = family_hash(4, &families[3].records);
        let valid = rebuilt_fixture_export(&products, families.clone());
        assert!(
            valid.is_ok(),
            "all producer states must be valid: {valid:?}"
        );

        for (cell, state) in [(3_usize, 0.0_f32), (1, 0.0), (2, 1.0), (0, 2.0)] {
            let mut mismatched = families.clone();
            corrupt_ros_payload(&mut mismatched[3].records, 0, |payload| {
                let offset = grid_layer_cell_offset(payload, 2, cell);
                payload[offset..offset + 4].copy_from_slice(&state.to_le_bytes());
            });
            mismatched[3].hash = family_hash(4, &mismatched[3].records);
            let result = rebuilt_fixture_export(&products, mismatched);
            assert!(result.is_err(), "cell {cell} with state {state} must fail");
        }

        let mut reverse = families.clone();
        corrupt_ros_payload(&mut reverse[3].records, 0, |payload| {
            let offset = grid_layer_cell_offset(payload, 0, 2);
            payload[offset..offset + 4].copy_from_slice(&0.25_f32.to_le_bytes());
        });
        reverse[3].hash = family_hash(4, &reverse[3].records);
        assert!(
            rebuilt_fixture_export(&products, reverse).is_err(),
            "an unmeasured state cannot carry a finite elevation"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn health_partition_is_saturating_and_residual_counts_are_independent() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let families = products.export.families.clone();
        let (counters, _) = health_offsets(&families[2].records);

        let mut saturated = families.clone();
        for (index, value) in [
            (0_usize, u64::MAX), // pose frames
            (1, u64::MAX),       // valid frames
            (2, 1),              // gap frames; MAX.saturating_add(1) == MAX
            (3, 1),              // longest gap
            (4, u64::MAX),       // residual readings, not frames
            (5, u64::MAX),       // malformed readings, not frames
        ] {
            let start = counters + index * 8;
            saturated[2].records[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }
        saturated[2].hash = family_hash(3, &saturated[2].records);
        assert!(
            rebuilt_fixture_export(&products, saturated).is_ok(),
            "saturating frame partition and independent residual counts are valid"
        );

        for (pose, valid, gap, longest) in [
            (4_u64, 5_u64, 0_u64, 0_u64), // valid subset
            (4, 3, 5, 0),                 // gap subset
            (4, 2, 1, 1),                 // partition
            (4, 3, 1, 2),                 // longest gap <= gap evidence
        ] {
            let mut invalid = families.clone();
            for (index, value) in [(0, pose), (1, valid), (2, gap), (3, longest)] {
                let start = counters + index * 8;
                invalid[2].records[start..start + 8].copy_from_slice(&value.to_le_bytes());
            }
            invalid[2].hash = family_hash(3, &invalid[2].records);
            assert!(
                rebuilt_fixture_export(&products, invalid).is_err(),
                "invalid frame relationship ({pose}, {valid}, {gap}, {longest}) must fail"
            );
        }

        let mut invalid_current_gap = families;
        invalid_current_gap[2].records[counters - 17] = 2;
        invalid_current_gap[2].records[counters - 16..counters - 8]
            .copy_from_slice(&2_u64.to_le_bytes());
        invalid_current_gap[2].hash = family_hash(3, &invalid_current_gap[2].records);
        assert!(
            rebuilt_fixture_export(&products, invalid_current_gap).is_err(),
            "current gap cannot exceed longest gap evidence"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn duplicate_monitor_readings_survive_health_encoder_and_public_constructor() {
        let bytes = fixture_with_duplicate_residuals();
        let products = replay_session(&bytes).expect("duplicate-residual fixture");
        assert_eq!(products.poses.count, 2, "one record per body and frame");
        assert_eq!(
            f64::from_bits(u64::from_le_bytes(
                products.poses.records[12..20]
                    .try_into()
                    .expect("first pose x framing")
            )),
            2.0,
            "last duplicate sample in the frame wins"
        );
        let config = fixture_config();
        let report = monitored_fixture_report(&bytes, &config);
        let body = report.body(BodyId::new(config.body.id)).expect("body row");
        assert!(
            body.residual_spikes > body.pose_frames,
            "duplicate readings must exceed pose frames: spikes={} pose_frames={}",
            body.residual_spikes,
            body.pose_frames
        );
        let records = encode_health_records(&ClockEvidence::from_config(&config), &report)
            .expect("health encoding");
        let health = ProductFamily::new(3, b"AUGAEXP/1/health", records, 1).expect("health family");
        let mut families = products.export.families.clone();
        families[2] = health;
        let rebuilt = ExportBundle::new(
            products.config_hash,
            SessionHash::from_bytes(products.export.calibration_hash),
            SessionHash::from_bytes(products.export.session_hash),
            &config,
            families,
            usize::MAX,
        );
        assert!(
            rebuilt.is_ok(),
            "valid duplicate-reading health evidence must remain constructible: {rebuilt:?}"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn rejects_absent_health_state_with_body_evidence() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let mut families = products.export.families.clone();
        assert!(rebuilt_fixture_export(&products, families.clone()).is_ok());
        let (_, state) = health_offsets(&families[2].records);
        families[2].records[state] = 0;
        families[2].records.drain(state + 1..state + 9);
        families[2].hash = family_hash(3, &families[2].records);
        assert!(
            rebuilt_fixture_export(&products, families).is_err(),
            "body evidence cannot carry absent source state"
        );
    }

    #[test]
    #[cfg(feature = "ros")]
    fn rejects_body_frame_counter_outside_partition() {
        let products = replay_session(&fixture(true)).expect("fixture");
        let mut families = products.export.families.clone();
        assert!(rebuilt_fixture_export(&products, families.clone()).is_ok());
        let (counters, _) = health_offsets(&families[2].records);
        families[2].records[counters + 8..counters + 16].copy_from_slice(&5_u64.to_le_bytes());
        families[2].hash = family_hash(3, &families[2].records);
        assert!(
            rebuilt_fixture_export(&products, families).is_err(),
            "valid frame count cannot exceed the pose-frame denominator"
        );
    }

    #[test]
    fn a_plan_with_only_reported_windows_still_has_exclusion_records() {
        use auga_core::{GapReason, Pose, RigidBodySample, Rotation};
        use auga_fusion::dynamics::UncoveredReason;
        let body = BodyId::new(7);
        let hulls = [Hull::new(
            body,
            "test",
            vec![
                HullPart::new(
                    "box",
                    Primitive::Box(BoxShape::new([0.1; 3]).expect("box")),
                    [0.0; 3],
                    Rotation::identity(),
                    GeometryProvenance::Assumed,
                )
                .expect("part"),
            ],
            InflationPolicy::new(0.0, 0.0, 1.0).expect("inflation"),
        )
        .expect("hull")];
        let mut poses = PoseBuffer::new();
        // 5 m in 10 ms is 500 m/s, far beyond the declared envelope: the
        // interval is falsified, so the plan emits no volume.
        for (ms, x) in [(0_i64, 0.0), (10, 5.0)] {
            poses
                .ingest(RigidBodySample {
                    body,
                    stamp: Timestamp::from_nanos(ms * 1_000_000),
                    pose: Pose::<Body, World>::from_parts(
                        body,
                        (),
                        [x, 0.0, 0.0],
                        Rotation::identity(),
                    )
                    .expect("finite pose"),
                    mean_marker_error: 0.001,
                })
                .expect("sample");
        }
        let params = HullPolicyParams::new(
            Duration::from_millis(50),
            1,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        )
        .expect("params");
        let (from, until) = (Timestamp::from_nanos(0), Timestamp::from_nanos(10_000_000));
        let falsified = MocapHull::new(&hulls, &poses, params).plan(from, until);
        assert!(falsified.exclusions().is_empty());
        assert_eq!(
            falsified
                .uncovered()
                .iter()
                .map(|window| window.reason)
                .collect::<Vec<_>>(),
            vec![UncoveredReason::Interval(GapReason::Falsified)]
        );
        assert!(has_exclusion_records(&falsified));
        let none = MocapHull::new(&[], &poses, params).plan(from, until);
        assert!(none.exclusions().is_empty() && none.uncovered().is_empty());
        assert!(!has_exclusion_records(&none));

        let two_hulls = [hulls[0].clone(), hulls[0].clone()];
        let budget_params = HullPolicyParams::new(
            Duration::from_nanos(1),
            HullPolicyParams::MAX_SUBSTEPS,
            GapPolicy::DropCoverage,
            HullPolicyParams::SUPPRESS,
        )
        .expect("budget params");
        let budget_window = (Timestamp::from_nanos(0), Timestamp::from_nanos(500_001));
        let over_budget = MocapHull::new(&two_hulls, &poses, budget_params)
            .plan(budget_window.0, budget_window.1);
        let encoded = encode_exclusion_records(&over_budget);
        // Both hulls share one body, so the fallback reports one window.
        assert_eq!(encoded.len(), 22);
        for record in encoded.chunks_exact(22) {
            assert_eq!(record[0], 2);
            assert_eq!(&record[5..13], &budget_window.0.as_nanos().to_le_bytes());
            assert_eq!(&record[13..21], &budget_window.1.as_nanos().to_le_bytes());
            assert_eq!(record[21], 10);
        }
    }

    #[test]
    #[cfg(feature = "ros")]
    fn a_session_falsifying_its_envelope_exports_its_reported_windows() {
        // The duplicate-residual fixture moves 2.0 m to 0.01 m in 10 ms
        // (199 m/s) against a declared 20 m/s, so no sub-step is assessed.
        let products =
            replay_session(&fixture_with_duplicate_residuals()).expect("exports, not refused");
        let records = &products.exclusions.records;
        assert!(products.exclusions.count > 0);
        let mut cursor = 0;
        while cursor < records.len() {
            assert_eq!(records[cursor], 2, "no volume record at {cursor}");
            assert_eq!(records[cursor + 21], 8, "Interval(Falsified) at {cursor}");
            cursor += 22;
        }
        assert_eq!(cursor, records.len());
        assert_eq!(
            u64::try_from(cursor / 22).expect("count"),
            products.exclusions.count
        );
    }

    #[test]
    fn exclusion_encoding_distinguishes_retention_and_interval_refusals() {
        use auga_core::{GapReason, Pose, RigidBodySample, Rotation};
        use auga_fusion::dynamics::UncoveredReason;
        let body = BodyId::new(7);
        let hulls = [Hull::new(
            body,
            "test",
            vec![
                HullPart::new(
                    "box",
                    Primitive::Box(BoxShape::new([0.1; 3]).expect("box")),
                    [0.0; 3],
                    Rotation::identity(),
                    GeometryProvenance::Assumed,
                )
                .expect("part"),
            ],
            InflationPolicy::new(0.0, 0.0, 1.0).expect("inflation"),
        )
        .expect("hull")];
        for (code, reason, second_ms, second_x, from_ms, until_ms) in [
            (
                6_u8,
                UncoveredReason::EvictedHistory,
                10_i64,
                0.0,
                0_i64,
                10_i64,
            ),
            (
                7,
                UncoveredReason::Interval(GapReason::Dropout),
                50,
                0.0,
                0,
                50,
            ),
            (
                8,
                UncoveredReason::Interval(GapReason::Falsified),
                10,
                5.0,
                0,
                10,
            ),
            (
                9,
                UncoveredReason::Interval(GapReason::Unassessable),
                10,
                0.0,
                10,
                20,
            ),
        ] {
            let mut poses = PoseBuffer::new();
            if code == 6 {
                poses = poses.with_retention(
                    Duration::from_secs(3600),
                    core::num::NonZeroUsize::new(2).expect("count"),
                );
            }
            for (ms, x) in [(0_i64, 0.0), (second_ms, second_x)] {
                poses
                    .ingest(RigidBodySample {
                        body,
                        stamp: Timestamp::from_nanos(ms * 1_000_000),
                        pose: Pose::<Body, World>::from_parts(
                            body,
                            (),
                            [x, 0.0, 0.0],
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        mean_marker_error: 0.001,
                    })
                    .expect("sample");
            }
            if code == 6 {
                poses
                    .ingest(RigidBodySample {
                        body,
                        stamp: Timestamp::from_nanos(20_000_000),
                        pose: Pose::<Body, World>::from_parts(
                            body,
                            (),
                            [0.0; 3],
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        mean_marker_error: 0.001,
                    })
                    .expect("evicts zero");
            }
            let from = Timestamp::from_nanos(from_ms * 1_000_000);
            let until = Timestamp::from_nanos(until_ms * 1_000_000);
            let params = HullPolicyParams::new(
                Duration::from_millis(50),
                1,
                GapPolicy::DropCoverage,
                HullPolicyParams::SUPPRESS,
            )
            .expect("params");
            let mask = MocapHull::new(&hulls, &poses, params).plan(from, until);
            assert!(mask.exclusions().is_empty());
            let [window] = mask.uncovered() else {
                panic!("one refusal for {code}");
            };
            assert_eq!(window.reason, reason);
            let mut expected = vec![2];
            expected.extend_from_slice(&7_u32.to_le_bytes());
            expected.extend_from_slice(&from.as_nanos().to_le_bytes());
            expected.extend_from_slice(&until.as_nanos().to_le_bytes());
            expected.push(code);
            assert_eq!(
                encode_exclusion_records(&mask),
                expected,
                "reason {reason:?}"
            );
        }
    }

    #[test]
    #[cfg(feature = "ros")]
    fn exclusion_exports_accept_reason_codes_six_through_ten_and_reject_unknown_codes() {
        let products = replay_session(&fixture(true)).expect("fixture");
        for reason in [6_u8, 7, 8, 9, 10, 0, 11, 254] {
            let mut families = products.export.families.clone();
            // Hand-derived pipeline layout: one 61-byte volume, then four
            // 22-byte uncovered records. Each uncovered reason is byte 21.
            assert_eq!(families[1].records[61], 2);
            families[1].records[82] = reason;
            families[1].hash = family_hash(2, &families[1].records);
            let result = rebuilt_fixture_export(&products, families);
            if (6..=10).contains(&reason) {
                let export = result.unwrap_or_else(|err| panic!("reason {reason}: {err}"));
                assert!(export.bytes.starts_with(b"AUGAEXP/1"));
            } else {
                let error = result.expect_err("unknown reason must be refused");
                assert!(
                    error
                        .to_string()
                        .contains("uncovered exclusion has an unknown reason"),
                    "reason {reason}: {error}"
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "ros")]
    fn replay_emits_four_nonempty_families_and_honest_ros_absence() {
        let products = replay_session(&fixture(true)).expect("positive fixture");
        assert_eq!(products.export.magic, *b"AUGAEXP/1");
        assert_eq!(products.export.identity.body_name, "fixture-body");
        assert_eq!(products.export.identity.body_id, 7);
        assert_eq!(products.export.identity.protocol_version, "4.1.0.0");
        assert_eq!(
            products.export.session_hash,
            *products.session_hash.as_bytes()
        );
        assert!(
            products
                .export
                .bytes
                .windows(products.session_hash.as_bytes().len())
                .any(|window| window == products.session_hash.as_bytes())
        );
        assert!(products.poses.count >= 2);
        assert!(products.exclusions.count > 0);
        assert_eq!(products.health.count, 1);
        assert_eq!(products.clock.tier, 2);
        assert_eq!(products.clock.basis, "unestimated:insufficient_samples");
        assert_eq!(products.clock.stamp_std_dev_secs, 0.005);
        assert!(products.health.records.starts_with(b"CLK1"));
        assert_eq!(products.ros.count, 3);
        assert!(!products.export.bytes.is_empty());
        assert_eq!(products.ros_products.serialized.len(), 3);
        if let auga_io::ros::sink::RosMessage::GridMap(grid) = &products.ros_products.grid_map {
            assert!(grid.data[0].data.iter().all(|value| value.is_nan()));
        } else {
            panic!("grid product has wrong type");
        }
        if let auga_io::ros::sink::RosMessage::PointCloud2(cloud) =
            &products.ros_products.point_cloud
        {
            assert_eq!(cloud.width, 0);
            assert!(cloud.data.is_empty());
        } else {
            panic!("cloud product has wrong type");
        }
    }

    #[test]
    #[cfg(feature = "ros")]
    fn degraded_mocap_health_is_warn_in_typed_and_serialized_ros() {
        let products = replay_session(&fixture_with_final_gap()).expect("degraded fixture");
        let auga_io::ros::sink::RosMessage::DiagnosticArray(diagnostics) =
            &products.ros_products.diagnostics
        else {
            panic!("diagnostics product has wrong type");
        };
        let mocap = diagnostics
            .status
            .iter()
            .find(|status| status.name == "mocap health")
            .expect("mocap diagnostic");
        assert_eq!(mocap.level, auga_io::ros::msg::DIAGNOSTIC_WARN);
        let levels = diagnostic_levels(&products.ros_products.serialized[2]);
        assert_eq!(levels.last(), Some(&auga_io::ros::msg::DIAGNOSTIC_WARN));
    }

    #[test]
    #[cfg(feature = "ros")]
    fn build_ros_products_preserves_every_mocap_health_state() {
        let config = DeploymentConfig::example();
        let mut report = SourceMocapHealth {
            source: SourceId::new(config.source.source_id),
            capabilities: CapabilitySet::from_slice(&[Capability::Pose]),
            continuity: FrameContinuity::default(),
            markers: MarkerHealth::NONE,
            bodies: Vec::new(),
            state: None,
            reasons: HealthReasons::default(),
        };
        for (state, expected_level) in [
            (Some(HealthState::Ok), auga_io::ros::msg::DIAGNOSTIC_OK),
            (
                Some(HealthState::Degraded),
                auga_io::ros::msg::DIAGNOSTIC_WARN,
            ),
            (Some(HealthState::Down), auga_io::ros::msg::DIAGNOSTIC_ERROR),
            (None, auga_io::ros::msg::DIAGNOSTIC_STALE),
        ] {
            report.state = state.map(|state| SourceHealth {
                state,
                since: Timestamp::ORIGIN,
            });
            let (products, _records) =
                build_ros_products(&config, Timestamp::ORIGIN, &report).expect("ROS products");
            let RosMessage::DiagnosticArray(diagnostics) = &products.diagnostics else {
                panic!("diagnostics product has wrong type");
            };
            let mocap = diagnostics
                .status
                .iter()
                .find(|status| status.name == "mocap health")
                .expect("mocap diagnostic");
            assert_eq!(mocap.level, expected_level);
            assert_eq!(
                diagnostic_levels(&products.serialized[2]).last(),
                Some(&expected_level)
            );
        }
    }

    #[test]
    #[cfg(feature = "ros")]
    fn ros_mocap_severity_preserves_all_health_states() {
        assert_eq!(
            ros_mocap_severity(Some(HealthState::Ok)),
            auga_io::ros::msg::DIAGNOSTIC_OK
        );
        assert_eq!(
            ros_mocap_severity(Some(HealthState::Degraded)),
            auga_io::ros::msg::DIAGNOSTIC_WARN
        );
        assert_eq!(
            ros_mocap_severity(Some(HealthState::Down)),
            auga_io::ros::msg::DIAGNOSTIC_ERROR
        );
        assert_eq!(
            ros_mocap_severity(None),
            auga_io::ros::msg::DIAGNOSTIC_STALE
        );
    }

    #[test]
    fn replay_rejects_nonfinite_recorded_translation() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = replay_session(&fixture_with_nonfinite_position(value))
                .expect_err("non-finite recorded position must refuse");
            assert!(
                matches!(error, ExportError::Session(ref message) if message.contains("non-finite pose translation on axis 0")),
                "{error}"
            );
        }
    }

    #[test]
    #[cfg(feature = "ros")]
    fn export_constructor_validates_public_family_structure_and_provenance() {
        let products = replay_session(&fixture(true)).expect("positive fixture");
        let config = {
            let mut config = DeploymentConfig::example();
            config.body.id = 7;
            config.identity = crate::config::IdentityConfig {
                application_name: "loopback".to_owned(),
                server_version: "1.0.0.0".to_owned(),
                protocol_version: "4.1.0.0".to_owned(),
                high_res_clock_frequency: 1_000_000,
                modeldef_digest: "00".repeat(32),
                server_endpoint: "127.0.0.1:1510".to_owned(),
            };
            config.clock.observed_tier = 2;
            config.clock.observed_basis = "unestimated:insufficient_samples".to_owned();
            config.clock.observed_sigma_secs = 0.005;
            config
        };
        let config_hash = ConfigHash::of(&config).expect("config hash");
        let calibration_hash = SessionHash::from_bytes(products.export.calibration_hash);
        let session_hash = SessionHash::from_bytes(products.export.session_hash);
        let valid_families = products.export.families.clone();
        let make = |families: Vec<ProductFamily>,
                    hash: ConfigHash,
                    calibration: SessionHash,
                    limit: usize| {
            ExportBundle::new(hash, calibration, session_hash, &config, families, limit)
        };

        let mut wrong_tag = valid_families.clone();
        wrong_tag[0].tag = 5;
        assert!(make(wrong_tag, config_hash, calibration_hash, usize::MAX).is_err());

        let mut missing_tag = valid_families.clone();
        missing_tag.pop();
        assert!(make(missing_tag, config_hash, calibration_hash, usize::MAX).is_err());

        let mut duplicate_tag = valid_families.clone();
        duplicate_tag[1].tag = duplicate_tag[0].tag;
        assert!(make(duplicate_tag, config_hash, calibration_hash, usize::MAX).is_err());

        let mut wrong_count = valid_families.clone();
        wrong_count[0].count = wrong_count[0].count.saturating_add(1);
        assert!(make(wrong_count, config_hash, calibration_hash, usize::MAX).is_err());

        let mut corrupt_hash = valid_families.clone();
        corrupt_hash[0].hash[0] ^= 1;
        assert!(make(corrupt_hash, config_hash, calibration_hash, usize::MAX).is_err());

        let configured_limit = valid_families.clone();
        let valid = make(
            configured_limit.clone(),
            config_hash,
            calibration_hash,
            usize::MAX,
        )
        .expect("valid families for configured limit");
        let config_limited = {
            let mut limited = config.clone();
            limited.limits.max_export_bytes = valid.bytes.len().saturating_sub(1);
            limited
        };
        let config_limited_hash = ConfigHash::of(&config_limited).expect("limited config hash");
        assert!(
            ExportBundle::new(
                config_limited_hash,
                calibration_hash,
                session_hash,
                &config_limited,
                configured_limit,
                usize::MAX,
            )
            .is_err(),
            "a permissive caller bound must not override the configured bound"
        );
        let mut config_exact = config.clone();
        config_exact.limits.max_export_bytes = valid.bytes.len();
        let config_exact_hash = ConfigHash::of(&config_exact).expect("exact config hash");
        assert!(
            ExportBundle::new(
                config_exact_hash,
                calibration_hash,
                session_hash,
                &config_exact,
                valid_families.clone(),
                usize::MAX,
            )
            .is_ok(),
            "an export exactly at the configured bound must fit"
        );

        let mut malformed_payload = valid_families.clone();
        malformed_payload[0].records = vec![0; 3];
        malformed_payload[0].hash = family_hash(1, &malformed_payload[0].records);
        malformed_payload[0].count = 1;
        assert!(make(malformed_payload, config_hash, calibration_hash, usize::MAX).is_err());

        for family_index in 0..3 {
            let mut malformed_ros = valid_families.clone();
            corrupt_ros_payload(&mut malformed_ros[3].records, family_index, |payload| {
                payload[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
            });
            malformed_ros[3].hash = family_hash(4, &malformed_ros[3].records);
            assert!(
                make(malformed_ros, config_hash, calibration_hash, usize::MAX).is_err(),
                "malformed CDR body {family_index} must be refused"
            );
        }

        for family_index in 0..3 {
            let mut truncated_ros = valid_families.clone();
            truncate_ros_payload(&mut truncated_ros[3].records, family_index);
            truncated_ros[3].hash = family_hash(4, &truncated_ros[3].records);
            assert!(
                make(truncated_ros, config_hash, calibration_hash, usize::MAX).is_err(),
                "truncated CDR body {family_index} must be refused"
            );

            let mut trailing_ros = valid_families.clone();
            append_ros_payload_byte(&mut trailing_ros[3].records, family_index, 0);
            trailing_ros[3].hash = family_hash(4, &trailing_ros[3].records);
            assert!(
                make(trailing_ros, config_hash, calibration_hash, usize::MAX).is_err(),
                "trailing CDR body {family_index} must be refused"
            );
        }

        let mut nonunit_pose = valid_families.clone();
        nonunit_pose[0].records[36..44].copy_from_slice(&2.0_f64.to_bits().to_le_bytes());
        nonunit_pose[0].hash = family_hash(1, &nonunit_pose[0].records);
        assert!(make(nonunit_pose, config_hash, calibration_hash, usize::MAX).is_err());

        let mut nan_rotation = valid_families.clone();
        nan_rotation[0].records[36..44].copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
        nan_rotation[0].hash = family_hash(1, &nan_rotation[0].records);
        assert!(make(nan_rotation, config_hash, calibration_hash, usize::MAX).is_err());

        for bits in [
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            0x7ff8_0000_0000_0001_u64,
        ] {
            let mut invalid_rotation = valid_families.clone();
            invalid_rotation[0].records[36..44].copy_from_slice(&bits.to_le_bytes());
            invalid_rotation[0].hash = family_hash(1, &invalid_rotation[0].records);
            assert!(
                make(invalid_rotation, config_hash, calibration_hash, usize::MAX).is_err(),
                "invalid quaternion bits {bits:#x} must be refused"
            );
        }

        let mut degenerate_rotation = valid_families.clone();
        degenerate_rotation[0].records[36..68].fill(0);
        degenerate_rotation[0].hash = family_hash(1, &degenerate_rotation[0].records);
        assert!(
            make(
                degenerate_rotation,
                config_hash,
                calibration_hash,
                usize::MAX
            )
            .is_err()
        );

        let mut negated_rotation = valid_families.clone();
        negated_rotation[0].records[36..44].copy_from_slice(&(-1.0_f64).to_bits().to_le_bytes());
        negated_rotation[0].hash = family_hash(1, &negated_rotation[0].records);
        assert!(make(negated_rotation, config_hash, calibration_hash, usize::MAX).is_ok());

        let mut rotated_pose = valid_families.clone();
        let half_turn = core::f64::consts::FRAC_1_SQRT_2.to_le_bytes();
        rotated_pose[0].records[36..44].copy_from_slice(&half_turn);
        rotated_pose[0].records[44..52].copy_from_slice(&0.0_f64.to_le_bytes());
        rotated_pose[0].records[52..60].copy_from_slice(&0.0_f64.to_le_bytes());
        rotated_pose[0].records[60..68].copy_from_slice(&half_turn);
        rotated_pose[0].hash = family_hash(1, &rotated_pose[0].records);
        assert!(make(rotated_pose, config_hash, calibration_hash, usize::MAX).is_ok());

        let mut malformed_residual = valid_families.clone();
        malformed_residual[0].records[68..76].copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
        malformed_residual[0].hash = family_hash(1, &malformed_residual[0].records);
        assert!(
            make(
                malformed_residual,
                config_hash,
                calibration_hash,
                usize::MAX
            )
            .is_ok()
        );

        let mut noncanonical_residual = valid_families.clone();
        noncanonical_residual[0].records[68..76]
            .copy_from_slice(&0x7ff8_0000_0000_0001_u64.to_le_bytes());
        noncanonical_residual[0].hash = family_hash(1, &noncanonical_residual[0].records);
        assert!(
            make(
                noncanonical_residual,
                config_hash,
                calibration_hash,
                usize::MAX
            )
            .is_err()
        );

        let mut negative_zero = valid_families.clone();
        negative_zero[0].records[12..20].copy_from_slice(&(-0.0_f64).to_bits().to_le_bytes());
        negative_zero[0].hash = family_hash(1, &negative_zero[0].records);
        assert!(make(negative_zero, config_hash, calibration_hash, usize::MAX).is_err());

        for offset in [12, 20, 28] {
            for bits in [
                f64::NAN.to_bits(),
                f64::INFINITY.to_bits(),
                f64::NEG_INFINITY.to_bits(),
            ] {
                let mut invalid_translation = valid_families.clone();
                invalid_translation[0].records[offset..offset + 8]
                    .copy_from_slice(&bits.to_le_bytes());
                invalid_translation[0].hash = family_hash(1, &invalid_translation[0].records);
                assert!(
                    make(
                        invalid_translation,
                        config_hash,
                        calibration_hash,
                        usize::MAX
                    )
                    .is_err(),
                    "invalid translation bits {bits:#x} at {offset} must be refused"
                );
            }
        }

        let mut reversed_pose = valid_families.clone();
        let records = &mut reversed_pose[0].records;
        let (first, rest) = records.split_at_mut(POSE_RECORD_LEN);
        first.swap_with_slice(&mut rest[..POSE_RECORD_LEN]);
        reversed_pose[0].hash = family_hash(1, &reversed_pose[0].records);
        assert!(make(reversed_pose, config_hash, calibration_hash, usize::MAX).is_err());

        let mut inverted_exclusion = valid_families.clone();
        inverted_exclusion[1].records[21..25].copy_from_slice(&1000.0_f32.to_bits().to_le_bytes());
        inverted_exclusion[1].records[33..37]
            .copy_from_slice(&(-1000.0_f32).to_bits().to_le_bytes());
        inverted_exclusion[1].hash = family_hash(2, &inverted_exclusion[1].records);
        assert!(
            make(
                inverted_exclusion,
                config_hash,
                calibration_hash,
                usize::MAX
            )
            .is_err()
        );

        let mut degenerate_exclusion = valid_families.clone();
        let min_x = degenerate_exclusion[1].records[21..25].to_owned();
        degenerate_exclusion[1].records[33..37].copy_from_slice(&min_x);
        degenerate_exclusion[1].hash = family_hash(2, &degenerate_exclusion[1].records);
        assert!(
            make(
                degenerate_exclusion,
                config_hash,
                calibration_hash,
                usize::MAX
            )
            .is_ok()
        );

        let mut invalid_interval = valid_families.clone();
        let from = invalid_interval[1].records[5..13].to_owned();
        invalid_interval[1].records[13..21].copy_from_slice(&from);
        invalid_interval[1].hash = family_hash(2, &invalid_interval[1].records);
        assert!(make(invalid_interval, config_hash, calibration_hash, usize::MAX).is_err());

        let mut reversed_exclusions = valid_families.clone();
        assert_eq!(reversed_exclusions[1].records[61], 2);
        let volume = reversed_exclusions[1].records[..61].to_owned();
        let uncovered = reversed_exclusions[1].records[61..83].to_owned();
        let remainder = reversed_exclusions[1].records[83..].to_owned();
        reversed_exclusions[1].records.clear();
        reversed_exclusions[1].records.extend_from_slice(&uncovered);
        reversed_exclusions[1].records.extend_from_slice(&volume);
        reversed_exclusions[1].records.extend_from_slice(&remainder);
        reversed_exclusions[1].hash = family_hash(2, &reversed_exclusions[1].records);
        assert!(
            make(
                reversed_exclusions,
                config_hash,
                calibration_hash,
                usize::MAX
            )
            .is_err()
        );

        let mut tied_pose = valid_families.clone();
        let first_pose = tied_pose[0].records[..POSE_RECORD_LEN].to_owned();
        tied_pose[0]
            .records
            .splice(POSE_RECORD_LEN..POSE_RECORD_LEN, first_pose);
        tied_pose[0].count += 1;
        tied_pose[0].hash = family_hash(1, &tied_pose[0].records);
        assert!(make(tied_pose, config_hash, calibration_hash, usize::MAX).is_ok());

        assert!(
            make(
                valid_families.clone(),
                ConfigHash::from_bytes([1; 32]),
                calibration_hash,
                usize::MAX,
            )
            .is_err()
        );
        let mut invalid_config = config.clone();
        invalid_config.identity.server_endpoint = "0.0.0.0:1510".to_owned();
        let invalid_config_hash = ConfigHash::of(&invalid_config).expect("invalid config hash");
        assert!(
            ExportBundle::new(
                invalid_config_hash,
                calibration_hash,
                session_hash,
                &invalid_config,
                valid_families.clone(),
                usize::MAX,
            )
            .is_err()
        );
        assert!(
            make(
                valid_families.clone(),
                config_hash,
                SessionHash::from_bytes([1; 32]),
                usize::MAX,
            )
            .is_err()
        );

        let valid = make(
            valid_families.clone(),
            config_hash,
            calibration_hash,
            usize::MAX,
        )
        .expect("valid families");
        assert!(
            make(
                valid_families.clone(),
                config_hash,
                calibration_hash,
                valid.bytes.len(),
            )
            .is_ok()
        );
        assert!(
            make(
                valid_families,
                config_hash,
                calibration_hash,
                valid.bytes.len().saturating_sub(1),
            )
            .is_err()
        );
    }

    #[test]
    #[cfg(not(feature = "ros"))]
    fn public_export_constructor_refuses_malformed_families_without_ros() {
        let config = fixture_config();
        let config_hash = ConfigHash::of(&config).expect("config hash");
        let calibration_hash = SessionHash::from_bytes(*blake3::hash(&[]).as_bytes());
        let session_hash = SessionHash::from_bytes([0; 32]);
        assert!(
            ExportBundle::new(
                config_hash,
                calibration_hash,
                session_hash,
                &config,
                Vec::new(),
                0,
            )
            .is_err(),
            "an empty public family set must be refused without the ROS feature"
        );

        let families = vec![
            ProductFamily::new(1, b"AUGAEXP/1/poses", Vec::new(), 0).expect("pose family"),
            ProductFamily::new(2, b"AUGAEXP/1/exclusions", Vec::new(), 0)
                .expect("exclusion family"),
            ProductFamily::new(3, b"AUGAEXP/1/health", Vec::new(), 0).expect("health family"),
            ProductFamily::new(4, b"AUGAEXP/1/ros-cdr", Vec::new(), 0).expect("ROS family"),
        ];
        let error = ExportBundle::new(
            config_hash,
            calibration_hash,
            session_hash,
            &config,
            families,
            0,
        )
        .expect_err("empty pose records must be refused before any ROS encoding");
        assert!(error.to_string().contains("pose family"), "{error}");
    }

    #[cfg(feature = "ros")]
    fn diagnostic_levels(bytes: &[u8]) -> Vec<u8> {
        assert_eq!(&bytes[..4], &[0, 1, 0, 0]);
        let mut cursor = 0_usize;
        let _ = cdr_i32(bytes, &mut cursor);
        let _ = cdr_u32(bytes, &mut cursor);
        let _ = cdr_string(bytes, &mut cursor);
        let count = cdr_u32(bytes, &mut cursor) as usize;
        let mut levels = Vec::with_capacity(count);
        for _ in 0..count {
            levels.push(bytes[4 + cursor]);
            cursor += 1;
            let _ = cdr_string(bytes, &mut cursor);
            let _ = cdr_string(bytes, &mut cursor);
            let _ = cdr_string(bytes, &mut cursor);
            let values = cdr_u32(bytes, &mut cursor) as usize;
            for _ in 0..values {
                let _ = cdr_string(bytes, &mut cursor);
                let _ = cdr_string(bytes, &mut cursor);
            }
        }
        assert_eq!(4 + cursor, bytes.len());
        levels
    }

    #[cfg(feature = "ros")]
    fn diagnostic_string_spans(bytes: &[u8]) -> Vec<(&'static str, std::ops::Range<usize>)> {
        let mut cursor = 0_usize;
        let _ = cdr_i32(bytes, &mut cursor);
        let _ = cdr_u32(bytes, &mut cursor);
        let mut spans = vec![("header.frame_id", cdr_string_span(bytes, &mut cursor))];
        let status_count = cdr_u32(bytes, &mut cursor) as usize;
        for _ in 0..status_count {
            cursor += 1;
            spans.push(("status.name", cdr_string_span(bytes, &mut cursor)));
            spans.push(("status.message", cdr_string_span(bytes, &mut cursor)));
            spans.push(("status.hardware_id", cdr_string_span(bytes, &mut cursor)));
            let value_count = cdr_u32(bytes, &mut cursor) as usize;
            for _ in 0..value_count {
                spans.push(("key", cdr_string_span(bytes, &mut cursor)));
                spans.push(("value", cdr_string_span(bytes, &mut cursor)));
            }
        }
        assert_eq!(4 + cursor, bytes.len());
        spans
    }

    #[cfg(feature = "ros")]
    fn cdr_string_span(bytes: &[u8], cursor: &mut usize) -> std::ops::Range<usize> {
        cdr_align(cursor, 4);
        let length = cdr_u32(bytes, cursor) as usize;
        let start = 4 + *cursor;
        *cursor += length;
        start..start + length.saturating_sub(1)
    }

    #[cfg(feature = "ros")]
    fn corrupt_ros_payload(records: &mut [u8], wanted: usize, mutate: impl FnOnce(&mut [u8])) {
        let mut cursor = 0_usize;
        for index in 0..3 {
            let name_len =
                u32::from_le_bytes(records[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4 + name_len;
            let payload_len =
                u64::from_le_bytes(records[cursor..cursor + 8].try_into().unwrap()) as usize;
            cursor += 8;
            if index == wanted {
                mutate(&mut records[cursor..cursor + payload_len]);
                return;
            }
            cursor += payload_len;
        }
        panic!("ROS family payload index out of range");
    }

    #[cfg(feature = "ros")]
    fn ros_payload_location(records: &[u8], wanted: usize) -> (usize, usize, usize) {
        let mut cursor = 0_usize;
        for index in 0..3 {
            let name_len =
                u32::from_le_bytes(records[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4 + name_len;
            let length_offset = cursor;
            let payload_len =
                u64::from_le_bytes(records[cursor..cursor + 8].try_into().unwrap()) as usize;
            cursor += 8;
            if index == wanted {
                return (length_offset, cursor, payload_len);
            }
            cursor += payload_len;
        }
        panic!("ROS family payload index out of range");
    }

    #[cfg(feature = "ros")]
    fn truncate_ros_payload(records: &mut Vec<u8>, wanted: usize) {
        let (length_offset, payload_start, payload_len) = ros_payload_location(records, wanted);
        records[length_offset..length_offset + 8]
            .copy_from_slice(&((payload_len - 1) as u64).to_le_bytes());
        records.remove(payload_start + payload_len - 1);
    }

    #[cfg(feature = "ros")]
    fn append_ros_payload_byte(records: &mut Vec<u8>, wanted: usize, byte: u8) {
        let (length_offset, payload_start, payload_len) = ros_payload_location(records, wanted);
        records[length_offset..length_offset + 8]
            .copy_from_slice(&((payload_len + 1) as u64).to_le_bytes());
        records.insert(payload_start + payload_len, byte);
    }

    #[cfg(feature = "ros")]
    fn replace_ros_payload(records: &mut Vec<u8>, wanted: usize, payload: Vec<u8>) {
        let (length_offset, payload_start, payload_len) = ros_payload_location(records, wanted);
        records[length_offset..length_offset + 8]
            .copy_from_slice(&(payload.len() as u64).to_le_bytes());
        records.splice(payload_start..payload_start + payload_len, payload);
    }

    #[cfg(feature = "ros")]
    fn cdr_align(cursor: &mut usize, alignment: usize) {
        *cursor += (alignment - (*cursor % alignment)) % alignment;
    }

    #[cfg(feature = "ros")]
    fn cdr_i32(bytes: &[u8], cursor: &mut usize) -> i32 {
        cdr_align(cursor, 4);
        let value = i32::from_le_bytes(bytes[4 + *cursor..4 + *cursor + 4].try_into().unwrap());
        *cursor += 4;
        value
    }

    #[cfg(feature = "ros")]
    fn cdr_u32(bytes: &[u8], cursor: &mut usize) -> u32 {
        cdr_align(cursor, 4);
        let value = u32::from_le_bytes(bytes[4 + *cursor..4 + *cursor + 4].try_into().unwrap());
        *cursor += 4;
        value
    }

    #[cfg(feature = "ros")]
    fn cdr_string(bytes: &[u8], cursor: &mut usize) -> String {
        let len = cdr_u32(bytes, cursor) as usize;
        let start = 4 + *cursor;
        let text = String::from_utf8(bytes[start..start + len - 1].to_vec()).unwrap();
        *cursor += len;
        text
    }

    #[cfg(feature = "ros")]
    fn family_hash(tag: u8, records: &[u8]) -> [u8; 32] {
        let domain = match tag {
            1 => b"AUGAEXP/1/poses".as_slice(),
            2 => b"AUGAEXP/1/exclusions".as_slice(),
            3 => b"AUGAEXP/1/health".as_slice(),
            4 => b"AUGAEXP/1/ros-cdr".as_slice(),
            _ => panic!("unknown family tag"),
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update(domain);
        hasher.update(&[0]);
        hasher.update(records);
        *hasher.finalize().as_bytes()
    }

    #[test]
    fn replay_rejects_all_invalid_selected_body() {
        let error = replay_session(&fixture(false)).expect_err("invalid fixture must refuse");
        assert!(error.to_string().contains("no valid pose"), "{error}");
    }

    #[cfg(feature = "ros")]
    #[test]
    fn replay_preserves_recorded_affine_corrected_stamp_without_remapping() {
        let products = replay_session(&affine_sentinel_fixture()).expect("sentinel fixture");
        let first_stamp = i64::from_le_bytes(
            products.poses.records[4..12]
                .try_into()
                .expect("pose timestamp framing"),
        );
        assert_eq!(first_stamp, 1_021_000_000);
        assert_eq!(products.poses.count, 2);
    }

    #[cfg(feature = "ros")]
    #[test]
    fn exported_poses_keep_the_last_sample_at_a_repeated_stamp() {
        // Two observations carry body 7 at the same stamp with different
        // poses; replay's pose buffer keeps the later one, and so must the
        // export.
        let products = replay_session(&pose_fixture(&[
            (0, 1_000_000_000, 0.25),
            (1, 1_000_000_000, 0.5),
            (2, 1_010_000_000, 0.75),
        ]))
        .expect("pose fixture");
        assert_eq!(products.poses.count, 2);
        let records: Vec<(i64, f64)> = products
            .poses
            .records
            .chunks_exact(POSE_RECORD_LEN)
            .map(|record| {
                (
                    i64::from_le_bytes(record[4..12].try_into().expect("stamp framing")),
                    f64::from_le_bytes(record[12..20].try_into().expect("x framing")),
                )
            })
            .collect();
        assert_eq!(records, [(1_000_000_000, 0.5), (1_010_000_000, 0.75)]);
    }

    #[cfg(not(feature = "ros"))]
    #[test]
    fn affine_no_double_mapping_sentinel_is_ros_scoped() {
        // The byte-level sentinel above must not be inferred from a no-ROS
        // replay: this build has no exported pose family to inspect.
        assert_eq!(
            crate::config::CORRECTED_STAMP_PROVENANCE,
            "auga-session-stamp-affine-v2"
        );
    }

    #[test]
    fn replay_rejects_missing_stamp_provenance_and_calibration_consistency() {
        let missing_marker = replay_session(&fixture_with(true, "", "none"))
            .expect_err("missing corrected-stamp marker must refuse");
        assert!(
            missing_marker.to_string().contains("provenance"),
            "{missing_marker}"
        );

        let old_marker = replay_session(&fixture_with(
            true,
            crate::config::LEGACY_CORRECTED_STAMP_PROVENANCE,
            "none",
        ))
        .expect_err("legacy corrected-stamp marker must refuse");
        assert!(
            old_marker.to_string().contains("provenance"),
            "{old_marker}"
        );

        let bad_calibration = replay_session(&fixture_with(
            true,
            crate::config::CORRECTED_STAMP_PROVENANCE,
            "unverified-calibration",
        ))
        .expect_err("unmatched calibration content must refuse");
        assert!(
            bad_calibration.to_string().contains("calibration"),
            "{bad_calibration}"
        );
    }
}

#[cfg(all(test, feature = "ros"))]
mod replay_schedule_tests {
    use super::{CadenceRate, Timestamp};

    #[test]
    fn noninteger_rate_uses_exact_nanosecond_boundary() {
        let cadence = CadenceRate::new(2.3).expect("valid cadence rate");
        assert_eq!(
            cadence
                .latest_due_index(Timestamp::ORIGIN, Timestamp::from_nanos(434_782_608))
                .expect("before boundary"),
            0
        );
        assert_eq!(
            cadence
                .latest_due_index(Timestamp::ORIGIN, Timestamp::from_nanos(434_782_609))
                .expect("at boundary"),
            1
        );
    }

    #[test]
    fn sparse_jump_calculates_coalesced_deadlines_in_constant_work() {
        let cadence = CadenceRate::new(2.3).expect("valid cadence rate");
        assert_eq!(
            cadence
                .latest_due_index(Timestamp::ORIGIN, Timestamp::from_nanos(2_000_000_000))
                .expect("sparse jump"),
            4
        );
    }

    #[test]
    fn signed_timestamp_extremes_use_widened_subtraction() {
        let start = Timestamp::from_nanos(i64::MIN);
        let end = Timestamp::from_nanos(i64::MAX);
        assert_eq!(
            CadenceRate::new(0.000_001)
                .expect("minimum rate")
                .latest_due_index(start, end)
                .expect("full span"),
            18_446
        );
        assert_eq!(
            CadenceRate::new(10_000.0)
                .expect("maximum rate")
                .latest_due_index(start, end)
                .expect("full span"),
            184_467_440_737_095
        );
    }
}
