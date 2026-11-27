//! The versioned TOML ground-truth artifact, written by
//! `auga capture ground-truth` and read by the evaluation harness.
//!
//! This module defines the shared serialized types and [`GroundTruthFile::parse`]
//! reader. `auga_cli::capture` records ground truth; `auga_bench` computes
//! accuracy figures. Both tools use this schema.
//!
//! # Why the format lives here
//!
//! `auga_cli` is a binary with one `[[bin]]` target and no `lib` target, while
//! `auga_bench` reads the artifact. Both can depend on `auga_core` and
//! `auga_derive`; the latter is a proc-macro crate that exports macros only.
//! Keeping the schema here gives the writer and reader one definition to share.
//!
//! The crate reserves seams for implementation plug points and requires
//! a new format version when one is added. This module defines plain data and a reader
//! outside [`crate::seam`], like persistence in [`crate::map::persist`], where
//! `Map::save`, `Map::load` and `MapProvenance` define an on-disk contract.
//!
//! # What the core takes on
//!
//! The parser reads no clock or I/O. [`GroundTruthFile::parse`] accepts text
//! held by its caller; filesystem access belongs to the consumer
//! (`auga_bench`), just as [`crate::map::persist`] accepts `std::io` traits
//! rather than a path. The types use the default-on `serde` feature, and the
//! reader uses `config`, which already includes `toml`. Both are absent from
//! `--no-default-features` and `wasm32` builds. This crate adds no dependency;
//! `serde` and `toml` were already declared here.
//!
//! # The serialised form is the contract
//!
//! Field names, the flat `stratum` string, `#[serde(deny_unknown_fields)]`
//! on every struct, `#[serde(default)]` on [`PlanEcho::cluster`] and the
//! value of [`OUTPUT_FORMAT_VERSION`] are all things a reader of an
//! already-written file depends on, so none of them may move without a
//! format-version bump. Round-trip checks preserve compatibility with existing files, while
//! dedicated checks cover unknown fields and omitted cluster data.

use serde::{Deserialize, Serialize};

/// The ground-truth output format version this build writes.
///
/// Format 2 carries protocol identity and per-material σ provenance. Format 1
/// is refused because it has no protocol identity; no compatibility reader is
/// retained.
pub const OUTPUT_FORMAT_VERSION: u32 = 2;

/// Maximum characterisation TOML size accepted by [`Characterisation::parse`].
pub const MAX_CHARACTERISATION_BYTES: usize = 1024 * 1024;

/// Maximum ground-truth TOML size accepted by [`GroundTruthFile::parse`].
pub const MAX_GROUND_TRUTH_BYTES: usize = 64 * 1024 * 1024;

/// A measured protocol and material characterisation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Characterisation {
    /// Protocol definition used to probe the material.
    pub protocol: ProtocolDefinition,
    /// Per-material measured penetration uncertainties.
    pub materials: Vec<MaterialResult>,
}

/// Protocol identity and probing schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolDefinition {
    /// Characterisation schema version (currently 1).
    pub schema_version: u32,
    /// Stable protocol identifier.
    pub protocol_id: String,
    /// Stable protocol version string.
    pub protocol_version: String,
    /// Human-readable protocol description.
    pub description: String,
    /// Contact force levels in newtons, strictly increasing.
    pub contact_force_levels_n: Vec<f64>,
    /// Repeats per location.
    pub repeats_per_location: u32,
}

/// A material's measured penetration uncertainty and maturity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialResult {
    /// Stable material identifier.
    pub material_id: String,
    /// Measured penetration uncertainty in metres.
    pub penetration_sigma_m: f64,
    /// Evidence maturity.
    pub maturity: SigmaMaturity,
}

/// Maturity of a measured σ value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SigmaMaturity {
    /// Preliminary result.
    Provisional,
    /// An accepted physical measurement.
    AcceptedMeasurement,
}

/// Hash identity of the validated protocol definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolIdentity {
    /// Protocol schema version.
    pub schema_version: u32,
    /// Stable protocol identifier.
    pub protocol_id: String,
    /// Stable protocol version string.
    pub protocol_version: String,
    /// Lowercase hexadecimal BLAKE3 of canonical protocol encoding.
    pub definition_hash: String,
}

/// Material identity embedded in a ground-truth artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialIdentity {
    /// Stable material identifier.
    pub material_id: String,
    /// Measured penetration uncertainty in metres.
    pub penetration_sigma_m: f64,
    /// Evidence maturity.
    pub maturity: SigmaMaturity,
    /// Lowercase hexadecimal BLAKE3 of canonical characterisation encoding.
    pub characterisation_hash: String,
}

#[cfg(feature = "config")]
impl Characterisation {
    /// Parses, bounds and validates a characterisation TOML document.
    pub fn parse(text: &str) -> Result<Self, GroundTruthError> {
        if text.len() > MAX_CHARACTERISATION_BYTES {
            return Err(GroundTruthError::CharacterisationTooLarge {
                limit: MAX_CHARACTERISATION_BYTES,
            });
        }
        let value: Self =
            toml::from_str(text).map_err(|error| GroundTruthError::CharacterisationParse {
                message: error.to_string(),
            })?;
        value.validate()?;
        Ok(value)
    }

    /// Checks every field rule [`Characterisation::parse`] enforces: schema
    /// version 1, protocol and material identities, a non-blank description,
    /// at least one repeat, finite, positive and strictly increasing force
    /// levels, and unique materials with a finite, positive σ.
    ///
    /// # Errors
    ///
    /// [`GroundTruthError::CharacterisationInvalid`] naming the first field
    /// that breaks a rule.
    pub fn validate(&self) -> Result<(), GroundTruthError> {
        let invalid = |field: &'static str, reason: String| {
            GroundTruthError::CharacterisationInvalid { field, reason }
        };
        if self.protocol.schema_version != 1 {
            return Err(invalid("protocol.schema_version", "must be 1".to_owned()));
        }
        for (field, id) in [
            ("protocol.protocol_id", self.protocol.protocol_id.as_str()),
            (
                "protocol.protocol_version",
                self.protocol.protocol_version.as_str(),
            ),
        ] {
            validate_identity(field, id).map_err(|reason| invalid(field, reason))?;
        }
        if self.protocol.description.trim().is_empty() {
            return Err(invalid(
                "protocol.description",
                "must not be blank".to_owned(),
            ));
        }
        if self.protocol.repeats_per_location == 0 {
            return Err(invalid(
                "protocol.repeats_per_location",
                "must be at least 1".to_owned(),
            ));
        }
        if self.protocol.contact_force_levels_n.is_empty() {
            return Err(invalid(
                "protocol.contact_force_levels_n",
                "must not be empty".to_owned(),
            ));
        }
        let mut previous = 0.0;
        for force in &self.protocol.contact_force_levels_n {
            if !force.is_finite() || *force <= previous {
                return Err(invalid(
                    "protocol.contact_force_levels_n",
                    "must be finite, positive and strictly increasing".to_owned(),
                ));
            }
            previous = *force;
        }
        if self.materials.is_empty() {
            return Err(invalid("materials", "must not be empty".to_owned()));
        }
        let mut ids = std::collections::BTreeSet::new();
        for material in &self.materials {
            validate_identity("materials.material_id", &material.material_id)
                .map_err(|reason| invalid("materials.material_id", reason))?;
            if !ids.insert(material.material_id.as_str()) {
                return Err(invalid(
                    "materials.material_id",
                    format!("duplicate `{}`", material.material_id),
                ));
            }
            if !material.penetration_sigma_m.is_finite() || material.penetration_sigma_m <= 0.0 {
                return Err(invalid(
                    "materials.penetration_sigma_m",
                    "must be positive and finite".to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Protocol and full-document hashes over the frozen versioned encoding.
    ///
    /// # Errors
    ///
    /// [`GroundTruthError::CharacterisationInvalid`] when the value breaks a
    /// rule of [`Characterisation::validate`], which runs first; an
    /// encoding error when a length or allocation cannot be represented.
    pub fn hashes(&self) -> Result<(ProtocolIdentity, String), GroundTruthError> {
        self.validate()?;
        let protocol_bytes = encode_protocol(&self.protocol)?;
        let characterisation_bytes = encode_characterisation(self, &protocol_bytes)?;
        let identity = ProtocolIdentity {
            schema_version: self.protocol.schema_version,
            protocol_id: copy_string(&self.protocol.protocol_id)?,
            protocol_version: copy_string(&self.protocol.protocol_version)?,
            definition_hash: hash_hex(&protocol_bytes)?,
        };
        Ok((identity, hash_hex(&characterisation_bytes)?))
    }
}

#[cfg(feature = "config")]
fn copy_string(value: &str) -> Result<String, GroundTruthError> {
    let mut copy = String::new();
    copy.try_reserve(value.len())
        .map_err(|_| GroundTruthError::CanonicalEncodingAllocation)?;
    copy.push_str(value);
    Ok(copy)
}

#[cfg(feature = "config")]
fn hash_hex(bytes: &[u8]) -> Result<String, GroundTruthError> {
    let mut hex = String::new();
    hex.try_reserve(64)
        .map_err(|_| GroundTruthError::CanonicalEncodingAllocation)?;
    use std::fmt::Write as _;
    write!(&mut hex, "{}", blake3::hash(bytes).to_hex())
        .map_err(|_| GroundTruthError::CanonicalEncodingAllocation)?;
    Ok(hex)
}

#[cfg(feature = "config")]
fn encoding_reserve(bytes: &mut Vec<u8>, additional: usize) -> Result<(), GroundTruthError> {
    bytes
        .try_reserve(additional)
        .map_err(|_| GroundTruthError::CanonicalEncodingAllocation)
}

#[cfg(feature = "config")]
fn encoding_bytes(bytes: &mut Vec<u8>, value: &[u8]) -> Result<(), GroundTruthError> {
    encoding_reserve(bytes, value.len())?;
    bytes.extend_from_slice(value);
    Ok(())
}

#[cfg(feature = "config")]
fn encoding_u32(bytes: &mut Vec<u8>, value: u32) -> Result<(), GroundTruthError> {
    encoding_bytes(bytes, &value.to_le_bytes())
}

#[cfg(feature = "config")]
fn encoding_u64(bytes: &mut Vec<u8>, value: u64) -> Result<(), GroundTruthError> {
    encoding_bytes(bytes, &value.to_le_bytes())
}

#[cfg(feature = "config")]
fn encoding_len(bytes: &mut Vec<u8>, len: usize) -> Result<(), GroundTruthError> {
    let len = u64::try_from(len).map_err(|_| GroundTruthError::CanonicalLengthOverflow)?;
    encoding_u64(bytes, len)
}

#[cfg(feature = "config")]
fn encoding_string(bytes: &mut Vec<u8>, value: &str) -> Result<(), GroundTruthError> {
    encoding_len(bytes, value.len())?;
    encoding_bytes(bytes, value.as_bytes())
}

#[cfg(feature = "config")]
fn encode_protocol(protocol: &ProtocolDefinition) -> Result<Vec<u8>, GroundTruthError> {
    let mut bytes = Vec::new();
    encoding_string(&mut bytes, "auga-gt-protocol/1")?;
    encoding_u32(&mut bytes, protocol.schema_version)?;
    encoding_string(&mut bytes, &protocol.protocol_id)?;
    encoding_string(&mut bytes, &protocol.protocol_version)?;
    encoding_string(&mut bytes, &protocol.description)?;
    encoding_len(&mut bytes, protocol.contact_force_levels_n.len())?;
    for force in &protocol.contact_force_levels_n {
        encoding_u64(&mut bytes, force.to_bits())?;
    }
    encoding_u32(&mut bytes, protocol.repeats_per_location)?;
    Ok(bytes)
}

#[cfg(feature = "config")]
fn encode_characterisation(
    characterisation: &Characterisation,
    protocol_bytes: &[u8],
) -> Result<Vec<u8>, GroundTruthError> {
    let mut bytes = Vec::new();
    encoding_string(&mut bytes, "auga-gt-characterisation/1")?;
    encoding_bytes(&mut bytes, protocol_bytes)?;
    let mut materials = Vec::new();
    materials
        .try_reserve(characterisation.materials.len())
        .map_err(|_| GroundTruthError::CanonicalEncodingAllocation)?;
    materials.extend(characterisation.materials.iter());
    materials.sort_unstable_by(|left, right| {
        left.material_id
            .as_bytes()
            .cmp(right.material_id.as_bytes())
    });
    encoding_len(&mut bytes, materials.len())?;
    for material in materials {
        encoding_string(&mut bytes, &material.material_id)?;
        encoding_u64(&mut bytes, material.penetration_sigma_m.to_bits())?;
        encoding_bytes(
            &mut bytes,
            &[match material.maturity {
                SigmaMaturity::Provisional => 0,
                SigmaMaturity::AcceptedMeasurement => 1,
            }],
        )?;
    }
    Ok(bytes)
}

#[cfg(feature = "config")]
fn validate_identity(field: &str, value: &str) -> Result<(), String> {
    if value.is_empty()
        || value.len() > 64
        || !value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        })
    {
        return Err(format!("{field} must be 1..=64 bytes of [a-z0-9._-]"));
    }
    Ok(())
}

/// The versioned ground-truth output file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundTruthFile {
    /// The output format version ([`OUTPUT_FORMAT_VERSION`]).
    pub format_version: u32,
    /// Points matching no planned stratum — data, just unplanned.
    pub unplanned_points: u32,
    /// Provenance: tool, inputs, and the σ terms the run used.
    pub header: GroundTruthHeader,
    /// The captured contact points, in capture (time) order.
    pub points: Vec<GtPoint>,
    /// Coverage against the configured plan, one row per planned stratum.
    pub coverage: Vec<CoverageRow>,
}

/// The output header: every identity a reader needs to trace the points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundTruthHeader {
    /// The producing tool.
    pub tool: String,
    /// The producing tool's crate version.
    pub tool_version: String,
    /// The wand body id (from the pivot artifact).
    pub body: u32,
    /// Protocol identity for this characterisation.
    pub protocol_identity: ProtocolIdentity,
    /// Material identity and measured uncertainty used for these points.
    pub material: MaterialIdentity,
    /// Identity of the capture session.
    pub session: SessionIdentity,
    /// Identity of the pivot artifact consumed.
    pub pivot_artifact: PivotArtifactIdentity,
    /// The validated capture config, echoed verbatim (identity by content).
    pub config: ConfigEcho,
}

/// The identity of a recorded `AUGASES` session: the two hashes its header
/// carries plus the stream hash of its canonical event encoding. All three
/// as 64-char lowercase hex.
///
/// It is **also** the pivot artifact's `session` field — that format records
/// the same identity, and `auga_cli::pivot_artifact` re-exports this type
/// rather than declaring a second copy of it. The constructor that derives
/// one from an opened session stays there
/// (`auga_cli::pivot_artifact::session_identity`): building it needs
/// `auga_io`, which the core deliberately cannot reach.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionIdentity {
    /// The session's recorded config hash (BLAKE3 of its config text).
    pub config_hash: String,
    /// The session's recorded calibration hash.
    pub calibration_hash: String,
    /// BLAKE3 over the canonical encoding of the session's event stream —
    /// the container's own identity.
    pub stream_hash: String,
}

/// The pivot artifact's identity as echoed into the output header: its fit
/// and the hashes of the session it was solved from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PivotArtifactIdentity {
    /// The artifact's fitted tip offset (body frame, metres).
    pub tip_offset_m: [f64; 3],
    /// The artifact's RMS pivot residual, metres (= the pivot σ component).
    pub rms_m: f64,
    /// Reported so readers can assess the pivot contribution to σ_gt. Values closer to the floor indicate
    /// that [`rms_m`](Self::rms_m) accounts for less of the pivot uncertainty.
    pub rotation_spread: f64,
    /// The artifact's sample count.
    pub sample_count: usize,
    /// The pivot session's config hash.
    pub session_config_hash: String,
    /// The pivot session's calibration hash.
    pub session_calibration_hash: String,
    /// The pivot session's stream hash.
    pub session_stream_hash: String,
}

/// The capture config echoed into the output header. Structurally the
/// validated `auga_cli::capture::CaptureConfig`; a separate
/// (de)serialisable mirror so the
/// output file round-trips without making the validated config
/// deserialisable-unvalidated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigEcho {
    /// `[dwell]` echo.
    pub dwell: DwellEcho,
    /// `[plan]` echo.
    pub plan: PlanEcho,
}

/// `[dwell]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DwellEcho {
    /// See `auga_cli::capture::DwellConfig::radius_m`.
    pub radius_m: f64,
    /// See `auga_cli::capture::DwellConfig::min_duration_s`.
    pub min_duration_s: f64,
    /// See `auga_cli::capture::DwellConfig::min_samples`.
    pub min_samples: usize,
    /// See `auga_cli::capture::DwellConfig::max_gap_s`.
    pub max_gap_s: f64,
}

/// `[plan]` as echoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanEcho {
    /// See `auga_cli::capture::PlanConfig::grid`.
    pub grid: GridPlan,
    /// See `auga_cli::capture::PlanConfig::cluster`.
    #[serde(default)]
    pub cluster: Vec<ClusterPlan>,
}

/// A `rows × cols` grid over the bed extent with a per-cell target count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridPlan {
    /// Bed extent lower `x` bound, metres.
    pub x_min_m: f64,
    /// Bed extent upper `x` bound, metres.
    pub x_max_m: f64,
    /// Bed extent lower `y` bound, metres.
    pub y_min_m: f64,
    /// Bed extent upper `y` bound, metres.
    pub y_max_m: f64,
    /// Number of grid rows (along `y`), ≥ 1.
    pub rows: u32,
    /// Number of grid columns (along `x`), ≥ 1.
    pub cols: u32,
    /// Target captured points per cell.
    pub target_per_cell: u32,
}

/// A named cluster region: a label, a rectangular extent, and a target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterPlan {
    /// The cluster's name (unique across clusters; e.g. `crater_rim`).
    pub label: String,
    /// Extent lower `x` bound, metres.
    pub x_min_m: f64,
    /// Extent upper `x` bound, metres.
    pub x_max_m: f64,
    /// Extent lower `y` bound, metres.
    pub y_min_m: f64,
    /// Extent upper `y` bound, metres.
    pub y_max_m: f64,
    /// Target captured points in this cluster.
    pub target: u32,
}

/// One ground-truth contact point. `sigma_gt_m` is non-optional: this
/// schema cannot express a point without its uncertainty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GtPoint {
    /// Contact position in the mocap/world frame, metres.
    pub position_m: [f64; 3],
    /// The composed ground-truth σ, metres.
    pub sigma_gt_m: f64,
    /// The assigned stratum label (`cluster:<l>`, `grid:r<r>:c<c>`,
    /// `unplanned`).
    pub stratum: String,
    /// First dwell sample instant, nanoseconds on the session timeline.
    pub t_start_ns: i64,
    /// Last dwell sample instant, nanoseconds on the session timeline.
    pub t_end_ns: i64,
    /// The named component breakdown behind `sigma_gt_m`.
    pub sigma: SigmaComponents,
    /// Dwell statistics behind this point.
    pub dwell: DwellStats,
}

/// The named components of one point's σ_gt, all metres. Serialised into
/// every output point so the composition is auditable per point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SigmaComponents {
    /// The dwell's positional RMS about its centroid.
    pub scatter_m: f64,
    /// Mean tracker marker residual over the dwell.
    pub mean_marker_error_m: f64,
    /// Tracking component: `√(scatter² + mean_marker_error²)`.
    pub tracking_m: f64,
    /// Pivot component: the artifact's RMS pivot residual.
    pub pivot_m: f64,
    /// Penetration uncertainty component, in metres.
    pub penetration_m: f64,
}

/// The dwell statistics carried by every output point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DwellStats {
    /// Number of samples in the dwell.
    pub samples: usize,
    /// Dwell duration `t_end − t_start`, seconds.
    pub duration_s: f64,
    /// RMS distance of the dwell samples from the centroid, metres.
    pub scatter_m: f64,
}

/// One row of the coverage-against-plan report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageRow {
    /// The stratum's label (`cluster:<label>` or `grid:r<row>:c<col>`).
    pub stratum: String,
    /// The plan's target count for this stratum.
    pub target: u32,
    /// Points actually captured in this stratum.
    pub captured: u32,
}

/// Why a ground-truth artifact could not be read.
///
/// Reports why parsing failed. The parser never returns a partially read file.
#[cfg(feature = "config")]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum GroundTruthError {
    /// TOML syntax or fields do not match this format. Every struct rejects
    /// unknown keys, so misspelled fields are reported.
    #[error("invalid ground-truth artifact: {message}")]
    Parse {
        /// The underlying TOML/serde error.
        message: String,
    },
    /// The file declares a format version this build does not read.
    ///
    /// Deserialisation or version validation rejects unsupported data before
    /// returning it.
    #[error(
        "refused: ground-truth artifact declares format_version {found}, and \
         this build reads version {expected} only"
    )]
    UnsupportedVersion {
        /// The version the file declares.
        found: u32,
        /// The only version this build reads ([`OUTPUT_FORMAT_VERSION`]).
        expected: u32,
    },
    /// Format 1 lacks protocol identity.
    #[error("refused: format 1 carries no protocol identity and is not supported")]
    FormatOneUnsupported,
    /// Characterisation parse failure.
    #[error("invalid characterisation: {message}")]
    CharacterisationParse {
        /// Parser or canonical serializer error.
        message: String,
    },
    /// Characterisation exceeds its input bound.
    #[error("characterisation exceeds the {limit}-byte limit")]
    CharacterisationTooLarge {
        /// Maximum accepted byte length.
        limit: usize,
    },
    /// Ground-truth artifact exceeds its bounded input size.
    #[error("ground-truth artifact exceeds the {limit}-byte limit")]
    GroundTruthTooLarge {
        /// Maximum accepted byte length.
        limit: usize,
    },
    /// Characterisation field validation failure.
    #[error("invalid characterisation field {field}: {reason}")]
    CharacterisationInvalid {
        /// TOML-style field path.
        field: &'static str,
        /// Failed constraint.
        reason: String,
    },
    /// Characterisation does not match artifact provenance.
    #[error("ground-truth characterisation identity mismatch: {message}")]
    CharacterisationMismatch {
        /// Which identity component differs.
        message: String,
    },
    /// Canonical encoding length cannot be represented as u64.
    #[error("canonical ground-truth encoding length exceeds u64")]
    CanonicalLengthOverflow,
    /// Canonical encoding allocation failed.
    #[error("could not allocate canonical ground-truth encoding")]
    CanonicalEncodingAllocation,
}

#[cfg(feature = "config")]
impl GroundTruthFile {
    /// Parses a ground-truth artifact from the TOML text of a written file.
    ///
    /// The reader half of the format: the writer is `toml::to_string` on the
    /// same types, in `auga_cli::capture`. No path and no filesystem — the
    /// caller owns where the bytes came from.
    ///
    /// # Errors
    ///
    /// [`GroundTruthError::GroundTruthTooLarge`] if the text exceeds
    /// [`MAX_GROUND_TRUTH_BYTES`]; [`GroundTruthError::Parse`] if the text is
    /// not this format;
    /// [`GroundTruthError::FormatOneUnsupported`] if it declares format 1;
    /// [`GroundTruthError::UnsupportedVersion`] if it parses but declares a
    /// `format_version` other than [`OUTPUT_FORMAT_VERSION`].
    ///
    /// # Examples
    ///
    /// ```
    /// use auga_core::ground_truth::GroundTruthFile;
    ///
    /// let text = r#"format_version = 2
    /// unplanned_points = 0
    ///
    /// [header]
    /// tool = "auga capture ground-truth"
    /// tool_version = "0.1.0"
    /// body = 3
    /// [header.protocol_identity]
    /// schema_version = 1
    /// protocol_id = "probe-v1"
    /// protocol_version = "1"
    /// definition_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    ///
    /// [header.material]
    /// material_id = "sand"
    /// penetration_sigma_m = 0.003
    /// maturity = "provisional"
    /// characterisation_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    ///
    /// [header.session]
    /// config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// calibration_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// stream_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    ///
    /// [header.pivot_artifact]
    /// tip_offset_m = [0.1, 0.0, 0.2]
    /// rms_m = 1e-6
    /// rotation_spread = 0.44
    /// sample_count = 60
    /// session_config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// session_calibration_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    /// session_stream_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    ///
    /// [header.config.dwell]
    /// radius_m = 0.005
    /// min_duration_s = 0.5
    /// min_samples = 5
    /// max_gap_s = 0.05
    ///
    /// [header.config.plan.grid]
    /// x_min_m = 0.0
    /// x_max_m = 2.0
    /// y_min_m = 0.0
    /// y_max_m = 2.0
    /// rows = 2
    /// cols = 2
    /// target_per_cell = 10
    ///
    /// [[points]]
    /// position_m = [0.75, 0.75, 0.1]
    /// sigma_gt_m = 0.003
    /// stratum = "grid:r0:c0"
    /// t_start_ns = 0
    /// t_end_ns = 590000000
    ///
    /// [points.sigma]
    /// scatter_m = 0.0
    /// mean_marker_error_m = 0.0002
    /// tracking_m = 0.0002
    /// pivot_m = 1e-6
    /// penetration_m = 0.003
    ///
    /// [points.dwell]
    /// samples = 60
    /// duration_s = 0.59
    /// scatter_m = 0.0
    ///
    /// [[coverage]]
    /// stratum = "grid:r0:c0"
    /// target = 10
    /// captured = 1
    /// "#;
    ///
    /// let file = GroundTruthFile::parse(text).unwrap();
    /// assert_eq!(file.format_version, 2);
    /// assert_eq!(file.points.len(), 1);
    /// // The stratum is a flat label on the point, not a nested table.
    /// assert_eq!(file.points[0].stratum, "grid:r0:c0");
    /// ```
    pub fn parse(text: &str) -> Result<Self, GroundTruthError> {
        if text.len() > MAX_GROUND_TRUTH_BYTES {
            return Err(GroundTruthError::GroundTruthTooLarge {
                limit: MAX_GROUND_TRUTH_BYTES,
            });
        }
        // One parse on the accepting path: the typed parse keeps toml's
        // line/column diagnostics. Only when it fails is the text read as an
        // untyped document, so that a format-1 artifact (which never matches
        // the format-2 type) is still refused as format 1 first.
        let file: Self = match toml::from_str(text) {
            Ok(file) => file,
            Err(error) => {
                let format_one = toml::from_str::<toml::Value>(text).is_ok_and(|value| {
                    value
                        .get("format_version")
                        .and_then(toml::Value::as_integer)
                        == Some(1)
                });
                if format_one {
                    return Err(GroundTruthError::FormatOneUnsupported);
                }
                return Err(GroundTruthError::Parse {
                    message: error.to_string(),
                });
            }
        };
        if file.format_version == 1 {
            return Err(GroundTruthError::FormatOneUnsupported);
        }
        if file.format_version != OUTPUT_FORMAT_VERSION {
            return Err(GroundTruthError::UnsupportedVersion {
                found: file.format_version,
                expected: OUTPUT_FORMAT_VERSION,
            });
        }
        validate_identity(
            "header.protocol_identity.protocol_id",
            &file.header.protocol_identity.protocol_id,
        )
        .map_err(|reason| GroundTruthError::Parse { message: reason })?;
        validate_identity(
            "header.protocol_identity.protocol_version",
            &file.header.protocol_identity.protocol_version,
        )
        .map_err(|reason| GroundTruthError::Parse { message: reason })?;
        validate_identity(
            "header.material.material_id",
            &file.header.material.material_id,
        )
        .map_err(|reason| GroundTruthError::Parse { message: reason })?;
        if file.header.protocol_identity.schema_version != 1 {
            return Err(GroundTruthError::Parse {
                message: "header.protocol_identity.schema_version must be 1".to_owned(),
            });
        }
        if !file.header.material.penetration_sigma_m.is_finite()
            || file.header.material.penetration_sigma_m <= 0.0
        {
            return Err(GroundTruthError::Parse {
                message: "header.material.penetration_sigma_m must be positive and finite"
                    .to_owned(),
            });
        }
        let identity_hashes = [
            (
                "header.session.config_hash",
                file.header.session.config_hash.as_str(),
            ),
            (
                "header.session.calibration_hash",
                file.header.session.calibration_hash.as_str(),
            ),
            (
                "header.session.stream_hash",
                file.header.session.stream_hash.as_str(),
            ),
            (
                "header.pivot_artifact.session_config_hash",
                file.header.pivot_artifact.session_config_hash.as_str(),
            ),
            (
                "header.pivot_artifact.session_calibration_hash",
                file.header.pivot_artifact.session_calibration_hash.as_str(),
            ),
            (
                "header.pivot_artifact.session_stream_hash",
                file.header.pivot_artifact.session_stream_hash.as_str(),
            ),
            (
                "header.protocol_identity.definition_hash",
                file.header.protocol_identity.definition_hash.as_str(),
            ),
            (
                "header.material.characterisation_hash",
                file.header.material.characterisation_hash.as_str(),
            ),
        ];
        for (field, hash) in identity_hashes {
            if hash.len() != 64
                || !hash
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(GroundTruthError::Parse {
                    message: format!("{field} must be 64 lowercase hexadecimal characters"),
                });
            }
        }
        for (axis, value) in file.header.pivot_artifact.tip_offset_m.iter().enumerate() {
            if !value.is_finite() {
                return Err(GroundTruthError::Parse {
                    message: format!("header.pivot_artifact.tip_offset_m[{axis}] must be finite"),
                });
            }
        }
        for (field, value) in [
            (
                "header.pivot_artifact.rms_m",
                file.header.pivot_artifact.rms_m,
            ),
            (
                "header.pivot_artifact.rotation_spread",
                file.header.pivot_artifact.rotation_spread,
            ),
            (
                "header.config.dwell.radius_m",
                file.header.config.dwell.radius_m,
            ),
            (
                "header.config.dwell.min_duration_s",
                file.header.config.dwell.min_duration_s,
            ),
            (
                "header.config.dwell.max_gap_s",
                file.header.config.dwell.max_gap_s,
            ),
            (
                "header.config.plan.grid.x_min_m",
                file.header.config.plan.grid.x_min_m,
            ),
            (
                "header.config.plan.grid.x_max_m",
                file.header.config.plan.grid.x_max_m,
            ),
            (
                "header.config.plan.grid.y_min_m",
                file.header.config.plan.grid.y_min_m,
            ),
            (
                "header.config.plan.grid.y_max_m",
                file.header.config.plan.grid.y_max_m,
            ),
        ] {
            if !value.is_finite() {
                return Err(GroundTruthError::Parse {
                    message: format!("{field} must be finite"),
                });
            }
        }
        for (index, cluster) in file.header.config.plan.cluster.iter().enumerate() {
            for (field, value) in [
                ("x_min_m", cluster.x_min_m),
                ("x_max_m", cluster.x_max_m),
                ("y_min_m", cluster.y_min_m),
                ("y_max_m", cluster.y_max_m),
            ] {
                if !value.is_finite() {
                    return Err(GroundTruthError::Parse {
                        message: format!(
                            "header.config.plan.cluster[{index}].{field} must be finite"
                        ),
                    });
                }
            }
        }
        for (index, point) in file.points.iter().enumerate() {
            for (axis, coordinate) in point.position_m.iter().enumerate() {
                if !coordinate.is_finite() {
                    return Err(GroundTruthError::Parse {
                        message: format!("points[{index}].position_m[{axis}] must be finite"),
                    });
                }
            }
            for (field, value) in [
                ("sigma_gt_m", point.sigma_gt_m),
                ("sigma.scatter_m", point.sigma.scatter_m),
                ("sigma.mean_marker_error_m", point.sigma.mean_marker_error_m),
                ("sigma.tracking_m", point.sigma.tracking_m),
                ("sigma.pivot_m", point.sigma.pivot_m),
                ("sigma.penetration_m", point.sigma.penetration_m),
                ("dwell.duration_s", point.dwell.duration_s),
                ("dwell.scatter_m", point.dwell.scatter_m),
            ] {
                if !value.is_finite() {
                    return Err(GroundTruthError::Parse {
                        message: format!("points[{index}].{field} must be finite"),
                    });
                }
            }
            if point.sigma.penetration_m != file.header.material.penetration_sigma_m {
                return Err(GroundTruthError::Parse {
                    message: format!(
                        "points[{index}].sigma.penetration_m must equal header.material.penetration_sigma_m"
                    ),
                });
            }
        }
        Ok(file)
    }

    /// Verifies the protocol and material identity against a validated characterisation.
    ///
    /// # Errors
    ///
    /// Returns [`GroundTruthError::CharacterisationInvalid`] if the supplied
    /// characterisation fails validation,
    /// [`GroundTruthError::CanonicalLengthOverflow`] or
    /// [`GroundTruthError::CanonicalEncodingAllocation`] if canonical encoding
    /// fails, and [`GroundTruthError::CharacterisationMismatch`] if its
    /// protocol identity, material id, material penetration sigma, maturity,
    /// or characterisation hash differs from this artifact.
    pub fn verify_characterisation(
        &self,
        characterisation: &Characterisation,
    ) -> Result<(), GroundTruthError> {
        let (protocol_identity, characterisation_hash) = characterisation.hashes()?;
        if self.header.protocol_identity != protocol_identity {
            return Err(GroundTruthError::CharacterisationMismatch {
                message: "protocol identity differs".to_owned(),
            });
        }
        let material = characterisation
            .materials
            .iter()
            .find(|item| item.material_id == self.header.material.material_id)
            .ok_or_else(|| GroundTruthError::CharacterisationMismatch {
                message: format!("unknown material `{}`", self.header.material.material_id),
            })?;
        if material.penetration_sigma_m != self.header.material.penetration_sigma_m
            || material.maturity != self.header.material.maturity
        {
            return Err(GroundTruthError::CharacterisationMismatch {
                message: "material σ or maturity differs".to_owned(),
            });
        }
        if characterisation_hash != self.header.material.characterisation_hash {
            return Err(GroundTruthError::CharacterisationMismatch {
                message: "characterisation hash differs".to_owned(),
            });
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "config"))]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

    use super::*;

    /// A complete ground-truth artifact **written by the binary that
    /// predates this module** — an earlier `auga capture ground-truth`,
    /// where the schema was `pub` inside `auga_cli`'s bin target. Copied
    /// verbatim out of that run's output file (the `chain_gt.toml` of
    /// `capture_ground_truth_runs_the_full_chain`).
    ///
    /// It exercises every struct the format has: three points spanning a
    /// cluster stratum, a grid stratum and an unplanned one, five coverage
    /// rows, and every nested table.
    const PRE_RELOCATION_FILE: &str = r#"format_version = 2
unplanned_points = 1

[header]
tool = "auga capture ground-truth"
tool_version = "0.1.0"
body = 3

[header.protocol_identity]
schema_version = 1
protocol_id = "probe-v1"
protocol_version = "1"
definition_hash = "0000000000000000000000000000000000000000000000000000000000000000"

[header.material]
material_id = "sand"
penetration_sigma_m = 0.003
maturity = "provisional"
characterisation_hash = "0000000000000000000000000000000000000000000000000000000000000000"

[header.session]
config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
calibration_hash = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
stream_hash = "acb40725fdc630be3467a554961f11ec2215f368edfd842fe3845e4c2d0488e1"

[header.pivot_artifact]
tip_offset_m = [0.12339999999999993, -0.05669999999999999, 0.20999999999999994]
rms_m = 0.00000000000000043118028398592294
rotation_spread = 0.4496540488790522
sample_count = 60
session_config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
session_calibration_hash = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
session_stream_hash = "732a7262a8c9e9dce6c8ea320eb34727c5052cb1d2a2982999d4543c0bf34b2f"

[header.config.dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[header.config.plan.grid]
x_min_m = 0.0
x_max_m = 2.0
y_min_m = 0.0
y_max_m = 2.0
rows = 2
cols = 2
target_per_cell = 10

[[header.config.plan.cluster]]
label = "crater_rim"
x_min_m = 0.5
x_max_m = 1.0
y_min_m = 0.5
y_max_m = 1.0
target = 20

[[points]]
position_m = [0.75, 0.75, 0.09999999999999988]
sigma_gt_m = 0.0030066592756745818
stratum = "cluster:crater_rim"
t_start_ns = 0
t_end_ns = 590000000

[points.sigma]
scatter_m = 0.00000000000000006938893903907228
mean_marker_error_m = 0.0002000000000000001
tracking_m = 0.0002000000000000001
pivot_m = 0.00000000000000043118028398592294
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.5900000000000001
scatter_m = 0.00000000000000006938893903907228

[[points]]
position_m = [1.5, 1.5, 0.04999999999999994]
sigma_gt_m = 0.0030066592756745818
stratum = "grid:r1:c1"
t_start_ns = 800000000
t_end_ns = 1390000000

[points.sigma]
scatter_m = 0.000000000000000020816681711721685
mean_marker_error_m = 0.0002000000000000001
tracking_m = 0.0002000000000000001
pivot_m = 0.00000000000000043118028398592294
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.5900000000000001
scatter_m = 0.000000000000000020816681711721685

[[points]]
position_m = [5.0, 5.0, -0.00000000000000005551115123125783]
sigma_gt_m = 0.0030066592756745818
stratum = "unplanned"
t_start_ns = 1600000000
t_end_ns = 2190000000

[points.sigma]
scatter_m = 0.0
mean_marker_error_m = 0.0002000000000000001
tracking_m = 0.0002000000000000001
pivot_m = 0.00000000000000043118028398592294
penetration_m = 0.003

[points.dwell]
samples = 60
duration_s = 0.5900000000000001
scatter_m = 0.0

[[coverage]]
stratum = "cluster:crater_rim"
target = 20
captured = 1

[[coverage]]
stratum = "grid:r0:c0"
target = 10
captured = 0

[[coverage]]
stratum = "grid:r0:c1"
target = 10
captured = 0

[[coverage]]
stratum = "grid:r1:c0"
target = 10
captured = 0

[[coverage]]
stratum = "grid:r1:c1"
target = 10
captured = 1
"#;

    /// The relocation must not have moved the serialised form. A file the
    /// **pre-relocation** binary wrote parses here and re-serialises to the
    /// same bytes — which pins, in one assertion, every field name, every
    /// field *order in the emitted file* (declaration order is a separate
    /// question and the module doc measures it), the flat `stratum` string,
    /// the nesting, and (because
    /// [`GroundTruthFile::parse`] compares it) the value of
    /// [`OUTPUT_FORMAT_VERSION`].
    #[test]
    fn a_pre_relocation_file_round_trips_byte_for_byte() {
        let file = GroundTruthFile::parse(PRE_RELOCATION_FILE).unwrap();
        let text = toml::to_string(&file).unwrap();
        assert_eq!(text, PRE_RELOCATION_FILE);
    }

    #[test]
    fn a_malformed_format_two_artifact_keeps_the_typed_parse_location() {
        // The typed parse reports where the document went wrong; a parse
        // through an untyped value first would lose the line and column.
        let error = GroundTruthFile::parse("format_version = 2\n").unwrap_err();
        let GroundTruthError::Parse { message } = error else {
            panic!("expected a parse error, got {error:?}");
        };
        assert!(message.contains("line 1, column 1"), "{message}");
        assert!(message.contains("missing field"), "{message}");
    }

    #[test]
    fn non_finite_point_coordinates_are_refused_with_the_point_path() {
        for replacement in ["nan", "inf", "-inf"] {
            let text = PRE_RELOCATION_FILE.replacen(
                "position_m = [0.75, 0.75, 0.09999999999999988]",
                &format!("position_m = [{replacement}, 0, 0]"),
                1,
            );
            let result = GroundTruthFile::parse(&text);
            assert!(
                matches!(
                    result,
                    Err(GroundTruthError::Parse { ref message })
                        if message.contains("points[0].position_m")
                ),
                "accepted {replacement} coordinate: {result:?}"
            );
        }
    }

    #[test]
    fn non_finite_other_measurement_fields_are_refused() {
        for (needle, replacement, path) in [
            (
                "rms_m = 0.00000000000000043118028398592294",
                "rms_m = nan",
                "header.pivot_artifact.rms_m",
            ),
            (
                "radius_m = 0.005",
                "radius_m = inf",
                "header.config.dwell.radius_m",
            ),
            (
                "x_min_m = 0.5",
                "x_min_m = -inf",
                "header.config.plan.cluster[0].x_min_m",
            ),
            (
                "scatter_m = 0.00000000000000006938893903907228",
                "scatter_m = nan",
                "points[0].sigma.scatter_m",
            ),
        ] {
            let text = PRE_RELOCATION_FILE.replacen(needle, replacement, 1);
            assert!(text.contains(replacement), "fixture missing `{needle}`");
            assert!(
                matches!(
                    GroundTruthFile::parse(&text),
                    Err(GroundTruthError::Parse { ref message }) if message.contains(path)
                ),
                "accepted non-finite {path}"
            );
        }
    }

    #[test]
    fn oversized_ground_truth_text_is_refused_before_parsing() {
        const LIMIT: usize = 64 * 1024 * 1024;
        let mut text = String::with_capacity(LIMIT + 1);
        text.push_str(PRE_RELOCATION_FILE);
        text.push_str(&" ".repeat(LIMIT + 1 - text.len()));
        let Err(error) = GroundTruthFile::parse(&text) else {
            panic!("oversized input accepted")
        };
        assert!(error.to_string().contains("67108864-byte limit"), "{error}");
    }

    /// Round-tripping is not vacuous: the parse really did read the file.
    /// Without this a reader could not tell the round-trip test from one
    /// that copied its input.
    #[test]
    fn the_parsed_values_are_the_ones_on_disk() {
        let file = GroundTruthFile::parse(PRE_RELOCATION_FILE).unwrap();
        assert_eq!(file.format_version, OUTPUT_FORMAT_VERSION);
        assert_eq!(file.unplanned_points, 1);
        assert_eq!(file.header.body, 3);
        assert_eq!(file.header.tool, "auga capture ground-truth");
        assert_eq!(file.header.session.config_hash.len(), 64);
        assert_eq!(file.header.config.plan.cluster.len(), 1);
        assert_eq!(file.header.config.plan.cluster[0].label, "crater_rim");
        assert_eq!(file.points.len(), 3);
        assert_eq!(file.points[0].stratum, "cluster:crater_rim");
        assert_eq!(file.points[1].stratum, "grid:r1:c1");
        assert_eq!(file.points[2].stratum, "unplanned");
        assert_eq!(file.points[0].dwell.samples, 60);
        assert_eq!(file.points[0].sigma.penetration_m, 0.003);
        assert_eq!(file.coverage.len(), 5);
        assert_eq!(file.coverage[0].stratum, "cluster:crater_rim");
        assert_eq!(file.coverage[0].target, 20);
        assert_eq!(file.coverage[0].captured, 1);
    }

    /// `deny_unknown_fields` on **every** struct of the format, checked one
    /// struct at a time: a typo'd or invented key is refused rather than
    /// silently dropped. The `ConfigEcho` and `PlanEcho` cases have to
    /// introduce their table headers, because those two structs carry no
    /// scalars of their own and so emit no header of their own.
    ///
    /// Control: the unmutated fixture parses (asserted first). Without it a
    /// refusal could mean the fixture itself had gone bad.
    #[test]
    fn an_unknown_key_is_refused_in_every_struct_of_the_format() {
        assert!(GroundTruthFile::parse(PRE_RELOCATION_FILE).is_ok());
        let cases = [
            (
                "format_version = 2",
                "format_version = 2\nauga_unknown_key = 1",
                "GroundTruthFile",
            ),
            (
                "[header]",
                "[header]\nauga_unknown_key = 1",
                "GroundTruthHeader",
            ),
            (
                "[header.session]",
                "[header.session]\nauga_unknown_key = 1",
                "SessionIdentity",
            ),
            (
                "[header.pivot_artifact]",
                "[header.pivot_artifact]\nauga_unknown_key = 1",
                "PivotArtifactIdentity",
            ),
            (
                "[header.config.dwell]",
                "[header.config]\nauga_unknown_key = 1\n\n[header.config.dwell]",
                "ConfigEcho",
            ),
            (
                "[header.config.dwell]",
                "[header.config.dwell]\nauga_unknown_key = 1",
                "DwellEcho",
            ),
            (
                "[header.protocol_identity]",
                "[header.protocol_identity]\nauga_unknown_key = 1",
                "ProtocolIdentity",
            ),
            (
                "[header.material]",
                "[header.material]\nauga_unknown_key = 1",
                "MaterialIdentity",
            ),
            (
                "[header.config.plan.grid]",
                "[header.config.plan]\nauga_unknown_key = 1\n\n[header.config.plan.grid]",
                "PlanEcho",
            ),
            (
                "[header.config.plan.grid]",
                "[header.config.plan.grid]\nauga_unknown_key = 1",
                "GridPlan",
            ),
            (
                "[[header.config.plan.cluster]]",
                "[[header.config.plan.cluster]]\nauga_unknown_key = 1",
                "ClusterPlan",
            ),
            ("[[points]]", "[[points]]\nauga_unknown_key = 1", "GtPoint"),
            (
                "[points.sigma]",
                "[points.sigma]\nauga_unknown_key = 1",
                "SigmaComponents",
            ),
            (
                "[points.dwell]",
                "[points.dwell]\nauga_unknown_key = 1",
                "DwellStats",
            ),
            (
                "[[coverage]]",
                "[[coverage]]\nauga_unknown_key = 1",
                "CoverageRow",
            ),
        ];
        for (needle, replacement, struct_name) in cases {
            let mutated = PRE_RELOCATION_FILE.replacen(needle, replacement, 1);
            assert_ne!(mutated, PRE_RELOCATION_FILE, "{struct_name}: no anchor");
            let error = GroundTruthFile::parse(&mutated)
                .expect_err(&format!("{struct_name} accepted an unknown key"));
            assert!(
                matches!(error, GroundTruthError::Parse { .. }),
                "{struct_name}: {error}"
            );
        }
    }
    /// A missing `cluster` key parses via `#[serde(default)]`; this test also covers
    /// `--all-targets` runs, which omit doctests.
    #[test]
    fn a_plan_with_no_clusters_still_reads() {
        let start = PRE_RELOCATION_FILE
            .find("[[header.config.plan.cluster]]")
            .unwrap();
        let end = PRE_RELOCATION_FILE.find("[[points]]").unwrap();
        let mut mutated = String::from(&PRE_RELOCATION_FILE[..start]);
        mutated.push_str(&PRE_RELOCATION_FILE[end..]);
        assert!(!mutated.contains("[[header.config.plan.cluster]]"));
        assert!(!mutated.contains("label = "));

        let file = GroundTruthFile::parse(&mutated).unwrap();
        assert!(file.header.config.plan.cluster.is_empty());
        // The rest of the file is unaffected — the control that says the
        // excision removed the cluster block and nothing else.
        assert_eq!(file.points.len(), 3);
        assert_eq!(file.coverage.len(), 5);
    }

    #[test]
    fn a_point_without_its_sigma_gt_is_unrepresentable() {
        let mutated = PRE_RELOCATION_FILE.replacen("sigma_gt_m = 0.0030066592756745818\n", "", 1);
        assert_ne!(mutated, PRE_RELOCATION_FILE);
        let error = GroundTruthFile::parse(&mutated).unwrap_err();
        assert!(matches!(error, GroundTruthError::Parse { .. }), "{error}");
    }

    #[test]
    fn a_format_version_this_build_does_not_read_is_refused_by_name() {
        let mutated = PRE_RELOCATION_FILE.replacen("format_version = 2", "format_version = 3", 1);
        let error = GroundTruthFile::parse(&mutated).unwrap_err();
        assert_eq!(
            error,
            GroundTruthError::UnsupportedVersion {
                found: 3,
                expected: OUTPUT_FORMAT_VERSION,
            }
        );
        assert!(error.to_string().contains("format_version 3"), "{error}");
    }

    #[test]
    fn format_one_is_distinctly_refused_without_identity() {
        let legacy = PRE_RELOCATION_FILE.replacen("format_version = 2", "format_version = 1", 1);
        let error = GroundTruthFile::parse(&legacy).unwrap_err();
        assert_eq!(error, GroundTruthError::FormatOneUnsupported);
        assert!(error.to_string().contains("carries no protocol identity"));
    }

    /// A legacy artifact in the format-1 layout written by an earlier build.
    /// Its header carries the session, pivot, and config tables but no
    /// protocol identity or material characterisation provenance.
    const LEGACY_FORMAT_ONE_FILE: &str = r#"format_version = 1
unplanned_points = 0

[header]
tool = "auga capture ground-truth"
tool_version = "0.1.0"
body = 3
penetration_sigma_m = 0.003

[header.session]
config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
calibration_hash = "0000000000000000000000000000000000000000000000000000000000000000"
stream_hash = "0000000000000000000000000000000000000000000000000000000000000000"

[header.pivot_artifact]
tip_offset_m = [0.1, 0.0, 0.2]
rms_m = 0.000001
rotation_spread = 0.44
sample_count = 60
session_config_hash = "0000000000000000000000000000000000000000000000000000000000000000"
session_calibration_hash = "0000000000000000000000000000000000000000000000000000000000000000"
session_stream_hash = "0000000000000000000000000000000000000000000000000000000000000000"

[header.config.dwell]
radius_m = 0.005
min_duration_s = 0.5
min_samples = 5
max_gap_s = 0.05

[header.config.sigma]
penetration_m = 0.003

[header.config.plan.grid]
x_min_m = 0.0
x_max_m = 2.0
y_min_m = 0.0
y_max_m = 2.0
rows = 2
cols = 2
target_per_cell = 10
"#;

    #[test]
    fn legacy_format_one_layout_is_refused_as_unsupported() {
        let error = GroundTruthFile::parse(LEGACY_FORMAT_ONE_FILE).unwrap_err();
        assert_eq!(error, GroundTruthError::FormatOneUnsupported);
    }

    #[test]
    fn format_two_requires_positive_material_sigma_and_matching_point_component() {
        for bad in ["0.0", "-0.001", "nan", "inf"] {
            let text = PRE_RELOCATION_FILE.replace(
                "penetration_sigma_m = 0.003",
                &format!("penetration_sigma_m = {bad}"),
            );
            assert!(matches!(
                GroundTruthFile::parse(&text),
                Err(GroundTruthError::Parse { .. })
            ));
        }
        let mut file = GroundTruthFile::parse(PRE_RELOCATION_FILE).unwrap();
        file.points[0].sigma.penetration_m = 0.002;
        let text = toml::to_string(&file).unwrap();
        let error = GroundTruthFile::parse(&text).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("must equal header.material.penetration_sigma_m")
        );
    }

    #[test]
    fn every_identity_hash_must_be_64_lowercase_hex_characters() {
        let fields = [
            "config_hash",
            "calibration_hash",
            "stream_hash",
            "session_config_hash",
            "session_calibration_hash",
            "session_stream_hash",
            "definition_hash",
            "characterisation_hash",
        ];
        for field in fields {
            for invalid in ["00", &"A".repeat(64), &"g".repeat(64)] {
                let key = format!("{field} = \"");
                let source = PRE_RELOCATION_FILE
                    .lines()
                    .map(|line| {
                        if line.starts_with(&key) {
                            format!("{field} = \"{invalid}\"")
                        } else {
                            line.to_owned()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                assert_ne!(
                    source, PRE_RELOCATION_FILE,
                    "{field}: fixture missing field"
                );
                assert!(
                    matches!(
                        GroundTruthFile::parse(&source),
                        Err(GroundTruthError::Parse { .. })
                    ),
                    "{field} accepted {invalid:?}"
                );
            }
        }
    }

    #[test]
    fn text_that_is_not_the_format_is_refused() {
        for text in ["", "not toml at all {{"] {
            let error = GroundTruthFile::parse(text).unwrap_err();
            assert!(matches!(error, GroundTruthError::Parse { .. }), "{error}");
        }
    }

    const CHARACTERISATION: &str = "\
[protocol]\n\
schema_version = 1\n\
protocol_id = \"probe-v1\"\n\
protocol_version = \"1.0\"\n\
description = \"Repeated contact probing\"\n\
contact_force_levels_n = [1.0, 2.0]\n\
repeats_per_location = 3\n\
[[materials]]\n\
material_id = \"sand\"\n\
penetration_sigma_m = 0.003\n\
maturity = \"accepted-measurement\"\n";

    #[test]
    fn characterisation_hashes_frozen_canonical_bytes() {
        let text = "\
[protocol]\n\
schema_version = 1\n\
protocol_id = \"p\"\n\
protocol_version = \"1\"\n\
description = \"x\"\n\
contact_force_levels_n = [1.0]\n\
repeats_per_location = 1\n\
[[materials]]\n\
material_id = \"m\"\n\
penetration_sigma_m = 0.5\n\
maturity = \"provisional\"\n";
        let value = Characterisation::parse(text).unwrap();
        let protocol_bytes = encode_protocol(&value.protocol).unwrap();
        let characterisation_bytes = encode_characterisation(&value, &protocol_bytes).unwrap();
        let expected_protocol = hex_bytes(
            "1200000000000000617567612d67742d70726f746f636f6c2f31010000000100000000000000700100000000000000310100000000000000780100000000000000000000000000f03f01000000",
        );
        let expected_characterisation = hex_bytes(
            "1a00000000000000617567612d67742d63686172616374657269736174696f6e2f311200000000000000617567612d67742d70726f746f636f6c2f31010000000100000000000000700100000000000000310100000000000000780100000000000000000000000000f03f01000000010000000000000001000000000000006d000000000000e03f00",
        );
        assert_eq!(protocol_bytes, expected_protocol);
        assert_eq!(characterisation_bytes, expected_characterisation);
        let (identity, full_hash) = value.hashes().unwrap();
        assert_eq!(identity.schema_version, 1);
        assert_eq!(identity.protocol_id, "p");
        assert_eq!(
            identity.definition_hash,
            "bc5d7e97fffe39933c9b1d59a4446a5f794cfc519b4f5975e3d3d70d506924f5"
        );
        assert_eq!(
            full_hash,
            "c8284491aa6112206db4238c0c2f5e4f3defa1443ada0927461937f81a2a762e"
        );
        assert_eq!(
            identity.definition_hash,
            blake3::hash(&expected_protocol).to_hex().to_string()
        );
        assert_eq!(
            full_hash,
            blake3::hash(&expected_characterisation)
                .to_hex()
                .to_string()
        );
        assert_eq!(value.materials[0].maturity, SigmaMaturity::Provisional);
    }

    fn hex_bytes(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .chunks_exact(2)
            .map(|pair| {
                let digit = |byte: u8| match byte {
                    b'0'..=b'9' => byte - b'0',
                    b'a'..=b'f' => byte - b'a' + 10,
                    _ => panic!("invalid test hex"),
                };
                (digit(pair[0]) << 4) | digit(pair[1])
            })
            .collect()
    }

    #[test]
    fn hashes_refuse_a_characterisation_built_without_validation() {
        let valid = Characterisation::parse(CHARACTERISATION).unwrap();
        assert!(valid.hashes().is_ok());
        let mut nan_sigma = valid.clone();
        nan_sigma.materials[0].penetration_sigma_m = f64::NAN;
        assert!(matches!(
            nan_sigma.hashes(),
            Err(GroundTruthError::CharacterisationInvalid {
                field: "materials.penetration_sigma_m",
                ..
            })
        ));
        let mut infinite_force = valid.clone();
        infinite_force.protocol.contact_force_levels_n = vec![f64::INFINITY];
        assert!(matches!(
            infinite_force.hashes(),
            Err(GroundTruthError::CharacterisationInvalid {
                field: "protocol.contact_force_levels_n",
                ..
            })
        ));
        let mut duplicate = valid;
        let first = duplicate.materials[0].clone();
        duplicate.materials.push(first);
        assert!(matches!(
            duplicate.hashes(),
            Err(GroundTruthError::CharacterisationInvalid {
                field: "materials.material_id",
                ..
            })
        ));
    }

    #[test]
    fn material_order_is_canonical_and_sigma_only_changes_characterisation_hash() {
        let two_materials = CHARACTERISATION.replace(
            "[[materials]]\nmaterial_id = \"sand\"\npenetration_sigma_m = 0.003\nmaturity = \"accepted-measurement\"\n",
            "[[materials]]\nmaterial_id = \"zinc\"\npenetration_sigma_m = 0.003\nmaturity = \"accepted-measurement\"\n[[materials]]\nmaterial_id = \"sand\"\npenetration_sigma_m = 0.003\nmaturity = \"accepted-measurement\"\n",
        );
        assert_ne!(two_materials, CHARACTERISATION);
        let reordered = two_materials.replace(
            "[[materials]]\nmaterial_id = \"zinc\"\npenetration_sigma_m = 0.003\nmaturity = \"accepted-measurement\"\n[[materials]]\nmaterial_id = \"sand\"\npenetration_sigma_m = 0.003\nmaturity = \"accepted-measurement\"\n",
            "[[materials]]\nmaterial_id = \"sand\"\npenetration_sigma_m = 0.003\nmaturity = \"accepted-measurement\"\n[[materials]]\nmaterial_id = \"zinc\"\npenetration_sigma_m = 0.003\nmaturity = \"accepted-measurement\"\n",
        );
        assert_ne!(reordered, two_materials);
        let first = Characterisation::parse(&two_materials).unwrap();
        let second = Characterisation::parse(&reordered).unwrap();
        let (first_protocol, first_characterisation) = first.hashes().unwrap();
        let (second_protocol, second_characterisation) = second.hashes().unwrap();
        assert_eq!(
            first_protocol.definition_hash,
            second_protocol.definition_hash
        );
        assert_eq!(first_characterisation, second_characterisation);

        let changed_sigma = Characterisation::parse(
            &two_materials.replace("penetration_sigma_m = 0.003", "penetration_sigma_m = 0.004"),
        )
        .unwrap();
        let (changed_protocol, changed_characterisation) = changed_sigma.hashes().unwrap();
        assert_eq!(
            first_protocol.definition_hash,
            changed_protocol.definition_hash
        );
        assert_ne!(first_characterisation, changed_characterisation);
    }

    #[test]
    fn characterisation_rejects_invalid_protocol_and_material_values() {
        for (needle, replacement) in [
            ("schema_version = 1", "schema_version = 2"),
            ("protocol_id = \"probe-v1\"", "protocol_id = \"Upper\""),
            (
                "contact_force_levels_n = [1.0, 2.0]",
                "contact_force_levels_n = [2.0, 1.0]",
            ),
            ("repeats_per_location = 3", "repeats_per_location = 0"),
            ("penetration_sigma_m = 0.003", "penetration_sigma_m = 0.0"),
        ] {
            let invalid = CHARACTERISATION.replacen(needle, replacement, 1);
            assert_ne!(invalid, CHARACTERISATION);
            assert!(
                Characterisation::parse(&invalid).is_err(),
                "accepted {replacement}"
            );
        }
        assert!(matches!(
            Characterisation::parse(&" ".repeat(MAX_CHARACTERISATION_BYTES + 1)),
            Err(GroundTruthError::CharacterisationTooLarge { .. })
        ));
    }

    #[test]
    fn artifact_verifies_protocol_material_and_characterisation_hash() {
        let characterisation = Characterisation::parse(CHARACTERISATION).unwrap();
        let mut file = GroundTruthFile::parse(PRE_RELOCATION_FILE).unwrap();
        let (protocol_identity, characterisation_hash) = characterisation.hashes().unwrap();
        file.header.protocol_identity = protocol_identity;
        file.header.material.maturity = SigmaMaturity::AcceptedMeasurement;
        file.header.material.characterisation_hash = characterisation_hash;
        file.verify_characterisation(&characterisation).unwrap();

        let mut unknown = file.clone();
        unknown.header.material.material_id = "rock".to_owned();
        assert!(unknown.verify_characterisation(&characterisation).is_err());
        let mut different_sigma = file;
        different_sigma.header.material.penetration_sigma_m = 0.004;
        assert!(
            different_sigma
                .verify_characterisation(&characterisation)
                .is_err()
        );
    }
}
