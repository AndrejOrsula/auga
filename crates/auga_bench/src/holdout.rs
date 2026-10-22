//! Validated session-role metadata and a fail-closed ground-truth holdout gate.
//!
//! Point source identifiers use `<GT session stream hash>#<point index>`,
//! where the index is the point's position in [`GroundTruthFile::points`].
//! A rejected leaked point reports that identifier and its inclusive dwell
//! interval `[t_start_ns, t_end_ns]`.
//!
//! The manifest is a typed Rust value; it has no persisted format. Its
//! identity is the exact validated manifest value, exposed by reference in
//! [`ManifestIdentity`]. This gate delegates clean inputs to
//! [`evaluate_gt_points`] unchanged. Its result is not a terrain-accuracy
//! result.

use std::fmt::Write as _;
use std::io::Read;

use auga_core::Timestamp;
use auga_core::ground_truth::{GroundTruthFile, SessionIdentity};
use auga_core::map::{AttenuationFactor, Map, MapParams, MapSourceProvenance, PersistError};
use auga_fusion::dem::{DemError, DemView, DemViewParams};
use thiserror::Error;

use crate::accuracy::{AccuracyError, GtPointAccuracy, evaluate_gt_points};

/// A session's declared evaluation role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SessionRole {
    /// Observations contributed to map reconstruction.
    ReconstructionInput,
    /// Observations contributed to calibration.
    Calibration,
    /// Wand observations reserved for evaluation.
    EvaluationHoldout,
}

impl SessionRole {
    const fn label(self) -> &'static str {
        match self {
            Self::ReconstructionInput => "reconstruction_input",
            Self::Calibration => "calibration",
            Self::EvaluationHoldout => "evaluation_holdout",
        }
    }
}

/// One session and its unique manifest role.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionRoleEntry {
    session: SessionIdentity,
    role: SessionRole,
}

impl SessionRoleEntry {
    /// Declares `session` under `role`.
    #[must_use]
    pub const fn new(session: SessionIdentity, role: SessionRole) -> Self {
        Self { session, role }
    }

    /// The declared session identity.
    #[must_use]
    pub const fn session(&self) -> &SessionIdentity {
        &self.session
    }

    /// The session's declared role.
    #[must_use]
    pub const fn role(&self) -> SessionRole {
        self.role
    }
}

/// A DEM view rebuilt from a persisted map stream and bound to that stream's
/// verified assembly lineage.
///
/// [`BoundDemView::load`] verifies the persisted source against the expected
/// source, loads the map, and rebuilds the view from that map. Future assembly paths
/// that feed ground-truth geometry must record those point IDs in lineage
/// before their views can be used for holdout evaluation.
#[derive(Debug, Clone)]
pub struct BoundDemView {
    view: DemView,
    sessions: Vec<SessionIdentity>,
}

impl BoundDemView {
    /// Loads a persisted map and builds the bound evaluation view from it.
    ///
    /// # Errors
    /// [`BoundViewError::Persistence`] when the map stream cannot be loaded,
    /// including when its persisted source differs from `expected_source`;
    /// [`BoundViewError::Dem`] when `dem` contains invalid DEM parameters
    /// rejected by [`DemView::new`]; rebuilding the view from the loaded map
    /// is infallible. [`BoundViewError::MissingSessions`] when the verified map
    /// source records no sessions; [`BoundViewError::DuplicateSession`]
    /// (defensive) when a repeated source session is encountered; and
    /// [`BoundViewError::Allocation`] when lineage cannot be copied.
    pub fn load(
        r: impl Read,
        expected: &MapParams,
        expected_source: &MapSourceProvenance,
        attenuation: AttenuationFactor,
        dem: DemViewParams,
        now: Timestamp,
    ) -> Result<Self, BoundViewError> {
        let (map, provenance) = Map::load(r, expected, expected_source, attenuation)?;
        if provenance.source.spans().is_empty() {
            return Err(BoundViewError::MissingSessions);
        }
        let mut view = DemView::new(dem, now)?;
        let _ = view.rebuild(&map);
        let mut sessions = Vec::new();
        sessions
            .try_reserve_exact(provenance.source.spans().len())
            .map_err(|_| BoundViewError::Allocation)?;
        for span in provenance.source.spans() {
            sessions.push(copy_session(&span.session)?);
        }
        sessions.sort_unstable_by(session_cmp);
        for pair in sessions.windows(2) {
            if let [left, right] = pair
                && left == right
            {
                return Err(BoundViewError::DuplicateSession {
                    stream_hash: copy_view_string(&right.stream_hash)?,
                });
            }
        }
        Ok(Self { view, sessions })
    }

    /// The DEM view supplied to this bound evaluation.
    #[must_use]
    pub const fn view(&self) -> &DemView {
        &self.view
    }

    /// The source sessions copied from the map's verified provenance, sorted
    /// by stream hash, then config and calibration hash.
    #[must_use]
    pub fn sessions(&self) -> &[SessionIdentity] {
        &self.sessions
    }

    /// Ground-truth point IDs recorded as geometry-fed, in stable order.
    ///
    /// Future assembly paths must add that lineage before their view can be
    /// evaluated.
    #[must_use]
    pub fn fed_ground_truth_point_ids(&self) -> &[String] {
        &[]
    }
}

fn copy_session(session: &SessionIdentity) -> Result<SessionIdentity, BoundViewError> {
    Ok(SessionIdentity {
        config_hash: copy_view_string(&session.config_hash)?,
        calibration_hash: copy_view_string(&session.calibration_hash)?,
        stream_hash: copy_view_string(&session.stream_hash)?,
    })
}

fn copy_view_string(value: &str) -> Result<String, BoundViewError> {
    let mut out = String::new();
    out.try_reserve_exact(value.len())
        .map_err(|_| BoundViewError::Allocation)?;
    out.push_str(value);
    Ok(out)
}

/// Refusal while binding an evaluated view to assembly provenance.
#[derive(Debug, Error)]
pub enum BoundViewError {
    /// Loading the persisted map failed.
    #[error("evaluation map persistence failed: {0}")]
    Persistence(#[from] PersistError),
    /// The evaluated DEM parameters were invalid for [`DemView::new`].
    #[error("evaluation DEM view failed: {0}")]
    Dem(#[from] DemError),
    /// No session was recorded as a source of the evaluated map.
    #[error("evaluation view provenance has no sessions")]
    MissingSessions,
    /// A source session appears more than once.
    ///
    /// Defensive: a validated [`MapSourceProvenance`] cannot reach this,
    /// because `MapSourceProvenance::new` already refuses two spans with one
    /// stream hash (`PersistError::DuplicateSessionSpan`), and that is the
    /// only way to build one.
    #[error("evaluation view provenance repeats session {stream_hash}")]
    DuplicateSession {
        /// Stream hash of the repeated session.
        stream_hash: String,
    },
    /// A required input-sized allocation could not be reserved.
    #[error("could not reserve memory for evaluation view lineage")]
    Allocation,
}

/// A validated evaluation manifest with deterministic ordering.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluationManifest {
    sessions: Vec<SessionRoleEntry>,
}

impl EvaluationManifest {
    /// Validates roles and stores entries in stable order (by stream hash,
    /// then config and calibration hash).
    ///
    /// # Errors
    /// [`ManifestError::DuplicateSession`] naming the stream when two entries
    /// share a stream hash; [`ManifestError::Allocation`] when that name
    /// cannot be copied.
    pub fn new(mut sessions: Vec<SessionRoleEntry>) -> Result<Self, ManifestError> {
        sessions.sort_unstable_by(|left, right| session_cmp(&left.session, &right.session));
        for pair in sessions.windows(2) {
            if let [left, right] = pair
                && left.session.stream_hash == right.session.stream_hash
            {
                return Err(ManifestError::DuplicateSession {
                    stream_hash: copy_string(&right.session.stream_hash)?,
                });
            }
        }

        Ok(Self { sessions })
    }

    /// The role entries, sorted by session identity; stream hashes are unique.
    #[must_use]
    pub fn sessions(&self) -> &[SessionRoleEntry] {
        &self.sessions
    }
}

/// An exact, deterministic identity handle for a validated manifest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManifestIdentity<'a> {
    manifest: &'a EvaluationManifest,
}

impl<'a> ManifestIdentity<'a> {
    /// The validated manifest contents represented by this identity.
    #[must_use]
    pub const fn manifest(self) -> &'a EvaluationManifest {
        self.manifest
    }
}

/// Successful held-out evaluation and the exact manifest identity used.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluationOutcome<'a> {
    /// The existing point-accuracy result, unchanged.
    pub accuracy: GtPointAccuracy,
    /// Exact validated manifest identity used by the gate.
    pub manifest_identity: ManifestIdentity<'a>,
}

/// One leaked point, with its stable source id and dwell interval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeakedPoint {
    /// `<stream hash>#<point index>`.
    pub source_id: String,
    /// First dwell instant in nanoseconds.
    pub t_start_ns: i64,
    /// Last dwell instant in nanoseconds.
    pub t_end_ns: i64,
}

/// Manifest construction or holdout-gate refusal.
#[derive(Debug, Error, PartialEq)]
pub enum ManifestError {
    /// Two manifest entries for one stream: their sessions share a stream
    /// hash, whatever their other identity fields or roles.
    #[error("stream {stream_hash} has more than one manifest entry")]
    DuplicateSession {
        /// The shared stream hash.
        stream_hash: String,
    },
    /// A map-contributing manifest session is absent from the evaluated view.
    #[error("map session {stream_hash} is missing from evaluation view lineage")]
    MissingMapSession {
        /// Stream hash of the absent map-contributing session.
        stream_hash: String,
    },
    /// The evaluated view contains a session the manifest does not mark as map input.
    #[error("evaluation view session {stream_hash} is not a map-contributing manifest session")]
    UnexpectedViewSession {
        /// Stream hash of the session without a map-contributing manifest role.
        stream_hash: String,
    },
    /// A stream the manifest holds out appears in the evaluated view's
    /// lineage, matched by stream hash whatever the view session's config
    /// or calibration hash.
    #[error("holdout session {stream_hash} appears in evaluation view lineage")]
    HoldoutInViewLineage {
        /// Stream hash of the held-out session found in the view lineage.
        stream_hash: String,
    },
    /// The GT file's session was not declared in the manifest.
    #[error("ground-truth session {stream_hash} is undeclared")]
    UndeclaredSession {
        /// Stream hash of the undeclared ground-truth session.
        stream_hash: String,
    },
    /// The GT file's session was declared with a non-holdout role.
    #[error("ground-truth session {stream_hash} has role {role}")]
    WrongRole {
        /// Stream hash of the ground-truth session.
        stream_hash: String,
        /// The role declared by the manifest.
        role: &'static str,
    },
    /// Every leaking source id is included in deterministic order.
    #[error("held-out wand points contributed to map geometry: {points:?}")]
    LeakedContactPoints {
        /// Leaked ids and their dwell intervals, sorted by source id.
        points: Vec<LeakedPoint>,
    },
    /// A required input-sized allocation could not be reserved.
    #[error("could not reserve memory for holdout validation")]
    Allocation,
    /// Source-id length arithmetic overflowed.
    #[error("ground-truth source id length overflow")]
    SourceIdTooLong,
    /// Accuracy scoring rejected the artifact after the holdout checks passed.
    #[error("ground-truth accuracy evaluation failed: {0}")]
    Accuracy(#[from] AccuracyError),
}

/// Checks held-out roles and the persisted map lineage before scoring.
///
/// In order: the ground-truth file's session must be declared (full
/// [`SessionIdentity`] match) as [`SessionRole::EvaluationHoldout`]; no
/// held-out stream may appear in the view's verified map lineage, matched by
/// stream hash whatever the view session's other identity fields; and the
/// view's sessions must equal the manifest's
/// [`SessionRole::ReconstructionInput`] sessions as full identities, both
/// ways, so one stream under another header is a mismatch. The view is loaded
/// and rebuilt from the persisted map by [`BoundDemView::load`].
///
/// # Errors
/// Returns a manifest error for an undeclared/non-holdout session, a held-out
/// stream in the view's lineage, any other mismatch between manifest map
/// roles and verified map provenance, or a failure from the unchanged
/// accuracy evaluator.
pub fn evaluate_holdout<'a>(
    manifest: &'a EvaluationManifest,
    file: &GroundTruthFile,
    view: &BoundDemView,
    voxel_size: f32,
) -> Result<EvaluationOutcome<'a>, ManifestError> {
    let gt_session = &file.header.session;
    let Some(entry) = manifest
        .sessions
        .iter()
        .find(|entry| entry.session == *gt_session)
    else {
        return Err(ManifestError::UndeclaredSession {
            stream_hash: copy_string(&gt_session.stream_hash)?,
        });
    };
    if entry.role != SessionRole::EvaluationHoldout {
        return Err(ManifestError::WrongRole {
            stream_hash: copy_string(&gt_session.stream_hash)?,
            role: entry.role.label(),
        });
    }
    // View sessions sort by stream hash first, so a stream-hash search is valid.
    for entry in &manifest.sessions {
        if entry.role != SessionRole::EvaluationHoldout {
            continue;
        }
        let stream = entry.session.stream_hash.as_str();
        if view
            .sessions
            .binary_search_by(|s| s.stream_hash.as_str().cmp(stream))
            .is_ok()
        {
            return Err(ManifestError::HoldoutInViewLineage {
                stream_hash: copy_string(stream)?,
            });
        }
    }
    for entry in &manifest.sessions {
        let in_view = view
            .sessions
            .binary_search_by(|s| session_cmp(s, &entry.session))
            .is_ok();
        let contributes = entry.role == SessionRole::ReconstructionInput;
        if contributes && !in_view {
            return Err(ManifestError::MissingMapSession {
                stream_hash: copy_string(&entry.session.stream_hash)?,
            });
        }
        if in_view && !contributes {
            return Err(ManifestError::UnexpectedViewSession {
                stream_hash: copy_string(&entry.session.stream_hash)?,
            });
        }
    }
    for session in &view.sessions {
        let role = manifest
            .sessions
            .binary_search_by(|entry| session_cmp(&entry.session, session))
            .ok()
            .and_then(|index| manifest.sessions.get(index))
            .map(SessionRoleEntry::role);
        if role != Some(SessionRole::ReconstructionInput) {
            return Err(ManifestError::UnexpectedViewSession {
                stream_hash: copy_string(&session.stream_hash)?,
            });
        }
    }
    // Keep the check for any future recorded lineage;
    // such IDs cannot be supplied by this crate's callers.

    let mut leaked = Vec::new();
    for (index, point) in file.points.iter().enumerate() {
        let source_id = point_source_id(&gt_session.stream_hash, index)?;
        if view
            .fed_ground_truth_point_ids()
            .binary_search(&source_id)
            .is_ok()
        {
            leaked
                .try_reserve(1)
                .map_err(|_| ManifestError::Allocation)?;
            leaked.push(LeakedPoint {
                source_id,
                t_start_ns: point.t_start_ns,
                t_end_ns: point.t_end_ns,
            });
        }
    }
    if !leaked.is_empty() {
        leaked.sort_unstable_by(|left, right| left.source_id.cmp(&right.source_id));
        return Err(ManifestError::LeakedContactPoints { points: leaked });
    }

    let accuracy = evaluate_gt_points(file, &view.view, voxel_size)?;
    Ok(EvaluationOutcome {
        accuracy,
        manifest_identity: ManifestIdentity { manifest },
    })
}

fn point_source_id(stream_hash: &str, index: usize) -> Result<String, ManifestError> {
    let capacity = stream_hash
        .len()
        .checked_add(1)
        .and_then(|length| length.checked_add(20))
        .ok_or(ManifestError::SourceIdTooLong)?;
    let mut source_id = String::new();
    source_id
        .try_reserve_exact(capacity)
        .map_err(|_| ManifestError::Allocation)?;
    source_id.push_str(stream_hash);
    source_id.push('#');
    write!(&mut source_id, "{index}").map_err(|_| ManifestError::Allocation)?;
    Ok(source_id)
}

fn copy_string(value: &str) -> Result<String, ManifestError> {
    let mut copy = String::new();
    copy.try_reserve_exact(value.len())
        .map_err(|_| ManifestError::Allocation)?;
    copy.push_str(value);
    Ok(copy)
}

fn session_cmp(left: &SessionIdentity, right: &SessionIdentity) -> std::cmp::Ordering {
    left.stream_hash
        .cmp(&right.stream_hash)
        .then_with(|| left.config_hash.cmp(&right.config_hash))
        .then_with(|| left.calibration_hash.cmp(&right.calibration_hash))
}
