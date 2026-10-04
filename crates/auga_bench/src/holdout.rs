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

use auga_core::ground_truth::{GroundTruthFile, SessionIdentity};
use auga_fusion::dem::DemView;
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

/// The map's session and fed-contact-point contribution lineage.
#[derive(Debug, Clone, PartialEq)]
pub struct MapContributionLineage {
    fused_sessions: Vec<SessionIdentity>,
    fed_contact_point_ids: Vec<String>,
}

impl MapContributionLineage {
    /// Constructs map lineage. Duplicate point ids are refused by the
    /// manifest constructor and named in its error.
    #[must_use]
    pub const fn new(
        fused_sessions: Vec<SessionIdentity>,
        fed_contact_point_ids: Vec<String>,
    ) -> Self {
        Self {
            fused_sessions,
            fed_contact_point_ids,
        }
    }
}

/// A validated evaluation manifest with deterministic ordering.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluationManifest {
    sessions: Vec<SessionRoleEntry>,
    lineage: MapContributionLineage,
}

impl EvaluationManifest {
    /// Validates roles and non-empty map lineage, then stores entries in
    /// stable order. Duplicate sessions (including sessions assigned two
    /// roles) and duplicate fed point ids are rejected here.
    pub fn new(
        mut sessions: Vec<SessionRoleEntry>,
        lineage: Option<MapContributionLineage>,
    ) -> Result<Self, ManifestError> {
        let Some(mut lineage) = lineage else {
            return Err(ManifestError::MissingLineage);
        };
        if lineage.fused_sessions.is_empty() && lineage.fed_contact_point_ids.is_empty() {
            return Err(ManifestError::EmptyLineage);
        }

        sessions.sort_unstable_by(|left, right| session_cmp(&left.session, &right.session));
        for index in 1..sessions.len() {
            let duplicate = sessions
                .get(index.wrapping_sub(1))
                .zip(sessions.get(index))
                .is_some_and(|(left, right)| left.session == right.session);
            if duplicate {
                let Some(entry) = sessions.get_mut(index) else {
                    return Err(ManifestError::Allocation);
                };
                let stream_hash = std::mem::take(&mut entry.session.stream_hash);
                return Err(ManifestError::DuplicateSession { stream_hash });
            }
        }

        lineage.fused_sessions.sort_unstable_by(session_cmp);
        for index in 1..lineage.fused_sessions.len() {
            let duplicate = lineage
                .fused_sessions
                .get(index.wrapping_sub(1))
                .zip(lineage.fused_sessions.get(index))
                .is_some_and(|(left, right)| left == right);
            if duplicate {
                let Some(session) = lineage.fused_sessions.get_mut(index) else {
                    return Err(ManifestError::Allocation);
                };
                let stream_hash = std::mem::take(&mut session.stream_hash);
                return Err(ManifestError::DuplicateFusedSession { stream_hash });
            }
        }

        lineage.fed_contact_point_ids.sort_unstable();
        for index in 1..lineage.fed_contact_point_ids.len() {
            let duplicate = lineage
                .fed_contact_point_ids
                .get(index.wrapping_sub(1))
                .zip(lineage.fed_contact_point_ids.get(index))
                .is_some_and(|(left, right)| left == right);
            if duplicate {
                let Some(id) = lineage.fed_contact_point_ids.get_mut(index) else {
                    return Err(ManifestError::Allocation);
                };
                let duplicate_id = std::mem::take(id);
                return Err(ManifestError::DuplicateFedPointId {
                    point_id: duplicate_id,
                });
            }
        }

        Ok(Self { sessions, lineage })
    }

    /// The role entries, sorted by session identity.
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
    /// No contribution lineage was provided.
    #[error("map contribution lineage is absent")]
    MissingLineage,
    /// Lineage contains neither fused sessions nor fed contact points.
    #[error("map contribution lineage is empty")]
    EmptyLineage,
    /// A session was declared more than once, possibly under two roles.
    #[error("session {stream_hash} has more than one declared role")]
    DuplicateSession {
        /// Stream hash of the repeated session.
        stream_hash: String,
    },
    /// A fused-session source was listed more than once.
    #[error("fused session {stream_hash} appears more than once in lineage")]
    DuplicateFusedSession {
        /// Stream hash of the repeated session.
        stream_hash: String,
    },
    /// A fed point source id was listed more than once.
    #[error("fed contact point {point_id} appears more than once in lineage")]
    DuplicateFedPointId {
        /// Repeated source id.
        point_id: String,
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
    /// A held-out session contributed observations to the map.
    #[error("holdout session {stream_hash} appears in fused-session lineage")]
    HoldoutInFusedLineage {
        /// Stream hash of the leaked session.
        stream_hash: String,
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

/// Checks holdout role and contribution lineage before evaluating any points.
///
/// # Errors
/// Returns a manifest error for an undeclared/non-holdout session, a session
/// present in fused lineage, every point source id also fed as geometry, or a
/// failure from the unchanged accuracy evaluator.
pub fn evaluate_holdout<'a>(
    manifest: &'a EvaluationManifest,
    file: &GroundTruthFile,
    view: &DemView,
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
    if manifest
        .lineage
        .fused_sessions
        .binary_search_by(|session| session_cmp(session, gt_session))
        .is_ok()
    {
        return Err(ManifestError::HoldoutInFusedLineage {
            stream_hash: copy_string(&gt_session.stream_hash)?,
        });
    }

    let mut leaked = Vec::new();
    for (index, point) in file.points.iter().enumerate() {
        let source_id = point_source_id(&gt_session.stream_hash, index)?;
        if manifest
            .lineage
            .fed_contact_point_ids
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

    let accuracy = evaluate_gt_points(file, view, voxel_size)?;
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
