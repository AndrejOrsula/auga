//! The pivot artifact: the file `auga calibrate wand-pivot --output` writes
//! and the ground-truth capture tool ([`crate::capture`]) consumes.
//!
//! Two invariants carry the
//! design:
//!
//! - **Existence implies acceptance.** The artifact is written only after a
//!   fit passes the gate ([`crate::calibrate::MAX_RMS_M`]);
//!   a rejected or refused fit writes nothing, and
//!   [`PivotArtifact::from_accepted`] refuses a non-accepted fit even if a
//!   caller tries. It also refuses a rotation spread above the 1.0 maximum,
//!   with the loader's own check, so it never builds an artifact the loader
//!   refuses on that ground.
//! - **Loading re-verifies.** A load refuses, each **by name** in its
//!   message — defence against a hand-edited file — an unknown format
//!   version; a recorded residual that is non-finite, strictly negative, or
//!   above the acceptance threshold; and the other acceptance-implied
//!   invariants the format can represent: sample count below the solver's
//!   minimum, rotation spread non-finite, below the degeneracy floor or
//!   above its mathematical maximum of 1.0, and a non-finite component in
//!   either fit vector. Beneath those, the schema
//!   itself refuses malformed TOML, a missing field and an unknown key
//!   (every struct is `deny_unknown_fields`), so a typo is an error rather
//!   than a silently defaulted value.
//!
//!   Two precisions, since this bullet is claimed exhaustive below. The
//!   refusals are named in their *messages*, not one enum variant each:
//!   `UnknownVersion`, `ResidualAboveThreshold` and `Parse` are distinct,
//!   while the remaining invariant failures share
//!   [`ArtifactError::InvariantViolated`] and are distinguished by its
//!   `reason`. And "strictly negative" is literal — the test is
//!   `rms_m < 0.0`, so `-0.0` is admitted; it squares to zero and so cannot
//!   affect the σ_gt this residual feeds.
//!
//! ## What loading does **not** verify
//!
//! The bullet above enumerates every check there is, so read it as
//! exhaustive rather than illustrative. Three things a reader might
//! reasonably expect are *not* checked, and no error variant exists for
//! them:
//!
//! - **The recorded fit is never re-derived.** The loader validates that the
//!   numbers describe a fit `auga calibrate wand-pivot` *could* have accepted;
//!   it does not re-run the solve to confirm they are the fit it *did*
//!   produce. A file whose fields are individually plausible but jointly fabricated loads clean.
//!   The only remedy is to re-run `auga calibrate wand-pivot` on the named
//!   session and compare.
//! - **The `[session]` hashes are recorded, not checked.** Nothing compares
//!   them against any session — not the one the fit came from, and
//!   deliberately not the capture session either, since a pivot session is
//!   *supposed* to differ from the capture session it is used on. They are
//!   provenance to be carried forward and audited by a human, not a
//!   constraint the loader enforces. `capture.rs` echoes both identities
//!   side by side in the output header for exactly that purpose.
//! - **The hash fields are not validated as digests.** They are `String`s
//!   written as 64 lowercase hex characters, but an empty or malformed value
//!   parses and is then echoed into the ground-truth header as provenance.
//!
//! The residual exposure these leave is a correct-looking artifact from the
//! wrong physical wand carrying the same body id — real, and outside
//! anything this format can detect.
//!
//! Format: versioned TOML. `format_version` is a root key; `[fit]` carries
//! the body id, fitted tip offset (body frame, metres), pivot point (world,
//! metres), RMS residual (metres), rotation spread and sample count;
//! `[session]` carries the source session's identity — the recorded config
//! hash, the recorded calibration hash, and the BLAKE3 stream hash of the
//! session's canonical event encoding
//! ([`auga_io::session::stream_hash`]) as the container's own identity.

use std::io::Read;
use std::path::Path;

use auga_core::BodyId;
pub use auga_core::ground_truth::SessionIdentity;
use auga_io::session::SessionReplayer;
use serde::{Deserialize, Serialize};

use crate::calibrate::{MAX_RMS_M, MIN_ROTATION_SPREAD, MIN_SAMPLES, PivotFit};

/// The pivot-artifact format version this build writes and the only one it
/// reads. Loading refuses any other value by name.
pub const ARTIFACT_FORMAT_VERSION: u32 = 1;

/// Largest pivot-artifact file accepted by the loader (1 MiB).
const MAX_ARTIFACT_BYTES: u64 = 1024 * 1024;

/// Maximum possible value of `λ_min(I − S̄ᵀS̄)`.
const MAX_ROTATION_SPREAD: f64 = 1.0;

/// The rotation-spread ceiling, one of the invariants [`verify_fit`]
/// applies on both the build and the load path.
fn check_spread_ceiling(spread: f64, path: &str) -> Result<(), ArtifactError> {
    if spread > MAX_ROTATION_SPREAD {
        return Err(ArtifactError::InvariantViolated {
            path: path.to_owned(),
            reason: format!("rotation spread {spread} is above the 1.0 maximum"),
        });
    }
    Ok(())
}

/// Every acceptance-implied invariant of a fit, shared by
/// [`PivotArtifact::from_accepted`] and [`PivotArtifact::parse`] so the
/// writer never builds an artifact the loader refuses. `path` names the
/// artifact in the error (`"<accepted fit>"` when building).
fn verify_fit(fit: &ArtifactFit, path: &str) -> Result<(), ArtifactError> {
    if !fit.rms_m.is_finite() || fit.rms_m < 0.0 {
        return Err(ArtifactError::InvariantViolated {
            path: path.to_owned(),
            reason: format!(
                "RMS residual {} is not a finite non-negative number",
                fit.rms_m
            ),
        });
    }
    if fit.rms_m > MAX_RMS_M {
        return Err(ArtifactError::ResidualAboveThreshold {
            path: path.to_owned(),
            rms_m: fit.rms_m,
        });
    }
    if fit.sample_count < MIN_SAMPLES {
        return Err(ArtifactError::InvariantViolated {
            path: path.to_owned(),
            reason: format!(
                "sample count {} is below the solver minimum {MIN_SAMPLES}",
                fit.sample_count
            ),
        });
    }
    if !fit.rotation_spread.is_finite() {
        return Err(ArtifactError::InvariantViolated {
            path: path.to_owned(),
            reason: format!(
                "rotation spread {} is not a finite number",
                fit.rotation_spread
            ),
        });
    }
    if fit.rotation_spread < MIN_ROTATION_SPREAD {
        return Err(ArtifactError::InvariantViolated {
            path: path.to_owned(),
            reason: format!(
                "rotation spread {} is below the {MIN_ROTATION_SPREAD} degeneracy floor",
                fit.rotation_spread
            ),
        });
    }
    check_spread_ceiling(fit.rotation_spread, path)?;
    let finite3 = |v: &[f64; 3]| v.iter().all(|x| x.is_finite());
    if !finite3(&fit.tip_offset_m) || !finite3(&fit.pivot_world_m) {
        return Err(ArtifactError::InvariantViolated {
            path: path.to_owned(),
            reason: "tip offset or pivot point carries a non-finite component".to_owned(),
        });
    }
    Ok(())
}

/// A loaded-or-built pivot artifact. The production paths build one only
/// from an accepted fit ([`Self::from_accepted`]) or a fully re-verified
/// file ([`Self::load`] / [`Self::parse`]), so a value from those paths
/// implies the acceptance gate passed. The type does not enforce
/// that by itself: its fields are public inside this binary and it derives
/// `Deserialize`, so a struct literal (the capture tests build fixtures that
/// way) or a direct deserialisation skips every check. Code that needs the
/// guarantee takes the value from one of those three functions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PivotArtifact {
    /// The artifact format version ([`ARTIFACT_FORMAT_VERSION`]).
    pub format_version: u32,
    /// The accepted fit.
    pub fit: ArtifactFit,
    /// Identity of the session the fit was solved from.
    pub session: SessionIdentity,
}

/// The accepted pivot fit as recorded in the artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactFit {
    /// The wand rigid-body id the fit was solved for.
    pub body: u32,
    /// Fitted tip offset in the body frame, metres.
    pub tip_offset_m: [f64; 3],
    /// Fitted pivot point in the world frame, metres.
    pub pivot_world_m: [f64; 3],
    /// RMS pivot residual at the solution, metres. Necessarily
    /// ≤ [`MAX_RMS_M`]: written only on acceptance, re-checked on load.
    pub rms_m: f64,
    /// The rotation-spread measure `λ_min(I − S̄ᵀS̄)` of the solve, in
    /// `[0, 1]`.
    pub rotation_spread: f64,
    /// Number of pose samples the fit used.
    pub sample_count: usize,
}

/// The identity of an opened session.
///
/// A free function rather than `SessionIdentity::of`, because
/// [`SessionIdentity`] is defined in
/// [`auga_core::ground_truth`](auga_core::ground_truth::SessionIdentity) —
/// the ground-truth artifact's header records the same identity, and one
/// on-disk shape must not have two definitions — and an inherent `impl` may
/// only be written in the crate that owns the type. The *constructor* has to
/// stay here: deriving the stream hash needs `auga_io`, which `auga_core`
/// deliberately cannot reach.
///
/// # Errors
///
/// [`ArtifactError::SessionEncode`] if an event cannot be re-encoded
/// for the stream hash (implies a container this format version cannot
/// express — not reachable for a session the replayer itself opened).
pub fn session_identity(replayer: &SessionReplayer) -> Result<SessionIdentity, ArtifactError> {
    let stream = auga_io::session::stream_hash(replayer.events()).map_err(|e| {
        ArtifactError::SessionEncode {
            message: e.to_string(),
        }
    })?;
    Ok(SessionIdentity {
        config_hash: replayer.config_hash().to_hex(),
        calibration_hash: replayer.calibration_hash().to_hex(),
        stream_hash: stream.to_hex(),
    })
}

/// Why a pivot artifact could not be built, written, or loaded. Every
/// refusal is named; a tampered or unknown file is never partially trusted.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ArtifactError {
    /// [`PivotArtifact::from_accepted`] was handed a fit that misses the
    /// acceptance gate — an artifact's existence must imply an accepted
    /// fit, so the constructor is a second gate, not a formality.
    #[error(
        "refusing to build a pivot artifact from a non-accepted fit: RMS \
         residual {rms_m:.6e} m exceeds the {MAX_RMS_M:.1e} m acceptance \
         threshold"
    )]
    NotAccepted {
        /// The offending residual, metres.
        rms_m: f64,
    },
    /// A session event could not be re-encoded for the stream hash.
    #[error("cannot hash session event stream: {message}")]
    SessionEncode {
        /// The underlying encoding error.
        message: String,
    },
    /// The artifact file could not be read.
    #[error("cannot read pivot artifact {path}: {message}")]
    Read {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        message: String,
    },
    /// The artifact bytes are not the TOML this format defines.
    #[error("invalid pivot artifact {path}: {message}")]
    Parse {
        /// The path that failed.
        path: String,
        /// The TOML error.
        message: String,
    },
    /// The artifact declares a format version this build does not read.
    #[error(
        "pivot artifact {path} declares format version {found}, but this \
         build reads only version {ARTIFACT_FORMAT_VERSION} — refusing to \
         guess at an unknown format"
    )]
    UnknownVersion {
        /// The path that failed.
        path: String,
        /// The declared version.
        found: u32,
    },
    /// The artifact's recorded residual misses the acceptance gate — an
    /// accepted-fit artifact cannot legitimately carry one, so this is a
    /// hand-edited or corrupted file.
    #[error(
        "pivot artifact {path} records an RMS residual of {rms_m:.6e} m, \
         above the {MAX_RMS_M:.1e} m acceptance threshold — an artifact is \
         written only for an accepted fit, so this file was edited or \
         corrupted; refusing it"
    )]
    ResidualAboveThreshold {
        /// The path that failed.
        path: String,
        /// The recorded residual, metres.
        rms_m: f64,
    },
    /// A recorded field violates an invariant every accepted fit satisfies
    /// (non-finite numbers, too few samples, degenerate rotation spread).
    #[error(
        "pivot artifact {path} is not a possible accepted fit: {reason} — \
         refusing it"
    )]
    InvariantViolated {
        /// The path that failed.
        path: String,
        /// Which invariant failed.
        reason: String,
    },
}

impl PivotArtifact {
    /// Builds the artifact for an **accepted** fit solved from the session
    /// behind `replayer`.
    ///
    /// # Errors
    ///
    /// [`ArtifactError::NotAccepted`] if `fit` misses the acceptance gate —
    /// the write-only-on-acceptance rule enforced at the type's boundary —
    /// [`ArtifactError::ResidualAboveThreshold`] or
    /// [`ArtifactError::InvariantViolated`] (path `"<accepted fit>"`) if it
    /// breaks any invariant [`Self::parse`] re-verifies on load, or
    /// [`ArtifactError::SessionEncode`] if the session stream cannot be
    /// hashed.
    pub fn from_accepted(
        fit: &PivotFit,
        body: BodyId,
        replayer: &SessionReplayer,
    ) -> Result<Self, ArtifactError> {
        if !fit.accepted() {
            return Err(ArtifactError::NotAccepted { rms_m: fit.rms_m });
        }
        let artifact_fit = ArtifactFit {
            body: body.get(),
            tip_offset_m: fit.tip_offset_m,
            pivot_world_m: fit.pivot_world_m,
            rms_m: fit.rms_m,
            rotation_spread: fit.rotation_spread,
            sample_count: fit.sample_count,
        };
        verify_fit(&artifact_fit, "<accepted fit>")?;
        Ok(Self {
            format_version: ARTIFACT_FORMAT_VERSION,
            fit: artifact_fit,
            session: session_identity(replayer)?,
        })
    }

    /// Serialises the artifact to its TOML form.
    ///
    /// # Errors
    ///
    /// [`ArtifactError::Parse`] with a `"<serialise>"` path if TOML
    /// serialisation fails.
    pub fn to_toml(&self) -> Result<String, ArtifactError> {
        toml::to_string(self).map_err(|e| ArtifactError::Parse {
            path: "<serialise>".to_owned(),
            message: e.to_string(),
        })
    }

    /// Parses and **re-verifies** an artifact: format version, residual
    /// gate, and every other acceptance-implied invariant the format
    /// represents.
    ///
    /// # Errors
    ///
    /// [`ArtifactError::Parse`], [`ArtifactError::UnknownVersion`],
    /// [`ArtifactError::ResidualAboveThreshold`] or
    /// [`ArtifactError::InvariantViolated`].
    pub fn parse(text: &str, path: &Path) -> Result<Self, ArtifactError> {
        let path_str = path.display().to_string();
        let artifact: Self = toml::from_str(text).map_err(|e| ArtifactError::Parse {
            path: path_str.clone(),
            message: e.to_string(),
        })?;
        if artifact.format_version != ARTIFACT_FORMAT_VERSION {
            return Err(ArtifactError::UnknownVersion {
                path: path_str,
                found: artifact.format_version,
            });
        }
        verify_fit(&artifact.fit, &path_str)?;
        Ok(artifact)
    }

    /// Reads and re-verifies an artifact file ([`Self::parse`]).
    ///
    /// # Errors
    ///
    /// [`ArtifactError::Read`] if the file cannot be read or exceeds 1 MiB,
    /// plus everything [`Self::parse`] refuses.
    pub fn load(path: &Path) -> Result<Self, ArtifactError> {
        let path_str = path.display().to_string();
        let mut text = String::new();
        std::fs::File::open(path)
            .map_err(|e| ArtifactError::Read {
                path: path_str.clone(),
                message: e.to_string(),
            })?
            .take(MAX_ARTIFACT_BYTES + 1)
            .read_to_string(&mut text)
            .map_err(|e| ArtifactError::Read {
                path: path_str.clone(),
                message: e.to_string(),
            })?;
        if text.len() > MAX_ARTIFACT_BYTES as usize {
            return Err(ArtifactError::Read {
                path: path_str,
                message: format!("artifact exceeds the {MAX_ARTIFACT_BYTES}-byte limit"),
            });
        }
        Self::parse(&text, path)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

    use auga_core::config::ConfigHash;
    use auga_core::{
        Body, Observation, Payload, Pose, Recorder, RigidBodySample, Rotation, SessionEvent,
        SourceId, Timestamp, World,
    };
    use auga_io::session::{SessionHeader, SessionRecorder};

    use super::*;

    /// The wand body id used throughout.
    const WAND: u32 = 3;

    /// A session carrying `n` wand pose samples — enough to give the
    /// artifact a real, reproducible session identity.
    fn session_bytes(n: usize) -> Vec<u8> {
        let header = SessionHeader::new(ConfigHash::from_bytes([7; 32]), "x = 1\n".to_owned());
        let mut recorder = SessionRecorder::new(header).unwrap();
        for i in 0..n {
            let stamp = Timestamp::from_nanos(1_000_000 * i as i64);
            recorder
                .record(&SessionEvent::Observation(Observation {
                    source: SourceId::new(1),
                    seq: i as u64,
                    stamp,
                    payload: Payload::Poses(vec![RigidBodySample {
                        body: BodyId::new(WAND),
                        stamp,
                        pose: Pose::<Body, World>::from_parts(
                            BodyId::new(WAND),
                            (),
                            [0.1 * i as f64, 0.0, 1.0],
                            Rotation::identity(),
                        )
                        .expect("finite pose"),
                        mean_marker_error: 1.0e-4,
                    }]),
                }))
                .unwrap();
        }
        recorder.finish().unwrap()
    }

    /// An accepted-looking fit (RMS well under the 0.5 mm gate).
    fn accepted_fit() -> PivotFit {
        PivotFit {
            tip_offset_m: [0.123_4, -0.056_7, 0.210_0],
            pivot_world_m: [1.5, -2.25, 0.8],
            sample_count: 60,
            rms_m: 1.234e-5,
            rotation_spread: 0.42,
        }
    }

    /// Round trip: an accepted fit becomes an artifact whose every field
    /// matches the fit, survives TOML serialisation, and loads back equal.
    #[test]
    fn accepted_fit_round_trips_through_toml() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let fit = accepted_fit();
        let artifact = PivotArtifact::from_accepted(&fit, BodyId::new(WAND), &replayer).unwrap();

        assert_eq!(artifact.format_version, ARTIFACT_FORMAT_VERSION);
        assert_eq!(artifact.fit.body, WAND);
        assert_eq!(artifact.fit.tip_offset_m, fit.tip_offset_m);
        assert_eq!(artifact.fit.pivot_world_m, fit.pivot_world_m);
        assert_eq!(artifact.fit.rms_m, fit.rms_m);
        assert_eq!(artifact.fit.rotation_spread, fit.rotation_spread);
        assert_eq!(artifact.fit.sample_count, fit.sample_count);
        // The session identity is the replayer's own, not invented.
        assert_eq!(
            artifact.session.config_hash,
            replayer.config_hash().to_hex()
        );
        assert_eq!(
            artifact.session.calibration_hash,
            replayer.calibration_hash().to_hex()
        );
        assert_eq!(
            artifact.session.stream_hash,
            auga_io::session::stream_hash(replayer.events())
                .unwrap()
                .to_hex()
        );

        let text = artifact.to_toml().unwrap();
        let back = PivotArtifact::parse(&text, Path::new("pivot.toml")).unwrap();
        assert_eq!(back, artifact);
    }

    /// The constructor is a second acceptance gate: a fit above the 0.5 mm
    /// threshold never becomes an artifact, so an artifact's existence
    /// implies an accepted fit.
    #[test]
    fn non_accepted_fit_never_becomes_an_artifact() {
        let bytes = session_bytes(10);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let mut fit = accepted_fit();
        fit.rms_m = 1.0e-3; // 1 mm > 0.5 mm
        let err = PivotArtifact::from_accepted(&fit, BodyId::new(WAND), &replayer).unwrap_err();
        assert_eq!(err, ArtifactError::NotAccepted { rms_m: 1.0e-3 });
        assert!(err.to_string().contains("non-accepted fit"), "{err}");
    }

    /// The writer applies the loader's rotation-spread ceiling, so it never
    /// builds an artifact that [`PivotArtifact::parse`] would refuse on it.
    #[test]
    fn rotation_spread_above_one_never_becomes_an_artifact() {
        let bytes = session_bytes(10);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let mut fit = accepted_fit();
        fit.rotation_spread = 1.01;
        let err = PivotArtifact::from_accepted(&fit, BodyId::new(WAND), &replayer).unwrap_err();
        assert!(
            matches!(err, ArtifactError::InvariantViolated { .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains("above the 1.0 maximum"), "{err}");

        fit.rotation_spread = 1.0;
        let text = PivotArtifact::from_accepted(&fit, BodyId::new(WAND), &replayer)
            .expect("the maximum itself is accepted")
            .to_toml()
            .unwrap();
        assert!(PivotArtifact::parse(&text, Path::new("maximum.toml")).is_ok());
    }

    /// Every invariant the loader re-verifies also gates the build: an
    /// accepted fit carrying a value `parse` refuses never becomes an
    /// artifact.
    #[test]
    fn fits_the_loader_would_refuse_never_become_artifacts() {
        let bytes = session_bytes(10);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        type Mutation = fn(&mut PivotFit);
        let cases: [(&str, Mutation); 4] = [
            ("NaN spread", |fit| fit.rotation_spread = f64::NAN),
            ("spread below the floor", |fit| fit.rotation_spread = 0.0),
            ("too few samples", |fit| fit.sample_count = 0),
            ("non-finite tip", |fit| fit.tip_offset_m[0] = f64::INFINITY),
        ];
        for (label, mutate) in cases {
            let mut fit = accepted_fit();
            mutate(&mut fit);
            match PivotArtifact::from_accepted(&fit, BodyId::new(WAND), &replayer) {
                Err(ArtifactError::InvariantViolated { path, .. }) => {
                    assert_eq!(path, "<accepted fit>", "{label}");
                }
                other => panic!("{label}: expected InvariantViolated, got {other:?}"),
            }
        }
    }

    /// A hand-edited residual above the acceptance threshold is refused on
    /// load, by name — the artifact cannot be talked into an accepted fit
    /// after the fact.
    #[test]
    fn tampered_residual_is_refused_on_load() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let artifact =
            PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer).unwrap();
        let text = artifact
            .to_toml()
            .unwrap()
            .replace("rms_m = 0.00001234", "rms_m = 0.02");
        assert!(text.contains("rms_m = 0.02"), "{text}");
        let err = PivotArtifact::parse(&text, Path::new("tampered.toml")).unwrap_err();
        match err {
            ArtifactError::ResidualAboveThreshold { path, rms_m } => {
                assert_eq!(path, "tampered.toml");
                assert!((rms_m - 0.02).abs() < 1e-12);
            }
            other => panic!("expected ResidualAboveThreshold, got {other:?}"),
        }
    }

    /// The residual gate is inclusive: a fit exactly at the limit is
    /// accepted when the artifact is loaded.
    #[test]
    fn residual_at_acceptance_limit_is_accepted_on_load() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let mut artifact =
            PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer).unwrap();
        artifact.fit.rms_m = MAX_RMS_M;
        let text = artifact.to_toml().unwrap();

        let loaded = PivotArtifact::parse(&text, Path::new("limit.toml")).unwrap();
        assert_eq!(loaded.fit.rms_m, MAX_RMS_M);
    }

    /// The solver's minimum sample count itself satisfies the loader gate.
    #[test]
    fn minimum_sample_count_is_accepted_on_load() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let mut artifact =
            PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer).unwrap();
        artifact.fit.sample_count = MIN_SAMPLES;
        let text = artifact.to_toml().unwrap();

        let loaded = PivotArtifact::parse(&text, Path::new("minimum.toml")).unwrap();
        assert_eq!(loaded.fit.sample_count, MIN_SAMPLES);
    }

    /// An unknown format version is refused by name — no guessing at a
    /// format this build does not define.
    #[test]
    fn unknown_format_version_is_refused_on_load() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let artifact =
            PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer).unwrap();
        let text = artifact
            .to_toml()
            .unwrap()
            .replace("format_version = 1", "format_version = 2");
        let err = PivotArtifact::parse(&text, Path::new("future.toml")).unwrap_err();
        match err {
            ArtifactError::UnknownVersion { found, .. } => assert_eq!(found, 2),
            other => panic!("expected UnknownVersion, got {other:?}"),
        }
        assert!(
            PivotArtifact::parse(&text, Path::new("future.toml"))
                .unwrap_err()
                .to_string()
                .contains("format version 2"),
        );
    }

    /// Every other acceptance-implied invariant the format can represent is
    /// re-checked on load: sample count, rotation spread, finiteness.
    #[test]
    fn impossible_accepted_fits_are_refused_on_load() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let text = PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer)
            .unwrap()
            .to_toml()
            .unwrap();

        let cases = [
            ("sample_count = 60", "sample_count = 2", "sample count"),
            (
                "rotation_spread = 0.42",
                "rotation_spread = 0.001",
                "rotation spread",
            ),
            ("rms_m = 0.00001234", "rms_m = nan", "not a finite"),
            // A *negative* residual is separately refused: it is finite and
            // below `MAX_RMS_M`, so only the explicit `< 0.0` arm catches it.
            ("rms_m = 0.00001234", "rms_m = -0.000001", "not a finite"),
            (
                "tip_offset_m = [0.1234, -0.0567, 0.21]",
                "tip_offset_m = [0.1234, -0.0567, inf]",
                "non-finite component",
            ),
            // …and the pivot point is checked too, not only the tip offset.
            (
                "pivot_world_m = [1.5, -2.25, 0.8]",
                "pivot_world_m = [1.5, -2.25, nan]",
                "non-finite component",
            ),
            (
                "tip_offset_m = [0.1234, -0.0567, 0.21]",
                "tip_offset_m = [inf, -0.0567, 0.21]",
                "non-finite component",
            ),
            (
                "tip_offset_m = [0.1234, -0.0567, 0.21]",
                "tip_offset_m = [0.1234, nan, 0.21]",
                "non-finite component",
            ),
            (
                "pivot_world_m = [1.5, -2.25, 0.8]",
                "pivot_world_m = [nan, -2.25, 0.8]",
                "non-finite component",
            ),
            (
                "pivot_world_m = [1.5, -2.25, 0.8]",
                "pivot_world_m = [1.5, -inf, 0.8]",
                "non-finite component",
            ),
        ];
        for (from, to, expected) in cases {
            let tampered = text.replace(from, to);
            assert!(
                tampered != text,
                "replacement `{from}` did not apply:\n{text}"
            );
            let err = PivotArtifact::parse(&tampered, Path::new("bad.toml")).unwrap_err();
            assert!(
                matches!(err, ArtifactError::InvariantViolated { .. }),
                "{to}: {err:?}"
            );
            assert!(err.to_string().contains(expected), "{to}: {err}");
        }
    }

    /// The rotation-spread refusal reports which of its two
    /// reasons fired. A non-finite spread is not "below the floor" — the
    /// floor does not apply to it — and used to render that text anyway.
    ///
    /// What this would fail on: a single combined `!(is_finite() && >= …)`
    /// arm, which renders `rotation spread inf is below the 0.02 degeneracy
    /// floor` and so fails the first row's `is not a finite number`
    /// assertion while still refusing the value. The finite-but-degenerate
    /// row is the NULL control: it must keep the floor wording, so the fix
    /// cannot be "delete the floor message".
    #[test]
    fn the_rotation_spread_refusal_names_which_reason_fired() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let text = PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer)
            .unwrap()
            .to_toml()
            .unwrap();
        for (value, expected, forbidden) in [
            ("inf", "is not a finite number", "degeneracy floor"),
            ("-inf", "is not a finite number", "degeneracy floor"),
            ("nan", "is not a finite number", "degeneracy floor"),
            ("0.001", "degeneracy floor", "is not a finite number"),
            ("0.0199", "degeneracy floor", "is not a finite number"),
        ] {
            let tampered = text.replace(
                "rotation_spread = 0.42",
                &format!("rotation_spread = {value}"),
            );
            assert!(tampered != text, "replacement did not apply for {value}");
            let err = PivotArtifact::parse(&tampered, Path::new("bad.toml")).unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(err, ArtifactError::InvariantViolated { .. }),
                "{value}: {err:?}"
            );
            assert!(message.contains(expected), "{value}: {message}");
            assert!(!message.contains(forbidden), "{value}: {message}");
        }
        // NULL control: the floor value itself is accepted, so these rows
        // are the value being refused and not the tampering.
        let at_floor = text.replace("rotation_spread = 0.42", "rotation_spread = 0.02");
        assert!(PivotArtifact::parse(&at_floor, Path::new("ok.toml")).is_ok());
    }

    /// The rotation-spread metric is bounded by its definition to [0, 1].
    #[test]
    fn rotation_spread_above_one_is_refused_on_load() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let text = PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer)
            .unwrap()
            .to_toml()
            .unwrap();
        let at_maximum = text.replace("rotation_spread = 0.42", "rotation_spread = 1.0");
        assert_ne!(at_maximum, text, "rotation spread field was not found");
        assert!(PivotArtifact::parse(&at_maximum, Path::new("maximum.toml")).is_ok());

        let tampered = text.replace("rotation_spread = 0.42", "rotation_spread = 1.01");
        assert_ne!(tampered, text, "rotation spread field was not found");

        let err = PivotArtifact::parse(&tampered, Path::new("invalid-spread.toml")).unwrap_err();
        assert!(
            matches!(err, ArtifactError::InvariantViolated { .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains("rotation spread"), "{err}");
        assert!(err.to_string().contains("above the 1.0 maximum"), "{err}");
    }

    /// A truncated or unknown-keyed artifact is a named parse error, never
    /// a partially trusted file.
    #[test]
    fn malformed_artifacts_are_named_parse_errors() {
        for text in [
            "not toml at all {{{",
            "format_version = 1\n",
            "format_version = 1\nsurprise = 3\n",
        ] {
            let err = PivotArtifact::parse(text, Path::new("junk.toml")).unwrap_err();
            assert!(
                matches!(err, ArtifactError::Parse { .. }),
                "{text}: {err:?}"
            );
        }
    }

    /// Unknown keys inside the nested fit table are refused as parse errors.
    #[test]
    fn unknown_nested_fit_key_is_a_parse_error() {
        let bytes = session_bytes(20);
        let replayer = SessionReplayer::open(&bytes).unwrap();
        let artifact =
            PivotArtifact::from_accepted(&accepted_fit(), BodyId::new(WAND), &replayer).unwrap();
        let text = artifact.to_toml().unwrap();
        let tampered = text.replace("[fit]\n", "[fit]\nsurprise = 3\n");
        assert_ne!(tampered, text, "fit table header was not found in TOML");

        let err = PivotArtifact::parse(&tampered, Path::new("unknown-fit-key.toml")).unwrap_err();
        assert!(matches!(err, ArtifactError::Parse { .. }), "{err:?}");
    }

    /// A missing artifact file is a named read error, not a panic.
    #[test]
    fn missing_artifact_file_is_a_named_read_error() {
        let err = PivotArtifact::load(Path::new("/nonexistent/nowhere.toml")).unwrap_err();
        assert!(matches!(err, ArtifactError::Read { .. }), "{err:?}");
    }

    /// Loading reads at most one byte beyond the documented file limit.
    #[test]
    fn oversized_artifact_file_is_refused_before_parsing() {
        let path = std::env::temp_dir().join(format!(
            "auga-pivot-artifact-oversized-{}.toml",
            std::process::id()
        ));
        let oversized = vec![b' '; 1024 * 1024 + 1];
        std::fs::write(&path, oversized).unwrap();

        let err = PivotArtifact::load(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        match err {
            ArtifactError::Read { message, .. } => assert!(
                message.contains("exceeds the 1048576-byte limit"),
                "{message}"
            ),
            other => panic!("expected bounded-read error, got {other:?}"),
        }
    }
}
