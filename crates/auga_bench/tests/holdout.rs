use auga_bench::{
    BoundDemView, BoundViewError, EvaluationManifest, LeakedPoint, ManifestError, SessionRole,
    SessionRoleEntry, accuracy::evaluate_gt_points, evaluate_holdout,
};
use auga_core::ground_truth::{
    ConfigEcho, DwellStats, GridPlan, GroundTruthFile, GroundTruthHeader, GtPoint,
    PivotArtifactIdentity, PlanEcho, SessionIdentity, SigmaComponents, SigmaEcho,
};
use auga_core::map::{MapSourceProvenance, PersistError, SessionSpan};
use auga_core::{Duration, Timestamp};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

fn hash(label: &str) -> String {
    let mut out = String::new();
    for byte in label.bytes().cycle().take(32) {
        use std::fmt::Write as _;
        write!(&mut out, "{byte:02x}").expect("writing to String cannot fail");
    }
    out
}

fn session(label: &str) -> SessionIdentity {
    session_with_config(label, "config")
}

/// The stream `label` under the config `config`: one stream, another header.
fn session_with_config(label: &str, config: &str) -> SessionIdentity {
    SessionIdentity {
        config_hash: hash(config),
        calibration_hash: hash("calibration"),
        stream_hash: hash(label),
    }
}

fn point() -> GtPoint {
    GtPoint {
        position_m: [0.0, 0.0, 1.0],
        sigma_gt_m: 0.1,
        stratum: "unplanned".into(),
        t_start_ns: 10,
        t_end_ns: 20,
        sigma: SigmaComponents {
            scatter_m: 0.0,
            mean_marker_error_m: 0.0,
            tracking_m: 0.0,
            pivot_m: 0.0,
            penetration_m: 0.1,
        },
        dwell: DwellStats {
            samples: 2,
            duration_s: 0.000_000_01,
            scatter_m: 0.0,
        },
    }
}

fn gt_file(label: &str, points: Vec<GtPoint>) -> GroundTruthFile {
    let stream_hash = hash(label);
    let identity = session(label);
    GroundTruthFile {
        format_version: 1,
        unplanned_points: points.len() as u32,
        header: GroundTruthHeader {
            tool: "test".into(),
            tool_version: "0".into(),
            body: 1,
            penetration_sigma_m: 0.1,
            session: identity,
            pivot_artifact: PivotArtifactIdentity {
                tip_offset_m: [0.0; 3],
                rms_m: 0.0,
                rotation_spread: 1.0,
                sample_count: 3,
                session_config_hash: hash("config"),
                session_calibration_hash: hash("calibration"),
                session_stream_hash: stream_hash,
            },
            config: ConfigEcho {
                dwell: auga_core::ground_truth::DwellEcho {
                    radius_m: 0.01,
                    min_duration_s: 0.0,
                    min_samples: 1,
                    max_gap_s: 1.0,
                },
                sigma: SigmaEcho { penetration_m: 0.1 },
                plan: PlanEcho {
                    grid: GridPlan {
                        x_min_m: -1.0,
                        x_max_m: 1.0,
                        y_min_m: -1.0,
                        y_max_m: 1.0,
                        rows: 1,
                        cols: 1,
                        target_per_cell: 1,
                    },
                    cluster: vec![],
                },
            },
        },
        points,
        coverage: vec![],
    }
}

fn provenance(sessions: &[&str]) -> MapSourceProvenance {
    provenance_of(sessions.iter().map(|label| session(label)).collect())
}

fn span(session: SessionIdentity) -> SessionSpan {
    SessionSpan {
        session,
        calibration_hash: [0xca; 32],
        start: Timestamp::ORIGIN,
        end: Timestamp::from_nanos(1),
    }
}

fn provenance_of(sessions: Vec<SessionIdentity>) -> MapSourceProvenance {
    let mut spans: Vec<_> = sessions.into_iter().map(span).collect();
    spans.sort_unstable_by(|left, right| left.session.stream_hash.cmp(&right.session.stream_hash));
    MapSourceProvenance::new(spans).expect("fixture provenance is valid")
}

fn manifest(roles: &[(&str, SessionRole)]) -> EvaluationManifest {
    EvaluationManifest::new(
        roles
            .iter()
            .map(|(label, role)| SessionRoleEntry::new(session(label), *role))
            .collect(),
    )
    .expect("fixture roles are unique")
}

fn bound(sessions: &[&str], fed_point_ids: &[String]) -> BoundDemView {
    BoundDemView::from_provenance(view(), &provenance(sessions), fed_point_ids.to_vec())
        .expect("fixture view lineage is valid")
}

fn bound_to(sessions: Vec<SessionIdentity>) -> BoundDemView {
    BoundDemView::from_provenance(view(), &provenance_of(sessions), vec![])
        .expect("fixture view lineage is valid")
}

fn point_id(label: &str, index: usize) -> String {
    format!("{}#{index}", hash(label))
}

fn view() -> DemView {
    DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(1),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("zero uncertainty is valid"),
        },
        Timestamp::ORIGIN,
    )
    .expect("fixture DEM parameters are valid")
}

#[test]
fn leaked_point_fails_with_its_source_id_and_dwell() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let leaked_id = point_id("holdout", 0);
    let view = bound(&["reconstruction"], std::slice::from_ref(&leaked_id));
    let error =
        evaluate_holdout(&manifest, &gt_file("holdout", vec![point()]), &view, 0.1).unwrap_err();
    let text = error.to_string();
    for needle in [leaked_id.as_str(), "t_start_ns: 10", "t_end_ns: 20"] {
        assert!(text.contains(needle), "{text}");
    }
    assert_eq!(
        error,
        ManifestError::LeakedContactPoints {
            points: vec![LeakedPoint {
                source_id: leaked_id,
                t_start_ns: 10,
                t_end_ns: 20,
            }],
        }
    );
}

#[test]
fn every_leaked_point_is_named_in_stable_order() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let view = bound(
        &["reconstruction"],
        &[point_id("holdout", 1), point_id("holdout", 0)],
    );
    let error = evaluate_holdout(
        &manifest,
        &gt_file("holdout", vec![point(), point()]),
        &view,
        0.1,
    )
    .unwrap_err();
    let text = error.to_string();
    let first = text
        .find(&point_id("holdout", 0))
        .expect("first point named");
    let second = text
        .find(&point_id("holdout", 1))
        .expect("second point named");
    assert!(first < second, "{text}");
    assert!(
        matches!(error, ManifestError::LeakedContactPoints { points }
        if points.iter().map(|point| point.source_id.clone()).collect::<Vec<_>>()
            == vec![point_id("holdout", 0), point_id("holdout", 1)])
    );
}

#[test]
fn non_holdout_and_undeclared_sessions_fail_closed() {
    for (role, label) in [
        (SessionRole::ReconstructionInput, "reconstruction_input"),
        (SessionRole::Calibration, "calibration"),
    ] {
        let manifest = manifest(&[("holdout", role)]);
        let view = bound(&["reconstruction"], &[]);
        let error = evaluate_holdout(&manifest, &gt_file("holdout", vec![point()]), &view, 0.1)
            .unwrap_err();
        let text = error.to_string();
        assert!(text.contains(&hash("holdout")), "{text}");
        assert!(text.contains(label), "{text}");
        assert_eq!(
            error,
            ManifestError::WrongRole {
                stream_hash: hash("holdout"),
                role: label,
            }
        );
    }
    let manifest = manifest(&[("holdout", SessionRole::EvaluationHoldout)]);
    let view = bound(&["reconstruction"], &[]);
    let error =
        evaluate_holdout(&manifest, &gt_file("missing", vec![point()]), &view, 0.1).unwrap_err();
    let text = error.to_string();
    assert!(text.contains(&hash("missing")), "{text}");
    assert!(text.contains("undeclared"), "{text}");
    assert_eq!(
        error,
        ManifestError::UndeclaredSession {
            stream_hash: hash("missing"),
        }
    );
}

#[test]
fn duplicate_roles_and_duplicate_fed_ids_are_rejected() {
    let duplicate_roles = EvaluationManifest::new(vec![
        SessionRoleEntry::new(session("holdout"), SessionRole::EvaluationHoldout),
        SessionRoleEntry::new(session("holdout"), SessionRole::Calibration),
    ])
    .unwrap_err();
    assert!(
        duplicate_roles.to_string().contains(&hash("holdout")),
        "{duplicate_roles}"
    );
    assert_eq!(
        duplicate_roles,
        ManifestError::DuplicateSession {
            stream_hash: hash("holdout"),
        }
    );

    let duplicate_ids = BoundDemView::from_provenance(
        view(),
        &provenance(&["reconstruction"]),
        vec![point_id("holdout", 0), point_id("holdout", 0)],
    )
    .unwrap_err();
    assert!(
        duplicate_ids.to_string().contains(&point_id("holdout", 0)),
        "{duplicate_ids}"
    );
    assert_eq!(
        duplicate_ids,
        BoundViewError::DuplicateGroundTruthPointId {
            point_id: point_id("holdout", 0),
        }
    );
}

#[test]
fn missing_empty_and_fused_holdout_lineage_are_rejected() {
    let empty = MapSourceProvenance::new(vec![]).unwrap();
    assert!(matches!(
        BoundDemView::from_provenance(view(), &empty, vec![]),
        Err(BoundViewError::MissingSessions)
    ));

    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let view = bound(&["holdout"], &[]);
    let error =
        evaluate_holdout(&manifest, &gt_file("holdout", vec![point()]), &view, 0.1).unwrap_err();
    let text = error.to_string();
    assert!(text.contains(&hash("holdout")), "{text}");
    assert!(text.contains("evaluation view lineage"), "{text}");
    assert_eq!(
        error,
        ManifestError::HoldoutInViewLineage {
            stream_hash: hash("holdout"),
        }
    );
}

#[test]
fn calibration_role_cannot_contribute_to_map_lineage() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("z-last", SessionRole::Calibration),
        ("a-first", SessionRole::ReconstructionInput),
    ]);
    let view = bound(&["z-last", "a-first"], &[]);
    assert_eq!(
        evaluate_holdout(&manifest, &gt_file("holdout", vec![point()]), &view, 0.1),
        Err(ManifestError::UnexpectedViewSession {
            stream_hash: hash("z-last"),
        })
    );
}

#[test]
fn multi_entry_lineage_still_rejects_holdout_contributions() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("z-last", SessionRole::ReconstructionInput),
        ("a-first", SessionRole::ReconstructionInput),
    ]);
    let with_holdout = bound(&["z-last", "holdout", "a-first"], &[]);
    assert_eq!(
        evaluate_holdout(
            &manifest,
            &gt_file("holdout", vec![point()]),
            &with_holdout,
            0.1
        ),
        Err(ManifestError::HoldoutInViewLineage {
            stream_hash: hash("holdout"),
        })
    );

    let map_only = bound(
        &["z-last", "a-first"],
        &[
            point_id("holdout", 1),
            point_id("other", 0),
            point_id("holdout", 0),
        ],
    );
    let error = evaluate_holdout(
        &manifest,
        &gt_file("holdout", vec![point(), point()]),
        &map_only,
        0.1,
    )
    .unwrap_err();
    assert!(
        matches!(error, ManifestError::LeakedContactPoints { points }
        if points.iter().map(|point| point.source_id.clone()).collect::<Vec<_>>()
            == vec![point_id("holdout", 0), point_id("holdout", 1)])
    );
}

#[test]
fn duplicate_fused_sessions_are_rejected() {
    let duplicate = SessionSpan {
        session: session("fused"),
        calibration_hash: [0xca; 32],
        start: Timestamp::ORIGIN,
        end: Timestamp::ORIGIN,
    };
    let error = MapSourceProvenance::new(vec![duplicate.clone(), duplicate]).unwrap_err();
    assert!(matches!(
        error,
        PersistError::DuplicateSessionSpan { index: 1 }
    ));

    let error = MapSourceProvenance::new(vec![
        span(session_with_config("fused", "config-1")),
        span(session_with_config("fused", "config-2")),
    ])
    .unwrap_err();
    assert!(matches!(
        error,
        PersistError::DuplicateSessionSpan { index: 1 }
    ));
}

#[test]
fn clean_holdout_returns_the_unchanged_accuracy_and_manifest_identity() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let file = gt_file("holdout", vec![point()]);
    let expected = evaluate_gt_points(&file, &view(), 0.1).unwrap();
    let evaluated_view = bound(&["reconstruction"], &[]);
    let outcome = evaluate_holdout(&manifest, &file, &evaluated_view, 0.1).unwrap();
    assert_eq!(outcome.accuracy, expected);
    assert_eq!(outcome.manifest_identity.manifest(), &manifest);
}

#[test]
fn bound_multi_session_view_matches_all_map_roles() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
        ("reconstruction-2", SessionRole::ReconstructionInput),
    ]);
    let file = gt_file("holdout", vec![point()]);
    let expected = evaluate_gt_points(&file, &view(), 0.1).unwrap();
    let evaluated_view = bound(&["reconstruction", "reconstruction-2"], &[]);
    let outcome = evaluate_holdout(&manifest, &file, &evaluated_view, 0.1).unwrap();
    assert_eq!(outcome.accuracy, expected);
}

#[test]
fn view_missing_manifest_map_session_is_rejected_before_scoring() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let evaluated_view = bound(&["other"], &[]);
    assert_eq!(
        evaluate_holdout(
            &manifest,
            &gt_file("holdout", vec![point()]),
            &evaluated_view,
            0.1
        ),
        Err(ManifestError::MissingMapSession {
            stream_hash: hash("reconstruction"),
        })
    );
}

#[test]
fn view_extra_session_is_rejected_before_scoring() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let evaluated_view = bound(&["reconstruction", "extra"], &[]);
    assert_eq!(
        evaluate_holdout(
            &manifest,
            &gt_file("holdout", vec![point()]),
            &evaluated_view,
            0.1
        ),
        Err(ManifestError::UnexpectedViewSession {
            stream_hash: hash("extra"),
        })
    );
}

#[test]
fn fed_ground_truth_point_that_is_evaluated_is_rejected() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let evaluated_view = bound(&["reconstruction"], &[point_id("holdout", 0)]);
    assert_eq!(
        evaluate_holdout(
            &manifest,
            &gt_file("holdout", vec![point()]),
            &evaluated_view,
            0.1
        ),
        Err(ManifestError::LeakedContactPoints {
            points: vec![LeakedPoint {
                source_id: point_id("holdout", 0),
                t_start_ns: 10,
                t_end_ns: 20,
            }],
        })
    );
}

#[test]
fn manifest_refuses_two_entries_for_one_stream() {
    // A stream cannot be both reconstruction input and held-out validation data.
    let error = EvaluationManifest::new(vec![
        SessionRoleEntry::new(
            session_with_config("stream", "config-1"),
            SessionRole::ReconstructionInput,
        ),
        SessionRoleEntry::new(
            session_with_config("stream", "config-2"),
            SessionRole::EvaluationHoldout,
        ),
    ])
    .unwrap_err();
    assert_eq!(
        error,
        ManifestError::DuplicateSession {
            stream_hash: hash("stream"),
        }
    );
}

#[test]
fn view_session_under_another_header_is_not_the_manifest_map_session() {
    let manifest = EvaluationManifest::new(vec![
        SessionRoleEntry::new(session("holdout"), SessionRole::EvaluationHoldout),
        SessionRoleEntry::new(
            session_with_config("stream", "config-2"),
            SessionRole::ReconstructionInput,
        ),
    ])
    .unwrap();
    let evaluated_view = bound_to(vec![session_with_config("stream", "config-1")]);
    assert_eq!(
        evaluate_holdout(
            &manifest,
            &gt_file("holdout", vec![point()]),
            &evaluated_view,
            0.1
        ),
        Err(ManifestError::MissingMapSession {
            stream_hash: hash("stream"),
        })
    );
}

#[test]
fn held_out_stream_in_view_is_refused_under_any_header() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let evaluated_view = bound_to(vec![
        session("reconstruction"),
        session_with_config("holdout", "config-2"),
    ]);
    assert_eq!(
        evaluate_holdout(
            &manifest,
            &gt_file("holdout", vec![point()]),
            &evaluated_view,
            0.1
        ),
        Err(ManifestError::HoldoutInViewLineage {
            stream_hash: hash("holdout"),
        })
    );
}

#[test]
fn ground_truth_session_lookup_uses_full_identity() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let mut file = gt_file("holdout", vec![point()]);
    file.header.session.config_hash = hash("config-2");
    file.header.pivot_artifact.session_config_hash = hash("config-2");
    assert_eq!(
        evaluate_holdout(&manifest, &file, &bound(&["reconstruction"], &[]), 0.1),
        Err(ManifestError::UndeclaredSession {
            stream_hash: hash("holdout"),
        })
    );
}
