use auga_bench::{
    EvaluationManifest, ManifestError, MapContributionLineage, SessionRole, SessionRoleEntry,
    accuracy::evaluate_gt_points, evaluate_holdout,
};
use auga_core::ground_truth::{
    ConfigEcho, DwellStats, GridPlan, GroundTruthFile, GroundTruthHeader, GtPoint,
    PivotArtifactIdentity, PlanEcho, SessionIdentity, SigmaComponents, SigmaEcho,
};
use auga_core::{Duration, Timestamp};
use auga_fusion::dem::{DemSigmaInputs, DemView, DemViewParams};

fn session(stream_hash: &str) -> SessionIdentity {
    SessionIdentity {
        config_hash: "config".into(),
        calibration_hash: "calibration".into(),
        stream_hash: stream_hash.into(),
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

fn gt_file(stream_hash: &str, points: Vec<GtPoint>) -> GroundTruthFile {
    GroundTruthFile {
        format_version: 1,
        unplanned_points: points.len() as u32,
        header: GroundTruthHeader {
            tool: "test".into(),
            tool_version: "0".into(),
            body: 1,
            penetration_sigma_m: 0.1,
            session: session(stream_hash),
            pivot_artifact: PivotArtifactIdentity {
                tip_offset_m: [0.0; 3],
                rms_m: 0.0,
                rotation_spread: 1.0,
                sample_count: 3,
                session_config_hash: "config".into(),
                session_calibration_hash: "calibration".into(),
                session_stream_hash: stream_hash.into(),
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

fn lineage(fused: Vec<SessionIdentity>, ids: &[&str]) -> MapContributionLineage {
    MapContributionLineage::new(fused, ids.iter().map(|id| (*id).to_owned()).collect())
}

fn holdout_manifest(
    role: SessionRole,
    fused: Vec<SessionIdentity>,
    ids: &[&str],
) -> Result<EvaluationManifest, ManifestError> {
    EvaluationManifest::new(
        vec![SessionRoleEntry::new(session("holdout"), role)],
        Some(lineage(fused, ids)),
    )
}

fn view() -> DemView {
    DemView::new(
        DemViewParams {
            stale_after: Duration::from_secs(1),
            sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("zero uncertainty is a valid fixture"),
        },
        Timestamp::ORIGIN,
    )
    .expect("fixture DEM parameters are valid")
}

#[test]
fn leaked_point_fails_with_its_source_id_and_dwell() {
    let manifest =
        holdout_manifest(SessionRole::EvaluationHoldout, vec![], &["holdout#0"]).unwrap();
    let error =
        evaluate_holdout(&manifest, &gt_file("holdout", vec![point()]), &view(), 0.1).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("holdout#0"), "{text}");
    assert!(text.contains("t_start_ns: 10"), "{text}");
    assert!(text.contains("t_end_ns: 20"), "{text}");
}

#[test]
fn every_leaked_point_is_named_in_stable_order() {
    let manifest = holdout_manifest(
        SessionRole::EvaluationHoldout,
        vec![],
        &["holdout#0", "holdout#1"],
    )
    .unwrap();
    let error = evaluate_holdout(
        &manifest,
        &gt_file("holdout", vec![point(), point()]),
        &view(),
        0.1,
    )
    .unwrap_err();
    let text = error.to_string();
    let first = text.find("holdout#0").unwrap();
    let second = text.find("holdout#1").unwrap();
    assert!(first < second, "{text}");
}

#[test]
fn non_holdout_and_undeclared_sessions_fail_closed() {
    for role in [SessionRole::ReconstructionInput, SessionRole::Calibration] {
        let manifest = holdout_manifest(role, vec![], &["other#0"]).unwrap();
        let error = evaluate_holdout(&manifest, &gt_file("holdout", vec![point()]), &view(), 0.1)
            .unwrap_err();
        let text = error.to_string();
        assert!(text.contains("holdout"), "{text}");
        assert!(
            text.contains(match role {
                SessionRole::ReconstructionInput => "reconstruction_input",
                SessionRole::Calibration => "calibration",
                SessionRole::EvaluationHoldout => unreachable!(),
            }),
            "{text}"
        );
    }

    let manifest = holdout_manifest(SessionRole::EvaluationHoldout, vec![], &["other#0"]).unwrap();
    let error =
        evaluate_holdout(&manifest, &gt_file("missing", vec![point()]), &view(), 0.1).unwrap_err();
    assert!(error.to_string().contains("missing"));
    assert!(error.to_string().contains("undeclared"));
}

#[test]
fn duplicate_roles_and_duplicate_fed_ids_are_rejected() {
    let duplicate_roles = EvaluationManifest::new(
        vec![
            SessionRoleEntry::new(session("holdout"), SessionRole::EvaluationHoldout),
            SessionRoleEntry::new(session("holdout"), SessionRole::Calibration),
        ],
        Some(lineage(vec![], &["x#0"])),
    )
    .unwrap_err();
    assert!(duplicate_roles.to_string().contains("holdout"));

    let duplicate_ids = EvaluationManifest::new(
        vec![SessionRoleEntry::new(
            session("holdout"),
            SessionRole::EvaluationHoldout,
        )],
        Some(lineage(vec![], &["x#0", "x#0"])),
    )
    .unwrap_err();
    assert!(duplicate_ids.to_string().contains("x#0"));
}

#[test]
fn missing_empty_and_fused_holdout_lineage_are_rejected() {
    let missing = EvaluationManifest::new(vec![], None).unwrap_err();
    assert!(matches!(missing, ManifestError::MissingLineage));
    let empty = EvaluationManifest::new(vec![], Some(lineage(vec![], &[]))).unwrap_err();
    assert!(matches!(empty, ManifestError::EmptyLineage));

    let manifest = holdout_manifest(
        SessionRole::EvaluationHoldout,
        vec![session("holdout")],
        &["other#0"],
    )
    .unwrap();
    let error =
        evaluate_holdout(&manifest, &gt_file("holdout", vec![point()]), &view(), 0.1).unwrap_err();
    assert!(error.to_string().contains("holdout"));
    assert!(error.to_string().contains("fused-session lineage"));
}

#[test]
fn unsorted_multi_entry_lineage_still_rejects_holdout_contributions() {
    let fused = holdout_manifest(
        SessionRole::EvaluationHoldout,
        vec![session("z-last"), session("holdout"), session("a-first")],
        &["holdout#1", "other#0", "holdout#0"],
    )
    .unwrap();
    let error = evaluate_holdout(
        &fused,
        &gt_file("holdout", vec![point(), point()]),
        &view(),
        0.1,
    )
    .unwrap_err();
    assert!(matches!(error, ManifestError::HoldoutInFusedLineage { .. }));

    let fed_points = holdout_manifest(
        SessionRole::EvaluationHoldout,
        vec![session("z-last"), session("a-first")],
        &["holdout#1", "other#0", "holdout#0"],
    )
    .unwrap();
    let error = evaluate_holdout(
        &fed_points,
        &gt_file("holdout", vec![point(), point()]),
        &view(),
        0.1,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ManifestError::LeakedContactPoints { points }
            if points.iter().map(|point| point.source_id.as_str()).collect::<Vec<_>>()
                == ["holdout#0", "holdout#1"]
    ));
}

#[test]
fn duplicate_fused_sessions_are_rejected() {
    let error = EvaluationManifest::new(
        vec![SessionRoleEntry::new(
            session("holdout"),
            SessionRole::EvaluationHoldout,
        )],
        Some(lineage(
            vec![session("fused"), session("fused")],
            &["other#0"],
        )),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        ManifestError::DuplicateFusedSession { stream_hash } if stream_hash == "fused"
    ));
}

#[test]
fn clean_holdout_returns_the_unchanged_accuracy_and_manifest_identity() {
    let manifest = holdout_manifest(
        SessionRole::EvaluationHoldout,
        vec![session("reconstruction")],
        &["other#0"],
    )
    .unwrap();
    let file = gt_file("holdout", vec![point()]);
    let expected = evaluate_gt_points(&file, &view(), 0.1).unwrap();
    let outcome = evaluate_holdout(&manifest, &file, &view(), 0.1).unwrap();
    assert_eq!(outcome.accuracy, expected);
    assert_eq!(outcome.manifest_identity.manifest(), &manifest);
}
