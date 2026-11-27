use auga_bench::{
    BoundDemView, BoundViewError, EvaluationManifest, ManifestError, SessionRole, SessionRoleEntry,
    accuracy::evaluate_gt_points, evaluate_holdout,
};
use auga_core::ground_truth::{
    ConfigEcho, DwellStats, GridPlan, GroundTruthFile, GroundTruthHeader, GtPoint,
    MaterialIdentity, PivotArtifactIdentity, PlanEcho, ProtocolIdentity, SessionIdentity,
    SigmaComponents, SigmaMaturity,
};
use auga_core::map::{
    AttenuationFactor, BlockId, Map, MapParams, MapSourceProvenance, PersistError, SessionSpan,
    Voxel, VoxelIndex, sdf_to_fixed,
};
use auga_core::{ConfigHash, Duration, Timestamp};
use auga_fusion::dem::{DemSigmaInputs, DemViewParams};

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
        format_version: 2,
        unplanned_points: points.len() as u32,
        header: GroundTruthHeader {
            tool: "test".into(),
            tool_version: "0".into(),
            body: 1,
            protocol_identity: ProtocolIdentity {
                schema_version: 1,
                protocol_id: "test-protocol".into(),
                protocol_version: "1".into(),
                definition_hash: hash("protocol-definition"),
            },
            material: MaterialIdentity {
                material_id: "test-material".into(),
                penetration_sigma_m: 0.1,
                maturity: SigmaMaturity::Provisional,
                characterisation_hash: hash("characterisation"),
            },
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

fn bound(sessions: &[&str]) -> BoundDemView {
    bound_to(sessions.iter().map(|label| session(label)).collect())
}

fn bound_to(sessions: Vec<SessionIdentity>) -> BoundDemView {
    let source = provenance_of(sessions);
    let params = map_params();
    let map = test_map();
    let mut bytes = Vec::new();
    map.save(&mut bytes, ConfigHash::from_bytes([0x42; 32]), &source)
        .expect("fixture map saves");
    load_bound(&bytes, &params, &source).expect("fixture map loads and binds")
}

fn load_bound(
    bytes: &[u8],
    params: &MapParams,
    source: &MapSourceProvenance,
) -> Result<BoundDemView, auga_bench::BoundViewError> {
    BoundDemView::load(
        bytes,
        params,
        source,
        AttenuationFactor::new(1.0).expect("unit attenuation is valid"),
        view_params(),
        Timestamp::ORIGIN,
    )
}

fn map_params() -> MapParams {
    MapParams {
        voxel_size: 0.05,
        truncation_voxels: 4.0,
        block_capacity: 4,
        bounds: None,
    }
}

fn test_map() -> Map {
    let mut map = Map::new(map_params()).expect("valid fixture map params");
    let stamp = Timestamp::from_nanos(1_000);
    let truncation = map.truncation_distance();
    for (z, distance) in [(0, -0.075), (1, -0.025), (2, 0.025), (3, 0.075)] {
        let id = BlockId::new(0, 0, 0);
        let index = VoxelIndex::new(4, 4, z).expect("test voxel index is in range");
        let block = map.allocate(id, stamp).expect("fixture map capacity");
        block.set_voxel(
            index,
            Voxel {
                sdf: sdf_to_fixed(distance, truncation).expect("finite test distance"),
                weight: 1,
                sources: 1,
                ..Voxel::default()
            },
        );
        map.record_observation(id, stamp);
    }
    map
}

fn view_params() -> DemViewParams {
    DemViewParams {
        stale_after: Duration::from_secs(1),
        sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("zero uncertainty is valid"),
    }
}

#[test]
fn bound_view_is_rebuilt_from_the_loaded_map_and_records_no_fed_points() {
    let source = provenance_of(vec![session("reconstruction")]);
    let params = map_params();
    let map = test_map();
    let mut bytes = Vec::new();
    map.save(&mut bytes, ConfigHash::from_bytes([0x42; 32]), &source)
        .expect("fixture map saves");
    let bound = load_bound(&bytes, &params, &source).expect("saved map loads");
    let extracted =
        auga_bench::accuracy::extract_dem(&map, Timestamp::ORIGIN, Duration::from_secs(1))
            .expect("DEM extracts from source map");
    assert_eq!(bound.view().snapshot(), extracted.snapshot());
    assert_eq!(bound.sessions(), &[session("reconstruction")]);
    assert!(bound.fed_ground_truth_point_ids().is_empty());

    let mut scored_point = point();
    scored_point.position_m = [0.225, 0.225, 0.1];
    let file = gt_file("holdout", vec![scored_point]);
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let expected = evaluate_gt_points(&file, &extracted, 0.05).expect("source DEM scores");
    let outcome = evaluate_holdout(&manifest, &file, &bound, 0.05).expect("holdout scores");
    assert_eq!(outcome.accuracy, expected);
    assert_eq!(outcome.accuracy.observed, 1);
}

#[test]
fn persistence_source_mismatch_is_surfaced_and_truncated_stream_is_refused() {
    let recorded = provenance_of(vec![session("recorded")]);
    let expected = provenance_of(vec![session("expected")]);
    let params = map_params();
    let mut bytes = Vec::new();
    test_map()
        .save(&mut bytes, ConfigHash::from_bytes([0x42; 32]), &recorded)
        .expect("fixture map saves");
    let mismatch = load_bound(&bytes, &params, &expected).unwrap_err();
    assert!(matches!(
        mismatch,
        auga_bench::BoundViewError::Persistence(PersistError::SessionSpanMismatch { .. })
    ));
    let truncated = load_bound(&bytes[..bytes.len() - 1], &params, &recorded).unwrap_err();
    assert!(matches!(
        truncated,
        auga_bench::BoundViewError::Persistence(PersistError::TruncatedInput { .. })
    ));
}

#[test]
fn invalid_dem_parameters_are_wrapped_by_bound_view_error() {
    let source = provenance_of(vec![session("reconstruction")]);
    let mut bytes = Vec::new();
    test_map()
        .save(&mut bytes, ConfigHash::from_bytes([0x42; 32]), &source)
        .expect("fixture map saves");
    let invalid = DemViewParams {
        stale_after: Duration::from_secs(-1),
        sigma: DemSigmaInputs::new(0.0, 0.0, 0.0).expect("zero uncertainty is valid"),
    };
    let error = BoundDemView::load(
        &bytes[..],
        &map_params(),
        &source,
        AttenuationFactor::new(1.0).expect("unit attenuation is valid"),
        invalid,
        Timestamp::ORIGIN,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        BoundViewError::Dem(auga_fusion::dem::DemError::InvalidParams { .. })
    ));
}

#[test]
fn non_holdout_and_undeclared_sessions_fail_closed() {
    for (role, label) in [
        (SessionRole::ReconstructionInput, "reconstruction_input"),
        (SessionRole::Calibration, "calibration"),
    ] {
        let manifest = manifest(&[("holdout", role)]);
        let view = bound(&["reconstruction"]);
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
    let view = bound(&["reconstruction"]);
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
fn duplicate_manifest_roles_are_rejected() {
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
}

#[test]
fn missing_empty_and_fused_holdout_lineage_are_rejected() {
    let empty = MapSourceProvenance::new(vec![]).unwrap();
    let mut bytes = Vec::new();
    Map::new(map_params())
        .unwrap()
        .save(&mut bytes, ConfigHash::from_bytes([0x42; 32]), &empty)
        .unwrap();
    assert!(matches!(
        load_bound(&bytes, &map_params(), &empty),
        Err(BoundViewError::MissingSessions)
    ));

    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let view = bound(&["holdout"]);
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
    let view = bound(&["z-last", "a-first"]);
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
    let with_holdout = bound(&["z-last", "holdout", "a-first"]);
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
    let evaluated_view = bound(&["reconstruction"]);
    let expected = evaluate_gt_points(&file, evaluated_view.view(), 0.05).unwrap();
    let outcome = evaluate_holdout(&manifest, &file, &evaluated_view, 0.05).unwrap();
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
    let evaluated_view = bound(&["reconstruction", "reconstruction-2"]);
    let expected = evaluate_gt_points(&file, evaluated_view.view(), 0.05).unwrap();
    let outcome = evaluate_holdout(&manifest, &file, &evaluated_view, 0.05).unwrap();
    assert_eq!(outcome.accuracy, expected);
}

#[test]
fn view_missing_manifest_map_session_is_rejected_before_scoring() {
    let manifest = manifest(&[
        ("holdout", SessionRole::EvaluationHoldout),
        ("reconstruction", SessionRole::ReconstructionInput),
    ]);
    let evaluated_view = bound(&["other"]);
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
    let evaluated_view = bound(&["reconstruction", "extra"]);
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
fn manifest_refuses_two_entries_for_one_stream() {
    // The same stream is held out under one config and fed to the map under
    // another.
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
        evaluate_holdout(&manifest, &file, &bound(&["reconstruction"]), 0.1),
        Err(ManifestError::UndeclaredSession {
            stream_hash: hash("holdout"),
        })
    );
}
