use auga_core::map::BlockId;
use auga_core::{
    Capability, CapabilitySet, ChangeDetector, DerivedView, DescriptorError, DeviceProvenance,
    DirtySet, DynamicsPolicy, GeometryProvider, IngestPath, InvalidValue, PoseBuffer, PoseError,
    PoseSource, PositiveFinite, Rate, Recorder, Replayer, Sink, SourceDescriptor, SourceId,
    StreamSource, Timestamp,
};

/// A synthetic descriptor for a Motive-compatible optical tracking rig.
/// The *model* differs per rig; the capabilities — and therefore the
/// path — do not.
fn mocap_descriptor(id: u32, model: &str) -> SourceDescriptor {
    SourceDescriptor {
        source: SourceId::new(id),
        provenance: DeviceProvenance {
            vendor: Some("OptiTrack".into()),
            model: Some(model.into()),
            serial: None,
            firmware: Some("Motive 3.1.2.1 / NatNet 4.1.0.0".into()),
            deployment: Some("synthetic-mocap-rig".into()),
        },
        capabilities: CapabilitySet::from_slice(&[
            Capability::OpticalTracking,
            Capability::Pose,
            Capability::Markers,
            Capability::HardwareTimestamps,
            Capability::Sync,
        ]),
        nominal_rate_hz: Some(PositiveFinite::new(120.0).expect("finite positive literal")),
        shutter: None,
        calibration: None,
    }
}

#[test]
fn descriptor_partition_is_capability_based_not_model_based() {
    // Two mocap rigs whose only difference is provenance *values*.
    let primex = mocap_descriptor(1, "SyntheticTrackingCamera-X");
    let other_rig = mocap_descriptor(2, "SyntheticTrackingCamera-W");
    assert_ne!(primex.provenance.model, other_rig.provenance.model);
    assert_eq!(
        primex.ingest_path().expect("mocap rig routes"),
        IngestPath::MocapTracking
    );
    assert_eq!(
        other_rig.ingest_path().expect("mocap rig routes"),
        IngestPath::MocapTracking,
        "a different Motive-compatible model shares the same mocap path"
    );

    // An unrelated scene imager: generic image path, regardless of vendor.
    let scene = SourceDescriptor {
        source: SourceId::new(3),
        provenance: DeviceProvenance {
            vendor: Some("SomeVendor".into()),
            model: Some("GenericSceneCam".into()),
            serial: None,
            firmware: None,
            deployment: Some("synthetic-scene-camera-left".into()),
        },
        capabilities: CapabilitySet::from_slice(&[Capability::SceneRgb]),
        nominal_rate_hz: None,
        shutter: None,
        calibration: None,
    };
    assert_eq!(
        scene.ingest_path().expect("scene imager routes"),
        IngestPath::SceneImage
    );

    // Metric depth routes to the scene-image path.

    let depth = CapabilitySet::from_slice(&[Capability::MetricDepth]);
    assert_eq!(depth.ingest_path(), Ok(IngestPath::SceneImage));

    // Mocap and scene descriptors partition: the two paths are disjoint.
    assert_ne!(
        primex.ingest_path().unwrap(),
        scene.ingest_path().unwrap(),
        "tracking and scene imaging are distinct ingest paths"
    );
}

#[test]
fn reference_video_is_diagnostic_only_never_geometry_bearing() {
    assert!(!Capability::ReferenceVideo.geometry_bearing());
    let ref_video =
        CapabilitySet::from_slice(&[Capability::ReferenceVideo, Capability::HardwareTimestamps]);
    assert!(!ref_video.geometry_bearing());
    assert_eq!(ref_video.ingest_path(), Ok(IngestPath::DiagnosticOnly));

    // Exactly the scene capabilities are geometry-bearing — enumerated, so
    // geometry-bearing capability classifications must be explicit.
    for c in Capability::ALL {
        let expected = matches!(
            c,
            Capability::SceneMono | Capability::SceneRgb | Capability::MetricDepth
        );
        assert_eq!(c.geometry_bearing(), expected, "{c:?}");
        assert_eq!(
            CapabilitySet::from_slice(&[c]).geometry_bearing(),
            expected,
            "{c:?} as a set"
        );
    }
}

/// Optical tracking alone is a mocap role; Pose and Markers must not mask a
/// missing `OpticalTracking` entry in the tracking-role partition.
#[test]
fn optical_tracking_alone_routes_to_mocap() {
    let optical_tracking = CapabilitySet::from_slice(&[Capability::OpticalTracking]);
    assert_eq!(
        optical_tracking.ingest_path(),
        Ok(IngestPath::MocapTracking)
    );
}

/// One descriptor claiming both tracking and scene-geometry roles is
/// rejected: a device serving both is two sources.
#[test]
fn mixed_tracking_and_scene_roles_are_rejected() {
    let mixed = CapabilitySet::from_slice(&[Capability::Pose, Capability::SceneMono]);
    assert_eq!(mixed.ingest_path(), Err(DescriptorError::AmbiguousRoles));
    assert_eq!(
        CapabilitySet::EMPTY.ingest_path(),
        Err(DescriptorError::NoUsableCapability)
    );
}

#[test]
fn capability_set_membership_round_trips() {
    for c in Capability::ALL {
        let set = CapabilitySet::EMPTY.with(c);
        assert!(set.contains(c));
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![c]);
        for other in Capability::ALL {
            assert_eq!(set.contains(other), other == c);
        }
    }
    assert!(CapabilitySet::EMPTY.is_empty());
    assert!(!CapabilitySet::EMPTY.with(Capability::Sync).is_empty());
}

/// `Rate` refuses non-positive and non-finite frequencies.
#[test]
fn rate_constructor_rejects_dishonest_frequencies() {
    assert_eq!(Rate::from_hz(0.0), Err(InvalidValue::NonPositive));
    assert_eq!(Rate::from_hz(-10.0), Err(InvalidValue::NonPositive));
    assert_eq!(Rate::from_hz(f64::INFINITY), Err(InvalidValue::NonFinite));
    assert!((Rate::from_hz(10.0).expect("valid rate").hz() - 10.0).abs() < f64::EPSILON);
}

/// An empty pose buffer never fabricates a pose: a query for
/// a body it has never seen is an honest `UnknownBody`, not a guess.
#[test]
fn empty_pose_buffer_reports_unknown_body_never_a_pose() {
    let buffer = PoseBuffer::new();
    let body = auga_core::BodyId::new(1);
    let answer = buffer.at(body, Timestamp::ORIGIN);
    assert!(
        matches!(answer, Err(PoseError::UnknownBody(b)) if b == body),
        "expected an honest UnknownBody, got {answer:?}"
    );
}

/// Dirty sets iterate in sorted, deduplicated `BlockId` order — the
/// determinism guarantee derived views rely on.
#[test]
fn dirty_set_iterates_sorted_and_deduplicated() {
    let set = DirtySet::from_blocks(vec![
        BlockId::new(5, 0, -1),
        BlockId::new(-2, 3, 0),
        BlockId::new(5, 0, -1),
        BlockId::new(0, 0, 0),
    ]);
    assert_eq!(set.len(), 3);
    let order: Vec<_> = set.iter().collect();
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert_eq!(order, sorted, "iteration is ascending BlockId order");
    assert!(set.contains(BlockId::new(0, 0, 0)));
    assert!(!set.contains(BlockId::new(9, 9, 9)));
    assert!(DirtySet::empty().is_empty());
}

/// Every seam trait is object-safe: the pipeline stores heterogeneous
/// sources/providers/sinks behind `dyn`. Compile-time proof via a function
/// signature over `&dyn` for each seam trait.
#[test]
fn seam_traits_are_object_safe() {
    #[allow(clippy::too_many_arguments)]
    fn assert_object_safe(
        _: &dyn StreamSource,
        _: &dyn PoseSource,
        _: &dyn GeometryProvider,
        _: &dyn DynamicsPolicy,
        _: &dyn DerivedView<Output = ()>,
        _: &dyn Sink,
        _: &dyn Recorder,
        _: &dyn Replayer,
        _: &dyn ChangeDetector,
    ) {
    }
    // Taking the function's address is the (compile-time) assertion; there
    // is nothing to call because eight of the nine seam traits have no
    // implementor inside `auga_core`. All nine are implemented in the
    // workspace, but the eight live in `auga_bench`, `auga_fusion` and
    // `auga_io` — crates that depend on this one, so a test here can never
    // reach them. `PoseBuffer` is the exception and is a `PoseSource`; one
    // value out of nine is not enough to call the function.
    let _proof = assert_object_safe
        as fn(
            &dyn StreamSource,
            &dyn PoseSource,
            &dyn GeometryProvider,
            &dyn DynamicsPolicy,
            &dyn DerivedView<Output = ()>,
            &dyn Sink,
            &dyn Recorder,
            &dyn Replayer,
            &dyn ChangeDetector,
        );
}

#[cfg(test)]
mod k4 {
    use auga_core::{
        Buf, Covariance6, DepthUncertainty, EvidenceKind, FrameInstance, FramePrior, FrameRef,
        FrameTransformUncertainty, GeometryEvidence, GeometryUncertaintyPrior, Intrinsics,
        KindPrior, ManifestError, NormalUncertainty, OrientedPointUncertainty, Pose,
        PositiveFinite, Probability, ProviderManifest, RayUncertainty, Sensor, SourceId,
        UncertaintyDeclaration, World,
    };

    fn frame_prior() -> FramePrior {
        FramePrior {
            translation_std_dev_m: PositiveFinite::new(0.01).unwrap(),
            rotation_std_dev_rad: PositiveFinite::new(0.02).unwrap(),
            stamp_std_dev_s: PositiveFinite::new(0.003).unwrap(),
        }
    }

    fn kind_priors() -> Vec<KindPrior> {
        vec![
            KindPrior::DepthMap {
                range_std_dev_m: PositiveFinite::new(0.1).unwrap(),
            },
            KindPrior::OrientedSurfacePoints {
                position_std_dev_m: PositiveFinite::new(0.2).unwrap(),
                normal_std_dev_rad: PositiveFinite::new(0.3).unwrap(),
            },
            KindPrior::Normals {
                angular_std_dev_rad: PositiveFinite::new(0.4).unwrap(),
            },
            KindPrior::FreeSpaceRays {
                confidence: Probability::new(0.0).unwrap(),
            },
        ]
    }

    fn estimated(model_id: &str, version: &str) -> UncertaintyDeclaration {
        UncertaintyDeclaration::EstimatedModel {
            model_id: model_id.into(),
            version: version.into(),
        }
    }

    #[test]
    fn estimated_manifest_declares_model() {
        let declaration = estimated("fixture.sigma", "1");
        let manifest = ProviderManifest::new(
            "fixture",
            Some("MIT".into()),
            vec![EvidenceKind::DepthMap],
            declaration.clone(),
        )
        .unwrap();
        assert_eq!(manifest.name, "fixture");
        assert_eq!(manifest.licence.as_deref(), Some("MIT"));
        assert_eq!(manifest.evidence(), &[EvidenceKind::DepthMap]);
        assert_eq!(manifest.uncertainty(), &declaration);
        fn requires_eq<T: Eq>(_: &T) {}
        requires_eq(&manifest);
    }

    #[test]
    fn prior_manifest_is_canonical_and_complete() {
        let expected_kinds = vec![
            EvidenceKind::DepthMap,
            EvidenceKind::OrientedSurfacePoints,
            EvidenceKind::Normals,
            EvidenceKind::FreeSpaceRays,
        ];
        let expected_priors = kind_priors();
        assert_eq!(
            expected_priors
                .iter()
                .map(KindPrior::kind)
                .collect::<Vec<_>>(),
            expected_kinds
        );
        let mut canonical = None;
        for offset in 0..4 {
            let mut evidence = expected_kinds.clone();
            evidence.rotate_left(offset);
            let mut kinds = expected_priors.clone();
            kinds.reverse();
            kinds.rotate_left(offset);
            let prior = GeometryUncertaintyPrior::new(frame_prior(), kinds).unwrap();
            assert_eq!(prior.frame(), &frame_prior());
            assert_eq!(prior.kinds(), expected_priors);
            let declaration = UncertaintyDeclaration::ConservativePrior(prior);
            let manifest =
                ProviderManifest::new("prior", None, evidence, declaration.clone()).unwrap();
            assert_eq!(manifest.evidence(), expected_kinds);
            assert_eq!(manifest.uncertainty(), &declaration);
            if let Some(previous) = canonical.replace(manifest.clone()) {
                assert_eq!(manifest, previous);
            }
        }
    }

    #[test]
    fn rejects_blank_model_identifiers() {
        for blank in ["", " \t\n", "\u{2003}"] {
            assert_eq!(
                ProviderManifest::new(
                    "fixture",
                    None,
                    vec![EvidenceKind::DepthMap],
                    estimated(blank, "1")
                ),
                Err(ManifestError::BlankModelId)
            );
            assert_eq!(
                ProviderManifest::new(
                    "fixture",
                    None,
                    vec![EvidenceKind::DepthMap],
                    estimated("fixture.sigma", blank)
                ),
                Err(ManifestError::BlankModelVersion)
            );
        }
    }

    #[test]
    fn rejects_missing_and_duplicate_evidence() {
        assert_eq!(
            ProviderManifest::new("fixture", None, vec![], estimated("model", "1")),
            Err(ManifestError::NoEvidenceKinds)
        );
        for kind in [
            EvidenceKind::DepthMap,
            EvidenceKind::OrientedSurfacePoints,
            EvidenceKind::Normals,
            EvidenceKind::FreeSpaceRays,
        ] {
            assert_eq!(
                ProviderManifest::new("fixture", None, vec![kind, kind], estimated("model", "1")),
                Err(ManifestError::DuplicateEvidenceKind { kind })
            );
        }
    }

    #[test]
    fn prior_rejects_empty_and_duplicate() {
        assert_eq!(
            GeometryUncertaintyPrior::new(frame_prior(), vec![]),
            Err(ManifestError::EmptyPrior)
        );
        for prior in kind_priors() {
            assert_eq!(
                GeometryUncertaintyPrior::new(frame_prior(), vec![prior.clone(), prior.clone()]),
                Err(ManifestError::DuplicatePrior { kind: prior.kind() })
            );
        }
    }

    #[test]
    fn manifest_rejects_missing_and_undeclared_priors() {
        let all = kind_priors();
        let evidence: Vec<_> = all.iter().map(KindPrior::kind).collect();
        for omitted in &all {
            let remaining = all
                .iter()
                .filter(|p| p.kind() != omitted.kind())
                .cloned()
                .collect();
            let declaration = UncertaintyDeclaration::ConservativePrior(
                GeometryUncertaintyPrior::new(frame_prior(), remaining).unwrap(),
            );
            assert_eq!(
                ProviderManifest::new("prior", None, evidence.clone(), declaration),
                Err(ManifestError::MissingPrior {
                    kind: omitted.kind()
                })
            );
            let declaration = UncertaintyDeclaration::ConservativePrior(
                GeometryUncertaintyPrior::new(frame_prior(), all.clone()).unwrap(),
            );
            let remaining = evidence
                .iter()
                .copied()
                .filter(|k| *k != omitted.kind())
                .collect();
            assert_eq!(
                ProviderManifest::new("prior", None, remaining, declaration),
                Err(ManifestError::UndeclaredPrior {
                    kind: omitted.kind()
                })
            );
        }
    }

    #[test]
    fn manifest_errors_display() {
        for (error, expected) in [
            (
                ManifestError::NoEvidenceKinds,
                "provider must declare at least one evidence kind",
            ),
            (
                ManifestError::BlankModelId,
                "uncertainty model id must not be blank",
            ),
            (
                ManifestError::BlankModelVersion,
                "uncertainty model version must not be blank",
            ),
            (
                ManifestError::EmptyPrior,
                "uncertainty prior must contain at least one evidence kind",
            ),
        ] {
            assert_eq!(error.to_string(), expected);
        }
        for (kind, name) in [
            (EvidenceKind::DepthMap, "DepthMap"),
            (EvidenceKind::OrientedSurfacePoints, "OrientedSurfacePoints"),
            (EvidenceKind::Normals, "Normals"),
            (EvidenceKind::FreeSpaceRays, "FreeSpaceRays"),
        ] {
            for (error, expected) in [
                (
                    ManifestError::DuplicateEvidenceKind { kind },
                    format!("duplicate evidence kind: {name}"),
                ),
                (
                    ManifestError::DuplicatePrior { kind },
                    format!("duplicate uncertainty prior for {name}"),
                ),
                (
                    ManifestError::MissingPrior { kind },
                    format!("missing uncertainty prior for declared kind {name}"),
                ),
                (
                    ManifestError::UndeclaredPrior { kind },
                    format!("uncertainty prior for undeclared kind {name}"),
                ),
            ] {
                assert_eq!(error.to_string(), expected);
            }
        }
    }

    #[test]
    fn geometry_evidence_kind() {
        let intrinsics = Intrinsics::new(
            1,
            1,
            PositiveFinite::new(1.0).unwrap(),
            PositiveFinite::new(1.0).unwrap(),
            0.0,
            0.0,
        )
        .unwrap();
        let source = SourceId::new(1);
        let view = Pose::<Sensor, World>::identity(source, ());
        let frame = FrameRef {
            instance: FrameInstance::Sensor(source),
        };
        let uncertainty = FrameTransformUncertainty {
            pose_covariance: Covariance6::from_row_major([0.0; 36]).unwrap(),
            calibration_covariance: Covariance6::from_row_major([0.0; 36]).unwrap(),
            stamp_std_dev: PositiveFinite::new(0.001).unwrap(),
        };
        let evidence = [
            GeometryEvidence::DepthMap {
                depth: Buf::from_vec(vec![]),
                intrinsics,
                view,
                uncertainty: DepthUncertainty {
                    range_std_dev: Buf::from_vec(vec![]),
                    view: uncertainty,
                },
            },
            GeometryEvidence::OrientedSurfacePoints {
                xyz: Buf::from_vec(vec![]),
                normals: Buf::from_vec(vec![]),
                frame,
                uncertainty: OrientedPointUncertainty {
                    position_covariance: Buf::from_vec(vec![]),
                    normal_angular_std_dev: Buf::from_vec(vec![]),
                    frame: uncertainty,
                },
            },
            GeometryEvidence::Normals {
                n: Buf::from_vec(vec![]),
                intrinsics,
                view,
                uncertainty: NormalUncertainty {
                    angular_std_dev: Buf::from_vec(vec![]),
                    view: uncertainty,
                },
            },
            GeometryEvidence::FreeSpaceRays {
                rays: Buf::from_vec(vec![]),
                frame,
                uncertainty: RayUncertainty {
                    confidence: Buf::from_vec(vec![]),
                    frame: uncertainty,
                },
            },
        ];
        assert_eq!(
            evidence.map(|e| e.kind()),
            [
                EvidenceKind::DepthMap,
                EvidenceKind::OrientedSurfacePoints,
                EvidenceKind::Normals,
                EvidenceKind::FreeSpaceRays
            ]
        );
    }
}
