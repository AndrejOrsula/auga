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
