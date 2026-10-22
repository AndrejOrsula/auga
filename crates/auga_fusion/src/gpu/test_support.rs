//! Small synthetic fixtures for device-independent mask tests.
#![allow(clippy::unwrap_used, reason = "test fixtures may panic")]
use crate::dynamics::{HullExclusion, HullMask, SubStepPlan, UncoveredReason, UncoveredWindow};
use auga_bench::analytic::{EvidenceCtx, InclinedPlane, SampleRegion, SigmaModel, generate};
use auga_core::{Aabb, BodyId, Duration, ExclusionVolume, GeometryObs, Timestamp};

pub(super) fn mask(
    volumes: Vec<ExclusionVolume>,
    windows: &[(i64, i64, UncoveredReason)],
    factor: u32,
) -> HullMask {
    let plan = SubStepPlan::new(
        Timestamp::from_nanos(10),
        Timestamp::from_nanos(20),
        Duration::from_nanos(10),
        1,
    );
    HullMask::new(
        &plan,
        volumes
            .into_iter()
            .map(|volume| HullExclusion {
                body: BodyId::new(1),
                volume,
                bridge_m: 0.0,
                max_inflation_m: 0.0,
            })
            .collect(),
        windows
            .iter()
            .map(|&(from, until, reason)| UncoveredWindow {
                body: BodyId::new(1),
                from: Timestamp::from_nanos(from),
                until: Timestamp::from_nanos(until),
                reason,
            })
            .collect(),
        vec![],
        factor,
    )
}

pub(super) fn volume(from: i64, until: i64) -> ExclusionVolume {
    ExclusionVolume {
        volume: Aabb::new([-1.0, -2.0, -3.0], [4.0, 5.0, 6.0]).unwrap(),
        from: Timestamp::from_nanos(from),
        until: Timestamp::from_nanos(until),
    }
}

pub(super) fn observations() -> Vec<GeometryObs> {
    let sigma = SigmaModel::truth().unwrap();
    let ctx = EvidenceCtx {
        provider: auga_core::ProviderId::new(1),
        stamp: Timestamp::from_nanos(15),
        frame: sigma.frame_uncertainty().unwrap(),
        sigma,
    };
    let scene = InclinedPlane::new(0.08, -0.05, 0.25).unwrap();
    let intr = auga_core::Intrinsics::new(
        2,
        2,
        auga_core::PositiveFinite::new(2.0).unwrap(),
        auga_core::PositiveFinite::new(2.0).unwrap(),
        1.0,
        1.0,
    )
    .unwrap();
    let view = auga_core::Pose::from_parts(
        auga_core::SourceId::new(1),
        (),
        [0.0, 0.0, 2.0],
        auga_core::Rotation::from_axis_angle([1.0, 0.0, 0.0], core::f64::consts::PI).unwrap(),
    )
    .unwrap();
    vec![
        generate::depth_map(&scene, &ctx, &intr, &view, 10.0).unwrap(),
        generate::oriented_points(
            &scene,
            &ctx,
            &SampleRegion::new(-0.4, 0.9, -0.8, 0.4).unwrap(),
            3,
            9,
        )
        .unwrap(),
        generate::free_space_rays(
            &scene,
            &ctx,
            [0.3, -0.2, 2.5],
            &SampleRegion::new(-0.4, 0.9, -0.8, 0.4).unwrap(),
            3,
            7,
        )
        .unwrap(),
    ]
}
