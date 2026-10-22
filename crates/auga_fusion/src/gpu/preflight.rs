use crate::cpu::{IntegrateError, IntegrateStats, source_bit, validate_normals};
use crate::dynamics::HullMask;
use auga_core::{FrameInstance, FrameRef, GeometryEvidence, GeometryObs};

/// Neutral-weight GPU counterpart of CPU's suppression preflight. Provider
/// validation precedes window selection; evidence validation precedes returning
/// suppression. Nothing uploads, allocates map blocks, or launches a kernel.
pub(super) fn suppression_preflight(
    obs: &GeometryObs,
    mask: &HullMask,
) -> Result<Option<IntegrateStats>, IntegrateError> {
    if source_bit(obs.provider).is_none() {
        return Err(IntegrateError::ProviderUnrepresentable {
            provider: obs.provider,
        });
    }
    let Some(window) = mask
        .uncovered()
        .iter()
        .find(|w| w.from <= obs.stamp && obs.stamp <= w.until)
    else {
        return Ok(None);
    };
    match &obs.evidence {
        GeometryEvidence::DepthMap {
            depth, intrinsics, ..
        } => {
            let pixels = usize::try_from(intrinsics.width()).ok().and_then(|w| {
                usize::try_from(intrinsics.height())
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            });
            if pixels != Some(depth.len()) {
                return Err(IntegrateError::MalformedEvidence {
                    what: "depth buffer length != width * height",
                });
            }
            if obs.validity.len() != depth.len() {
                return Err(IntegrateError::MalformedEvidence {
                    what: "validity length != depth buffer length",
                });
            }
        }
        GeometryEvidence::OrientedSurfacePoints {
            xyz,
            normals,
            frame,
            ..
        } => {
            require_world_frame(frame)?;
            if xyz.len() != normals.len() {
                return Err(IntegrateError::MalformedEvidence {
                    what: "xyz length != normals length",
                });
            }
            if obs.validity.len() != xyz.len() {
                return Err(IntegrateError::MalformedEvidence {
                    what: "validity length != point count",
                });
            }
            validate_normals(normals.as_slice(), &obs.validity)?;
        }
        GeometryEvidence::FreeSpaceRays { rays, frame, .. } => {
            require_world_frame(frame)?;
            if obs.validity.len() != rays.len() {
                return Err(IntegrateError::MalformedEvidence {
                    what: "validity length != ray count",
                });
            }
        }
        GeometryEvidence::Normals { .. } => {
            return Err(IntegrateError::UnsupportedEvidence {
                what: "Normals carry orientation without range; no per-voxel signed distance exists for them",
            });
        }
    }
    Ok(Some(IntegrateStats {
        suppressed_observations: 1,
        suppression_reason: Some(window.reason),
        ..IntegrateStats::default()
    }))
}

fn require_world_frame(frame: &FrameRef) -> Result<(), IntegrateError> {
    if frame.instance == FrameInstance::World {
        Ok(())
    } else {
        Err(IntegrateError::UnsupportedEvidence {
            what: "evidence frame is not World; frame resolution through the pose seam is unsupported",
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test fixtures may panic")]
mod tests {
    use super::*;
    use crate::cpu::{CpuIntegrator, IntegratorParams};
    use crate::dynamics::UncoveredReason;
    use crate::gpu::test_support::{mask, observations};
    use auga_core::{Buf, Timestamp, ValidityMask};

    fn compare(obs: &GeometryObs, mask: &HullMask) {
        let mut map = auga_core::map::Map::new(auga_core::map::MapParams {
            voxel_size: 0.025,
            truncation_voxels: 4.0,
            block_capacity: 128,
            bounds: None,
        })
        .unwrap();
        let before = map.state_hash();
        let expected = CpuIntegrator::new(IntegratorParams {
            w_max: 64,
            w_provider: 1,
        })
        .unwrap()
        .integrate_masked(&mut map, obs, mask);
        assert_eq!(suppression_preflight(obs, mask), expected.map(Some));
        assert_eq!(map.state_hash(), before);
        assert!(map.is_empty());
    }

    #[test]
    fn suppression_preflight_matches_cpu_endpoints_and_first_reason() {
        let mask = mask(
            vec![],
            &[
                (10, 20, UncoveredReason::PoseGap),
                (10, 30, UncoveredReason::Bounds),
            ],
            0,
        );
        for mut obs in observations() {
            for stamp in [10, 15, 20] {
                obs.stamp = Timestamp::from_nanos(stamp);
                compare(&obs, &mask);
                let stats = suppression_preflight(&obs, &mask).unwrap().unwrap();
                assert_eq!(stats.suppressed_observations, 1);
                assert_eq!(stats.suppression_reason, Some(UncoveredReason::PoseGap));
            }
            for stamp in [9, 31] {
                obs.stamp = Timestamp::from_nanos(stamp);
                assert_eq!(suppression_preflight(&obs, &mask), Ok(None));
            }
        }
    }

    #[test]
    fn suppression_preflight_preserves_cpu_errors_and_order() {
        let mask = mask(vec![], &[(10, 20, UncoveredReason::PoseGap)], 0);
        for obs in observations() {
            compare(&obs, &mask);
            let mut bad = obs.clone();
            bad.validity = ValidityMask::from_bools(&[]);
            compare(&bad, &mask);
            bad.provider = auga_core::ProviderId::new(8);
            compare(&bad, &mask); // provider wins over malformed evidence
            let mut bad = obs.clone();
            match &mut bad.evidence {
                GeometryEvidence::DepthMap { depth, .. } => *depth = Buf::from_vec(vec![]),
                GeometryEvidence::OrientedSurfacePoints { normals, .. } => {
                    *normals = Buf::from_vec(vec![]);
                }
                GeometryEvidence::FreeSpaceRays { frame, .. } => {
                    frame.instance = FrameInstance::Sensor(auga_core::SourceId::new(1));
                }
                _ => unreachable!(),
            }
            bad.validity = ValidityMask::from_bools(&[]);
            compare(&bad, &mask); // shape/frame wins over validity
            if let GeometryEvidence::OrientedSurfacePoints { normals, .. } = &mut bad.evidence {
                *normals = Buf::from_vec(vec![[0.0; 3]; obs.validity.len()]);
                bad.validity = obs.validity.clone();
                compare(&bad, &mask);
            }
        }
        let mut obs = observations().remove(0);
        if let GeometryEvidence::DepthMap {
            intrinsics,
            view,
            uncertainty,
            ..
        } = obs.evidence
        {
            obs.evidence = GeometryEvidence::Normals {
                n: Buf::from_vec(vec![]),
                intrinsics,
                view,
                uncertainty: auga_core::NormalUncertainty {
                    angular_std_dev: Buf::from_vec(vec![]),
                    view: uncertainty.view,
                },
            };
        }
        compare(&obs, &mask);
        let mut points = observations().remove(1);
        if let GeometryEvidence::OrientedSurfacePoints { frame, .. } = &mut points.evidence {
            frame.instance = FrameInstance::Sensor(auga_core::SourceId::new(1));
        }
        compare(&points, &mask);
    }
}
