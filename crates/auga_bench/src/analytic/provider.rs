//! The first implementor of the frozen [`GeometryProvider`] seam: an in-process analytic depth source.
//!
//! [`AnalyticDepthProvider`] renders exact depth maps of a closed-form
//! scene from the **measured** views handed to it in the
//! [`ProviderBatch`] — it never queries a stored "current pose", and every output is stamped with the *acquisition* instant of
//! the resolved view it came from, never a completion time. The resolved
//! view's own [`FrameTransformUncertainty`](auga_core::FrameTransformUncertainty)
//! is passed through into the evidence unchanged: uncertainty is carried,
//! not absorbed.

use auga_core::{
    Demand, EvidenceKind, FrameInstance, GeometryObs, GeometryProvider, ProviderBatch,
    ProviderError, ProviderId, ProviderManifest, SourceId, UncertaintyDeclaration,
};

use super::generate::{self, EvidenceCtx};
use super::scene::AnalyticScene;
use super::sigma::SigmaModel;

/// An analytic depth-map provider over one closed-form scene.
///
/// Declares uncertainty model `auga_bench.analytic.sigma_model`, version `1`:
/// the configured [`SigmaModel`] fills each depth pixel's range uncertainty;
/// acquisition-time frame uncertainty comes from the resolved input view.
/// This provider assumes each resolved camera view has a global shutter.
#[derive(Debug, Clone)]
pub struct AnalyticDepthProvider<S> {
    id: ProviderId,
    source: SourceId,
    scene: S,
    sigma: SigmaModel,
    max_range: f64,
}

impl<S: AnalyticScene> AnalyticDepthProvider<S> {
    /// A provider with identity `id`, rendering `scene` for every resolved
    /// view of `source`, filling σ fields from `sigma` and invalidating
    /// hits beyond `max_range` (metres; validated by the render call).
    #[must_use]
    pub const fn new(
        id: ProviderId,
        source: SourceId,
        scene: S,
        sigma: SigmaModel,
        max_range: f64,
    ) -> Self {
        Self {
            id,
            source,
            scene,
            sigma,
            max_range,
        }
    }

    /// The scene this provider renders.
    #[must_use]
    pub const fn scene(&self) -> &S {
        &self.scene
    }
}

impl<S: AnalyticScene + Send> GeometryProvider for AnalyticDepthProvider<S> {
    fn id(&self) -> ProviderId {
        self.id
    }

    fn manifest(&self) -> ProviderManifest {
        // Name and licence are deployment *values* — nothing
        // dispatches on them.
        ProviderManifest::new(
            "analytic-depth (closed-form bench truth)",
            None,
            vec![EvidenceKind::DepthMap],
            UncertaintyDeclaration::EstimatedModel {
                model_id: "auga_bench.analytic.sigma_model".into(),
                version: "1".into(),
            },
        )
        // Infallible: one evidence kind and non-blank model/version literals.
        .expect("static provider manifest satisfies validation")
    }

    fn demand(&self) -> Demand {
        // Self-paced: the analytic source needs no raw payload, only the
        // resolved acquisition-time views of its declared source.
        Demand::new(vec![self.source], None)
    }

    fn produce(&mut self, batch: ProviderBatch) -> Result<Vec<GeometryObs>, ProviderError> {
        let mut out = Vec::new();
        for view in &batch.views {
            if view.source != self.source {
                continue;
            }
            if view.view.from_instance() != FrameInstance::Sensor(self.source) {
                return Err(ProviderError::MissingInput(
                    "resolved view pose belongs to a different sensor than its source",
                ));
            }
            let Some(intrinsics) = view.intrinsics else {
                return Err(ProviderError::MissingInput(
                    "resolved view carries no intrinsics for a camera-model render",
                ));
            };
            let ctx = EvidenceCtx {
                provider: self.id,
                // Acquisition instant of the input view — never "now".
                stamp: view.stamp,
                sigma: self.sigma,
                // Pass the resolution uncertainty through unchanged.
                frame: view.uncertainty,
            };
            let obs =
                generate::depth_map(&self.scene, &ctx, &intrinsics, &view.view, self.max_range)
                    .map_err(|e| ProviderError::Failed(e.to_string()))?;
            out.push(obs);
        }
        if out.is_empty() {
            return Err(ProviderError::MissingInput(
                "batch carried no resolved view for the demanded source",
            ));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::AnalyticDepthProvider;
    use crate::analytic::{InclinedPlane, SigmaModel};
    use auga_core::{
        GeometryProvider, Intrinsics, Pose, PositiveFinite, ProviderBatch, ProviderError,
        ProviderId, ResolvedView, Sensor, Shutter, SourceId, Timestamp, World,
    };

    #[test]
    fn provider_rejects_view_whose_pose_sensor_differs_from_source() {
        let source = SourceId::new(3);
        let pose_sensor = SourceId::new(4);
        let sigma = SigmaModel::truth().expect("truth sigma");
        let intrinsics = Intrinsics::new(
            1,
            1,
            PositiveFinite::new(1.0).expect("positive focal length"),
            PositiveFinite::new(1.0).expect("positive focal length"),
            0.5,
            0.5,
        )
        .expect("valid intrinsics");
        let view = ResolvedView {
            source,
            stamp: Timestamp::ORIGIN,
            view: Pose::<Sensor, World>::identity(pose_sensor, ()),
            // The analytic provider fixture is a global-shutter camera.
            shutter: Shutter::Global,
            uncertainty: sigma.frame_uncertainty().expect("truth uncertainty"),
            intrinsics: Some(intrinsics),
        };
        let mut provider = AnalyticDepthProvider::new(
            ProviderId::new(9),
            source,
            InclinedPlane::new(1.0, 0.0, 1.0).expect("valid plane"),
            sigma,
            10.0,
        );

        assert!(matches!(
            provider.produce(ProviderBatch::new(vec![], vec![view])),
            Err(ProviderError::MissingInput(_))
        ));
    }
}
