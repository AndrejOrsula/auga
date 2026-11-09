//! The **type boundary** between optical marker centroids and calibrated
//! contact observations.
//!
//! # The claim, stated exactly
//!
//! *An arbitrary labelled or unlabelled marker centroid cannot be converted
//! into a terrain [`GeometryObs`].* This module makes that a **type-level**
//! property rather than a convention nobody happens to have broken yet:
//!
//! 1. [`SurfaceEvidenceSource`] is the one capability in this crate that
//!    yields a [`GeometryObs`] carrying a positive terrain surface.
//! 2. It is **sealed** — its supertrait lives in a private module — so no
//!    code outside `auga_io` can implement it for anything, and no code
//!    inside `auga_io` can implement it for a marker type without first
//!    breaking the seal in this file.
//! 3. The only implementor is [`CalibratedContactSet`], whose samples cannot
//!    be constructed without a **measured unit normal** and its angular σ
//!    ([`ContactSample::new`] refuses anything else). A marker centroid
//!    carries a position and an optional label and nothing else, so it cannot
//!    supply the missing terms — the free side of the surface is exactly the
//!    information [`GeometryEvidence`] requires and a marker does not have.
//! 4. [`SurfaceEvidenceProbe`] turns 1–3 into two compile-time assertions,
//!    one negative and one positive, checked on every build.
//!
//! The boundary applies to conversions from marker data. A marker cannot
//! supply the measured normal and angular uncertainty required for a calibrated
//! contact observation.
//!
//! # Why proximity is not contact
//!
//! A retroreflective marker sits **above** the surface it is mounted on, and
//! an unlabelled marker may not be attached to terrain at all. A
//! marker near a surface is a marker near a surface: no distance threshold,
//! however small, turns one into a surface sample, because the missing datum
//! is not distance but *orientation* — which side is free. That is why the
//! boundary is drawn at a type carrying a normal rather than at a runtime
//! proximity check, and why nothing in this module reads a marker position.
//!
//! No source, provider or ingest path in this crate produces a
//! [`CalibratedContactSet`]. The type exists so the boundary is explicit and checkable now, and so
//! that calibrated contact data includes a measured normal.

use core::marker::PhantomData;

use auga_core::{
    Buf, CalibrationRef, Covariance3, FrameRef, FrameTransformUncertainty, GeometryEvidence,
    GeometryObs, InvalidValue, MarkerSample, Observation, Payload, PositiveFinite, ProviderId,
    Timestamp, ValidityMask,
};

/// How far a supplied contact normal may deviate from unit length before it is
/// refused, as `|‖n‖² − 1|`.
///
/// `1e-6` on the squared norm is `≈5e-7` on the norm — three orders of
/// magnitude above `f32` epsilon, so an honestly normalised `f32` normal
/// passes, while a normal that was never normalised (or was scaled to carry a
/// magnitude) does not. The normal is **never renormalised**: a caller that
/// supplies a non-unit vector has not measured what it claims to have
/// measured, and silently fixing it would manufacture the datum this whole
/// boundary exists to require.
pub const NORMAL_UNIT_TOLERANCE: f32 = 1e-6;

/// A contact observation that could not be constructed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ContactError {
    /// A coordinate or normal component is NaN or infinite.
    #[error("contact sample carries a non-finite value")]
    NonFinite,
    /// The supplied free-side normal is not a unit vector. Refused, never
    /// renormalised — see [`NORMAL_UNIT_TOLERANCE`].
    #[error("contact normal is not a unit vector (squared norm {squared_norm})")]
    NonUnitNormal {
        /// The squared norm actually supplied.
        squared_norm: f32,
    },
    /// The set carries no samples. An observation with no evidence in it is
    /// refused rather than emitted as an empty measurement.
    #[error("contact set carries no samples")]
    NoSamples,
    /// The protocol's name or its tip-calibration reference is empty or
    /// only whitespace. The contact API admits contact geometry only under a
    /// recorded protocol and an explicitly calibrated tip, so unnamed
    /// provenance is refused rather than recorded as an empty string.
    #[error("contact protocol is unnamed or names no tip calibration")]
    UnnamedProtocol,
    /// A core support type rejected a value.
    #[error("invalid contact value: {0}")]
    Invalid(#[from] InvalidValue),
}

/// The recorded protocol a contact was taken under.
///
/// Both fields are mandatory: the contact API admits contact geometry only from "an
/// explicitly calibrated tip **plus** a recorded contact protocol", so
/// [`CalibratedContactSet::new`] refuses a protocol whose name or
/// tip-calibration reference is empty or only whitespace
/// ([`ContactError::UnnamedProtocol`]). The fields stay public, so a value
/// of this type alone does not prove it is named; the contact set does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactProtocol {
    /// Human-readable name of the contact procedure (a value, never
    /// dispatched on).
    pub name: String,
    /// The calibration artifact the probe tip was qualified with.
    pub tip_calibration: CalibrationRef,
}

impl ContactProtocol {
    /// Records the protocol a contact set was taken under.
    #[must_use]
    pub fn new(name: impl Into<String>, tip_calibration: CalibrationRef) -> Self {
        Self {
            name: name.into(),
            tip_calibration,
        }
    }
}

/// One calibrated contact: a **measured** surface point with a **measured or
/// calibrated** free-side normal, and the uncertainty of both.
///
/// The fields are private and the constructor validates, so a value of this
/// type is evidence that a normal was supplied — which is precisely what an
/// optical marker centroid can never provide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactSample {
    position: [f32; 3],
    normal: [f32; 3],
    position_covariance: Covariance3,
    normal_angular_std_dev: PositiveFinite<f32>,
}

impl ContactSample {
    /// Validates and wraps one contact.
    ///
    /// `position` and `normal` are in the contact set's evidence frame,
    /// metres and dimensionless respectively; `normal` points to the **free**
    /// side.
    ///
    /// # Errors
    ///
    /// [`ContactError::NonFinite`] for a NaN or infinite component;
    /// [`ContactError::NonUnitNormal`] when the normal's squared norm differs
    /// from 1 by more than [`NORMAL_UNIT_TOLERANCE`].
    pub fn new(
        position: [f32; 3],
        normal: [f32; 3],
        position_covariance: Covariance3,
        normal_angular_std_dev: PositiveFinite<f32>,
    ) -> Result<Self, ContactError> {
        if position.iter().chain(normal.iter()).any(|v| !v.is_finite()) {
            return Err(ContactError::NonFinite);
        }
        let squared_norm = normal[0].mul_add(
            normal[0],
            normal[1].mul_add(normal[1], normal[2] * normal[2]),
        );
        if (squared_norm - 1.0).abs() > NORMAL_UNIT_TOLERANCE {
            return Err(ContactError::NonUnitNormal { squared_norm });
        }
        Ok(Self {
            position,
            normal,
            position_covariance,
            normal_angular_std_dev,
        })
    }

    /// The contact point in the evidence frame, metres.
    #[must_use]
    pub const fn position(&self) -> [f32; 3] {
        self.position
    }

    /// The unit free-side normal in the evidence frame.
    #[must_use]
    pub const fn normal(&self) -> [f32; 3] {
        self.normal
    }

    /// Position covariance, m².
    #[must_use]
    pub const fn position_covariance(&self) -> Covariance3 {
        self.position_covariance
    }

    /// 1-σ angular error of the normal, radians.
    #[must_use]
    pub const fn normal_angular_std_dev(&self) -> PositiveFinite<f32> {
        self.normal_angular_std_dev
    }
}

/// A batch of calibrated contacts taken under one recorded protocol — the
/// **only** type in this crate that may become terrain surface evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibratedContactSet {
    provider: ProviderId,
    stamp: Timestamp,
    frame: FrameRef,
    frame_uncertainty: FrameTransformUncertainty,
    protocol: ContactProtocol,
    samples: Vec<ContactSample>,
}

impl CalibratedContactSet {
    /// Assembles a contact set.
    ///
    /// `stamp` is the **acquisition** instant of the contacts on the session
    /// timeline, never the instant the batch was assembled.
    ///
    /// # Errors
    ///
    /// [`ContactError::NoSamples`] for an empty batch;
    /// [`ContactError::UnnamedProtocol`] when the protocol's name or
    /// tip-calibration reference is empty or only whitespace.
    pub fn new(
        provider: ProviderId,
        stamp: Timestamp,
        frame: FrameRef,
        frame_uncertainty: FrameTransformUncertainty,
        protocol: ContactProtocol,
        samples: Vec<ContactSample>,
    ) -> Result<Self, ContactError> {
        if samples.is_empty() {
            return Err(ContactError::NoSamples);
        }
        if protocol.name.trim().is_empty() || protocol.tip_calibration.as_str().trim().is_empty() {
            return Err(ContactError::UnnamedProtocol);
        }
        Ok(Self {
            provider,
            stamp,
            frame,
            frame_uncertainty,
            protocol,
            samples,
        })
    }

    /// The protocol these contacts were taken under.
    #[must_use]
    pub const fn protocol(&self) -> &ContactProtocol {
        &self.protocol
    }

    /// The contacts.
    #[must_use]
    pub fn samples(&self) -> &[ContactSample] {
        &self.samples
    }
}

/// The sealing supertrait. Private module, so [`SurfaceEvidenceSource`] can
/// only be implemented for types listed in this file.
mod sealed {
    /// Implemented only for types this file admits as surface evidence.
    pub trait Sealed {}
}

impl sealed::Sealed for CalibratedContactSet {}

/// The one capability in this crate that yields a terrain-bearing
/// [`GeometryObs`] — **sealed**.
///
/// A type implementing this asserts that its evidence carries a measured or
/// calibrated free side, which is what [`GeometryEvidence`] needs and
/// refuses to fabricate: "position alone cannot define TSDF sign".
pub trait SurfaceEvidenceSource: sealed::Sealed {
    /// The surface observation this evidence supports.
    ///
    /// # Errors
    ///
    /// [`ContactError`] when the evidence cannot be expressed as a valid
    /// observation.
    fn surface_observation(&self) -> Result<GeometryObs, ContactError>;
}

impl SurfaceEvidenceSource for CalibratedContactSet {
    /// Emits [`GeometryEvidence::OrientedSurfacePoints`]: the contact points,
    /// their measured free-side normals, and the position/normal/frame
    /// uncertainty triple that an oriented point requires.
    ///
    /// Every point is marked valid, because
    /// [`ContactSample::new`] already refused anything the provider would
    /// reject — the mask is a statement, not an optimistic default.
    fn surface_observation(&self) -> Result<GeometryObs, ContactError> {
        if self.samples.is_empty() {
            return Err(ContactError::NoSamples);
        }
        // Reserve each per-sample buffer fallibly
        // before it is filled, so a contact set too large for memory is an
        // error, not an abort.
        let xyz = collect_exact(&self.samples, ContactSample::position)?;
        let normals = collect_exact(&self.samples, ContactSample::normal)?;
        let position_covariance = collect_exact(&self.samples, ContactSample::position_covariance)?;
        let normal_angular_std_dev =
            collect_exact(&self.samples, ContactSample::normal_angular_std_dev)?;
        let validity = ValidityMask::try_from_fn(self.samples.len(), |_| true)?;
        Ok(GeometryObs {
            provider: self.provider,
            stamp: self.stamp,
            evidence: GeometryEvidence::OrientedSurfacePoints {
                xyz: Buf::from_vec(xyz),
                normals: Buf::from_vec(normals),
                frame: self.frame,
                uncertainty: auga_core::OrientedPointUncertainty {
                    position_covariance: Buf::from_vec(position_covariance),
                    normal_angular_std_dev: Buf::from_vec(normal_angular_std_dev),
                    frame: self.frame_uncertainty,
                },
            },
            validity,
        })
    }
}

/// Maps every sample into a vector whose storage is reserved fallibly first.
///
/// # Errors
///
/// [`ContactError::Invalid`] carrying [`InvalidValue::AllocationFailed`] when
/// the storage cannot be reserved.
fn collect_exact<T>(
    samples: &[ContactSample],
    f: impl Fn(&ContactSample) -> T,
) -> Result<Vec<T>, ContactError> {
    let mut out = Vec::new();
    out.try_reserve_exact(samples.len())
        .map_err(|_| InvalidValue::AllocationFailed)?;
    out.extend(samples.iter().map(f));
    Ok(out)
}

// The compile-time proof

/// Compile-time question: *may `T` become terrain surface evidence?*
///
/// `SurfaceEvidenceProbe::<T>::IS_SURFACE_EVIDENCE` resolves to the inherent
/// `true` when `T: SurfaceEvidenceSource`, and otherwise falls back to a
/// private blanket trait constant that is `false`. The answers are asserted in
/// `const` context below, so the compiler checks them on every build, and both
/// ways of breaking the boundary are compile errors:
///
/// - adding `impl SurfaceEvidenceSource for MarkerSample` fails on the seal
///   (`the trait bound MarkerSample: Sealed is not satisfied`);
/// - additionally adding `impl sealed::Sealed for MarkerSample` compiles the
///   impl but flips this probe, and the negative `const` assertion below then
///   fails to evaluate.
pub struct SurfaceEvidenceProbe<T: ?Sized>(PhantomData<T>);

/// The negative arm: every type gets `false`, and the inherent `true` on
/// [`SurfaceEvidenceProbe`] shadows it for the types that qualify. Private, so
/// no downstream crate can answer the question for itself.
trait NotSurfaceEvidence {
    const IS_SURFACE_EVIDENCE: bool = false;
}

impl<T: ?Sized> NotSurfaceEvidence for SurfaceEvidenceProbe<T> {}

impl<T: SurfaceEvidenceSource> SurfaceEvidenceProbe<T> {
    /// `true`: this type may become terrain surface evidence.
    pub const IS_SURFACE_EVIDENCE: bool = true;
}

/// Whether a single [`MarkerSample`] — the frozen ingest currency for a
/// marker centroid — may become terrain surface evidence. Compile-time
/// `false`.
pub const MARKER_SAMPLE_IS_SURFACE_EVIDENCE: bool =
    SurfaceEvidenceProbe::<MarkerSample>::IS_SURFACE_EVIDENCE;

/// Whether a whole batch of marker centroids may. Compile-time `false`:
/// arbitrarily many positions are still only positions.
pub const MARKER_BATCH_IS_SURFACE_EVIDENCE: bool =
    SurfaceEvidenceProbe::<Vec<MarkerSample>>::IS_SURFACE_EVIDENCE;

/// Whether the raw ingest payload may. Compile-time `false` — the check
/// covers the currency itself, not only the marker struct.
pub const PAYLOAD_IS_SURFACE_EVIDENCE: bool = SurfaceEvidenceProbe::<Payload>::IS_SURFACE_EVIDENCE;

/// Whether a whole [`Observation`] may. Compile-time `false`.
pub const OBSERVATION_IS_SURFACE_EVIDENCE: bool =
    SurfaceEvidenceProbe::<Observation>::IS_SURFACE_EVIDENCE;

/// Whether a calibrated contact set may. Compile-time `true` — the positive
/// half that makes the negative half non-vacuous.
pub const CALIBRATED_CONTACT_IS_SURFACE_EVIDENCE: bool =
    SurfaceEvidenceProbe::<CalibratedContactSet>::IS_SURFACE_EVIDENCE;

// The boundary, checked by the compiler on every build. The negative
// assertions are worthless without the positive one: a probe that answered
// `false` for everything would pass them all.
const _: () = assert!(!MARKER_SAMPLE_IS_SURFACE_EVIDENCE);
const _: () = assert!(!MARKER_BATCH_IS_SURFACE_EVIDENCE);
const _: () = assert!(!SurfaceEvidenceProbe::<[MarkerSample]>::IS_SURFACE_EVIDENCE);
const _: () = assert!(!PAYLOAD_IS_SURFACE_EVIDENCE);
const _: () = assert!(!OBSERVATION_IS_SURFACE_EVIDENCE);
const _: () = assert!(CALIBRATED_CONTACT_IS_SURFACE_EVIDENCE);

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::{Covariance6, FrameInstance, SourceId};

    fn identity_covariance3() -> Covariance3 {
        Covariance3::from_row_major([1e-6, 0.0, 0.0, 0.0, 1e-6, 0.0, 0.0, 0.0, 1e-6])
            .expect("symmetric finite")
    }

    fn identity_covariance6() -> Covariance6 {
        let mut rows = [0.0; 36];
        for i in 0..6 {
            rows[i * 6 + i] = 1e-6;
        }
        Covariance6::from_row_major(rows).expect("symmetric finite")
    }

    fn frame_uncertainty() -> FrameTransformUncertainty {
        FrameTransformUncertainty {
            pose_covariance: identity_covariance6(),
            calibration_covariance: identity_covariance6(),
            stamp_std_dev: PositiveFinite::new(1e-4).expect("positive"),
        }
    }

    fn contact(position: [f32; 3], normal: [f32; 3]) -> ContactSample {
        ContactSample::new(
            position,
            normal,
            identity_covariance3(),
            PositiveFinite::new(1e-2_f32).expect("positive"),
        )
        .expect("valid contact")
    }

    fn contact_set(samples: Vec<ContactSample>) -> CalibratedContactSet {
        CalibratedContactSet::new(
            ProviderId::new(1),
            Timestamp::from_nanos(1_000),
            FrameRef {
                instance: FrameInstance::Sensor(SourceId::new(1)),
            },
            frame_uncertainty(),
            ContactProtocol::new(
                "wand tip touch",
                CalibrationRef::new("synthetic-calibration"),
            ),
            samples,
        )
        .expect("non-empty")
    }

    /// The positive half: contacts really do reach a `GeometryObs`, so the
    /// negative half is a statement about markers rather than about a dead
    /// code path.
    #[test]
    fn a_calibrated_contact_set_becomes_oriented_surface_points() {
        let set = contact_set(vec![
            contact([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            contact([0.1, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ]);
        let obs = set.surface_observation().expect("emits");
        assert_eq!(obs.provider, ProviderId::new(1));
        assert_eq!(obs.stamp, Timestamp::from_nanos(1_000));
        assert_eq!(obs.validity.len(), 2);
        assert_eq!(obs.validity.count_valid(), 2);
        match obs.evidence {
            GeometryEvidence::OrientedSurfacePoints {
                xyz,
                normals,
                frame,
                uncertainty,
            } => {
                assert_eq!(
                    frame,
                    FrameRef {
                        instance: FrameInstance::Sensor(SourceId::new(1))
                    }
                );
                assert_eq!(xyz.as_slice(), [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]);
                assert_eq!(normals.as_slice(), [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
                assert_eq!(uncertainty.position_covariance.len(), 2);
                assert_eq!(uncertainty.normal_angular_std_dev.len(), 2);
            }
            other => panic!("expected oriented surface points, got {other:?}"),
        }
    }

    #[test]
    fn a_contact_set_returns_its_samples_in_order() {
        let first = contact([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let second = contact([0.1, 0.2, 0.3], [1.0, 0.0, 0.0]);
        let set = contact_set(vec![first, second]);
        assert_eq!(set.samples(), [first, second]);
        assert_eq!(set.samples()[1].position(), [0.1, 0.2, 0.3]);
        assert_eq!(set.samples()[1].normal(), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn a_non_unit_normal_is_refused_not_renormalised() {
        let err = ContactSample::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            identity_covariance3(),
            PositiveFinite::new(1e-2_f32).expect("positive"),
        )
        .expect_err("a scaled normal is not a measured direction");
        assert_eq!(err, ContactError::NonUnitNormal { squared_norm: 4.0 });
    }

    /// A zero normal is exactly what a caller reaching for "the marker has no
    /// normal, put zero" would supply. It is refused.
    #[test]
    fn an_absent_normal_cannot_be_faked_with_zero() {
        let err = ContactSample::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            identity_covariance3(),
            PositiveFinite::new(1e-2_f32).expect("positive"),
        )
        .expect_err("zero is not a direction");
        assert_eq!(err, ContactError::NonUnitNormal { squared_norm: 0.0 });
    }

    #[test]
    fn a_non_finite_contact_is_refused() {
        assert_eq!(
            ContactSample::new(
                [f32::NAN, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                identity_covariance3(),
                PositiveFinite::new(1e-2_f32).expect("positive"),
            )
            .expect_err("NaN is not a position"),
            ContactError::NonFinite
        );
    }

    #[test]
    fn an_empty_contact_set_is_refused() {
        let err = CalibratedContactSet::new(
            ProviderId::new(1),
            Timestamp::ORIGIN,
            FrameRef {
                instance: FrameInstance::World,
            },
            frame_uncertainty(),
            ContactProtocol::new("wand tip touch", CalibrationRef::new("tip")),
            Vec::new(),
        )
        .expect_err("an observation with no evidence is not an observation");
        assert_eq!(err, ContactError::NoSamples);
    }

    #[test]
    fn an_unnamed_protocol_is_refused() {
        for (name, tip) in [
            ("", "tip"),
            (" \t", "tip"),
            ("wand tip touch", ""),
            ("wand", "  "),
        ] {
            let err = CalibratedContactSet::new(
                ProviderId::new(1),
                Timestamp::ORIGIN,
                FrameRef {
                    instance: FrameInstance::World,
                },
                frame_uncertainty(),
                ContactProtocol::new(name, CalibrationRef::new(tip)),
                vec![contact([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])],
            )
            .expect_err("unnamed provenance is not recorded provenance");
            assert_eq!(err, ContactError::UnnamedProtocol, "{name:?} / {tip:?}");
        }
    }

    /// The probe answers, restated where a reader of the test suite will look
    /// for them. Every assertion is a `const` block, so it is checked when
    /// this file is **compiled**: breaking the boundary does not produce a
    /// failing test, it produces a failing build.
    #[test]
    fn the_probe_separates_markers_from_contacts() {
        const {
            assert!(!MARKER_SAMPLE_IS_SURFACE_EVIDENCE);
            assert!(!MARKER_BATCH_IS_SURFACE_EVIDENCE);
            assert!(!PAYLOAD_IS_SURFACE_EVIDENCE);
            assert!(!OBSERVATION_IS_SURFACE_EVIDENCE);
            // The positive half: without it the four above would be satisfied
            // by a probe that always answered `false`.
            assert!(CALIBRATED_CONTACT_IS_SURFACE_EVIDENCE);
        }
    }

    /// A marker sample carries a position and a label and nothing that could
    /// stand in for a free-side normal. Pinned structurally: if a normal-like
    /// field ever appeared on the frozen currency, this destructuring would
    /// stop compiling and the boundary argument would have to be revisited.
    #[test]
    fn a_marker_sample_carries_no_orientation_at_all() {
        let m = MarkerSample {
            position: [1.0, 2.0, 3.0],
            label: Some(7),
        };
        let MarkerSample { position, label } = m;
        assert_eq!(position, [1.0, 2.0, 3.0]);
        assert_eq!(label, Some(7));
    }
}
