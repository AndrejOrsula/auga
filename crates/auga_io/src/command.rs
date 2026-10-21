//! This module is **sans-io**: it re-exposes the `natnet` command builders and
//! immutable validated [`Request`] values, and structures a Tier-1 write as
//! the canary-first + re-read obligation, but it owns no socket and transmits
//! nothing. The receive-only NatNet adapter enables `natnet`'s `net` feature
//! in `mocap::transport`; this command module remains send-free and never
//! invokes those write-capable socket APIs.
//!
//! # The gate, restated at the auga boundary
//!
//! - **Tier 2** (transmission type/interface/port, Live/Edit, recording,
//!   calibration, asset definition) is **refused by default**:
//!   [`SetProperty::plan`] returns [`CommandError::Tier2Refused`], and the
//!   authorized path is unconstructible without an explicit
//!   [`Tier2Grant`]. auga never mints a grant in-process.
//! - **Tier 1** (per-camera `Enabled` / `Video Mode`, streaming-pane asset
//!   toggles) is structured through [`Tier1Write`], which carries the
//!   canary-first + re-read obligation in its type.

pub use natnet::command::{
    CanaryStep, CommandError, CommandResponse, ProgressLog, ProgressPhase, ProgressRecord,
    PropertyValue, Request, SetProperty, Tier1Write, Tier2Grant, Tier2Property, Tier2Write,
    Verified, WriteTier, classify_property, connect_request, get_property, request_modeldef,
};

/// Structures a **Tier-1** per-camera `Enabled` write across `serials` as the
/// canary-first + re-read obligation. The camera streaming ids are
/// resolved by the caller from a decoded [`ModelDef`](natnet::ModelDef) — never
/// hard-coded.
///
/// # Errors
///
/// Returns [`CommandError::NoTargets`] if `serials` is empty,
/// [`CommandError::DuplicateTarget`] if a serial occurs more than once,
/// [`CommandError::InvalidComponent`] if a serial cannot be represented in
/// NatNet's command grammar, or [`CommandError::RequestTooLong`] if a planned
/// request exceeds NatNet's payload limit.
pub fn plan_camera_enable(serials: Vec<String>, enabled: bool) -> Result<Tier1Write, CommandError> {
    Tier1Write::camera_enabled(serials, enabled)
}

/// Structures a **Tier-1** per-camera `Video Mode` write across `serials`.
///
/// # Errors
///
/// Returns [`CommandError::NoTargets`] if `serials` is empty,
/// [`CommandError::DuplicateTarget`] if a serial occurs more than once,
/// [`CommandError::InvalidComponent`] if a serial cannot be represented in
/// NatNet's command grammar, or [`CommandError::RequestTooLong`] if a planned
/// request exceeds NatNet's payload limit.
pub fn plan_camera_video_mode(serials: Vec<String>, mode: i64) -> Result<Tier1Write, CommandError> {
    Tier1Write::camera_video_mode(serials, mode)
}

/// Attempts a property write through the ergonomic path — the auga-boundary
/// proof that a **Tier-2** (or unsanctioned) property is refused. Tier-1
/// properties yield the obligation-carrying [`Tier1Write`]; everything else is
/// [`CommandError::Tier2Refused`].
///
/// # Errors
///
/// Returns [`CommandError::Tier2Refused`] for a Tier-2 or unsanctioned
/// property. Tier-1 plans can also return [`CommandError::NoTargets`] if
/// `nodes` is empty, [`CommandError::DuplicateTarget`] if a node occurs more
/// than once, [`CommandError::InvalidComponent`] if the property, a node, or
/// the value cannot be represented in NatNet's command grammar, or
/// [`CommandError::RequestTooLong`] if a planned request exceeds NatNet's
/// payload limit.
pub fn plan_write(
    nodes: Vec<String>,
    property: &str,
    value: PropertyValue,
) -> Result<Tier1Write, CommandError> {
    SetProperty::plan(nodes, property, value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tier-2 refusal, at the auga boundary: transmission settings can interrupt
    /// Motive streaming, so these writes require an explicit grant.
    #[test]
    fn tier2_transmission_type_is_refused_at_auga_boundary() {
        let err = plan_write(
            vec![String::new()],
            "Transmission Type",
            PropertyValue::Int(1),
        )
        .unwrap_err();
        assert!(matches!(err, CommandError::Tier2Refused { .. }));
        // Unsanctioned properties are fail-closed too.
        assert!(matches!(
            plan_write(vec!["n".into()], "Frobnicate", PropertyValue::Int(0)),
            Err(CommandError::Tier2Refused { .. })
        ));
    }

    /// Tier-1 structuring: a camera-enable plan carries the canary in its
    /// type; the batch is only reachable after a verified re-read.
    #[test]
    fn tier1_camera_enable_is_structured_with_a_canary() {
        let plan = plan_camera_enable(vec!["camA".into(), "camB".into()], true).expect("targets");
        let step = plan.begin();
        assert!(step.is_canary());
        assert_eq!(step.target(), "camA");
        // A matching re-read unlocks exactly the remaining target.
        let reply = CommandResponse::value_datagram("1");
        let verified = step.verify(&reply).expect("match");
        let next = verified.next().expect("remaining target");
        assert_eq!(next.target(), "camB");
    }

    #[test]
    fn tier1_camera_video_mode_delegates_to_video_mode_plan() {
        let plan = plan_camera_video_mode(vec!["camA".into()], 2).expect("targets");
        assert_eq!(plan.property(), "Video Mode");
        assert_eq!(plan.value(), &PropertyValue::Int(2));
    }

    /// classify surfaces the same tiers auga would branch on.
    #[test]
    fn classify_is_available_at_boundary() {
        assert_eq!(classify_property("Enabled"), WriteTier::Tier1);
        assert_eq!(classify_property("Calibration"), WriteTier::Tier2);
    }
}
