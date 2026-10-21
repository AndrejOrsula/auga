//! # The absence clause, published
//!
//! > Exact provider provenance that cannot be represented losslessly in
//! > float layers stays in the canonical session/API and **is documented as
//! > absent from the compatibility topic**.
//!
//! A doc comment in this repository is not visible to someone subscribed to
//! the topic, so [`dem_status`] carries the absence as a
//! [`KeyValue`] on each DEM status it builds. The caller must include that
//! status in the published array for a consumer to see it; sink statuses do
//! not carry this key
//! ([`PROVENANCE_ABSENCE_KEY`] / [`PROVENANCE_ABSENCE_NOTE`]). Two things
//! are named as absent:
//!
//! - **per-cell provider provenance** —
//!   [`NonEmptySourceMask`](auga_core::NonEmptySourceMask) is an 8-bit mask
//!   over [`ProviderId`](auga_core::ProviderId)s 0–7. Its current integer
//!   value fits exactly in `f32`, but this compatibility view has no layer
//!   that carries that mask and its provider semantics;
//! - **the reason a cell is unobserved** —
//!   [`UnobservedReason`](auga_core::UnobservedReason) is
//!   `#[non_exhaustive]`, so no fixed float code can be closed over it. The
//!   `state` layer says *that* there is no estimate, never *why*.
//!
//! Both remain in the canonical Rust/session API. The compatibility view
//! does not carry them and must not be read as carrying them.
//!
//! # Levels
//!
//! | Component | Level |
//! |---|---|
//! | sink, no reported loss | `OK` |
//! | sink, `dropped > 0` | `WARN` |
//! | sink, `encoding_failures > 0` or `transport_failures > 0` | `ERROR` |
//! | DEM, at least one current measurement | `OK` |
//! | DEM, measurements exist but every one is stale | `STALE` |
//! | DEM, no measurement at all | `OK` |
//!
//! The last row is deliberate. A DEM that measured nothing is not a fault —
//! a mocap-only session legitimately has no terrain — and reporting it as
//! `ERROR` would train a consumer to ignore the level. The counts and level
//! reflect what the sink observed and reported. A transport that silently
//! loses a sample can still report `OK` here; this status is not proof of
//! delivery or loss-free operation.
//!
//! `hardware_id` is empty on every status; these diagnostics contain no hardware identity.

use auga_core::Rate;

use super::grid_map::{CellState, DemCensus};
use super::msg::{
    DIAGNOSTIC_ERROR, DIAGNOSTIC_OK, DIAGNOSTIC_STALE, DIAGNOSTIC_WARN, DiagnosticArray,
    DiagnosticStatus, Header, KeyValue,
};
use super::sink::SinkStats;

/// Key that explains when exact per-cell provider provenance is unavailable.
pub const PROVENANCE_ABSENCE_KEY: &str = "absent_from_this_view";

/// Description published when exact per-cell provider provenance is unavailable.
pub const PROVENANCE_ABSENCE_NOTE: &str = "exact per-cell provider provenance (source bitmask) \
     and the reason a cell is unobserved are NOT represented in this compatibility view; they \
     stay in the canonical auga session/API only.";

/// The `KeyValue` key carrying the `state` layer's code legend.
pub const STATE_LEGEND_KEY: &str = "state_layer_codes";

/// The `state` layer legend, so the topic decodes itself.
pub const STATE_LEGEND: &str = "-1=not_extracted, 0=unobserved, 1=observed, 2=stale";

/// A `DiagnosticStatus` for one sink: its rate, and every counter it keeps.
///
/// Each published status includes the sink's drop count.
#[must_use]
pub fn sink_status(name: &str, stats: SinkStats, rate: Rate) -> DiagnosticStatus {
    let level = if stats.encoding_failures > 0 || stats.transport_failures > 0 {
        DIAGNOSTIC_ERROR
    } else if stats.dropped > 0 {
        DIAGNOSTIC_WARN
    } else {
        DIAGNOSTIC_OK
    };
    let message = format!(
        "{} emitted, {} dropped under backpressure, {} encoding failure(s), \
         {} transport failure(s), {} decimated by rate",
        stats.emitted,
        stats.dropped,
        stats.encoding_failures,
        stats.transport_failures,
        stats.skipped_by_rate
    );
    DiagnosticStatus {
        level,
        name: name.to_owned(),
        message,
        hardware_id: String::new(),
        values: vec![
            KeyValue::new("rate_hz", format!("{}", rate.hz())),
            KeyValue::new("offered", stats.offered.to_string()),
            KeyValue::new("emitted", stats.emitted.to_string()),
            KeyValue::new("dropped", stats.dropped.to_string()),
            KeyValue::new("encoding_failures", stats.encoding_failures.to_string()),
            KeyValue::new("transport_failures", stats.transport_failures.to_string()),
            KeyValue::new("skipped_by_rate", stats.skipped_by_rate.to_string()),
            KeyValue::new(
                "skipped_non_monotonic",
                stats.skipped_non_monotonic.to_string(),
            ),
            KeyValue::new(
                "accounting_closed",
                stats.accounts_for_every_offer().to_string(),
            ),
        ],
    }
}

/// Returns `None` if the census's observed-plus-stale count overflows.
#[must_use]
pub fn dem_status(name: &str, census: DemCensus) -> Option<DiagnosticStatus> {
    let measured = census.measured()?;
    let level = if measured > 0 && census.observed == 0 {
        DIAGNOSTIC_STALE
    } else {
        DIAGNOSTIC_OK
    };
    let message = format!(
        "{} cells: {} observed, {} stale, {} unobserved, {} never extracted",
        census.cells, census.observed, census.stale, census.unobserved, census.not_extracted
    );
    Some(DiagnosticStatus {
        level,
        name: name.to_owned(),
        message,
        hardware_id: String::new(),
        values: vec![
            KeyValue::new("cells", census.cells.to_string()),
            KeyValue::new(
                CellState::Observed.code().to_string() + ":observed",
                census.observed.to_string(),
            ),
            KeyValue::new(
                CellState::Stale.code().to_string() + ":stale",
                census.stale.to_string(),
            ),
            KeyValue::new(
                CellState::Unobserved.code().to_string() + ":unobserved",
                census.unobserved.to_string(),
            ),
            KeyValue::new(
                CellState::NotExtracted.code().to_string() + ":not_extracted",
                census.not_extracted.to_string(),
            ),
            KeyValue::new("outside_window", census.outside_window.to_string()),
            KeyValue::new("measured", measured.to_string()),
            KeyValue::new(STATE_LEGEND_KEY, STATE_LEGEND),
            KeyValue::new(PROVENANCE_ABSENCE_KEY, PROVENANCE_ABSENCE_NOTE),
        ],
    })
}

/// Assembles the health message.
#[must_use]
pub fn diagnostic_array(header: Header, status: Vec<DiagnosticStatus>) -> DiagnosticArray {
    DiagnosticArray { header, status }
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga_core::Rate;

    fn rate() -> Rate {
        Rate::from_hz(5.0).expect("positive")
    }

    #[test]
    fn a_drop_raises_the_level_and_appears_as_a_number() {
        let stats = SinkStats {
            offered: 10,
            emitted: 7,
            dropped: 3,
            ..SinkStats::default()
        };
        let s = sink_status("dem", stats, rate());
        assert_eq!(s.level, DIAGNOSTIC_WARN);
        let dropped = s
            .values
            .iter()
            .find(|kv| kv.key == "dropped")
            .expect("dropped is published");
        assert_eq!(dropped.value, "3");
        assert!(s.message.contains("3 dropped"));
        assert!(s.hardware_id.is_empty(), "no hardware identity is claimed");
    }

    #[test]
    fn a_clean_sink_is_ok_and_a_failing_one_is_error() {
        let clean = SinkStats {
            offered: 4,
            emitted: 4,
            ..SinkStats::default()
        };
        assert_eq!(sink_status("dem", clean, rate()).level, DIAGNOSTIC_OK);
        let encoding = SinkStats {
            offered: 4,
            emitted: 3,
            encoding_failures: 1,
            ..SinkStats::default()
        };
        let encoded = sink_status("dem", encoding, rate());
        assert_eq!(encoded.level, DIAGNOSTIC_ERROR);
        assert!(
            encoded
                .values
                .iter()
                .any(|kv| { kv.key == "encoding_failures" && kv.value == "1" })
        );
        let failing = SinkStats {
            offered: 4,
            emitted: 3,
            transport_failures: 1,
            ..SinkStats::default()
        };
        assert_eq!(sink_status("dem", failing, rate()).level, DIAGNOSTIC_ERROR);
    }

    #[test]
    fn the_absence_clause_and_the_legend_are_on_every_dem_status() {
        let s = dem_status("dem window", DemCensus::default()).unwrap();
        let note = s
            .values
            .iter()
            .find(|kv| kv.key == PROVENANCE_ABSENCE_KEY)
            .expect("the absence clause must be published");
        assert_eq!(note.value, PROVENANCE_ABSENCE_NOTE);
        assert!(note.value.contains("provenance"));
        assert!(note.value.contains("canonical auga session/API"));
        let legend = s
            .values
            .iter()
            .find(|kv| kv.key == STATE_LEGEND_KEY)
            .expect("the state legend must be published");
        assert_eq!(legend.value, STATE_LEGEND);
    }

    #[test]
    fn an_all_stale_dem_reports_stale_but_an_empty_one_does_not() {
        let all_stale = DemCensus {
            cells: 4,
            stale: 4,
            ..DemCensus::default()
        };
        assert_eq!(dem_status("d", all_stale).unwrap().level, DIAGNOSTIC_STALE);
        let nothing = DemCensus {
            cells: 4,
            unobserved: 4,
            ..DemCensus::default()
        };
        assert_eq!(
            dem_status("d", nothing).unwrap().level,
            DIAGNOSTIC_OK,
            "an honest empty DEM is not a fault"
        );
        let fresh = DemCensus {
            cells: 4,
            observed: 1,
            stale: 3,
            ..DemCensus::default()
        };
        assert_eq!(dem_status("d", fresh).unwrap().level, DIAGNOSTIC_OK);
    }

    #[test]
    fn an_overflowing_measured_count_is_propagated() {
        let census = DemCensus {
            observed: usize::MAX,
            stale: 1,
            ..DemCensus::default()
        };

        assert_eq!(census.measured(), None);
        assert_eq!(dem_status("d", census), None);
    }
}
