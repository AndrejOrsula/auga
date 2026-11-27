//! The HTML file fetches nothing: styles, the SVG figures and a small script
//! (the time scrubber) are inline, and every string that came from the session
//! is escaped. The figures draw the selected body's path and tracking state.
//! They never draw terrain: a body path is not a terrain measurement,
//! and the ROS window is labelled terrain `Unobserved` when the session
//! carries no terrain-capable payload, and terrain `not evaluated` when it
//! carries image or depth payloads this report does not evaluate.

use std::fmt::Write as _;

use crate::unicode::{is_combining_mark, is_format_char};
use auga::config::DeploymentConfig;
use auga::{BodyTrack, FrameSample, ReplayVerdict, SessionInspection};
use auga_core::HealthState;
use auga_io::mocap::health::{MarkerCount, Residual, SourceMocapHealth, TrackingValidity};

/// Gap rows listed in the text report.
const TEXT_GAP_ROWS: usize = 20;
/// Gap rows listed in the HTML report.
const HTML_GAP_ROWS: usize = 200;
/// Most samples drawn per HTML series; every tracked/untracked boundary is
/// kept on top of this, so thinning never bridges a gap.
const HTML_SAMPLE_BUDGET: usize = 20_000;

/// The last recorded clock-model snapshot, or that none was recorded.
fn latest_clock(model: Option<&auga_core::ClockModel>) -> String {
    model.map_or_else(
        || "none recorded".to_owned(),
        |m| {
            format!(
                "offset {} s, drift {} ppm, confidence {}, updated at {} s",
                num(m.offset.as_secs_f64(), 6),
                num(m.drift_ppm, 3),
                num(m.confidence.get(), 3),
                num(m.updated.as_secs_f64(), 3)
            )
        },
    )
}

fn num(value: f64, decimals: usize) -> String {
    if value.is_finite() {
        format!("{value:.decimals$}")
    } else {
        "–".to_owned()
    }
}

/// Decimals that keep six time ticks over `span` seconds distinct.
fn tick_decimals(span: f64) -> usize {
    let step = span / 6.0;
    if !step.is_finite() || step <= 0.0 {
        return 3;
    }

    let mut decimals = 1;
    let mut scale = 10.0;
    while step * scale < 1.0 {
        decimals += 1;
        scale *= 10.0;
    }
    decimals
}

fn opt(value: Option<f64>, decimals: usize) -> String {
    value.map_or_else(|| "–".to_owned(), |v| num(v, decimals))
}

fn foreign_source_count(value: Option<u64>) -> String {
    value.map_or_else(|| "unknown".to_owned(), |count| count.to_string())
}

fn gap_summary(track: &BodyTrack, decimals: usize) -> String {
    format!(
        "maximum run {} frames; longest recovered duration {} s",
        track.longest_gap_frames,
        opt(track.longest_gap_secs, decimals)
    )
}

fn pct(value: Option<f64>) -> String {
    value.map_or_else(|| "–".to_owned(), |v| format!("{} %", num(v * 100.0, 1)))
}

/// `stamp` in seconds since the track origin (the first recorded pose
/// frame), the timeline every other time in the report uses.
fn relative_secs(stamp: auga_core::Timestamp, origin: Option<auga_core::Timestamp>) -> f64 {
    let origin = origin.map_or(0, |o| o.as_nanos());
    (i128::from(stamp.as_nanos()) - i128::from(origin)) as f64 * 1.0e-9
}

fn health_state(health: &SourceMocapHealth, origin: Option<auga_core::Timestamp>) -> String {
    match health.state {
        Some(state) => {
            let name = match state.state {
                HealthState::Ok => "Ok",
                HealthState::Degraded => "Degraded",
                HealthState::Down => "Down",
            };
            format!(
                "{name} (since t = {} s)",
                num(relative_secs(state.since, origin), 3)
            )
        }
        None => "no evidence".to_owned(),
    }
}

fn health_reasons(health: &SourceMocapHealth) -> String {
    let r = health.reasons;
    let names = [
        (r.no_evidence, "no evidence"),
        (r.frame_drops, "frame drops"),
        (r.late_frame, "late frame"),
        (r.out_of_order, "out of order"),
        (r.tracking_gap, "tracking gap"),
        (r.residual_spike, "residual spike"),
        (r.malformed_residual, "malformed residual"),
        (r.pose_evidence_stale, "pose evidence stale"),
        (r.marker_evidence_stale, "marker evidence stale"),
        (r.foreign_payload, "foreign payload"),
    ];
    let set: Vec<&str> = names
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, name)| *name)
        .collect();
    if set.is_empty() {
        "none (latest frame)".to_owned()
    } else {
        format!("{} (latest frame)", set.join(", "))
    }
}

fn residual(value: Residual) -> String {
    value
        .metres()
        .map_or_else(|| "–".to_owned(), |m| format!("{} mm", num(m * 1000.0, 2)))
}

fn marker_count(count: MarkerCount) -> String {
    match count {
        MarkerCount::NeverReported => "never reported".to_owned(),
        MarkerCount::Reported {
            latest, min, max, ..
        } => format!("latest {latest}, min {min}, max {max}"),
    }
}

fn validity(value: TrackingValidity) -> String {
    match value {
        TrackingValidity::Valid { .. } => "tracked at the last frame".to_owned(),
        TrackingValidity::Gap { frames, .. } => format!("lost for the last {frames} frames"),
    }
}

/// Whether the recorded source looks synthetic (loopback endpoint).
fn loopback(config: &DeploymentConfig) -> bool {
    config.identity.server_endpoint.starts_with("127.") || config.source.server.starts_with("127.")
}

// Text

/// The terminal report for `inspection` of the file named `name`.
pub fn render_text(inspection: &SessionInspection, name: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "auga inspect: {}", field(name));
    match &inspection.replay {
        ReplayVerdict::Accepted(d) => {
            let _ = writeln!(
                out,
                "  replay        ACCEPTED: poses={} exclusions={} health_records={} ros_records={} export_bytes={}",
                d.poses, d.exclusions, d.health_records, d.ros_records, d.export_bytes
            );
        }
        ReplayVerdict::Refused(reason) => {
            let _ = writeln!(out, "  replay        REFUSED: {}", field(reason));
        }
    }
    let _ = writeln!(out, "\nSession");
    let _ = writeln!(
        out,
        "  format        AUGASES v{}",
        inspection.format_version
    );
    let _ = writeln!(
        out,
        "  config hash   {} ({})",
        inspection.config_hash,
        if inspection.config_hash_matches {
            "matches the recorded config"
        } else {
            "DOES NOT MATCH the recorded config"
        }
    );
    match &inspection.stream_hash {
        Ok(hash) => {
            let _ = writeln!(out, "  stream hash   {hash}");
        }
        Err(error) => {
            let _ = writeln!(out, "  stream hash   unavailable: {}", field(error));
        }
    }
    let _ = writeln!(out, "  calibration   {}", inspection.calibration_hash);
    let e = inspection.events;
    let _ = writeln!(
        out,
        "  events        {} total: {} clock, {} pose frames, {} marker frames, {} image, {} depth, {} illumination, {} foreign source, {} other",
        e.total,
        e.clock,
        e.pose_observations,
        e.marker_observations,
        e.images,
        e.depth,
        e.illumination,
        foreign_source_count(e.foreign_source),
        e.other
    );
    let _ = writeln!(
        out,
        "  clock model   {}",
        latest_clock(inspection.latest_clock.as_ref())
    );

    match &inspection.config {
        Ok(config) => text_config(&mut out, config),
        Err(error) => {
            let _ = writeln!(out, "\nRecorded config does not parse: {}", field(error));
        }
    }
    if let Some(track) = &inspection.track {
        text_track(&mut out, track);
    }
    match &inspection.health {
        Some(Ok(health)) => text_health(
            &mut out,
            health,
            inspection.track.as_ref().and_then(|t| t.origin),
        ),
        Some(Err(error)) => {
            let _ = writeln!(out, "\nHealth fold refused the session: {}", field(error));
        }
        None => {}
    }
    let _ = writeln!(out, "\nTerrain");
    if inspection.terrain_payloads() == 0 {
        let _ = writeln!(
            out,
            "  0 terrain-capable payloads: no terrain was measured, so every map cell is Unobserved.\n  The body path above is where the body was, not where the ground is."
        );
    } else {
        let _ = writeln!(
            out,
            "  {} terrain-capable payloads (image/depth); this inspection does not evaluate them.",
            inspection.terrain_payloads()
        );
    }
    let _ = writeln!(
        out,
        "\nInspection is structural: the replay line at the top is the validation status."
    );
    out
}

fn text_config(out: &mut String, config: &DeploymentConfig) {
    let id = &config.identity;
    let source = &config.source;
    let _ = writeln!(out, "\nSource");
    let _ = writeln!(
        out,
        "  server        {} {}, NatNet {}, clock {} Hz{}",
        field(&id.application_name),
        field(&id.server_version),
        field(&id.protocol_version),
        id.high_res_clock_frequency,
        if loopback(config) {
            "  [loopback: synthetic, not Motive]"
        } else {
            ""
        }
    );
    let delivery = if source.delivery == "multicast" {
        format!(
            "multicast {}:{}",
            field(&source.multicast_group),
            source.data_port
        )
    } else {
        format!("{} data port {}", field(&source.delivery), source.data_port)
    };
    let _ = writeln!(
        out,
        "  endpoint      {} ({delivery}, interface {})",
        field(&id.server_endpoint),
        field(&source.interface)
    );
    let _ = writeln!(out, "  deployment    {}", field(&source.deployment));
    let _ = writeln!(out, "  modeldef      {}", field(&id.modeldef_digest));
    let _ = writeln!(out, "  nominal rate  {} Hz", num(source.nominal_rate_hz, 1));
    let _ = writeln!(
        out,
        "  clock         tier {}, basis {}, σ {} ms (first frame's report)",
        config.clock.observed_tier,
        field(&config.clock.observed_basis),
        num(config.clock.observed_sigma_secs * 1000.0, 3)
    );
    let _ = writeln!(
        out,
        "  hull          {} half extents [{}, {}, {}] m",
        field(&config.body.hull_label),
        num(config.hull.half_extents[0], 3),
        num(config.hull.half_extents[1], 3),
        num(config.hull.half_extents[2], 3)
    );
}

/// Caveats a reader of the track must see: truncated lists and frames whose
/// position could not be used.
fn track_notes(track: &BodyTrack) -> Vec<String> {
    let mut notes = Vec::new();
    if track.series_truncated {
        notes.push(format!(
            "the per-frame series (map, charts, scrubber) stops at {} frames{}; counts cover every frame",
            track.frames.len(),
            track
                .frames
                .last()
                .map_or_else(String::new, |f| format!(" (t = {} s)", num(f.t_secs, 2)))
        ));
    }
    if track.gaps_truncated {
        notes.push(format!(
            "{} of {} gaps are listed, exact up to t = {} s; the timeline does not draw later time",
            track.gaps.len(),
            track.gap_count,
            opt(track.gaps_listed_until_secs, 2)
        ));
    }
    if track.nonfinite_frames > 0 {
        notes.push(format!(
            "{} frames carried a non-finite position for the body; they count as untracked, and replay refuses such a session",
            track.nonfinite_frames
        ));
    }
    notes
}

fn text_track(out: &mut String, track: &BodyTrack) {
    let s = track.stats;
    let _ = writeln!(
        out,
        "\nBody {} (NatNet id {})",
        field(&track.body_name),
        track.body_id
    );
    let _ = writeln!(
        out,
        "  frames        {} over {} s (measured {} Hz; interval min/median/max {}/{}/{} ms)",
        track.pose_frames,
        opt(s.span_secs, 2),
        opt(s.measured_rate_hz, 2),
        opt(s.interval_min_secs.map(|v| v * 1000.0), 2),
        opt(s.interval_median_secs.map(|v| v * 1000.0), 2),
        opt(s.interval_max_secs.map(|v| v * 1000.0), 2),
    );
    let _ = writeln!(
        out,
        "  tracked       {} frames, {} of frames since first seen; {}",
        track.tracked_frames,
        pct(s.valid_fraction),
        track.first_seen_secs.map_or_else(
            || "never seen".to_owned(),
            |_| format!("first seen after {} frames", track.unseen_leading_frames)
        )
    );
    let _ = writeln!(
        out,
        "  gaps          {} runs, {} frames; {}",
        track.gap_count,
        track.gap_frames,
        gap_summary(track, 3)
    );
    let _ = writeln!(
        out,
        "  path          {} m measured; peak speed {} m/s (gaps add no distance)",
        num(s.path_length_m, 3),
        opt(s.peak_speed_m_s, 3)
    );
    if let (Some(min), Some(max)) = (s.bounds_min, s.bounds_max) {
        let _ = writeln!(
            out,
            "  bounds        x [{}, {}]  y [{}, {}]  z [{}, {}] m (World, Z-up)",
            num(min[0], 3),
            num(max[0], 3),
            num(min[1], 3),
            num(max[1], 3),
            num(min[2], 3),
            num(max[2], 3)
        );
    }
    for note in track_notes(track) {
        let _ = writeln!(out, "  note          {note}");
    }
    if !track.gaps.is_empty() {
        let _ = writeln!(
            out,
            "\nGaps (first {} of {})",
            track.gaps.len().min(TEXT_GAP_ROWS),
            track.gap_count
        );
        let _ = writeln!(
            out,
            "  {:>4}  {:>16}  {:>13}  {:>8}  {:>13}",
            "#", "last tracked s", "recovered s", "frames", "duration s"
        );
        for (index, gap) in track.gaps.iter().take(TEXT_GAP_ROWS).enumerate() {
            let _ = writeln!(
                out,
                "  {:>4}  {:>16}  {:>13}  {:>8}  {:>13}",
                index + 1,
                num(gap.last_tracked_secs, 3),
                opt(gap.recovered_secs, 3),
                gap.frames,
                gap.duration_secs()
                    .map_or_else(|| "not recovered".to_owned(), |d| num(d, 3))
            );
        }
    }
}

fn text_health(out: &mut String, health: &SourceMocapHealth, origin: Option<auga_core::Timestamp>) {
    let c = health.continuity;
    let _ = writeln!(
        out,
        "\nHealth (re-folded with the recorded policy, as replay does)"
    );
    let _ = writeln!(out, "  state         {}", health_state(health, origin));
    let _ = writeln!(out, "  reasons       {}", health_reasons(health));
    let _ = writeln!(
        out,
        "  continuity    {} frames, {} dropped (longest run {}), {} late, {} out of order, {} duplicate bodies, longest interval {} ms",
        c.frames,
        c.dropped,
        c.longest_drop_run,
        c.late_frames,
        c.out_of_order,
        c.duplicate_bodies,
        c.longest_interval
            .map_or_else(|| "–".to_owned(), |d| num(d.as_secs_f64() * 1000.0, 2))
    );
    for body in &health.bodies {
        let _ = writeln!(
            out,
            "  body {:<8} {}/{} valid ({}), {} gap frames, longest gap {}, residual {} (max {}), {} spikes; {}",
            body.body.get(),
            body.valid_frames,
            body.pose_frames,
            pct(body.valid_fraction()),
            body.gap_frames,
            body.longest_gap_frames,
            residual(body.residual),
            residual(body.max_residual),
            body.residual_spikes,
            validity(body.validity)
        );
    }
    let _ = writeln!(
        out,
        "  markers       {}",
        marker_count(health.markers.total)
    );
}

/// The rendered report `text` safe to write to a terminal: control and
/// format characters are rendered visibly, except the line feeds that
/// separate report lines. A combining mark at the start of the text or a
/// report line is also rendered visibly so it cannot attach to the label
/// before it. Session strings are already escaped by [`field`] as the report
/// interpolates them, line feeds included, so a crafted string cannot fake a
/// report line; this pass is the backstop for terminal controls.
pub fn terminal_safe(text: &str) -> String {
    let mut line_start = true;
    escape_unsafe(text, |c, first| {
        let leading_mark = (first || line_start) && is_combining_mark(c);
        line_start = c == '\n';
        (c != '\n' && unsafe_terminal_char(c)) || leading_mark
    })
}

/// A session or command-line string as one report field: every control and
/// format character, line feeds included, and a leading combining mark are
/// rendered visibly.
pub fn field(text: &str) -> String {
    escape_unsafe(text, |c, first| {
        unsafe_terminal_char(c) || (first && is_combining_mark(c))
    })
}

fn escape_unsafe(text: &str, mut unsafe_char: impl FnMut(char, bool) -> bool) -> String {
    let mut out = String::with_capacity(text.len());
    for (index, c) in text.chars().enumerate() {
        if unsafe_char(c, index == 0) {
            let _ = write!(out, "\\u{{{:04X}}}", u32::from(c));
        } else {
            out.push(c);
        }
    }
    out
}

fn unsafe_terminal_char(c: char) -> bool {
    c.is_control() || is_format_char(c)
}

// HTML

/// Escapes text for HTML element content and quoted attribute values,
/// including a leading combining mark.
pub fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (index, ch) in text.chars().enumerate() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other if unsafe_terminal_char(other) || (index == 0 && is_combining_mark(other)) => {
                let _ = write!(out, "\\u{{{:04X}}}", u32::from(other));
            }
            other => out.push(other),
        }
    }
    out
}

/// The frames drawn: every `stride`-th frame plus both sides of every
/// tracked/untracked boundary, so a thinned series never bridges a gap.
fn drawn_frames(frames: &[FrameSample]) -> Vec<&FrameSample> {
    let stride = frames.len().div_ceil(HTML_SAMPLE_BUDGET).max(1);
    let mut previous_tracked = None;
    let mut out: Vec<&FrameSample> = Vec::new();
    let mut iter = frames.iter().enumerate().peekable();
    while let Some((index, frame)) = iter.next() {
        let tracked = frame.position.is_some();
        let next_tracked = iter.peek().map(|(_, next)| next.position.is_some());
        let boundary =
            previous_tracked != Some(tracked) || next_tracked.is_some_and(|n| n != tracked);
        if index % stride == 0 || boundary || next_tracked.is_none() {
            out.push(frame);
        }
        previous_tracked = Some(tracked);
    }
    out
}

/// Maps `World` floor-plane metres into SVG pixels.
#[derive(Clone, Copy)]
struct View {
    x0: f64,
    y1: f64,
    scale: f64,
    pad: f64,
}

impl View {
    fn px(&self, x: f64) -> f64 {
        (x - self.x0) * self.scale + self.pad
    }
    fn py(&self, y: f64) -> f64 {
        (self.y1 - y) * self.scale + self.pad
    }
}

/// The terrain state the HTML labels claim: `Unobserved` only when the
/// session carries no terrain-capable payload; image or depth payloads exist
/// but are not evaluated here, so they are not called unobserved terrain.
fn terrain_label(inspection: &SessionInspection) -> &'static str {
    if inspection.terrain_payloads() == 0 {
        "terrain Unobserved"
    } else {
        "terrain not evaluated"
    }
}

fn top_view(inspection: &SessionInspection, frames: &[&FrameSample]) -> (String, Option<View>) {
    let window = inspection.config.as_ref().ok().map(|config| {
        let r = config.ros.resolution_m;
        let x0 = config.ros.window_x as f64 * r;
        let y0 = config.ros.window_y as f64 * r;
        (
            x0,
            y0,
            x0 + config.ros.size_x as f64 * r,
            y0 + config.ros.size_y as f64 * r,
        )
    });
    let bounds = inspection
        .track
        .as_ref()
        .and_then(|t| t.stats.bounds_min.zip(t.stats.bounds_max));
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    let mut include = |x: f64, y: f64| {
        if x.is_finite() && y.is_finite() {
            lo = [lo[0].min(x), lo[1].min(y)];
            hi = [hi[0].max(x), hi[1].max(y)];
        }
    };
    include(0.0, 0.0);
    if let Some((x0, y0, x1, y1)) = window {
        include(x0, y0);
        include(x1, y1);
    }
    if let Some((min, max)) = bounds {
        include(min[0], min[1]);
        include(max[0], max[1]);
    }
    let margin = 0.5;
    let (x0, y0, x1, y1) = (
        lo[0] - margin,
        lo[1] - margin,
        hi[0] + margin,
        hi[1] + margin,
    );
    let span_x = (x1 - x0).max(1.0);
    let span_y = (y1 - y0).max(1.0);
    let width = 760.0;
    let pad = 28.0;
    let scale = (width - 2.0 * pad) / span_x;
    let height = (span_y * scale + 2.0 * pad).min(900.0);
    let scale = scale.min((height - 2.0 * pad) / span_y);
    let view = View { x0, y1, scale, pad };
    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg id="top" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Top view of the body path">
<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="#3a4250" stroke-width="2"/></pattern>
<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="context-stroke"/></marker></defs>
<rect x="0" y="0" width="{w}" height="{h}" fill="#141821"/>"##,
        w = num(width, 1),
        h = num(height, 1)
    );
    if let Some((wx0, wy0, wx1, wy1)) = window {
        let _ = write!(
            svg,
            r##"<rect x="{}" y="{}" width="{}" height="{}" fill="url(#hatch)" stroke="#59657a" stroke-dasharray="6 4"/><text x="{}" y="{}" class="lbl">ROS map window · {}</text>"##,
            num(view.px(wx0), 1),
            num(view.py(wy1), 1),
            num((wx1 - wx0) * scale, 1),
            num((wy1 - wy0) * scale, 1),
            num(view.px(wx0) + 6.0, 1),
            num(view.py(wy1) + 16.0, 1),
            terrain_label(inspection)
        );
    }
    // A 1, 2 or 5 × 10^k m grid with at most about sixteen lines per axis.
    // Lines are counted by index, so a huge finite coordinate (where adding
    // the step no longer changes the value) cannot loop forever.
    let step = grid_step(span_x.max(span_y));
    for gx in grid_values(x0, x1, step) {
        let _ = write!(
            svg,
            r#"<line x1="{x}" y1="{}" x2="{x}" y2="{}" class="grid"/><text x="{x}" y="{}" class="tick" text-anchor="middle">{}</text>"#,
            num(pad, 1),
            num(height - pad, 1),
            num(height - pad + 14.0, 1),
            num(gx, 0),
            x = num(view.px(gx), 1)
        );
    }
    for gy in grid_values(y0, y1, step) {
        let _ = write!(
            svg,
            r#"<line x1="{}" y1="{y}" x2="{}" y2="{y}" class="grid"/><text x="{}" y="{y}" class="tick" text-anchor="end" dy="4">{}</text>"#,
            num(pad, 1),
            num(width - pad, 1),
            num(pad - 4.0, 1),
            num(gy, 0),
            y = num(view.py(gy), 1)
        );
    }
    // Origin axes, 1 m long.
    let (ox, oy) = (view.px(0.0), view.py(0.0));
    let _ = write!(
        svg,
        r##"<line x1="{ox}" y1="{oy}" x2="{}" y2="{oy}" stroke="#e57373" stroke-width="2" marker-end="url(#arrow)"/><line x1="{ox}" y1="{oy}" x2="{ox}" y2="{}" stroke="#81c784" stroke-width="2" marker-end="url(#arrow)"/><text x="{}" y="{}" class="lbl">x</text><text x="{}" y="{}" class="lbl">y</text>"##,
        num(view.px(1.0), 1),
        num(view.py(1.0), 1),
        num(view.px(1.0) + 4.0, 1),
        num(oy + 4.0, 1),
        num(ox + 4.0, 1),
        num(view.py(1.0) - 4.0, 1),
        ox = num(ox, 1),
        oy = num(oy, 1)
    );
    // Tracked runs and the unmeasured connectors across gaps.
    let mut run: Vec<String> = Vec::new();
    let mut last_tracked: Option<[f64; 3]> = None;
    let mut in_gap = false;
    let flush = |svg: &mut String, run: &mut Vec<String>| {
        if run.len() > 1 {
            let _ = write!(
                svg,
                r#"<polyline class="path" points="{}"/>"#,
                run.join(" ")
            );
        } else if let Some(point) = run.first() {
            let mut parts = point.split(',');
            if let (Some(x), Some(y)) = (parts.next(), parts.next()) {
                let _ = write!(
                    svg,
                    r##"<circle cx="{x}" cy="{y}" r="1.5" fill="#4fc3f7"/>"##
                );
            }
        }
        run.clear();
    };
    for frame in frames {
        match frame.position {
            Some(position @ [x, y, _]) => {
                if in_gap && let Some([lx, ly, _]) = last_tracked {
                    let _ = write!(
                        svg,
                        r#"<line class="gap" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
                        num(view.px(lx), 1),
                        num(view.py(ly), 1),
                        num(view.px(x), 1),
                        num(view.py(y), 1)
                    );
                }
                in_gap = false;
                run.push(format!("{},{}", num(view.px(x), 1), num(view.py(y), 1)));
                last_tracked = Some(position);
            }
            None => {
                flush(&mut svg, &mut run);
                in_gap = last_tracked.is_some();
            }
        }
    }
    flush(&mut svg, &mut run);
    let first = frames.iter().find_map(|f| f.position);
    let last = frames.iter().rev().find_map(|f| f.position);
    if let Some([x, y, _]) = first {
        let _ = write!(
            svg,
            r##"<circle cx="{}" cy="{}" r="6" fill="#66bb6a" stroke="#0b0e14" stroke-width="2"><title>start</title></circle>"##,
            num(view.px(x), 1),
            num(view.py(y), 1)
        );
    }
    if let Some([x, y, _]) = last {
        let _ = write!(
            svg,
            r##"<rect x="{}" y="{}" width="10" height="10" fill="#ef5350" stroke="#0b0e14" stroke-width="2"><title>end</title></rect>"##,
            num(view.px(x) - 5.0, 1),
            num(view.py(y) - 5.0, 1)
        );
    }
    let _ = write!(
        svg,
        r##"<circle id="cursor" cx="-20" cy="-20" r="7" fill="none" stroke="#ffd54f" stroke-width="3"/></svg>"##
    );
    (svg, Some(view))
}

/// Upper bound on grid lines per axis of the top view.
const MAX_GRID_LINES: u32 = 64;

/// The smallest 1, 2 or 5 × 10^k metre step (at least 1 m) that keeps
/// `span` metres to about sixteen grid lines.
fn grid_step(span: f64) -> f64 {
    let target = span / 16.0;
    if !(target.is_finite() && target > 1.0) {
        return if target.is_finite() { 1.0 } else { f64::MAX };
    }
    let magnitude = 10_f64.powf(target.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * magnitude)
        .find(|step| *step >= target)
        .unwrap_or(10.0 * magnitude)
}

/// Grid positions in `[lo, hi]` at multiples of `step`, at most
/// `MAX_GRID_LINES + 1` of them.
fn grid_values(lo: f64, hi: f64, step: f64) -> impl Iterator<Item = f64> {
    let start = (lo / step).ceil() * step;
    (0..=MAX_GRID_LINES)
        .map(move |i| start + f64::from(i) * step)
        .take_while(move |g| *g <= hi)
}

/// The tracked / lost / not-yet-seen timeline, from the exact gap list. When
/// the gap list is truncated, time after the first unlisted gap is drawn as
/// not listed, never as tracked.
fn timeline(track: &BodyTrack) -> String {
    let span = track.stats.span_secs.unwrap_or(0.0).max(1e-9);
    let (w, h, pad) = (760.0, 54.0, 28.0);
    let x = |t: f64| pad + (t / span).clamp(0.0, 1.0) * (w - 2.0 * pad);
    let mut svg = format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Tracking timeline"><rect x="0" y="0" width="{w}" height="{h}" fill="#141821"/>"##
    );
    match track.first_seen_secs {
        Some(start) => {
            let listed_end = track.gaps_listed_until_secs.unwrap_or(span).min(span);
            if start > 0.0 {
                let _ = write!(
                    svg,
                    r##"<rect x="{}" y="10" width="{}" height="22" fill="#5c6370"><title>not yet seen</title></rect>"##,
                    num(x(0.0), 1),
                    num(x(start) - x(0.0), 1)
                );
            }
            let _ = write!(
                svg,
                r##"<rect x="{}" y="10" width="{}" height="22" fill="#2e7d32"><title>tracked</title></rect>"##,
                num(x(start), 1),
                num((x(listed_end) - x(start)).max(0.0), 1)
            );
            if listed_end < span {
                let _ = write!(
                    svg,
                    r##"<rect x="{}" y="10" width="{}" height="22" fill="#3a4250"><title>after {} s: beyond the {} listed gaps, not drawn</title></rect>"##,
                    num(x(listed_end), 1),
                    num(x(span) - x(listed_end), 1),
                    num(listed_end, 2),
                    track.gaps.len()
                );
            }
            for gap in &track.gaps {
                let end = gap.recovered_secs.unwrap_or(span);
                let _ = write!(
                    svg,
                    r##"<rect x="{}" y="10" width="{}" height="22" fill="#e53935"><title>lost {} frames at {} s</title></rect>"##,
                    num(x(gap.last_tracked_secs), 1),
                    num((x(end) - x(gap.last_tracked_secs)).max(1.0), 1),
                    gap.frames,
                    num(gap.last_tracked_secs, 2)
                );
            }
        }
        None => {
            let _ = write!(
                svg,
                r##"<rect x="{}" y="10" width="{}" height="22" fill="#5c6370"><title>never seen</title></rect>"##,
                num(pad, 1),
                num(w - 2.0 * pad, 1)
            );
        }
    }
    let ticks = 6;
    for i in 0..=ticks {
        let t = span * i as f64 / ticks as f64;
        let _ = write!(
            svg,
            r#"<text x="{}" y="48" class="tick" text-anchor="middle">{} s</text>"#,
            num(x(t), 1),
            num(t, tick_decimals(span))
        );
    }
    svg.push_str(r##"<line id="tcursor" x1="-10" y1="6" x2="-10" y2="36" stroke="#ffd54f" stroke-width="2"/></svg>"##);
    svg
}

/// A line chart of `value(frame)` over time, broken wherever a frame has no
/// value.
fn series_chart(
    frames: &[&FrameSample],
    span: f64,
    label: &str,
    unit: &str,
    values: &[Option<f64>],
) -> String {
    let (w, h, pad) = (1100.0, 170.0, 44.0);
    let finite: Vec<f64> = values
        .iter()
        .flatten()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let (lo, hi) = finite
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        });
    let (lo, hi) = if lo.is_finite() && hi.is_finite() {
        if (hi - lo).abs() < 1e-9 {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        }
    } else {
        (0.0, 1.0)
    };
    let span = span.max(1e-9);
    let x = |t: f64| pad + (t / span).clamp(0.0, 1.0) * (w - 2.0 * pad);
    let y = |v: f64| h - pad - (v - lo) / (hi - lo) * (h - 2.0 * pad - 10.0);
    let mut svg = format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{label} over time"><rect x="0" y="0" width="{w}" height="{h}" fill="#141821"/><text x="{pad}" y="16" class="lbl">{label} ({unit})</text>"##
    );
    for value in [hi, (hi + lo) / 2.0, lo] {
        let _ = write!(
            svg,
            r#"<line x1="{pad}" y1="{yy}" x2="{}" y2="{yy}" class="grid"/><text x="{}" y="{yy}" class="tick" text-anchor="end" dy="3">{}</text>"#,
            num(w - pad, 1),
            num(pad - 4.0, 1),
            num(value, 2),
            yy = num(y(value), 1)
        );
    }
    for i in 0..=6 {
        let t = span * f64::from(i) / 6.0;
        let _ = write!(
            svg,
            r#"<text x="{}" y="{}" class="tick" text-anchor="middle">{} s</text>"#,
            num(x(t), 1),
            num(h - pad + 16.0, 1),
            num(t, tick_decimals(span))
        );
    }
    let mut run: Vec<String> = Vec::new();
    let flush = |svg: &mut String, run: &mut Vec<String>| {
        if run.len() > 1 {
            let _ = write!(
                svg,
                r#"<polyline class="series" points="{}"/>"#,
                run.join(" ")
            );
        }
        run.clear();
    };
    for (frame, value) in frames.iter().zip(values) {
        match value {
            Some(v) if v.is_finite() => {
                run.push(format!("{},{}", num(x(frame.t_secs), 1), num(y(*v), 1)));
            }
            _ => flush(&mut svg, &mut run),
        }
    }
    flush(&mut svg, &mut run);
    svg.push_str("</svg>");
    svg
}

fn tile(label: &str, value: &str, class: &str) -> String {
    format!(
        r#"<div class="tile {class}"><div class="v">{}</div><div class="k">{}</div></div>"#,
        esc(value),
        esc(label)
    )
}

fn row(key: &str, value: &str) -> String {
    format!("<tr><th>{}</th><td>{}</td></tr>", esc(key), esc(value))
}

/// The self-contained HTML report for `inspection` of the file named `name`.
#[allow(clippy::too_many_lines)]
pub fn render_html(inspection: &SessionInspection, name: &str) -> String {
    let drawn: Vec<&FrameSample> = inspection
        .track
        .as_ref()
        .map(|track| drawn_frames(&track.frames))
        .unwrap_or_default();
    let (accepted, verdict) = match &inspection.replay {
        ReplayVerdict::Accepted(_) => (true, "replay ACCEPTED".to_owned()),
        ReplayVerdict::Refused(reason) => (false, format!("replay REFUSED: {reason}")),
    };
    let synthetic = inspection.config.as_ref().is_ok_and(loopback);
    let title = inspection.track.as_ref().map_or_else(
        || "unknown body".to_owned(),
        |t| format!("{} · NatNet id {}", t.body_name, t.body_id),
    );

    let mut html = String::new();
    let _ = write!(
        html,
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>auga · {}</title>
<style>
:root {{ color-scheme: dark; }}
body {{ margin: 0; background: #0b0e14; color: #d7dce5; font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }} h2 {{ font-size: 15px; margin: 0 0 10px; color: #9aa4b5; text-transform: uppercase; letter-spacing: .06em; }}
.sub {{ color: #8b95a7; margin-bottom: 18px; word-break: break-all; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 600; margin-right: 8px; }}
.ok {{ background: #1b5e20; color: #c8e6c9; }} .bad {{ background: #7f1d1d; color: #fecaca; }} .warn {{ background: #5d4a00; color: #ffe8a3; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(128px, 1fr)); gap: 10px; margin: 18px 0; }}
.tile {{ background: #151a24; border: 1px solid #222a38; border-radius: 10px; padding: 12px 14px; }}
.tile .v {{ font-size: 20px; font-weight: 650; }} .tile .k {{ color: #8b95a7; font-size: 12px; }}
.tile.good .v {{ color: #81c784; }} .tile.alert .v {{ color: #ef9a9a; }}
.card {{ background: #11151d; border: 1px solid #222a38; border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }} @media (max-width: 900px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }} th, td {{ text-align: left; padding: 5px 8px; border-bottom: 1px solid #1d2430; vertical-align: top; }}
th {{ color: #8b95a7; font-weight: 500; width: 34%; }} td {{ word-break: break-all; font-variant-numeric: tabular-nums; }}
table.gaps th {{ width: auto; }}
svg text.lbl {{ fill: #aab3c2; font-size: 12px; }} svg text.tick {{ fill: #6f7a8c; font-size: 10px; }}
svg .grid {{ stroke: #222a38; stroke-width: 1; }} svg .path {{ fill: none; stroke: #4fc3f7; stroke-width: 2; stroke-linejoin: round; }}
svg .gap {{ stroke: #ffb74d; stroke-width: 1.5; stroke-dasharray: 4 4; }} svg .series {{ fill: none; stroke: #4fc3f7; stroke-width: 1.5; }}
.legend span {{ margin-right: 14px; color: #aab3c2; font-size: 12px; }} .sw {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; vertical-align: -1px; margin-right: 5px; }}
.scrub {{ display: flex; gap: 12px; align-items: center; margin-top: 8px; }} .scrub input {{ flex: 1; min-width: 0; }} #readout {{ font-variant-numeric: tabular-nums; min-width: 0; color: #ffd54f; }}
@media (max-width: 600px) {{ .scrub {{ align-items: stretch; flex-direction: column; }} .scrub input {{ box-sizing: border-box; flex: none; width: 100%; }} }}
.note {{ color: #8b95a7; font-size: 12.5px; }} .warn-card {{ border-color: #8d6e1f; color: #ffd54f; }} code {{ color: #c3e88d; }}
</style></head><body><main>
<h1>{}</h1>
<div class="sub">{}</div>
<div><span class="badge {}">{}</span>{}<span class="badge warn">{}</span></div>
"#,
        esc(&title),
        esc(&title),
        esc(name),
        if accepted { "ok" } else { "bad" },
        esc(&verdict),
        if synthetic {
            r#"<span class="badge warn">synthetic loopback source — not Motive</span>"#
        } else {
            ""
        },
        terrain_label(inspection)
    );

    // Tiles.
    html.push_str(r#"<div class="tiles">"#);
    if let Some(track) = &inspection.track {
        let s = track.stats;
        html.push_str(&tile("duration", &format!("{} s", opt(s.span_secs, 1)), ""));
        html.push_str(&tile("pose frames", &track.pose_frames.to_string(), ""));
        let good = s.valid_fraction.is_some_and(|v| v >= 0.95);
        html.push_str(&tile(
            "tracked since first seen",
            &pct(s.valid_fraction),
            if good { "good" } else { "alert" },
        ));
        html.push_str(&tile(
            &format!("tracking gaps · {}", gap_summary(track, 2)),
            &track.gap_count.to_string(),
            if track.gap_count == 0 { "good" } else { "" },
        ));
        html.push_str(&tile(
            "measured rate",
            &format!("{} Hz", opt(s.measured_rate_hz, 1)),
            "",
        ));
        html.push_str(&tile(
            "path measured",
            &format!("{} m", num(s.path_length_m, 2)),
            "",
        ));
        html.push_str(&tile(
            "peak speed",
            &format!("{} m/s", opt(s.peak_speed_m_s, 2)),
            "",
        ));
    }
    html.push_str(&tile(
        "terrain payloads",
        &inspection.terrain_payloads().to_string(),
        "",
    ));
    html.push_str("</div>");
    if let Some(track) = &inspection.track {
        let notes = track_notes(track);
        if !notes.is_empty() {
            html.push_str(r#"<div class="card warn-card"><h2>Caveats</h2><ul>"#);
            for note in notes {
                let _ = write!(html, "<li>{}</li>", esc(&note));
            }
            html.push_str("</ul></div>");
        }
    }

    // Top view + scrubber.
    let (top, view) = top_view(inspection, &drawn);
    let _ = write!(
        html,
        r#"<div class="card"><h2>Top view — World X–Y (Z-up), metres</h2>{top}
<div class="legend"><span><i class="sw" style="background:#4fc3f7"></i>tracked path</span><span><i class="sw" style="background:#ffb74d"></i>gap (not measured, straight connector)</span><span><i class="sw" style="background:#66bb6a"></i>start</span><span><i class="sw" style="background:#ef5350"></i>end</span><span><i class="sw" style="background:repeating-linear-gradient(45deg,#3a4250 0 2px,#141821 2px 6px);border:1px dashed #59657a"></i>ROS window, {}</span></div>
<div class="scrub"><input id="scrub" type="range" min="0" max="{}" value="0" aria-label="time"><span id="readout">drag to scrub through the take</span></div></div>"#,
        terrain_label(inspection),
        drawn.len().saturating_sub(1)
    );

    if let Some(track) = &inspection.track {
        let span = track.stats.span_secs.unwrap_or(0.0);
        let z: Vec<Option<f64>> = drawn
            .iter()
            .map(|f| f.position.map(|[_, _, z]| z))
            .collect();
        let speed = drawn_speeds(&drawn);
        let _ = write!(
            html,
            r#"<div class="card"><h2>Tracking timeline</h2>{}
<div class="legend"><span><i class="sw" style="background:#2e7d32"></i>tracked</span><span><i class="sw" style="background:#e53935"></i>lost (gap)</span><span><i class="sw" style="background:#5c6370"></i>not yet seen</span><span><i class="sw" style="background:#3a4250"></i>beyond the listed gaps</span></div></div>
<div class="card"><h2>Height</h2>{}</div><div class="card"><h2>Speed</h2>{}</div>"#,
            timeline(track),
            series_chart(&drawn, span, "height z", "m", &z),
            series_chart(&drawn, span, "speed between drawn samples", "m/s", &speed),
        );
    }

    // Tables.
    html.push_str(r#"<div class="grid2"><div class="card"><h2>Identity</h2><table>"#);
    html.push_str(&row("file", name));
    html.push_str(&row(
        "format",
        &format!("AUGASES v{}", inspection.format_version),
    ));
    html.push_str(&row(
        "config hash",
        &format!(
            "{} ({})",
            inspection.config_hash,
            if inspection.config_hash_matches {
                "matches recorded config"
            } else {
                "DOES NOT MATCH recorded config"
            }
        ),
    ));
    html.push_str(&row(
        "stream hash",
        &inspection
            .stream_hash
            .clone()
            .unwrap_or_else(|e| format!("unavailable: {e}")),
    ));
    html.push_str(&row("calibration hash", &inspection.calibration_hash));
    match &inspection.config {
        Ok(config) => {
            let id = &config.identity;
            html.push_str(&row(
                "server",
                &format!(
                    "{} {} · NatNet {} · clock {} Hz",
                    id.application_name,
                    id.server_version,
                    id.protocol_version,
                    id.high_res_clock_frequency
                ),
            ));
            html.push_str(&row("endpoint", &id.server_endpoint));
            html.push_str(&row(
                "delivery",
                &format!(
                    "{} {}:{} via {}",
                    config.source.delivery,
                    config.source.multicast_group,
                    config.source.data_port,
                    config.source.interface
                ),
            ));
            html.push_str(&row("deployment", &config.source.deployment));
            html.push_str(&row("MODELDEF digest", &id.modeldef_digest));
            html.push_str(&row(
                "nominal rate",
                &format!("{} Hz", num(config.source.nominal_rate_hz, 1)),
            ));
            html.push_str(&row(
                "clock evidence",
                &format!(
                    "tier {} · {} · σ {} ms (first frame's report)",
                    config.clock.observed_tier,
                    config.clock.observed_basis,
                    num(config.clock.observed_sigma_secs * 1000.0, 3)
                ),
            ));
            html.push_str(&row(
                "hull",
                &format!(
                    "{} · half extents [{}, {}, {}] m",
                    config.body.hull_label,
                    num(config.hull.half_extents[0], 3),
                    num(config.hull.half_extents[1], 3),
                    num(config.hull.half_extents[2], 3)
                ),
            ));
        }
        Err(error) => html.push_str(&row("recorded config", &format!("does not parse: {error}"))),
    }
    let e = inspection.events;
    html.push_str(&row(
        "events",
        &format!(
            "{} total · {} clock · {} pose · {} marker · {} image · {} depth · {} illumination · {} foreign · {} other",
            e.total, e.clock, e.pose_observations, e.marker_observations, e.images, e.depth, e.illumination, foreign_source_count(e.foreign_source), e.other
        ),
    ));
    html.push_str(&row(
        "latest clock model",
        &latest_clock(inspection.latest_clock.as_ref()),
    ));
    html.push_str("</table></div>");

    html.push_str(r#"<div class="card"><h2>Health (re-folded as replay does)</h2><table>"#);
    match &inspection.health {
        Some(Ok(health)) => {
            let c = health.continuity;
            html.push_str(&row(
                "state",
                &health_state(health, inspection.track.as_ref().and_then(|t| t.origin)),
            ));
            html.push_str(&row("reasons", &health_reasons(health)));
            html.push_str(&row(
                "continuity",
                &format!(
                    "{} frames · {} dropped (longest run {}) · {} late · {} out of order · {} duplicate bodies",
                    c.frames, c.dropped, c.longest_drop_run, c.late_frames, c.out_of_order, c.duplicate_bodies
                ),
            ));
            html.push_str(&row(
                "longest interval",
                &c.longest_interval.map_or_else(
                    || "–".to_owned(),
                    |d| format!("{} ms", num(d.as_secs_f64() * 1000.0, 2)),
                ),
            ));
            for body in &health.bodies {
                html.push_str(&row(
                    &format!("body {}", body.body.get()),
                    &format!(
                        "{}/{} valid ({}) · {} gap frames · longest gap {} · residual {} (max {}) · {} spikes · {}",
                        body.valid_frames,
                        body.pose_frames,
                        pct(body.valid_fraction()),
                        body.gap_frames,
                        body.longest_gap_frames,
                        residual(body.residual),
                        residual(body.max_residual),
                        body.residual_spikes,
                        validity(body.validity)
                    ),
                ));
            }
            html.push_str(&row("markers", &marker_count(health.markers.total)));
        }
        Some(Err(error)) => html.push_str(&row("fold", &format!("refused: {error}"))),
        None => html.push_str(&row("fold", "not run: the recorded config does not parse")),
    }
    html.push_str("</table>");
    if let ReplayVerdict::Accepted(d) = &inspection.replay {
        html.push_str(r#"<h2 style="margin-top:16px">Replay products</h2><table>"#);
        html.push_str(&row(
            "families",
            &format!(
                "{} poses · {} exclusions · {} health · {} ROS · {} bytes",
                d.poses, d.exclusions, d.health_records, d.ros_records, d.export_bytes
            ),
        ));
        html.push_str(&row("pose hash", &d.pose_hash));
        html.push_str(&row("exclusion hash", &d.exclusion_hash));
        html.push_str(&row("health hash", &d.health_hash));
        html.push_str(&row("ROS hash", &d.ros_hash));
        html.push_str("</table>");
    }
    html.push_str("</div></div>");

    if let Some(track) = inspection.track.as_ref().filter(|t| !t.gaps.is_empty()) {
        let _ = write!(
            html,
            r#"<div class="card"><h2>Tracking gaps ({} shown of {})</h2><table class="gaps"><tr><th>#</th><th>last tracked (s)</th><th>recovered (s)</th><th>frames</th><th>duration (s)</th></tr>"#,
            track.gaps.len().min(HTML_GAP_ROWS),
            track.gap_count
        );
        for (index, gap) in track.gaps.iter().take(HTML_GAP_ROWS).enumerate() {
            let _ = write!(
                html,
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                index + 1,
                num(gap.last_tracked_secs, 3),
                opt(gap.recovered_secs, 3),
                gap.frames,
                gap.duration_secs()
                    .map_or_else(|| "not recovered".to_owned(), |d| num(d, 3))
            );
        }
        html.push_str("</table></div>");
    }

    let terrain = if inspection.terrain_payloads() == 0 {
        "This session carries no image or depth payload, so no terrain was measured and every map cell is <b>Unobserved</b>. The path above is where the tracked body was, not where the ground is."
    } else {
        "This session carries image or depth payloads; this report does not evaluate them as terrain."
    };
    let _ = write!(
        html,
        r#"<div class="card note"><p>{terrain}</p><p>Inspection is structural. The replay badge at the top is the validation status: only an accepted replay means <code>auga replay</code> accepts this session. Times are seconds since the first recorded pose frame on the corrected session timeline.</p></div>"#
    );

    // Scrubber data: numbers only, so no session string reaches the script.
    let mut data = String::from("const D={t:[");
    let join = |values: Vec<String>| values.join(",");
    data.push_str(&join(drawn.iter().map(|f| num(f.t_secs, 3)).collect()));
    data.push_str("],x:[");
    data.push_str(&join(
        drawn
            .iter()
            .map(|f| f.position.map_or("null".to_owned(), |[x, _, _]| num(x, 4)))
            .collect(),
    ));
    data.push_str("],y:[");
    data.push_str(&join(
        drawn
            .iter()
            .map(|f| f.position.map_or("null".to_owned(), |[_, y, _]| num(y, 4)))
            .collect(),
    ));
    data.push_str("],z:[");
    data.push_str(&join(
        drawn
            .iter()
            .map(|f| f.position.map_or("null".to_owned(), |[_, _, z]| num(z, 4)))
            .collect(),
    ));
    let span = inspection
        .track
        .as_ref()
        .and_then(|t| t.stats.span_secs)
        .unwrap_or(0.0);
    let _ = write!(data, "],span:{}}};", num(span.max(1e-9), 6));
    let view = view.map_or_else(
        || "const V=null;".to_owned(),
        |v| {
            format!(
                "const V={{x0:{},y1:{},s:{},p:{}}};",
                num(v.x0, 6),
                num(v.y1, 6),
                num(v.scale, 6),
                num(v.pad, 6)
            )
        },
    );
    let _ = write!(
        html,
        r"<script>{data}{view}
(function(){{const s=document.getElementById('scrub'),r=document.getElementById('readout'),c=document.getElementById('cursor'),tc=document.getElementById('tcursor');
function f(v){{return v===null?'–':v.toFixed(3)}}
function u(){{const i=+s.value;if(i>=D.t.length)return;const t=D.t[i],x=D.x[i],y=D.y[i],z=D.z[i];
if(V&&x!==null){{c.setAttribute('cx',(x-V.x0)*V.s+V.p);c.setAttribute('cy',(V.y1-y)*V.s+V.p);c.setAttribute('stroke','#ffd54f')}}else{{c.setAttribute('stroke','#ef5350')}}
if(tc){{const X=28+Math.min(Math.max(t/D.span,0),1)*(760-56);tc.setAttribute('x1',X);tc.setAttribute('x2',X)}}
r.textContent='t = '+t.toFixed(2)+' s   '+(x===null?'LOST':'x '+f(x)+'  y '+f(y)+'  z '+f(z)+' m')}}
s.addEventListener('input',u);if(D.t.length)u();}})();</script>
</main></body></html>
"
    );
    html
}

/// Speed between consecutive drawn samples when both are tracked.
fn drawn_speeds(frames: &[&FrameSample]) -> Vec<Option<f64>> {
    let mut out = Vec::with_capacity(frames.len());
    let mut previous: Option<&FrameSample> = None;
    for frame in frames {
        let speed = match (
            previous.and_then(|p| p.position.map(|pos| (p.t_secs, pos))),
            frame.position,
        ) {
            (Some((t0, [x0, y0, z0])), Some([x1, y1, z1])) if frame.t_secs > t0 => {
                let d = (x1 - x0).hypot(y1 - y0).hypot(z1 - z0);
                Some(d / (frame.t_secs - t0))
            }
            _ => None,
        };
        out.push(speed);
        previous = Some(frame);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use auga::inspect::{TrackGap, TrackStats};

    #[test]
    fn terminal_text_keeps_line_feeds_and_drops_escapes() {
        assert_eq!(
            terminal_safe("body \u{1b}[2Jx\r\t\u{9b}2J\nnext\n"),
            "body \\u{001B}[2Jx\\u{000D}\\u{0009}\\u{009B}2J\nnext\n"
        );
        assert_eq!(terminal_safe("x\u{202E}y"), "x\\u{202E}y");
        assert_eq!(
            field("body \u{1b}[2J\nnext\u{202E}"),
            "body \\u{001B}[2J\\u{000A}next\\u{202E}"
        );
    }

    #[test]
    fn field_escapes_only_a_leading_combining_mark() {
        assert_eq!(field("\u{0301}name"), "\\u{0301}name");
        assert_eq!(field("a\u{0338}b"), "a\u{0338}b");
        assert_eq!(field("\u{0338}\u{20DD}"), "\\u{0338}\u{20DD}");
    }

    #[test]
    fn terminal_text_escapes_marks_at_line_starts_only() {
        assert_eq!(
            terminal_safe("\u{0301}start\n\u{0338}next\nmid\u{20DD}line"),
            "\\u{0301}start\n\\u{0338}next\nmid\u{20DD}line"
        );
    }

    #[test]
    fn foreign_source_count_renders_unknown_or_preserves_known_number() {
        let make_inspection = |foreign_source| SessionInspection {
            format_version: 1,
            config_hash: String::new(),
            config_hash_matches: true,
            calibration_hash: String::new(),
            stream_hash: Ok(String::new()),
            config: Err("invalid config".to_owned()),
            events: auga::EventCounts {
                foreign_source,
                ..auga::EventCounts::default()
            },
            latest_clock: None,
            track: None,
            health: None,
            replay: ReplayVerdict::Refused("invalid config".to_owned()),
        };

        let unknown = make_inspection(None);
        let text = render_text(&unknown, "fixture");
        assert!(text.contains("unknown foreign source"), "{text}");
        let html = render_html(&unknown, "fixture");
        assert!(html.contains("unknown foreign"), "{html}");

        let known = make_inspection(Some(0));
        let text = render_text(&known, "fixture");
        assert!(
            text.lines().any(|line| line
                == "  events        0 total: 0 clock, 0 pose frames, 0 marker frames, 0 image, 0 depth, 0 illumination, 0 foreign source, 0 other"),
            "{text}"
        );
        let html = render_html(&known, "fixture");
        assert!(
            html.contains("<tr><th>events</th><td>0 total · 0 clock · 0 pose · 0 marker · 0 image · 0 depth · 0 illumination · 0 foreign · 0 other</td></tr>"),
            "{html}"
        );
    }

    #[test]
    fn terrain_is_called_unobserved_only_without_terrain_payloads() {
        let make_inspection = |images| SessionInspection {
            format_version: 1,
            config_hash: String::new(),
            config_hash_matches: true,
            calibration_hash: String::new(),
            stream_hash: Ok(String::new()),
            config: Err("invalid config".to_owned()),
            events: auga::EventCounts {
                images,
                ..auga::EventCounts::default()
            },
            latest_clock: None,
            track: None,
            health: None,
            replay: ReplayVerdict::Refused("invalid config".to_owned()),
        };

        let html = render_html(&make_inspection(0), "fixture");
        assert!(html.contains("terrain Unobserved"), "{html}");
        assert!(!html.contains("terrain not evaluated"), "{html}");

        let html = render_html(&make_inspection(3), "fixture");
        assert!(!html.contains("terrain Unobserved"), "{html}");
        assert_eq!(html.matches("terrain not evaluated").count(), 2, "{html}");
    }

    fn frame(seq: u64, position: Option<[f64; 3]>) -> FrameSample {
        FrameSample {
            seq,
            t_secs: seq as f64 * 0.01,
            position,
            residual_m: position.map(|_| 0.001),
        }
    }

    #[test]
    fn escaping_neutralises_markup() {
        assert_eq!(
            esc(r#"<script>alert("x")</script> & 'y'"#),
            "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; &#39;y&#39;"
        );
        assert_eq!(
            esc("a\n\r\u{0085}\u{202E}b"),
            "a\\u{000A}\\u{000D}\\u{0085}\\u{202E}b"
        );
        assert_eq!(esc("\u{0301}name"), "\\u{0301}name");
        assert_eq!(esc("a\u{0338}b"), "a\u{0338}b");
    }

    #[test]
    fn report_renderers_show_injected_controls_and_format_characters() {
        let inspection = SessionInspection {
            format_version: 1,
            config_hash: String::new(),
            config_hash_matches: true,
            calibration_hash: String::new(),
            stream_hash: Ok(String::new()),
            config: Err("fixture".to_owned()),
            events: auga::EventCounts::default(),
            latest_clock: None,
            track: None,
            health: None,
            replay: ReplayVerdict::Refused("fixture".to_owned()),
        };
        let injected = "take\n\u{0085}\u{202E}";
        let text = terminal_safe(&render_text(&inspection, injected));
        assert!(
            text.starts_with("auga inspect: take\\u{000A}\\u{0085}\\u{202E}\n  replay"),
            "{text:?}"
        );
        let html = render_html(&inspection, injected);
        assert!(html.contains("take\\u{000A}\\u{0085}\\u{202E}"), "{html}");
    }

    #[test]
    fn thinning_keeps_every_gap_boundary() {
        // 100 000 frames with a two-frame gap at an index the stride skips.
        let frames: Vec<FrameSample> = (0..100_000_u64)
            .map(|i| {
                frame(
                    i,
                    (!(50_001..50_003).contains(&i)).then_some([i as f64, 0.0, 0.0]),
                )
            })
            .collect();
        let drawn = drawn_frames(&frames);
        assert!(drawn.len() <= HTML_SAMPLE_BUDGET + 8, "{}", drawn.len());
        let seqs: Vec<u64> = drawn.iter().map(|f| f.seq).collect();
        for boundary in [50_000, 50_001, 50_002, 50_003] {
            assert!(
                seqs.contains(&boundary),
                "missing boundary frame {boundary}"
            );
        }
        assert_eq!(seqs.last(), Some(&99_999), "the last frame is always drawn");
    }

    #[test]
    fn speeds_break_at_gaps() {
        let frames = [
            frame(0, Some([0.0, 0.0, 0.0])),
            frame(1, Some([0.01, 0.0, 0.0])),
            frame(2, None),
            frame(3, Some([0.5, 0.0, 0.0])),
        ];
        let drawn: Vec<&FrameSample> = frames.iter().collect();
        let speeds = drawn_speeds(&drawn);
        assert_eq!(speeds.len(), 4);
        assert_eq!(speeds[0], None);
        assert!((speeds[1].expect("speed") - 1.0).abs() < 1e-9);
        assert_eq!(speeds[2], None);
        assert_eq!(speeds[3], None, "no speed across a gap");
    }

    #[test]
    fn millisecond_track_time_ticks_have_distinct_labels() {
        let frames = [
            FrameSample {
                seq: 0,
                t_secs: 0.0,
                position: Some([0.0, 0.0, 0.0]),
                residual_m: Some(0.001),
            },
            FrameSample {
                seq: 1,
                t_secs: 0.001,
                position: Some([0.001, 0.0, 0.0]),
                residual_m: Some(0.001),
            },
        ];
        let refs: Vec<&FrameSample> = frames.iter().collect();
        let chart = series_chart(&refs, 0.001, "position", "m", &[Some(0.0), Some(0.001)]);
        let labels: Vec<&str> = chart
            .split("class=\"tick\"")
            .skip(1)
            .filter_map(|tick| {
                let label = tick.split_once('>')?.1.split('<').next()?;
                label.ends_with(" s").then_some(label)
            })
            .collect();
        assert_eq!(labels.len(), 7, "{chart}");
        let mut unique = labels.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), labels.len(), "duplicate labels: {labels:?}");
    }

    fn track(gaps: Vec<TrackGap>, gap_count: u64, listed_until: Option<f64>) -> BodyTrack {
        BodyTrack {
            body_name: "b".to_owned(),
            body_id: 1,
            origin: None,
            frames: Vec::new(),
            series_truncated: false,
            pose_frames: 1001,
            tracked_frames: 990,
            unseen_leading_frames: 0,
            gap_frames: 11,
            gaps_truncated: listed_until.is_some(),
            gaps,
            gap_count,
            gaps_listed_until_secs: listed_until,
            first_seen_secs: Some(0.0),
            nonfinite_frames: 0,
            longest_gap_frames: 1,
            longest_gap_secs: Some(0.02),
            stats: TrackStats {
                span_secs: Some(10.0),
                ..TrackStats::default()
            },
        }
    }

    #[test]
    fn text_report_escapes_body_name_starting_with_a_combining_mark() {
        let mut body = track(Vec::new(), 0, None);
        body.body_name = "\u{0301}leo".to_owned();
        let inspection = SessionInspection {
            format_version: 1,
            config_hash: String::new(),
            config_hash_matches: true,
            calibration_hash: String::new(),
            stream_hash: Ok(String::new()),
            config: Err("fixture".to_owned()),
            events: auga::EventCounts::default(),
            latest_clock: None,
            track: Some(body),
            health: None,
            replay: ReplayVerdict::Refused("fixture".to_owned()),
        };
        let text = terminal_safe(&render_text(&inspection, "fixture"));
        assert!(text.contains("Body \\u{0301}leo (NatNet id 1)"), "{text}");
    }

    #[test]
    fn reports_terminal_run_and_longest_recovered_duration_separately() {
        let mut track = track(
            vec![
                TrackGap {
                    first_frame: 100,
                    frames: 178,
                    last_tracked_secs: 15.958,
                    recovered_secs: Some(17.748),
                },
                TrackGap {
                    first_frame: 1831,
                    frames: 4169,
                    last_tracked_secs: 18.298,
                    recovered_secs: None,
                },
            ],
            11,
            None,
        );
        track.longest_gap_frames = 4169;
        track.longest_gap_secs = Some(1.790);
        let expected = "maximum run 4169 frames; longest recovered duration 1.790 s";
        let inspection = SessionInspection {
            format_version: 1,
            config_hash: String::new(),
            config_hash_matches: true,
            calibration_hash: String::new(),
            stream_hash: Ok(String::new()),
            config: Err("test fixture".to_owned()),
            events: auga::EventCounts::default(),
            latest_clock: None,
            track: Some(track),
            health: None,
            replay: ReplayVerdict::Refused("test fixture".to_owned()),
        };
        let text = render_text(&inspection, "fixture");
        assert!(text.contains(&format!("; {expected}")), "{text}");
        assert!(!text.contains("4169 frames (1.790 s)"), "{text}");

        let html = render_html(&inspection, "fixture");
        assert!(
            html.contains("maximum run 4169 frames; longest recovered duration 1.79 s"),
            "{html}"
        );
        assert!(!html.contains("4169 frames (1.790 s)"), "{html}");
    }

    #[test]
    fn terminal_report_keeps_its_lines_and_escapes_injected_line_feeds() {
        let forged = "\n  replay        ACCEPTED: poses=1";
        let inspection = SessionInspection {
            format_version: 1,
            config_hash: String::new(),
            config_hash_matches: true,
            calibration_hash: String::new(),
            stream_hash: Err(format!("unreadable{forged}")),
            config: Err(format!("bad{forged}")),
            events: auga::EventCounts::default(),
            latest_clock: None,
            track: None,
            health: Some(Err(format!("refused{forged}"))),
            replay: ReplayVerdict::Refused(format!("no pose{forged}")),
        };
        let text = terminal_safe(&render_text(&inspection, "take"));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.first(), Some(&"auga inspect: take"), "{text}");
        assert_eq!(
            lines.get(1),
            Some(&"  replay        REFUSED: no pose\\u{000A}  replay        ACCEPTED: poses=1"),
            "{text}"
        );
        assert!(lines.contains(&"Session"), "{text}");
        assert!(lines.contains(&"Terrain"), "{text}");
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.starts_with("  replay"))
                .count(),
            1,
            "{text}"
        );
        assert_eq!(text.matches("\\u{000A}").count(), 4, "{text}");

        let mut body = track(Vec::new(), 0, None);
        body.body_name = format!("tracker{forged}");
        let mut report = String::new();
        text_track(&mut report, &body);
        assert!(
            report.starts_with(
                "\nBody tracker\\u{000A}  replay        ACCEPTED: poses=1 (NatNet id "
            ),
            "{report}"
        );
    }

    #[test]
    fn body_never_seen_is_reported_as_never_seen() {
        let mut body = track(Vec::new(), 0, None);
        body.first_seen_secs = None;
        body.tracked_frames = 0;
        body.unseen_leading_frames = body.pose_frames;
        let mut report = String::new();
        text_track(&mut report, &body);
        assert!(report.contains("never seen"), "{report}");
        assert!(!report.contains("first seen after"), "{report}");
    }

    #[test]
    fn grid_steps_are_nice_and_huge_coordinates_terminate() {
        assert_eq!(grid_step(13.0), 1.0);
        assert_eq!(grid_step(40.0), 5.0);
        assert_eq!(grid_step(8.0), 1.0);
        assert_eq!(grid_step(120.0), 10.0);
        assert_eq!(grid_step(500.0), 50.0);
        assert_eq!(grid_step(f64::INFINITY), f64::MAX);
        // Where adding 1 m no longer changes the value, the grid still ends.
        assert!(grid_values(1.0e300, 1.0e300 + 5.0, 1.0).count() <= MAX_GRID_LINES as usize + 1);
        let wide = grid_values(-1.0e300, 1.0e300, grid_step(2.0e300)).count();
        assert!((1..=MAX_GRID_LINES as usize + 1).contains(&wide), "{wide}");
        assert_eq!(
            grid_values(-6.5, 6.5, 2.0).collect::<Vec<_>>(),
            [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]
        );
    }

    #[test]
    fn a_truncated_gap_list_never_draws_later_time_as_tracked() {
        let gap = TrackGap {
            first_frame: 100,
            frames: 1,
            last_tracked_secs: 1.0,
            recovered_secs: Some(1.02),
        };
        // Complete list: tracked green spans the whole take.
        let full = timeline(&track(vec![gap], 1, None));
        assert!(
            full.contains(r##"width="704.0" height="22" fill="#2e7d32""##),
            "{full}"
        );
        assert!(!full.contains("beyond the"), "{full}");
        // Truncated at 5 s: green stops at the midpoint, the rest is drawn
        // as not listed.
        let cut = track(vec![gap], 11, Some(5.0));
        let svg = timeline(&cut);
        assert!(
            svg.contains(r##"width="352.0" height="22" fill="#2e7d32""##),
            "{svg}"
        );
        assert!(
            svg.contains("after 5.00 s: beyond the 1 listed gaps"),
            "{svg}"
        );
        let notes = track_notes(&cut);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].contains("exact up to t = 5.00 s"), "{notes:?}");
    }
}
