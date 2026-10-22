//! When stderr is a terminal, `auga run` redraws this panel in place on every
//! progress report instead of printing `progress …` lines. Rendering is a pure
//! function of the panel state and the latest [`RunProgress`], so it is tested
//! without a terminal. Run duration is stream time — recorded frames over the
//! nominal rate — and health entry times use the session timeline; neither is
//! a wall-clock reading. Clock-corrected observation stamps are
//! receive-equivalent: the one-way envelope fit cannot separate the clock
//! offset from the minimum transport latency, so a corrected stamp lies near
//! the acquisition instant plus that unknown minimum latency (capped at the
//! receive stamp), and a health age measured from it carries that
//! uncertainty.

use std::collections::VecDeque;
use std::fmt::Write as _;

use auga::RunProgress;
use auga::config::DeploymentConfig;
use auga_core::HealthState;

#[cfg(test)]
use crate::unicode::COMBINING_MARKS;
use crate::unicode::{is_combining_mark, is_format_char};

/// Top-view map width in character cells, border excluded.
const MAP_COLS: usize = 42;
/// Top-view map height in character cells, border excluded. Terminal cells
/// are about twice as tall as wide, so 42 × 14 cells draw a 3:2 area.
const MAP_ROWS: usize = 14;
/// Trail points kept (one per progress report, about one per second).
const TRAIL_LEN: usize = 240;
/// Progress bar width in cells.
const BAR_CELLS: usize = 20;

/// The floor-plane window the map draws: the configured ROS map window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arena {
    min_x: f64,
    min_y: f64,
    width: f64,
    height: f64,
}

impl Arena {
    /// The ROS window of `config` in `World` metres, or `None` when it is
    /// degenerate.
    pub fn from_config(config: &DeploymentConfig) -> Option<Self> {
        let resolution = config.ros.resolution_m;
        let min_x = config.ros.window_x as f64 * resolution;
        let min_y = config.ros.window_y as f64 * resolution;
        let width = config.ros.size_x as f64 * resolution;
        let height = config.ros.size_y as f64 * resolution;
        let arena = Self {
            min_x,
            min_y,
            width,
            height,
        };
        (arena.width() > 0.0
            && arena.height() > 0.0
            && arena.width().is_finite()
            && arena.height().is_finite())
        .then_some(arena)
    }

    fn width(&self) -> f64 {
        self.width
    }

    fn height(&self) -> f64 {
        self.height
    }

    /// The map cell of a floor-plane point, clamped to the border, and
    /// whether it had to be clamped.
    fn cell(&self, x: f64, y: f64) -> Option<(usize, usize, bool)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let u = (x - self.min_x) / self.width();
        let v = 1.0 - (y - self.min_y) / self.height();
        let outside = !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v);
        let col = (u.clamp(0.0, 1.0) * (MAP_COLS - 1) as f64).round() as usize;
        let row = (v.clamp(0.0, 1.0) * (MAP_ROWS - 1) as f64).round() as usize;
        Some((col.min(MAP_COLS - 1), row.min(MAP_ROWS - 1), outside))
    }
}

/// What the panel knows besides the latest progress report.
#[derive(Debug)]
pub struct LivePanel {
    output: String,
    nominal_rate_hz: f64,
    arena: Option<Arena>,
    colour: bool,
    trail: VecDeque<[f64; 2]>,
    last_seen: Option<[f64; 3]>,
    drawn_lines: usize,
}

/// ANSI styles, or nothing when colour is off.
struct Style {
    on: bool,
}

impl Style {
    fn paint(&self, code: &str, text: &str) -> String {
        if self.on {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }
}

/// Widest body name and output path the panel prints, in terminal cells;
/// with the fixed labels every panel line fits 80 columns.
const NAME_COLS: usize = 44;
const PATH_COLS: usize = 68;
/// Widest run outcome the panel prints after `auga run  `, in terminal
/// cells, so a caller's outcome cannot wrap the first line either.
const OUTCOME_COLS: usize = 70;

/// At most the terminal cells `c` takes, without a width table dependency.
/// Unicode has no East Asian Wide or Fullwidth character below U+1100, so
/// those count one; above it only blocks with no wide character count one
/// (Latin and Greek extended, punctuation, super- and subscripts, currency,
/// letterlike and number forms, arrows, mathematical operators, box drawing,
/// block elements, geometric shapes but U+25FD–U+25FE, checked against the
/// Unicode 15.0 East Asian Width data) and everything else counts two. The
/// estimate errs towards a shorter line, never a wrapped one. East Asian
/// Ambiguous characters, which the panel itself draws (box drawing, `·`,
/// `●`), count one: the panel assumes a terminal that draws them narrow, and
/// `--plain` serves the others.
fn cells(c: char) -> usize {
    match u32::from(c) {
        0..=0x10FF | 0x1E00..=0x20CF | 0x2100..=0x22FF | 0x2500..=0x25FC => 1,
        _ => 2,
    }
}

/// `text` with control characters replaced, so a name cannot move the
/// cursor or inject escapes, and format characters and combining marks
/// escaped, so it cannot reorder the line or attach a mark to the text
/// printed before it (a leading U+0338 would strike through the `=` of
/// `body=`).
fn printable(text: &str) -> Vec<char> {
    text.chars()
        .flat_map(|c| {
            if is_format_char(c) || is_combining_mark(c) {
                format!("\\u{{{:04X}}}", u32::from(c))
                    .chars()
                    .collect::<Vec<_>>()
            } else if c.is_control() {
                vec!['?']
            } else {
                vec![c]
            }
        })
        .collect()
}

/// `text` safe to print on the panel's terminal: control characters
/// replaced, format characters and combining marks escaped, nothing cut.
pub fn sanitize(text: &str) -> String {
    printable(text).into_iter().collect()
}

/// [`printable`] `text` in at most `cols` cells, cut at the end with `…`.
fn clip_start(text: &str, cols: usize) -> String {
    let clean = printable(text);
    if clean.iter().map(|c| cells(*c)).sum::<usize>() <= cols {
        return clean.into_iter().collect();
    }
    let mut out = String::new();
    let mut used = 1; // the ellipsis
    for c in clean {
        used += cells(c);
        if used > cols {
            break;
        }
        out.push(c);
    }
    out.push('…');
    out
}

/// Like [`clip_start`] but keeps the end, where a path names its file.
fn clip_end(text: &str, cols: usize) -> String {
    let clean = printable(text);
    if clean.iter().map(|c| cells(*c)).sum::<usize>() <= cols {
        return clean.into_iter().collect();
    }
    let mut tail = Vec::new();
    let mut used = 1;
    for c in clean.into_iter().rev() {
        used += cells(c);
        if used > cols {
            break;
        }
        tail.push(c);
    }
    let mut out = String::from('…');
    out.extend(tail.into_iter().rev());
    out
}

impl LivePanel {
    /// A panel for a run writing `output`, at `nominal_rate_hz`, drawing the
    /// `arena` map when known.
    pub fn new(output: String, nominal_rate_hz: f64, arena: Option<Arena>, colour: bool) -> Self {
        Self {
            output,
            nominal_rate_hz,
            arena,
            colour,
            trail: VecDeque::with_capacity(TRAIL_LEN),
            last_seen: None,
            drawn_lines: 0,
        }
    }

    /// Folds `progress` into the panel and returns the bytes that redraw it:
    /// cursor-up over the previous panel, clear, then the new panel.
    pub fn update(&mut self, progress: &RunProgress) -> String {
        self.fold(progress);
        let panel = self.render(progress, None);
        self.redraw(panel)
    }

    /// Folds the run's final `progress` and redraws the panel one last time
    /// with the run's outcome.
    pub fn finish(&mut self, progress: &RunProgress, outcome: &str) -> String {
        self.fold(progress);
        let panel = self.render(progress, Some(outcome));
        self.redraw(panel)
    }

    /// Adds a tracked position to the trail and the last-seen position.
    fn fold(&mut self, progress: &RunProgress) {
        if let Some(position) = progress.latest_position {
            self.last_seen = Some(position);
            if self.trail.len() == TRAIL_LEN {
                self.trail.pop_front();
            }
            let [x, y, _] = position;
            self.trail.push_back([x, y]);
        }
    }

    fn redraw(&mut self, panel: String) -> String {
        let mut out = String::new();
        if self.drawn_lines > 0 {
            let _ = write!(out, "\x1b[{}A\r\x1b[0J", self.drawn_lines);
        }
        self.drawn_lines = panel.lines().count();
        out.push_str(&panel);
        out
    }

    /// The panel text for `progress`; `outcome` replaces the recording status
    /// once the run has ended.
    pub fn render(&self, progress: &RunProgress, outcome: Option<&str>) -> String {
        let style = Style { on: self.colour };
        let mut out = String::new();
        let rule = "─".repeat(MAP_COLS + 2);
        let status = match outcome {
            Some(outcome) => style.paint("1", &clip_start(outcome, OUTCOME_COLS)),
            None => style.paint("1;36", "● recording"),
        };
        // One logical line per terminal row: redraw moves the cursor up by
        // logical lines, so no line may wrap on an 80-column terminal.
        let _ = writeln!(out, "{}  {}", style.paint("1", "auga run"), status);
        let _ = writeln!(
            out,
            " body      {} (NatNet id {})",
            style.paint("1", &clip_start(&progress.body_name, NAME_COLS)),
            progress.body_id
        );
        let _ = writeln!(out, " output    {}", clip_end(&self.output, PATH_COLS));
        let _ = writeln!(out, "{rule}");

        let limit = progress.max_frames.max(1);
        let fraction = (progress.frames as f64 / limit as f64).clamp(0.0, 1.0);
        let filled = ((fraction * BAR_CELLS as f64).round() as usize).min(BAR_CELLS);
        let bar = format!(
            "{}{}",
            style.paint("36", &"█".repeat(filled)),
            style.paint("2", &"░".repeat(BAR_CELLS - filled))
        );
        let _ = writeln!(
            out,
            " frames    {:>7} / {:<7} {bar} {:>3.0} %   {} of {} s",
            progress.frames,
            progress.max_frames,
            fraction * 100.0,
            seconds(progress.frames, self.nominal_rate_hz),
            seconds(progress.max_frames, self.nominal_rate_hz),
        );

        let tracked = progress.latest_position.is_some();
        let state = if progress.frames == 0 {
            style.paint("2", "○ waiting ")
        } else if tracked {
            style.paint("1;32", "● TRACKED ")
        } else {
            style.paint("1;31", "○ LOST    ")
        };
        let valid_pct = if progress.frames == 0 {
            "–".to_owned()
        } else {
            format!(
                "{:.1} %",
                progress.valid_poses as f64 / progress.frames as f64 * 100.0
            )
        };
        let _ = writeln!(
            out,
            " tracking  {state} valid {} ({valid_pct})   lost {} frames",
            progress.valid_poses, progress.lost_frames
        );
        let state = progress.health.as_ref().and_then(|report| report.state);
        let health = match state.map(|state| state.state) {
            Some(HealthState::Ok) => "healthy",
            Some(HealthState::Degraded) => "degraded",
            Some(HealthState::Down) => "down",
            None => "unknown",
        };
        if let (Some(state), Some(queried_at)) = (state, progress.health_queried_at) {
            let elapsed_nanos = queried_at
                .as_nanos()
                .saturating_sub(state.since.as_nanos())
                .max(0);
            let elapsed = timestamp_seconds(elapsed_nanos);
            let _ = writeln!(out, " health    {health} for {elapsed} s");
        } else {
            let _ = writeln!(out, " health    {health}");
        }
        let position = match (progress.latest_position, self.last_seen) {
            (Some([x, y, z]), _) => format!("x {x:>7.3}  y {y:>7.3}  z {z:>7.3} m"),
            (None, Some([x, y, z])) => format!(
                "{} x {x:>7.3}  y {y:>7.3}  z {z:>7.3} m",
                style.paint("2", "last seen")
            ),
            (None, None) => style.paint("2", "not seen yet"),
        };
        let _ = writeln!(out, " position  {position}   (World, Z-up)");
        let _ = writeln!(out, " events    {} recorded", progress.events);

        if let Some(arena) = self.arena {
            self.render_map(&mut out, &style, arena, tracked);
        }
        let _ = writeln!(
            out,
            " {}",
            style.paint(
                "33",
                &format!(
                    "Ctrl-C discards the whole take; let it end at {} frames.",
                    progress.max_frames
                )
            )
        );
        out
    }

    fn render_map(&self, out: &mut String, style: &Style, arena: Arena, tracked: bool) {
        let mut grid = [[' '; MAP_COLS]; MAP_ROWS];
        if let Some((col, row, false)) = arena.cell(0.0, 0.0)
            && let Some(cell) = grid.get_mut(row).and_then(|r| r.get_mut(col))
        {
            *cell = '+';
        }
        let newest = self.trail.len().saturating_sub(1);
        for (index, [x, y]) in self.trail.iter().enumerate() {
            let Some((col, row, outside)) = arena.cell(*x, *y) else {
                continue;
            };
            let glyph = if outside {
                '×'
            } else if index == newest {
                if tracked { '●' } else { '○' }
            } else {
                '·'
            };
            if let Some(cell) = grid.get_mut(row).and_then(|r| r.get_mut(col)) {
                *cell = glyph;
            }
        }
        let _ = writeln!(
            out,
            " top view  ROS window {:.1} × {:.1} m, + origin, · trail (1/s), × outside",
            arena.width(),
            arena.height()
        );
        let _ = writeln!(out, " ┌{}┐", "─".repeat(MAP_COLS));
        for row in &grid {
            let line: String = row
                .iter()
                .map(|glyph| match glyph {
                    '●' => style.paint("1;32", "●"),
                    '○' => style.paint("1;31", "○"),
                    '×' => style.paint("33", "×"),
                    '·' => style.paint("36", "·"),
                    '+' => style.paint("2", "+"),
                    other => other.to_string(),
                })
                .collect();
            let _ = writeln!(out, " │{line}│");
        }
        let _ = writeln!(out, " └{}┘", "─".repeat(MAP_COLS));
    }
}

/// `frames` at `rate` as whole seconds of stream time.
fn seconds(frames: usize, rate: f64) -> String {
    if rate > 0.0 && rate.is_finite() {
        format!("{:.0}", frames as f64 / rate)
    } else {
        "–".to_owned()
    }
}

fn timestamp_seconds(nanos: i64) -> i64 {
    let seconds = nanos.div_euclid(1_000_000_000);
    let remainder = nanos.rem_euclid(1_000_000_000);
    if remainder > 500_000_000 || (remainder == 500_000_000 && seconds % 2 != 0) {
        seconds.saturating_add(1)
    } else {
        seconds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress(frames: usize, position: Option<[f64; 3]>) -> RunProgress {
        RunProgress {
            body_name: "body_1".to_owned(),
            body_id: 1,
            frames,
            valid_poses: frames.saturating_sub(5),
            events: frames * 3,
            lost_frames: 5,
            latest_position: position,
            max_frames: 18_000,
            health: None,
            health_queried_at: None,
        }
    }

    fn arena() -> Arena {
        Arena::from_config(&DeploymentConfig::example()).expect("example ROS window")
    }

    #[test]
    fn arena_keeps_configured_extent_at_large_integer_origin() {
        let mut config = DeploymentConfig::example();
        config.ros.window_x = i64::MAX;
        config.ros.size_x = 120;
        config.ros.resolution_m = 1.0e-6;
        let arena = Arena::from_config(&config).expect("positive configured extent");
        assert!((arena.width() - 120.0e-6).abs() < 1.0e-18);
    }

    #[test]
    fn plain_render_names_body_counts_state_and_warning() {
        let panel = LivePanel::new("take1.augases".to_owned(), 100.0, Some(arena()), false);
        let text = panel.render(&progress(4_200, Some([1.5, -0.5, 0.3])), None);
        assert!(text.contains(" body      body_1 (NatNet id 1)"), "{text}");
        assert!(text.contains(" output    take1.augases"), "{text}");
        assert!(text.contains("4200 / 18000"), "{text}");
        assert!(text.contains("42 of 180 s"), "{text}");
        assert!(text.contains("● TRACKED"), "{text}");
        assert!(text.contains("valid 4195 (99.9 %)"), "{text}");
        assert!(text.contains("lost 5 frames"), "{text}");
        assert!(text.contains("x   1.500  y  -0.500  z   0.300 m"), "{text}");
        assert!(text.contains("Ctrl-C discards the whole take; let it end at 18000 frames."));
        assert!(!text.contains('\x1b'), "colour off must emit no escape");
        // Map: border plus MAP_ROWS rows, origin marked, the body drawn.
        assert_eq!(
            text.lines().filter(|line| line.starts_with(" │")).count(),
            MAP_ROWS,
            "{text}"
        );
        assert!(text.contains('+') && text.contains('●'), "{text}");
    }

    #[test]
    fn health_row_shows_state_and_elapsed_session_entry_time() {
        use auga_core::{
            Capability, CapabilitySet, DeviceProvenance, Duration, HealthState, SourceDescriptor,
            SourceHealth, SourceId, Timestamp,
        };
        use auga_io::mocap::health::{HealthPolicy, MocapHealthMonitor};

        let descriptor = SourceDescriptor {
            source: SourceId::new(1),
            provenance: DeviceProvenance::default(),
            capabilities: CapabilitySet::from_slice(&[
                Capability::OpticalTracking,
                Capability::Pose,
                Capability::Markers,
            ]),
            nominal_rate_hz: None,
            calibration: None,
            shutter: None,
        };
        let policy = HealthPolicy::new(
            0.1,
            1,
            Duration::from_millis(1000),
            Duration::from_millis(100),
        )
        .expect("policy");
        let monitor = MocapHealthMonitor::new(&descriptor, policy).expect("monitor");
        let mut report = monitor.report_at(Timestamp::ORIGIN);
        report.state = Some(SourceHealth {
            state: HealthState::Down,
            since: Timestamp::from_nanos(2_500_000_000),
        });
        let mut progress = progress(1, None);
        progress.health = Some(report);
        progress.health_queried_at = Some(Timestamp::from_nanos(10_000_000_000));
        let panel = LivePanel::new("take.augases".to_owned(), 100.0, None, false);
        assert!(
            panel
                .render(&progress, None)
                .contains(" health    down for 8 s")
        );
        for (nanos, expected) in [(2_500_000_000, 2), (3_500_000_000, 4), (8_500_000_000, 8)] {
            assert_eq!(timestamp_seconds(nanos), expected);
        }
        assert_eq!(timestamp_seconds(i64::MAX), 9_223_372_037);
        progress.health_queried_at = Some(Timestamp::from_nanos(1_000_000_000));
        assert!(
            panel
                .render(&progress, None)
                .contains(" health    down for 0 s")
        );
        progress.health_queried_at = None;
        assert!(panel.render(&progress, None).contains(" health    down\n"));
        progress.health = None;
        assert!(
            panel
                .render(&progress, None)
                .contains(" health    unknown\n")
        );
    }

    #[test]
    fn sanitize_makes_format_characters_visible() {
        assert_eq!(sanitize("a\u{200b}b\u{202e}c"), "a\\u{200B}b\\u{202E}c");
    }

    /// Combining marks are escaped at the start of a name and inside it,
    /// nonspacing (`Mn`) and enclosing (`Me`) alike; precomposed letters and
    /// spacing marks (`Mc`) print as they are.
    #[test]
    fn sanitize_makes_combining_marks_visible() {
        assert_eq!(sanitize("\u{0338}leo"), "\\u{0338}leo");
        assert_eq!(sanitize("le\u{0338}o"), "le\\u{0338}o");
        assert_eq!(sanitize("o\u{20DD}"), "o\\u{20DD}", "Me");
        assert_eq!(sanitize("\u{E0100}"), "\\u{E0100}", "last range");
        assert_eq!(sanitize("Ræven é"), "Ræven é", "precomposed");
        assert_eq!(sanitize("\u{0903}"), "\u{0903}", "Mc is spacing");
        // The panel's clipped name escapes them too.
        assert_eq!(clip_start("\u{0338}leo", NAME_COLS), "\\u{0338}leo");
    }

    /// The table binary search relies on: ascending, disjoint, merged.
    #[test]
    fn combining_mark_ranges_are_sorted_disjoint_and_merged() {
        for (first, last) in COMBINING_MARKS {
            assert!(first <= last, "{first:X}..{last:X}");
        }
        for pair in COMBINING_MARKS.windows(2) {
            let ((_, last), (next, _)) = (pair[0], pair[1]);
            assert!(next > last + 1, "{last:X} then {next:X}");
        }
        // Boundaries on either side of the first and an inner range.
        assert!(!is_combining_mark('\u{02FF}'));
        assert!(is_combining_mark('\u{0300}'));
        assert!(is_combining_mark('\u{036F}'));
        assert!(!is_combining_mark('\u{0370}'));
        assert!(!is_combining_mark('\u{0482}'));
        assert!(is_combining_mark('\u{0483}'), "Mn");
        assert!(is_combining_mark('\u{0489}'), "Me");
        assert!(!is_combining_mark('\u{048A}'));
        assert!(!is_combining_mark('a'));
    }

    #[test]
    fn every_line_fits_80_columns_and_names_cannot_inject_escapes() {
        let output = format!("/very/long/{}take.augases", "nested/".repeat(30));
        let panel = LivePanel::new(output, 100.0, Some(arena()), false);
        let mut long = progress(17_999_999, Some([1.0, 1.0, 0.3]));
        long.body_id = u32::MAX;
        long.max_frames = 18_000_000;
        long.valid_poses = 17_999_999;
        long.lost_frames = 17_999_999;
        long.body_name = format!("evil\x1b[2J{}", "n".repeat(200));
        let wide = LivePanel::new("\u{FE10}".repeat(80), 100.0, Some(arena()), false);
        let mut wide_name = long.clone();
        wide_name.body_name = "\u{FE10}".repeat(80);
        let text = wide.render(&wide_name, None);
        for line in text.lines() {
            let width: usize = line.chars().map(cells).sum();
            assert!(width <= 80, "{width} > 80: {line}");
        }
        let long_outcome = format!("✖ {}\x1b[2J", "stopped ".repeat(20));
        for outcome in [
            None,
            Some("✖ stopped early, session written"),
            Some(long_outcome.as_str()),
        ] {
            let text = panel.render(&long, outcome);
            for line in text.lines() {
                let width: usize = line.chars().map(cells).sum();
                assert!(width <= 80, "{width} > 80: {line}");
            }
            assert!(!text.contains('\x1b'), "{text:?}");
            assert!(text.contains("evil?[2J"), "{text}");
            assert!(
                text.contains("…") && text.contains("/nested/take.augases"),
                "{text}"
            );
        }
    }

    #[test]
    fn wide_names_are_clipped_by_cells() {
        let name = "測".repeat(60);
        let clipped = clip_start(&name, NAME_COLS);
        assert!(
            clipped.chars().map(cells).sum::<usize>() <= NAME_COLS,
            "{clipped}"
        );
        assert!(clipped.ends_with('…'));
        assert_eq!(clip_start("body_1", NAME_COLS), "body_1");
        assert_eq!(clip_end("abcdef", 4), "…def");
        assert_eq!(clip_start("abcdef", 4), "abc…");
        assert_eq!(clip_start("", 0), "");
        assert_eq!(clip_start("ab", 0), "…");
        for wide in [
            '⌚',
            '⏩',
            '⏰',
            '⏳',
            '◽',
            '⬛',
            '⭐',
            '⭕',
            '〈',
            '가',
            '😀',
            '\u{FE10}',
            '\u{3000}',
            '\u{1F300}',
            '\u{2E80}',
            '\u{FF01}',
        ] {
            assert_eq!(cells(wide), 2, "{wide}");
        }
        for narrow in ['─', '█', '░', '●', '○', '×', '·', '…', 'é', 'Ж'] {
            assert_eq!(cells(narrow), 1, "{narrow}");
        }
    }

    #[test]
    fn lost_body_shows_last_seen_position() {
        let mut panel = LivePanel::new("t.augases".to_owned(), 100.0, Some(arena()), false);
        let _ = panel.update(&progress(100, Some([0.5, 0.5, 0.2])));
        let text = panel.render(&progress(200, None), None);
        assert!(text.contains("○ LOST"), "{text}");
        assert!(
            text.contains("last seen x   0.500  y   0.500  z   0.200 m"),
            "{text}"
        );
        assert!(
            text.contains('○'),
            "the newest trail point is drawn as lost: {text}"
        );
    }

    #[test]
    fn redraw_moves_up_over_the_previous_panel() {
        let mut panel = LivePanel::new("t.augases".to_owned(), 100.0, None, false);
        let first = panel.update(&progress(0, None));
        assert!(
            !first.starts_with('\x1b'),
            "the first draw does not move the cursor"
        );
        let lines = first.lines().count();
        let second = panel.update(&progress(100, Some([0.0, 0.0, 0.0])));
        assert!(
            second.starts_with(&format!("\x1b[{lines}A\r\x1b[0J")),
            "{second:?}"
        );
        let done = panel.finish(&progress(18_000, None), "✔ finished");
        assert!(done.contains("✔ finished"), "{done}");
    }

    #[test]
    fn finish_shows_the_final_frame_not_the_last_periodic_report() {
        let mut panel = LivePanel::new("t.augases".to_owned(), 100.0, Some(arena()), false);
        let _ = panel.update(&progress(200, None));
        let done = panel.finish(&progress(250, Some([2.0, 1.0, 0.4])), "✔ finished");
        assert!(done.contains("● TRACKED"), "{done}");
        assert!(done.contains("x   2.000  y   1.000  z   0.400 m"), "{done}");
        assert!(!done.contains("last seen"), "{done}");
    }

    #[test]
    fn points_outside_the_window_are_clamped_and_marked() {
        let arena = arena();
        assert_eq!(
            arena.cell(1.0e6, 0.0).map(|(c, _, o)| (c, o)),
            Some((MAP_COLS - 1, true))
        );
        assert_eq!(arena.cell(f64::NAN, 0.0), None);
        let mut panel = LivePanel::new("t.augases".to_owned(), 100.0, Some(arena), false);
        let text = panel.update(&progress(100, Some([50.0, 0.0, 0.0])));
        assert!(text.contains('×'), "{text}");
    }

    #[test]
    fn colour_wraps_state_in_escapes_and_zero_rate_is_honest() {
        let panel = LivePanel::new("t.augases".to_owned(), 0.0, None, true);
        let text = panel.render(&progress(10, Some([0.0, 0.0, 0.0])), None);
        assert!(text.contains("\x1b[1;32m● TRACKED \x1b[0m"), "{text:?}");
        assert!(text.contains("– of – s"), "{text}");
    }

    #[test]
    fn trail_is_bounded() {
        let mut panel = LivePanel::new("t.augases".to_owned(), 100.0, Some(arena()), false);
        for i in 0..(TRAIL_LEN + 50) {
            let _ = panel.update(&progress(i, Some([0.01 * i as f64, 0.0, 0.0])));
        }
        assert_eq!(panel.trail.len(), TRAIL_LEN);
    }
}
