//! When stderr is a terminal, `auga run` redraws this panel in place on every
//! progress report instead of printing `progress …` lines. Rendering is a pure
//! function of the panel state and the latest [`RunProgress`], so it is tested
//! without a terminal. Elapsed time is stream time — recorded frames over the
//! nominal rate — never a wall-clock reading.

use std::collections::VecDeque;
use std::fmt::Write as _;

use auga::RunProgress;
use auga::config::DeploymentConfig;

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

/// Unicode format characters can invisibly reorder or join terminal text.
fn is_format_char(c: char) -> bool {
    matches!(u32::from(c), 0x00AD | 0x0600..=0x0605 | 0x061C | 0x06DD | 0x070F
        | 0x0890..=0x0891 | 0x08E2 | 0x180E | 0x200B..=0x200F | 0x202A..=0x202E
        | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB
        | 0x110BD | 0x110CD | 0x13430..=0x1343F | 0x1BCA0..=0x1BCA3
        | 0x1D173..=0x1D17A | 0xE0001 | 0xE0020..=0xE007F)
}

/// Unicode combining marks: General_Category `Mn` (nonspacing) and `Me`
/// (enclosing). A mark draws onto the character before it, so an unescaped
/// leading mark in a body name would alter the label printed before the name.
fn is_combining_mark(c: char) -> bool {
    let c = u32::from(c);
    COMBINING_MARKS
        .binary_search_by(|&(first, last)| {
            if last < c {
                std::cmp::Ordering::Less
            } else if first > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Inclusive code point ranges of General_Category `Mn` and `Me` in the
/// Unicode 16.0.0 Character Database: 354 ranges, sorted, disjoint and with
/// adjacent ranges merged, covering 2,033 code points. Generated from the
/// UCD 16.0.0 `NONSPACING_MARK` and `ENCLOSING_MARK` tables of regex-syntax
/// 0.8.11 (`ucd-generate` 0.3.1) and checked to cover exactly the `Mn` and
/// `Me` code points of the official `DerivedGeneralCategory-16.0.0.txt`
/// (dated 2024-04-30). Unicode 15.1.0 has 1,998 such code points; this table
/// differs from it by the 36 code points 16.0 newly assigned as marks, all
/// unassigned in 15.1, and by U+1171E, which 16.0 moved from `Mn` to `Mc`.
#[rustfmt::skip]
const COMBINING_MARKS: &[(u32, u32)] = &[
    (0x0300, 0x036F), (0x0483, 0x0489), (0x0591, 0x05BD), (0x05BF, 0x05BF),
    (0x05C1, 0x05C2), (0x05C4, 0x05C5), (0x05C7, 0x05C7), (0x0610, 0x061A),
    (0x064B, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06DC), (0x06DF, 0x06E4),
    (0x06E7, 0x06E8), (0x06EA, 0x06ED), (0x0711, 0x0711), (0x0730, 0x074A),
    (0x07A6, 0x07B0), (0x07EB, 0x07F3), (0x07FD, 0x07FD), (0x0816, 0x0819),
    (0x081B, 0x0823), (0x0825, 0x0827), (0x0829, 0x082D), (0x0859, 0x085B),
    (0x0897, 0x089F), (0x08CA, 0x08E1), (0x08E3, 0x0902), (0x093A, 0x093A),
    (0x093C, 0x093C), (0x0941, 0x0948), (0x094D, 0x094D), (0x0951, 0x0957),
    (0x0962, 0x0963), (0x0981, 0x0981), (0x09BC, 0x09BC), (0x09C1, 0x09C4),
    (0x09CD, 0x09CD), (0x09E2, 0x09E3), (0x09FE, 0x09FE), (0x0A01, 0x0A02),
    (0x0A3C, 0x0A3C), (0x0A41, 0x0A42), (0x0A47, 0x0A48), (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51), (0x0A70, 0x0A71), (0x0A75, 0x0A75), (0x0A81, 0x0A82),
    (0x0ABC, 0x0ABC), (0x0AC1, 0x0AC5), (0x0AC7, 0x0AC8), (0x0ACD, 0x0ACD),
    (0x0AE2, 0x0AE3), (0x0AFA, 0x0AFF), (0x0B01, 0x0B01), (0x0B3C, 0x0B3C),
    (0x0B3F, 0x0B3F), (0x0B41, 0x0B44), (0x0B4D, 0x0B4D), (0x0B55, 0x0B56),
    (0x0B62, 0x0B63), (0x0B82, 0x0B82), (0x0BC0, 0x0BC0), (0x0BCD, 0x0BCD),
    (0x0C00, 0x0C00), (0x0C04, 0x0C04), (0x0C3C, 0x0C3C), (0x0C3E, 0x0C40),
    (0x0C46, 0x0C48), (0x0C4A, 0x0C4D), (0x0C55, 0x0C56), (0x0C62, 0x0C63),
    (0x0C81, 0x0C81), (0x0CBC, 0x0CBC), (0x0CBF, 0x0CBF), (0x0CC6, 0x0CC6),
    (0x0CCC, 0x0CCD), (0x0CE2, 0x0CE3), (0x0D00, 0x0D01), (0x0D3B, 0x0D3C),
    (0x0D41, 0x0D44), (0x0D4D, 0x0D4D), (0x0D62, 0x0D63), (0x0D81, 0x0D81),
    (0x0DCA, 0x0DCA), (0x0DD2, 0x0DD4), (0x0DD6, 0x0DD6), (0x0E31, 0x0E31),
    (0x0E34, 0x0E3A), (0x0E47, 0x0E4E), (0x0EB1, 0x0EB1), (0x0EB4, 0x0EBC),
    (0x0EC8, 0x0ECE), (0x0F18, 0x0F19), (0x0F35, 0x0F35), (0x0F37, 0x0F37),
    (0x0F39, 0x0F39), (0x0F71, 0x0F7E), (0x0F80, 0x0F84), (0x0F86, 0x0F87),
    (0x0F8D, 0x0F97), (0x0F99, 0x0FBC), (0x0FC6, 0x0FC6), (0x102D, 0x1030),
    (0x1032, 0x1037), (0x1039, 0x103A), (0x103D, 0x103E), (0x1058, 0x1059),
    (0x105E, 0x1060), (0x1071, 0x1074), (0x1082, 0x1082), (0x1085, 0x1086),
    (0x108D, 0x108D), (0x109D, 0x109D), (0x135D, 0x135F), (0x1712, 0x1714),
    (0x1732, 0x1733), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B4, 0x17B5),
    (0x17B7, 0x17BD), (0x17C6, 0x17C6), (0x17C9, 0x17D3), (0x17DD, 0x17DD),
    (0x180B, 0x180D), (0x180F, 0x180F), (0x1885, 0x1886), (0x18A9, 0x18A9),
    (0x1920, 0x1922), (0x1927, 0x1928), (0x1932, 0x1932), (0x1939, 0x193B),
    (0x1A17, 0x1A18), (0x1A1B, 0x1A1B), (0x1A56, 0x1A56), (0x1A58, 0x1A5E),
    (0x1A60, 0x1A60), (0x1A62, 0x1A62), (0x1A65, 0x1A6C), (0x1A73, 0x1A7C),
    (0x1A7F, 0x1A7F), (0x1AB0, 0x1ACE), (0x1B00, 0x1B03), (0x1B34, 0x1B34),
    (0x1B36, 0x1B3A), (0x1B3C, 0x1B3C), (0x1B42, 0x1B42), (0x1B6B, 0x1B73),
    (0x1B80, 0x1B81), (0x1BA2, 0x1BA5), (0x1BA8, 0x1BA9), (0x1BAB, 0x1BAD),
    (0x1BE6, 0x1BE6), (0x1BE8, 0x1BE9), (0x1BED, 0x1BED), (0x1BEF, 0x1BF1),
    (0x1C2C, 0x1C33), (0x1C36, 0x1C37), (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE0),
    (0x1CE2, 0x1CE8), (0x1CED, 0x1CED), (0x1CF4, 0x1CF4), (0x1CF8, 0x1CF9),
    (0x1DC0, 0x1DFF), (0x20D0, 0x20F0), (0x2CEF, 0x2CF1), (0x2D7F, 0x2D7F),
    (0x2DE0, 0x2DFF), (0x302A, 0x302D), (0x3099, 0x309A), (0xA66F, 0xA672),
    (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1), (0xA802, 0xA802),
    (0xA806, 0xA806), (0xA80B, 0xA80B), (0xA825, 0xA826), (0xA82C, 0xA82C),
    (0xA8C4, 0xA8C5), (0xA8E0, 0xA8F1), (0xA8FF, 0xA8FF), (0xA926, 0xA92D),
    (0xA947, 0xA951), (0xA980, 0xA982), (0xA9B3, 0xA9B3), (0xA9B6, 0xA9B9),
    (0xA9BC, 0xA9BD), (0xA9E5, 0xA9E5), (0xAA29, 0xAA2E), (0xAA31, 0xAA32),
    (0xAA35, 0xAA36), (0xAA43, 0xAA43), (0xAA4C, 0xAA4C), (0xAA7C, 0xAA7C),
    (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4), (0xAAB7, 0xAAB8), (0xAABE, 0xAABF),
    (0xAAC1, 0xAAC1), (0xAAEC, 0xAAED), (0xAAF6, 0xAAF6), (0xABE5, 0xABE5),
    (0xABE8, 0xABE8), (0xABED, 0xABED), (0xFB1E, 0xFB1E), (0xFE00, 0xFE0F),
    (0xFE20, 0xFE2F), (0x101FD, 0x101FD), (0x102E0, 0x102E0), (0x10376, 0x1037A),
    (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F), (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6), (0x10D24, 0x10D27), (0x10D69, 0x10D6D),
    (0x10EAB, 0x10EAC), (0x10EFC, 0x10EFF), (0x10F46, 0x10F50), (0x10F82, 0x10F85),
    (0x11001, 0x11001), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074),
    (0x1107F, 0x11081), (0x110B3, 0x110B6), (0x110B9, 0x110BA), (0x110C2, 0x110C2),
    (0x11100, 0x11102), (0x11127, 0x1112B), (0x1112D, 0x11134), (0x11173, 0x11173),
    (0x11180, 0x11181), (0x111B6, 0x111BE), (0x111C9, 0x111CC), (0x111CF, 0x111CF),
    (0x1122F, 0x11231), (0x11234, 0x11234), (0x11236, 0x11237), (0x1123E, 0x1123E),
    (0x11241, 0x11241), (0x112DF, 0x112DF), (0x112E3, 0x112EA), (0x11300, 0x11301),
    (0x1133B, 0x1133C), (0x11340, 0x11340), (0x11366, 0x1136C), (0x11370, 0x11374),
    (0x113BB, 0x113C0), (0x113CE, 0x113CE), (0x113D0, 0x113D0), (0x113D2, 0x113D2),
    (0x113E1, 0x113E2), (0x11438, 0x1143F), (0x11442, 0x11444), (0x11446, 0x11446),
    (0x1145E, 0x1145E), (0x114B3, 0x114B8), (0x114BA, 0x114BA), (0x114BF, 0x114C0),
    (0x114C2, 0x114C3), (0x115B2, 0x115B5), (0x115BC, 0x115BD), (0x115BF, 0x115C0),
    (0x115DC, 0x115DD), (0x11633, 0x1163A), (0x1163D, 0x1163D), (0x1163F, 0x11640),
    (0x116AB, 0x116AB), (0x116AD, 0x116AD), (0x116B0, 0x116B5), (0x116B7, 0x116B7),
    (0x1171D, 0x1171D), (0x1171F, 0x1171F), (0x11722, 0x11725), (0x11727, 0x1172B),
    (0x1182F, 0x11837), (0x11839, 0x1183A), (0x1193B, 0x1193C), (0x1193E, 0x1193E),
    (0x11943, 0x11943), (0x119D4, 0x119D7), (0x119DA, 0x119DB), (0x119E0, 0x119E0),
    (0x11A01, 0x11A0A), (0x11A33, 0x11A38), (0x11A3B, 0x11A3E), (0x11A47, 0x11A47),
    (0x11A51, 0x11A56), (0x11A59, 0x11A5B), (0x11A8A, 0x11A96), (0x11A98, 0x11A99),
    (0x11C30, 0x11C36), (0x11C38, 0x11C3D), (0x11C3F, 0x11C3F), (0x11C92, 0x11CA7),
    (0x11CAA, 0x11CB0), (0x11CB2, 0x11CB3), (0x11CB5, 0x11CB6), (0x11D31, 0x11D36),
    (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45), (0x11D47, 0x11D47),
    (0x11D90, 0x11D91), (0x11D95, 0x11D95), (0x11D97, 0x11D97), (0x11EF3, 0x11EF4),
    (0x11F00, 0x11F01), (0x11F36, 0x11F3A), (0x11F40, 0x11F40), (0x11F42, 0x11F42),
    (0x11F5A, 0x11F5A), (0x13440, 0x13440), (0x13447, 0x13455), (0x1611E, 0x16129),
    (0x1612D, 0x1612F), (0x16AF0, 0x16AF4), (0x16B30, 0x16B36), (0x16F4F, 0x16F4F),
    (0x16F8F, 0x16F92), (0x16FE4, 0x16FE4), (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D),
    (0x1CF30, 0x1CF46), (0x1D167, 0x1D169), (0x1D17B, 0x1D182), (0x1D185, 0x1D18B),
    (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36), (0x1DA3B, 0x1DA6C),
    (0x1DA75, 0x1DA75), (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F), (0x1DAA1, 0x1DAAF),
    (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021), (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF), (0x1E4EC, 0x1E4EF), (0x1E5EE, 0x1E5EF), (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A), (0xE0100, 0xE01EF),
];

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
