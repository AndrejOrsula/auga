//! `params_scan` — read a `natnet_capture` container and report every
//! transition of `FrameOfData::params`, and of its bit 0 in particular.
//!
//! This exists for one open question: `natnet` documents
//! `params` bit 0 as *recording*, and across 144 356 consecutive captured
//! frames it is `0x0000` with zero transitions — including a window
//! believed at the time to contain a running Take. Either Motive
//! 3.1.2.1 does not reflect Take state in that bit, or no Take was running.
//! Passive listening cannot choose between those; a capture taken while
//! someone presses record can.
//!
//! Read-only in the strongest sense: it opens a file and decodes it.
//!
//! The decode is `natnet`'s own, not a second implementation of it — the
//! bitstream version comes from the capture's SERVERINFO when one is present,
//! rather than being assumed.
//!
//! Usage:
//!   cargo run --release -p auga_bench --example params_scan -- <file.aucap>
//!   cargo run --release -p auga_bench --example params_scan -- --self-test

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::process::ExitCode;

use auga_bench::capture::container::{MAGIC, PacketRecord, decode_container, encode_container};
use natnet::{Decoder, Message, Version, generate::SyntheticServer};

/// The bit this whole exercise is about.
const RECORDING_BIT: u16 = 0x0001;

/// The version assumed when a capture carries no SERVERINFO. Stated in the
/// output whenever it is used, because an assumed decode is not a measured one.
const FALLBACK_VERSION: Version = Version::new(4, 1, 0, 0);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--self-test") => match self_test() {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("params_scan self-test FAILED: {message}");
                ExitCode::FAILURE
            }
        },
        Some(path) if !path.starts_with("--") => match scan_file(path) {
            Ok(report) => {
                print!("{report}");
                ExitCode::SUCCESS
            }
            Err(message) => {
                eprintln!("params_scan: {message}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!(
                "usage: params_scan <file.aucap>\n       params_scan --self-test\n\n\
                 Reports every `FrameOfData::params` transition in a capture."
            );
            ExitCode::from(2)
        }
    }
}

/// One decoded frame, reduced to the two fields this question needs.
struct Frame {
    number: i32,
    params: u16,
    /// Rigid bodies present in the frame, and how many carry tracking-valid.
    rigid_bodies: usize,
    rigid_tracked: usize,
    /// Unlabelled ("other") point markers, and labelled ones.
    other_markers: usize,
    labeled_markers: usize,
    marker_sets: usize,
}

/// The datagrams in a capture, whichever of the two recorders wrote it.
///
/// `natnet_capture` writes an `AUGACAP` container. Headerless captures
/// use `u64 LE nanos | u32 LE len | len bytes` records with no source
/// address. The scanner accepts both formats.
fn datagrams(bytes: &[u8]) -> Result<(Vec<Vec<u8>>, &'static str), String> {
    if bytes.starts_with(&MAGIC) {
        let records = decode_container(bytes).map_err(|e| format!("container: {e:?}"))?;
        return Ok((
            records.into_iter().map(|r| r.bytes).collect(),
            "AUGACAP container",
        ));
    }
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let header_end = offset
            .checked_add(12)
            .ok_or_else(|| "raw stream offset overflow".to_owned())?;
        if header_end > bytes.len() {
            return Err(format!(
                "headerless stream truncated in a record header at byte {offset}"
            ));
        }
        let mut len_bytes = [0u8; 4];
        len_bytes.copy_from_slice(&bytes[offset + 8..header_end]);
        let len = u32::from_le_bytes(len_bytes) as usize;
        let payload_end = header_end
            .checked_add(len)
            .ok_or_else(|| "raw stream length overflow".to_owned())?;
        if payload_end > bytes.len() {
            return Err(format!(
                "headerless stream truncated in a payload at byte {header_end} (declared {len})"
            ));
        }
        out.push(bytes[header_end..payload_end].to_vec());
        offset = payload_end;
    }
    Ok((out, "headerless nanos|len|bytes stream"))
}

/// Decode every FrameOfData in `bytes`, and the bitstream version to use.
fn decode(bytes: &[u8]) -> Result<(Vec<Frame>, Version, bool), String> {
    let (payloads, _format) = datagrams(bytes)?;
    let records: Vec<PacketRecord> = payloads
        .into_iter()
        .map(|bytes| PacketRecord {
            recv_mono_ns: 0,
            source: SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0),
            bytes,
        })
        .collect();

    // Prefer the version the server itself declared. Scanning for it first
    // means the frame decode below is never done at an assumed version when
    // the capture actually says which one to use.
    let mut version = FALLBACK_VERSION;
    let mut version_measured = false;
    let fallback_decoder = Decoder::new(FALLBACK_VERSION)
        .map_err(|error| format!("unsupported fallback NatNet version: {error}"))?;
    for record in &records {
        if let Ok(decoded) = fallback_decoder.parse(&record.bytes)
            && let Message::ServerInfo(info) = decoded.message()
        {
            version = info.protocol_version;
            version_measured = true;
            break;
        }
    }

    let decoder = Decoder::new(version)
        .map_err(|error| format!("unsupported capture NatNet version {version}: {error}"))?;
    let mut frames = Vec::new();
    for record in &records {
        if let Ok(decoded) = decoder.parse(&record.bytes)
            && let Message::FrameOfData(frame) = decoded.message()
        {
            frames.push(Frame {
                number: frame.frame_number,
                params: frame.params,
                rigid_bodies: frame.rigid_bodies.len(),
                rigid_tracked: frame
                    .rigid_bodies
                    .iter()
                    .filter(|body| body.params & 0x0001 != 0)
                    .count(),
                other_markers: frame.other_markers.len(),
                labeled_markers: frame.labeled_markers.len(),
                marker_sets: frame.marker_sets.len(),
            });
        }
    }
    Ok((frames, version, version_measured))
}

/// Human-readable report for one capture.
fn scan_file(path: &str) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let (frames, version, measured) = decode(&bytes)?;
    Ok(report(path, &frames, version, measured))
}

fn report(label: &str, frames: &[Frame], version: Version, version_measured: bool) -> String {
    let mut out = String::new();
    out.push_str(&format!("capture: {label}\n"));
    out.push_str(&format!(
        "bitstream version: {}.{}.{}.{} ({})\n",
        version.major,
        version.minor,
        version.build,
        version.revision,
        if version_measured {
            "from the capture's SERVERINFO"
        } else {
            "ASSUMED — no SERVERINFO in this capture"
        }
    ));
    out.push_str(&format!("FrameOfData frames: {}\n", frames.len()));

    if frames.is_empty() {
        out.push_str("no frames decoded; nothing to say about params\n");
        return out;
    }

    // What the volume actually contained during the capture. Reported as a
    // range rather than an average: "2 rigid bodies throughout" and "0 to 4,
    // mostly 0" are different patterns; an average hides that variation.
    let summarise = |pick: fn(&Frame) -> usize| -> String {
        let lo = frames.iter().map(pick).min().unwrap_or(0);
        let hi = frames.iter().map(pick).max().unwrap_or(0);
        if lo == hi {
            format!("{lo}")
        } else {
            format!("{lo}..{hi}")
        }
    };
    out.push_str("frame content (min..max across the capture):\n");
    out.push_str(&format!(
        "  rigid bodies: {}  of which tracking-valid: {}\n",
        summarise(|f| f.rigid_bodies),
        summarise(|f| f.rigid_tracked)
    ));
    out.push_str(&format!(
        "  marker sets: {}  labelled markers: {}  unlabelled markers: {}\n",
        summarise(|f| f.marker_sets),
        summarise(|f| f.labeled_markers),
        summarise(|f| f.other_markers)
    ));

    let mut histogram: BTreeMap<u16, usize> = BTreeMap::new();
    for frame in frames {
        *histogram.entry(frame.params).or_default() += 1;
    }
    out.push_str("params values seen:\n");
    for (value, count) in &histogram {
        out.push_str(&format!(
            "  0x{value:04x} x {count}  (bit 0 = {})\n",
            u16::from(value & RECORDING_BIT != 0)
        ));
    }

    let mut transitions = Vec::new();
    let mut recording_transitions = Vec::new();
    let mut sequence_gaps = 0;
    for pair in frames.windows(2) {
        let (previous, current) = (&pair[0], &pair[1]);
        if previous.number.checked_add(1) != Some(current.number) {
            sequence_gaps += 1;
            continue;
        }
        if previous.params != current.params {
            transitions.push((current.number, previous.params, current.params));
            if (previous.params ^ current.params) & RECORDING_BIT != 0 {
                recording_transitions.push((current.number, current.params & RECORDING_BIT != 0));
            }
        }
    }

    out.push_str(&format!(
        "frame_number range: {} .. {}\n",
        frames[0].number,
        frames[frames.len() - 1].number
    ));
    out.push_str(&format!(
        "frame sequence discontinuities: {sequence_gaps}\n"
    ));
    out.push_str(&format!("params transitions: {}\n", transitions.len()));
    for (number, from, to) in transitions.iter().take(64) {
        out.push_str(&format!(
            "  at frame {number}: 0x{from:04x} -> 0x{to:04x}\n"
        ));
    }
    if transitions.len() > 64 {
        out.push_str(&format!(
            "  ... {} additional transitions omitted\n",
            transitions.len() - 64
        ));
    }
    out.push_str(&format!(
        "bit-0 (recording) transitions: {}\n",
        recording_transitions.len()
    ));
    for (number, now_set) in recording_transitions.iter().take(64) {
        out.push_str(&format!("  at frame {number}: recording -> {now_set}\n"));
    }
    if recording_transitions.len() > 64 {
        out.push_str(&format!(
            "  ... {} additional recording transitions omitted\n",
            recording_transitions.len() - 64
        ));
    }
    if !recording_transitions.is_empty() {
        out.push_str(
            "VERDICT: bit 0 changed. The documented meaning is exercised and the \
             doc comment is verified against a known-true case.\n",
        );
    } else if sequence_gaps > 0 {
        out.push_str(
            "VERDICT: indeterminate; frame sequence discontinuities could hide bit-0 transitions.\n",
        );
    } else {
        out.push_str(
            "VERDICT: bit 0 never changed in this capture. If a Take was running \
             inside it, that is a finding about Motive and not about the parser.\n",
        );
    }
    out
}

/// Builds a capture whose frames carry `params_by_frame[i]`.
fn synthetic_capture(params_by_frame: &[u16]) -> Result<Vec<u8>, String> {
    let server = SyntheticServer::new(FALLBACK_VERSION, 10_000_000);
    let source = SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 20), 1511);
    let records = params_by_frame
        .iter()
        .enumerate()
        .map(|(index, params)| {
            let index_i32 = i32::try_from(index).unwrap_or(i32::MAX);
            let mut frame = server.frame(index_i32, f64::from(index_i32) / 120.0, &[]);
            frame.params = *params;
            let bytes = frame
                .to_datagram(server.version)
                .map_err(|error| format!("encode synthetic frame {index}: {error}"))?;
            Ok(PacketRecord {
                recv_mono_ns: (index as u64) * 8_333_333,
                source,
                bytes,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    encode_container(&records).map_err(|error| error.to_string())
}

/// The instrument's own ablation.
///
/// A scanner that always answered "no transitions" would agree with every
/// capture taken so far, which is exactly why it cannot be trusted on the
/// strength of agreeing with them. So: plant a transition and require that it
/// is found, then remove it and require that none is reported.
fn self_test() -> Result<(), String> {
    let mut planted = vec![0x0000_u16; 200];
    for slot in planted.iter_mut().skip(80).take(40) {
        *slot = RECORDING_BIT;
    }
    let planted_capture = synthetic_capture(&planted)?;
    let (frames, _, _) = decode(&planted_capture)?;
    if frames.len() != 200 {
        return Err(format!(
            "planted capture decoded {} frames, want 200",
            frames.len()
        ));
    }
    let planted_report = report("<planted>", &frames, FALLBACK_VERSION, false);
    if !planted_report.contains("bit-0 (recording) transitions: 2") {
        return Err(format!(
            "planted transition not found; report was:\n{planted_report}"
        ));
    }
    if !planted_report.contains("at frame 80: recording -> true")
        || !planted_report.contains("at frame 120: recording -> false")
    {
        return Err(format!(
            "planted transition found at the wrong frames; report was:\n{planted_report}"
        ));
    }

    let clean = vec![0x0000_u16; 200];
    let clean_capture = synthetic_capture(&clean)?;
    let (frames, _, _) = decode(&clean_capture)?;
    let clean_report = report("<clean>", &frames, FALLBACK_VERSION, false);
    if !clean_report.contains("bit-0 (recording) transitions: 0") {
        return Err(format!(
            "clean capture reported a transition; report was:\n{clean_report}"
        ));
    }
    if !clean_report.contains("VERDICT: bit 0 never changed") {
        return Err(format!("clean capture verdict wrong:\n{clean_report}"));
    }

    let many: Vec<Frame> = (0..140)
        .map(|number| Frame {
            number,
            params: (number as u16) & RECORDING_BIT,
            rigid_bodies: 0,
            rigid_tracked: 0,
            other_markers: 0,
            labeled_markers: 0,
            marker_sets: 0,
        })
        .collect();
    let many_report = report("<many-transitions>", &many, FALLBACK_VERSION, false);
    if !many_report.contains("params transitions: 139")
        || !many_report.contains("75 additional transitions omitted")
        || !many_report.contains("bit-0 (recording) transitions: 139")
        || !many_report.contains("75 additional recording transitions omitted")
    {
        return Err(format!(
            "large transition report hides the omitted count:\n{many_report}"
        ));
    }

    // A missing frame can hide both edges of a recording interval. Frames 10
    // and 12 look unchanged, but frame 11 may have had bit 0 set.
    let gapped = [
        Frame {
            number: 10,
            params: 0,
            rigid_bodies: 0,
            rigid_tracked: 0,
            other_markers: 0,
            labeled_markers: 0,
            marker_sets: 0,
        },
        Frame {
            number: 12,
            params: 0,
            rigid_bodies: 0,
            rigid_tracked: 0,
            other_markers: 0,
            labeled_markers: 0,
            marker_sets: 0,
        },
    ];
    let gapped_report = report("<gap>", &gapped, FALLBACK_VERSION, false);
    if !gapped_report.contains("frame sequence discontinuities: 1")
        || !gapped_report.contains("VERDICT: indeterminate; frame sequence discontinuities")
    {
        return Err(format!("gapped capture verdict wrong:\n{gapped_report}"));
    }

    println!(
        "params_scan self-test OK\n  \
         planted 0x0000 -> 0x0001 at frame 80 and back at 120: both found, 2 bit-0 transitions\n  \
         same capture with the bit never set: 0 transitions, negative verdict reported\n  \
         so the scanner distinguishes a capture with a transition from one without."
    );
    Ok(())
}
