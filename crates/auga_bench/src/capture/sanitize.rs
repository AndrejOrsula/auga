//! Sanitation: extract a committed subset that **provably** resolves
//! against the full capture by hash.
//!
//! # Mechanism
//!
//! The full capture is not committed. The committed
//! artifact is a *subset container* plus a text *manifest*:
//!
//! - every packet record has a canonical encoding
//!   ([`PacketRecord::encode`]: timestamp + source + length + bytes) and
//!   therefore a per-packet SHA-256;
//! - the manifest records the SHA-256 of the **full** container image, the
//!   SHA-256 of the **subset** container image, the selection rule, and —
//!   per subset packet — its index in the full capture and its per-packet
//!   record hash;
//! - [`verify`] recomputes everything from the two container images:
//!   container hashes must match the manifest; the entry list must cover
//!   every subset record **exactly once** (`subset_index` values are
//!   required to be exactly `0..n` in order — a bijection, so a repeated
//!   index can never leave a record unverified) with `full_index` values
//!   **strictly ascending** (the subsequence-in-capture-order property
//!   [`select_subset`] actually produces — no duplicated or reordered
//!   full-capture packets); and each subset record's hash must equal both
//!   the manifest entry and the hash of the record at the claimed index of
//!   the full capture. A reviewer holding the full capture (or only its
//!   published hash plus the packet hashes) can therefore prove the
//!   committed subset is drawn verbatim from it — metadata included —
//!   without trusting the sanitiser. Finally the manifest's rule line must
//!   be exactly a line [`SubsetRule::describe`] writes, and re-applying that
//!   rule to the full capture must select exactly the listed packets, so
//!   the rule is a checked claim rather than a free-text label.
//!
//! Selection ([`select_subset`]) uses only the 4-byte framing peek
//! ([`crate::capture::frame`]): first N FrameOfData-shaped packets plus
//! every SERVERINFO/RESPONSE/MODELDEF-shaped packet.

use super::container::{PacketRecord, decode_container, encode_container};
use super::frame::{self, MSG_FRAME_OF_DATA, MSG_MODELDEF, MSG_RESPONSE, MSG_SERVERINFO};
use super::sha256::{hex, sha256};

/// Manifest format identifier line.
pub const MANIFEST_HEADER: &str = "auga-natnet-capture-manifest v1";
/// Maximum manifest input size (64 MiB; enough for roughly half a million
/// packet bindings while keeping text parsing bounded).
pub const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum packet bindings in a manifest (500,000; supports long captures
/// while keeping per-entry allocation and rendered manifests finite).
pub const MAX_MANIFEST_ENTRIES: usize = 500_000;

/// Which packets the sanitation pass keeps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubsetRule {
    /// Keep at most this many FrameOfData-shaped packets (id 7), in
    /// capture order, from the start.
    pub first_frames: usize,
    /// Keep every SERVERINFO- (1), RESPONSE- (3) and MODELDEF-shaped (5)
    /// packet regardless of position.
    pub keep_command_replies: bool,
}

impl SubsetRule {
    /// Render the rule as the manifest's one-line description.
    pub fn describe(&self) -> String {
        format!(
            "first {} FrameOfData-shaped (id 7) packets{}; selection by 4-byte id+size framing peek only",
            self.first_frames,
            if self.keep_command_replies {
                " + all SERVERINFO/RESPONSE/MODELDEF-shaped (id 1/3/5) packets"
            } else {
                ""
            }
        )
    }
}

impl SubsetRule {
    /// The rule whose [`describe`](Self::describe) line is exactly `text`,
    /// or `None` when no rule renders as `text` (another wording, a leading
    /// zero, trailing text).
    pub fn from_description(text: &str) -> Option<Self> {
        let count = text.strip_prefix("first ")?.split_once(' ')?.0;
        let first_frames = count.parse::<usize>().ok()?;
        [false, true]
            .into_iter()
            .map(|keep_command_replies| Self {
                first_frames,
                keep_command_replies,
            })
            .find(|rule| rule.describe() == text)
    }
}

/// Select the subset indices (into `records`) the rule keeps, ascending.
///
/// At most [`MAX_MANIFEST_ENTRIES`] + 1 indices are retained. The extra
/// index lets callers detect and refuse an oversized selection before an
/// input-sized index vector is allocated.
pub fn select_subset(records: &[PacketRecord], rule: &SubsetRule) -> Vec<usize> {
    select_subset_with_limit(records, rule, MAX_MANIFEST_ENTRIES)
}

fn select_subset_with_limit(
    records: &[PacketRecord],
    rule: &SubsetRule,
    max_entries: usize,
) -> Vec<usize> {
    let mut kept = Vec::new();
    let mut frames = 0usize;
    for (i, r) in records.iter().enumerate() {
        let Some(f) = frame::peek(&r.bytes) else {
            continue; // runts are never committed by this rule
        };
        let keep = match f.message_id {
            MSG_FRAME_OF_DATA => {
                if frames < rule.first_frames {
                    frames += 1;
                    true
                } else {
                    false
                }
            }
            MSG_SERVERINFO | MSG_RESPONSE | MSG_MODELDEF => rule.keep_command_replies,
            _ => false,
        };
        if keep {
            kept.push(i);
            if kept.len() > max_entries {
                break;
            }
        }
    }
    kept
}

/// One manifest line binding a subset packet to the full capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEntry {
    /// Zero-based index of this packet in the **subset** container.
    pub subset_index: usize,
    /// Zero-based index of the same packet in the **full** container.
    pub full_index: usize,
    /// Lower-case hex SHA-256 of the packet's canonical record encoding.
    pub record_sha256: String,
}

/// The sanitation manifest: container hashes, rule, per-packet bindings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// Hex SHA-256 of the full container image.
    pub full_sha256: String,
    /// Packet count of the full container.
    pub full_packet_count: usize,
    /// Hex SHA-256 of the subset container image.
    pub subset_sha256: String,
    /// Human-readable selection-rule description.
    pub rule: String,
    /// Per-subset-packet bindings, in subset order.
    ///
    /// Manifest contract (enforced by [`verify`], produced by
    /// [`sanitize`]): entry `i` has `subset_index == i` (the list is a
    /// bijection onto the subset's records — every record verified
    /// exactly once), and the `full_index` values are strictly ascending
    /// (the subset is a subsequence of the full capture in receive
    /// order, with no duplicates).
    pub entries: Vec<ManifestEntry>,
}

/// Sanitation and verification failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SanitizeError {
    /// A container image failed to parse.
    Container(super::container::ContainerError),
    /// A manifest line did not parse.
    ManifestParse {
        /// One-based line number, or `None` when a required line is absent.
        line: Option<usize>,
        /// What was wrong.
        reason: String,
    },
    /// A recomputed hash or binding did not match the manifest.
    Mismatch {
        /// What failed to resolve.
        what: String,
    },
}

impl core::fmt::Display for SanitizeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container: {e}"),
            Self::ManifestParse {
                line: Some(line),
                reason,
            } => write!(f, "manifest line {line}: {reason}"),
            Self::ManifestParse { line: None, reason } => write!(f, "manifest: {reason}"),
            Self::Mismatch { what } => write!(f, "verification mismatch: {what}"),
        }
    }
}

impl std::error::Error for SanitizeError {}

impl From<super::container::ContainerError> for SanitizeError {
    fn from(e: super::container::ContainerError) -> Self {
        Self::Container(e)
    }
}

/// Output of a sanitation pass: the subset container image + manifest.
#[derive(Debug, Clone)]
pub struct Sanitized {
    /// Encoded subset container (commit this).
    pub subset_container: Vec<u8>,
    /// The manifest binding the subset to the full capture (commit this).
    pub manifest: Manifest,
}

/// Run the sanitation pass over a full container image.
pub fn sanitize(full_container: &[u8], rule: &SubsetRule) -> Result<Sanitized, SanitizeError> {
    let full_records = decode_container(full_container)?;
    let kept = select_subset(&full_records, rule);
    if kept.len() > MAX_MANIFEST_ENTRIES {
        return Err(SanitizeError::Mismatch {
            what: format!(
                "selected {} packets exceeds manifest entry limit {MAX_MANIFEST_ENTRIES}",
                kept.len()
            ),
        });
    }
    // `select_subset` returns indices into `full_records`; validate each
    // index and reserve every copied payload before extending it.
    let mut subset_records = Vec::new();
    subset_records.try_reserve_exact(kept.len()).map_err(|_| {
        super::container::ContainerError::AllocationFailed {
            what: "subset records",
        }
    })?;
    for &i in &kept {
        let record = full_records.get(i).ok_or_else(|| SanitizeError::Mismatch {
            what: format!("selected full packet index {i} is out of range"),
        })?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(record.bytes.len()).map_err(|_| {
            super::container::ContainerError::AllocationFailed {
                what: "subset packet payload",
            }
        })?;
        bytes.extend_from_slice(&record.bytes);
        subset_records.push(PacketRecord {
            recv_mono_ns: record.recv_mono_ns,
            source: record.source,
            bytes,
        });
    }
    let subset_container = encode_container(&subset_records)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(kept.len())
        .map_err(|_| SanitizeError::ManifestParse {
            line: None,
            reason: "could not allocate manifest entries".to_owned(),
        })?;
    for (subset_index, &full_index) in kept.iter().enumerate() {
        let record = full_records
            .get(full_index)
            .ok_or_else(|| SanitizeError::Mismatch {
                what: format!("selected full packet index {full_index} is out of range"),
            })?;
        entries.push(ManifestEntry {
            subset_index,
            full_index,
            record_sha256: hex(&sha256(&record.encode()?)),
        });
    }
    Ok(Sanitized {
        manifest: Manifest {
            full_sha256: hex(&sha256(full_container)),
            full_packet_count: full_records.len(),
            subset_sha256: hex(&sha256(&subset_container)),
            rule: rule.describe(),
            entries,
        },
        subset_container,
    })
}

impl Manifest {
    /// Render the manifest in its canonical text form.
    pub fn render(&self) -> String {
        let mut s = String::new();
        s.push_str(MANIFEST_HEADER);
        s.push('\n');
        s.push_str(&format!("full_container_sha256 = {}\n", self.full_sha256));
        s.push_str(&format!("full_packet_count = {}\n", self.full_packet_count));
        s.push_str(&format!(
            "subset_container_sha256 = {}\n",
            self.subset_sha256
        ));
        s.push_str(&format!("rule = {}\n", self.rule));
        for e in &self.entries {
            s.push_str(&format!(
                "packet {} from {} sha256 {}\n",
                e.subset_index, e.full_index, e.record_sha256
            ));
        }
        s
    }

    /// Parse the canonical text form back into a manifest.
    pub fn parse(text: &str) -> Result<Self, SanitizeError> {
        Self::parse_with_limit(
            text,
            usize::try_from(MAX_MANIFEST_BYTES).unwrap_or(usize::MAX),
        )
    }

    fn parse_with_limit(text: &str, max_bytes: usize) -> Result<Self, SanitizeError> {
        fn err(line: usize, reason: impl Into<String>) -> SanitizeError {
            SanitizeError::ManifestParse {
                line: Some(line),
                reason: reason.into(),
            }
        }
        if text.len() > max_bytes {
            return Err(SanitizeError::ManifestParse {
                line: None,
                reason: format!("manifest exceeds {max_bytes} byte limit"),
            });
        }
        let mut lines = text.lines().enumerate();
        let (_, header) = lines.next().ok_or_else(|| err(1, "empty manifest"))?;
        if header != MANIFEST_HEADER {
            return Err(err(1, format!("expected {MANIFEST_HEADER:?}")));
        }
        let mut field = |name: &str| -> Result<String, SanitizeError> {
            let (n, l) = lines.next().ok_or_else(|| SanitizeError::ManifestParse {
                line: None,
                reason: format!("missing field {name}"),
            })?;
            l.strip_prefix(&format!("{name} = "))
                .map(str::to_owned)
                .ok_or_else(|| err(n + 1, format!("expected field {name}")))
        };
        let full_sha256 = field("full_container_sha256")?;
        let full_packet_count = field("full_packet_count")?;
        let full_packet_count = full_packet_count
            .parse::<usize>()
            .map_err(|_| err(3, "full_packet_count not a number"))?;
        let subset_sha256 = field("subset_container_sha256")?;
        let rule = field("rule")?;
        let mut entries = Vec::new();
        for (n, l) in lines {
            if l.is_empty() {
                continue;
            }
            let mut parts = l.splitn(7, ' ');
            let (Some(p), Some(si), Some(from), Some(fi), Some(sh), Some(digest)) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) else {
                return Err(err(n + 1, "expected: packet <i> from <j> sha256 <hex>"));
            };
            if parts.next().is_some() {
                return Err(err(n + 1, "expected: packet <i> from <j> sha256 <hex>"));
            }
            if p != "packet" || from != "from" || sh != "sha256" {
                return Err(err(n + 1, "expected: packet <i> from <j> sha256 <hex>"));
            }
            let subset_index = si
                .parse::<usize>()
                .map_err(|_| err(n + 1, "bad subset index"))?;
            let full_index = fi
                .parse::<usize>()
                .map_err(|_| err(n + 1, "bad full index"))?;
            if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(err(n + 1, "bad sha256 hex"));
            }
            if entries.len() >= full_packet_count.min(MAX_MANIFEST_ENTRIES) {
                return Err(err(
                    n + 1,
                    "manifest entries exceed the full packet count or manifest entry limit",
                ));
            }
            entries
                .try_reserve(1)
                .map_err(|_| err(n + 1, "could not allocate manifest entries"))?;
            entries.push(ManifestEntry {
                subset_index,
                full_index,
                record_sha256: digest.to_owned(),
            });
        }
        Ok(Self {
            full_sha256,
            full_packet_count,
            subset_sha256,
            rule,
            entries,
        })
    }
}

/// Verify a subset container against its full capture and manifest.
///
/// Check container hashes and counts, then require `subset_index == i` and
/// strictly ascending `full_index` values. For every entry, compare the
/// canonical subset record hash with both the manifest and claimed full
/// record. This bijection prevents an unchecked subset record from passing on
/// packet count alone. Finally, parse the manifest rule and require
/// [`select_subset`] to reproduce `full_index`.
pub fn verify(
    full_container: &[u8],
    subset_container: &[u8],
    manifest: &Manifest,
) -> Result<(), SanitizeError> {
    let mismatch = |what: String| SanitizeError::Mismatch { what };
    let full_hash = hex(&sha256(full_container));
    if full_hash != manifest.full_sha256 {
        return Err(mismatch(format!(
            "full container sha256 {full_hash} != manifest {}",
            manifest.full_sha256
        )));
    }
    let subset_hash = hex(&sha256(subset_container));
    if subset_hash != manifest.subset_sha256 {
        return Err(mismatch(format!(
            "subset container sha256 {subset_hash} != manifest {}",
            manifest.subset_sha256
        )));
    }
    if manifest.entries.len() > MAX_MANIFEST_ENTRIES {
        return Err(mismatch(format!(
            "manifest entry count {} exceeds limit {MAX_MANIFEST_ENTRIES}",
            manifest.entries.len()
        )));
    }
    let full = decode_container(full_container)?;
    let subset = decode_container(subset_container)?;
    if full.len() != manifest.full_packet_count {
        return Err(mismatch(format!(
            "full packet count {} != manifest {}",
            full.len(),
            manifest.full_packet_count
        )));
    }
    if subset.len() != manifest.entries.len() {
        return Err(mismatch(format!(
            "subset packet count {} != manifest entry count {}",
            subset.len(),
            manifest.entries.len()
        )));
    }
    // `subset_index` must cover 0..n in order, and `full_index` must be a
    // strictly ascending, duplicate-free subsequence of the full capture.
    let mut prev_full: Option<usize> = None;
    for (i, e) in manifest.entries.iter().enumerate() {
        if e.subset_index != i {
            return Err(mismatch(format!(
                "manifest entry {i} has subset_index {} — entries must cover every subset \
                 record exactly once, in order (expected {i})",
                e.subset_index
            )));
        }
        if let Some(p) = prev_full
            && e.full_index <= p
        {
            return Err(mismatch(format!(
                "manifest entry {i} has full_index {} after {p} — full_index must be \
                 strictly ascending (subset is a duplicate-free subsequence of the capture)",
                e.full_index
            )));
        }
        prev_full = Some(e.full_index);
    }
    for e in &manifest.entries {
        let sub_rec = subset
            .get(e.subset_index)
            .ok_or_else(|| mismatch(format!("subset index {} out of range", e.subset_index)))?;
        let full_rec = full
            .get(e.full_index)
            .ok_or_else(|| mismatch(format!("full index {} out of range", e.full_index)))?;
        let sub_hash = hex(&sha256(&sub_rec.encode()?));
        if sub_hash != e.record_sha256 {
            return Err(mismatch(format!(
                "subset packet {} hash {sub_hash} != manifest {}",
                e.subset_index, e.record_sha256
            )));
        }
        let full_rec_hash = hex(&sha256(&full_rec.encode()?));
        if full_rec_hash != e.record_sha256 {
            return Err(mismatch(format!(
                "subset packet {} does not resolve against full packet {} ({} != {})",
                e.subset_index, e.full_index, e.record_sha256, full_rec_hash
            )));
        }
    }
    let rule = SubsetRule::from_description(&manifest.rule).ok_or_else(|| {
        mismatch(format!(
            "manifest rule {:?} is not a selection rule this tool writes",
            manifest.rule
        ))
    })?;
    let selected = select_subset(&full, &rule);
    if !selection_matches_entries(&selected, &manifest.entries) {
        return Err(mismatch(format!(
            "the manifest rule selects {} packets of the full capture but the manifest \
             lists {}; the subset does not follow its own rule",
            selected.len(),
            manifest.entries.len()
        )));
    }
    Ok(())
}

fn selection_matches_entries(selected: &[usize], entries: &[ManifestEntry]) -> bool {
    selected.len() == entries.len()
        && selected
            .iter()
            .zip(entries)
            .all(|(&selected_index, entry)| selected_index == entry.full_index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::synthetic;

    fn full_image() -> Vec<u8> {
        encode_container(&synthetic::multicast_fixture_records()).expect("encode fixture")
    }

    #[test]
    fn sanitize_then_verify_round_trips() {
        let full = full_image();
        let rule = SubsetRule {
            first_frames: 3,
            keep_command_replies: true,
        };
        let s = sanitize(&full, &rule).expect("sanitize");
        verify(&full, &s.subset_container, &s.manifest).expect("verify");
        // Manifest text round trip preserves everything verify needs.
        let reparsed = Manifest::parse(&s.manifest.render()).expect("parse");
        assert_eq!(reparsed, s.manifest);
        verify(&full, &s.subset_container, &reparsed).expect("verify reparsed");
    }

    #[test]
    fn missing_required_manifest_field_has_no_line_number() {
        let lines = [
            MANIFEST_HEADER,
            "full_container_sha256 = hash",
            "full_packet_count = 0",
            "subset_container_sha256 = hash",
            "rule = example",
        ];
        let fields = [
            "full_container_sha256",
            "full_packet_count",
            "subset_container_sha256",
            "rule",
        ];

        for (missing_line, field) in (1..lines.len()).zip(fields) {
            let text = format!("{}\n", lines[..missing_line].join("\n"));
            let error = Manifest::parse(&text).expect_err("missing field must fail");
            assert!(matches!(
                &error,
                SanitizeError::ManifestParse {
                    line: None,
                    reason,
                } if reason == &format!("missing field {field}")
            ));
            assert_eq!(
                error.to_string(),
                format!("manifest: missing field {field}")
            );
        }
    }

    #[test]
    fn parser_rejects_input_over_byte_limit_before_parsing() {
        let error = Manifest::parse_with_limit("not a manifest", 4)
            .expect_err("oversized text is rejected before header parsing");
        assert!(
            error.to_string().contains("exceeds 4 byte limit"),
            "{error}"
        );
    }

    #[test]
    fn manifest_entries_cannot_exceed_claimed_full_packet_count() {
        let text = format!(
            "{MANIFEST_HEADER}\nfull_container_sha256 = {}\nfull_packet_count = 1\nsubset_container_sha256 = {}\nrule = example\npacket 0 from 0 sha256 {}\npacket 1 from 1 sha256 {}\n",
            "0".repeat(64),
            "0".repeat(64),
            "0".repeat(64),
            "0".repeat(64),
        );
        let error = Manifest::parse(&text).expect_err("too many entries rejected");
        assert!(error.to_string().contains("full packet count"), "{error}");
    }

    /// Reapply the manifest selection rule when verifying a subset.
    #[test]
    fn a_subset_must_follow_its_own_rule() {
        let full = full_image();
        let rule = SubsetRule {
            first_frames: 3,
            keep_command_replies: true,
        };
        let s = sanitize(&full, &rule).expect("sanitize");
        assert_eq!(SubsetRule::from_description(&s.manifest.rule), Some(rule));

        // The same verbatim subset under a rule that selects fewer packets.
        let mut fewer = s.manifest.clone();
        fewer.rule = SubsetRule {
            first_frames: 2,
            keep_command_replies: true,
        }
        .describe();
        let err = verify(&full, &s.subset_container, &fewer).expect_err("rule mismatch");
        assert!(
            err.to_string().contains("does not follow its own rule"),
            "{err}"
        );

        // A rule line this tool never writes.
        for text in [
            "first 03 FrameOfData-shaped (id 7) packets; selection by 4-byte id+size framing peek only",
            "hand-picked packets",
            "",
        ] {
            let mut free = s.manifest.clone();
            free.rule = text.to_owned();
            let err = verify(&full, &s.subset_container, &free).expect_err("unparsed rule");
            assert!(err.to_string().contains("not a selection rule"), "{err}");
        }

        // Drop the middle frame while keeping hashes, indices, and the
        // bijection consistent.
        let records = decode_container(&s.subset_container).expect("subset parses");
        let picked: Vec<PacketRecord> = records
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 1)
            .map(|(_, r)| r.clone())
            .collect();
        let picked_subset = encode_container(&picked).expect("encode picked subset");
        let mut picked_manifest = s.manifest.clone();
        picked_manifest.subset_sha256 = hex(&sha256(&picked_subset));
        picked_manifest.entries.remove(1);
        for (i, e) in picked_manifest.entries.iter_mut().enumerate() {
            e.subset_index = i;
        }
        let err = verify(&full, &picked_subset, &picked_manifest).expect_err("hand-picked subset");
        assert!(
            err.to_string().contains("does not follow its own rule"),
            "{err}"
        );
    }

    #[test]
    fn tampered_subset_fails_verification() {
        let full = full_image();
        let rule = SubsetRule {
            first_frames: 2,
            keep_command_replies: false,
        };
        let s = sanitize(&full, &rule).expect("sanitize");

        // Flip one payload byte in the subset image (past header+record header).
        let mut tampered = s.subset_container.clone();
        let idx = tampered.len() - 1;
        tampered[idx] ^= 0x01;
        assert!(verify(&full, &tampered, &s.manifest).is_err());

        // Point an entry at the wrong full index.
        let mut wrong = s.manifest.clone();
        wrong.entries[0].full_index = wrong.full_packet_count - 1;
        assert!(verify(&full, &s.subset_container, &wrong).is_err());

        // Claim a different full capture.
        let mut other_full = full.clone();
        let last = other_full.len() - 1;
        other_full[last] ^= 0x01;
        assert!(verify(&other_full, &s.subset_container, &s.manifest).is_err());
    }

    /// Replaces a subset record with a packet absent from the full capture,
    /// recomputes `subset_container_sha256`, and repeats a verified
    /// `subset_index` to hide the forged record. The count-only check accepted
    /// this forgery; the bijection check must refuse it.
    #[test]
    fn duplicate_subset_index_forgery_fails_verification() {
        let full = full_image();
        let rule = SubsetRule {
            first_frames: 3,
            keep_command_replies: true,
        };
        let s = sanitize(&full, &rule).expect("sanitize");
        assert_eq!(
            s.manifest.entries.len(),
            3,
            "3 frames + no cmd replies in this fixture"
        );

        // This packet is absent from the full capture: id 7, declared size 14,
        // with a 15-byte payload.
        let mut forged_bytes = vec![0x07, 0x00, 0x0e, 0x00];
        forged_bytes.extend_from_slice(b"FORGED-INJECTED");
        let mut subset_records = decode_container(&s.subset_container).expect("subset parses");
        subset_records[2] = PacketRecord {
            recv_mono_ns: 999,
            source: subset_records[2].source,
            bytes: forged_bytes,
        };
        let forged_subset = encode_container(&subset_records).expect("encode forged subset");

        // Keep valid container hashes but set entries to [0 from 0, 1 from 1,
        // 0 from 0]. The duplicate subset_index hides forged record 2.
        let mut forged_manifest = s.manifest.clone();
        forged_manifest.subset_sha256 = hex(&sha256(&forged_subset));
        forged_manifest.entries[2] = forged_manifest.entries[0].clone();

        let err = verify(&full, &forged_subset, &forged_manifest)
            .expect_err("forged subset must not verify");
        assert!(
            err.to_string().contains("exactly once"),
            "must fail on the bijection check, got: {err}"
        );
        // And the same forgery survives a manifest text round trip (the
        // attack hands `natnet_capture verify` a rendered file).
        let reparsed = Manifest::parse(&forged_manifest.render()).expect("parse");
        assert!(verify(&full, &forged_subset, &reparsed).is_err());
    }

    #[test]
    fn out_of_order_or_duplicate_full_index_fails_verification() {
        let full = full_image();
        let rule = SubsetRule {
            first_frames: 3,
            keep_command_replies: false,
        };
        let s = sanitize(&full, &rule).expect("sanitize");

        // Out of order: swap subset records 0 and 1 AND their manifest
        // bindings. Every record still resolves verbatim, but the subset
        // no longer preserves capture order — must be refused.
        let mut records = decode_container(&s.subset_container).expect("parses");
        records.swap(0, 1);
        let swapped_subset = encode_container(&records).expect("encode swapped subset");
        let mut swapped_manifest = s.manifest.clone();
        swapped_manifest.subset_sha256 = hex(&sha256(&swapped_subset));
        swapped_manifest.entries.swap(0, 1);
        for (i, e) in swapped_manifest.entries.iter_mut().enumerate() {
            e.subset_index = i;
        }
        let err = verify(&full, &swapped_subset, &swapped_manifest)
            .expect_err("reordered subset must not verify");
        assert!(err.to_string().contains("strictly ascending"), "{err}");

        // Duplicate: subset presents full packet 0 twice.
        let first = decode_container(&s.subset_container).expect("parses")[0].clone();
        let dup_subset =
            encode_container(&[first.clone(), first.clone()]).expect("encode duplicate subset");
        let dup_hash = hex(&sha256(&first.encode().expect("encode duplicate record")));
        let dup_manifest = Manifest {
            full_sha256: s.manifest.full_sha256.clone(),
            full_packet_count: s.manifest.full_packet_count,
            subset_sha256: hex(&sha256(&dup_subset)),
            rule: s.manifest.rule.clone(),
            entries: vec![
                ManifestEntry {
                    subset_index: 0,
                    full_index: 0,
                    record_sha256: dup_hash.clone(),
                },
                ManifestEntry {
                    subset_index: 1,
                    full_index: 0,
                    record_sha256: dup_hash,
                },
            ],
        };
        let err = verify(&full, &dup_subset, &dup_manifest)
            .expect_err("duplicated full packet must not verify");
        assert!(err.to_string().contains("strictly ascending"), "{err}");
    }

    #[test]
    fn selection_uses_only_framing_and_skips_runts() {
        let records = synthetic::multicast_fixture_records();
        let rule = SubsetRule {
            first_frames: 1,
            keep_command_replies: false,
        };
        let kept = select_subset(&records, &rule);
        assert_eq!(kept.len(), 1);
        let peeked = crate::capture::frame::peek(&records[kept[0]].bytes).expect("frame");
        assert_eq!(peeked.message_id, crate::capture::frame::MSG_FRAME_OF_DATA);
    }

    #[test]
    fn selection_stops_at_limit_plus_one_indices() {
        let records = synthetic::unicast_fixture_records();
        let selected = select_subset_with_limit(
            &records,
            &SubsetRule {
                first_frames: usize::MAX,
                keep_command_replies: true,
            },
            1,
        );
        assert_eq!(selected.len(), 2, "one extra index signals cap overflow");
        assert_eq!(selected, vec![0, 1]);
        assert!(
            !selection_matches_entries(
                &selected,
                &[ManifestEntry {
                    subset_index: 0,
                    full_index: 0,
                    record_sha256: "0".repeat(64),
                }]
            ),
            "verify's rule comparison refuses a selection that reached the cap"
        );
    }

    #[test]
    fn selection_keeps_command_replies_when_requested() {
        let records = synthetic::unicast_fixture_records();
        let kept = select_subset(
            &records,
            &SubsetRule {
                first_frames: 1,
                keep_command_replies: true,
            },
        );
        let ids: Vec<_> = kept
            .iter()
            .map(|&index| {
                crate::capture::frame::peek(&records[index].bytes)
                    .expect("selected packet has a frame header")
                    .message_id
            })
            .collect();
        assert_eq!(
            ids,
            vec![
                crate::capture::frame::MSG_SERVERINFO,
                crate::capture::frame::MSG_RESPONSE,
                crate::capture::frame::MSG_MODELDEF,
                crate::capture::frame::MSG_FRAME_OF_DATA,
            ]
        );
    }
}
