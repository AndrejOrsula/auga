//! Standing guard for the session seam's `compile_fail` pair.
//!
//! The pair in [`auga_core::Recorder`]'s documentation is the shipped oracle
//! for "a caller holding only `&mut dyn Recorder` cannot record a
//! calibration": the fence must fail to compile, and its companion — one
//! identifier apart — must compile. Between them they detect a `Calibration`
//! variant in any shape, and a rename or an import that rots.
//!
//! What they cannot detect is a typo in the fence's **own** guarded token.
//! `SessionEvent::Calibraton` and `SessionEvent::Calibration` are both absent
//! from the enum and both raise `E0599`, so the fence stays green on stable,
//! under `RUSTC_BOOTSTRAP=1` and on nightly — and a fence whose token no
//! longer names its subject is dead: the real variant can land and it will
//! say nothing.
//!
//! While the variant is absent the typo reads the same to the compiler, which
//! is the whole window the fence is meant to cover; the two diverge only once
//! the variant lands, after the event the fence exists to announce. Measured:
//! with the token typo'd, and with the fence retargeted to another absent
//! name, the pair stays green on stable and under `RUSTC_BOOTSTRAP=1`. This
//! guard catches both by reading the fence as text — deliberately mechanical,
//! in the same spirit as
//! `hull_code_never_names_a_terrain_or_evidence_type` and
//! `scripts/check_core_purity.sh`.
//!
//! The compile-fail pair also needs the feature matrix: run
//! `cargo test -p auga_core --doc --locked` and
//! `cargo test -p auga_core --doc --no-default-features --locked`. The latter
//! catches a `Calibration` variant gated out of the default feature set;
//! `--all-targets` does not include doctests.
//!
//! If this public API changes, update the test in the same change. The
//! token is pinned so accidental edits are caught.

/// The exact line the fence exists to hold. A typo anywhere in it — in the
/// token, the path or the pattern — fails here.
const GUARDED: &str = "matches!(e, SessionEvent::Calibration { .. })";

/// The single identifier the companion substitutes, and what it substitutes.
const DELTA: (&str, &str) = ("Calibration", "Clock");

/// Returns `(info string, body lines)` for every fenced block in a `///`
/// doc comment, in source order.
fn fenced_blocks(source: &str) -> Vec<(String, Vec<String>)> {
    let mut blocks = Vec::new();
    let mut open: Option<(String, Vec<String>)> = None;
    for line in source.lines() {
        let Some(doc) = line.trim_start().strip_prefix("///") else {
            continue;
        };
        let doc = doc.strip_prefix(' ').unwrap_or(doc);
        if let Some(info) = doc.strip_prefix("```") {
            match open.take() {
                None => open = Some((info.trim().to_string(), Vec::new())),
                Some(block) => blocks.push(block),
            }
        } else if let Some((_, body)) = open.as_mut() {
            body.push(doc.to_string());
        }
    }
    assert!(open.is_none(), "unterminated fence in seam/session.rs");
    blocks
}

#[test]
fn session_fence_and_companion_differ_by_exactly_the_guarded_token() {
    const SOURCE: &str = include_str!("../src/seam/session.rs");
    let blocks = fenced_blocks(SOURCE);

    // Non-vacuity: the extraction really found the pair, rather than walking
    // past it and comparing two empty vectors.
    assert_eq!(
        blocks.len(),
        2,
        "seam/session.rs must carry exactly the fence and its companion"
    );
    let (fence_info, fence) = &blocks[0];
    let (companion_info, companion) = &blocks[1];
    assert_eq!(fence_info, "compile_fail,E0599");
    assert_eq!(companion_info, "");
    assert!(fence.iter().any(|l| l.contains("matches!")));
    assert!(companion.iter().any(|l| l.contains("matches!")));

    // The fence still names the variant the contract names.
    assert!(
        fence.iter().any(|l| l.trim() == GUARDED),
        "the fence no longer contains `{GUARDED}` — a fence whose token does \
         not name its subject is green forever, and the compiler cannot see it"
    );

    // And the pair really is a single-delta pair: the companion is the fence
    // with one identifier substituted, so the fence's failure is attributable
    // to that identifier and to nothing else the two snippets share.
    let expected: Vec<String> = fence
        .iter()
        .map(|line| line.replace(DELTA.0, DELTA.1))
        .collect();

    // The substitution is not a no-op — checked on the text it produced, not
    // on the constants. Equal halves and a `DELTA.0` that does not occur in
    // the fence both land here as `expected == fence`, which would let the
    // companion be the fence itself and attribute nothing.
    assert_ne!(
        expected, *fence,
        "substituting `{}` -> `{}` changed nothing, so the pair would \
         attribute nothing",
        DELTA.0, DELTA.1
    );
    assert_eq!(
        companion, &expected,
        "the companion must be the fence with `{}` -> `{}` and no other edit",
        DELTA.0, DELTA.1
    );
}
