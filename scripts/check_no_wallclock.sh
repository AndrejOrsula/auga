#!/usr/bin/env bash
# Scan Rust under crates/ (including tests/examples; skip target/) for
# SystemTime::now, Instant::now, elapsed(), aliases and chrono/time clock reads.
# Joins multiline use/type items; oversized or unterminated items fail closed.
# Text scan does not expand macros or resolve indirect access; comments remain
# in the raw scan. Durations, constants and sleep alone are not clock reads.
# Exact-path/signal/reason allowlist entries must still match. Missing or
# undecidable inputs exit 2; stale entries and unpermitted reads exit 1.
# Usage: ./scripts/check_no_wallclock.sh [WORKSPACE_DIR] (default: repository root).

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="${1:-"$(dirname -- "$script_dir")"}"

if [[ ! -f "$workspace_dir/Cargo.toml" ]]; then
    echo "check_no_wallclock: no Cargo.toml at $workspace_dir" >&2
    exit 2
fi
if [[ ! -d "$workspace_dir/crates" ]]; then
    echo "check_no_wallclock: no crates/ directory at $workspace_dir" >&2
    exit 2
fi

python3 - "$workspace_dir" <<'PY'
import os
import re
import sys

workspace = sys.argv[1]
crates = os.path.join(workspace, "crates")

# Signal 3 and ITEM_START accept repeated literal attributes before an item.
ATTRS = r"(?:\#\[[^\]]*\]\s*)*"

SIGNALS = {
    # 1. The direct read. Substring on the `Type::now` pair, so
    #    `std::time::Instant::now` and a `use`d bare `Instant::now` both match.
    "std-clock-now": re.compile(r"\b(?:SystemTime|Instant)::now\b"),
    # 2. A second read through a stored instant.
    "elapsed-read": re.compile(
        r"\.elapsed\s*\(|\b(?:Instant|SystemTime)::elapsed\s*\("
    ),
    # 3. A binding that renames the clock type past signal 1.
    "clock-alias": re.compile(
        r"^\s*" + ATTRS + r"(?:pub(?:\([^)]*\))?\s+)?"
        r"use\s+[^;]*\b(?:Instant|SystemTime)\s+as\b"
        r"|"
        r"^\s*" + ATTRS + r"(?:pub(?:\([^)]*\))?\s+)?"
        r"type\s+\w+\s*=[^;]*\b(?:Instant|SystemTime)\b"
    ),
    # 4. The `chrono` / `time` read constructs, ahead of either dependency.
    "foreign-clock-now": re.compile(
        r"\b(?:Utc|Local)::now\b|\bnow_utc\s*\(|\bnow_local\s*\("
    ),
}

# Join formatted use/type items before checking aliases.
ITEM_START = re.compile(r"^\s*" + ATTRS + r"(?:pub(?:\([^)]*\))?\s+)?(?:use|type)\b")

# Track block-comment depth across lines. The joined scan also keeps the raw text.
COMMENT_LINE = "//"
COMMENT_OPEN = "/*"
COMMENT_CLOSE = "*/"

# Undecided items fail closed rather than disappearing from the scan.
ITEM_MAX_LINES = 64


def strip_comments(part, depth):
    """Remove comment text and return the remaining code and nesting depth."""
    code = []
    index = 0
    total = len(part)
    while index < total:
        pair = part[index : index + 2]
        if depth:
            if pair == COMMENT_OPEN:
                depth += 1
                index += 2
            elif pair == COMMENT_CLOSE:
                depth -= 1
                index += 2
            else:
                index += 1
        elif pair == COMMENT_OPEN:
            depth += 1
            index += 2
        elif pair == COMMENT_LINE:
            break
        else:
            code.append(part[index])
            index += 1
    return "".join(code), depth


def logical_items(lines):
    """Join use/type items; report items that lack a terminator within the bound."""
    items = []
    undecided = []
    index = 0
    total = len(lines)
    while index < total:
        if ITEM_START.match(lines[index]):
            start = index
            parts = [lines[index]]
            code_parts = []
            code_line, depth = strip_comments(lines[index], 0)
            code_parts.append(code_line)
            while (
                ";" not in code_parts[-1]
                and len(parts) < ITEM_MAX_LINES
                and index + 1 < total
            ):
                index += 1
                parts.append(lines[index])
                code_line, depth = strip_comments(lines[index], depth)
                code_parts.append(code_line)
            if ";" not in code_parts[-1]:
                why = (
                    f"the {ITEM_MAX_LINES}-line ITEM_MAX_LINES bound"
                    if len(parts) >= ITEM_MAX_LINES
                    else "end of file"
                )
                undecided.append((start + 1, len(parts), why))
                index += 1
                continue
            # Keep comments for parity with the raw scan; strip them for syntax spans.
            text = " ".join(part.strip() for part in parts)
            code = " ".join(part.strip() for part in code_parts)
            items.append((start + 1, text, code))
        index += 1
    return items, undecided


# Exact-path exceptions. Each entry lists its allowed signals and reason.
ALLOWLIST = {
    "crates/auga_cli/src/publish_replay.rs": (
        "cli-replay-pacing",
        {"std-clock-now"},
        "CLI replay pacing policy places recorded ROS replay pacing in the CLI; this monotonic "
        "Instant clock schedules publication deadlines and does not enter "
        "the replay fold or published data",
    ),
    "crates/auga_cli/tests/publish_replay.rs": (
        "cli-replay-process-test",
        {"std-clock-now"},
        "the CLI integration test uses a monotonic Instant clock for bounded "
        "process waiting; the test clock does not enter library behavior",
    ),
    "crates/auga_io/src/mocap/transport.rs": (
        "mocap-receive-boundary",
        {"std-clock-now", "elapsed-read"},
        "the live NatNet receive boundary establishes a monotonic session "
        "origin after negotiation and measures elapsed time immediately "
        "after each successful UDP read; a fitted SourceClock model maps "
        "the source-clock stamp, while an unestimated fallback retains the "
        "integer arrival; nominal-rate provenance never synthesizes a "
        "timestamp",
    ),
    "crates/auga_io/src/ros/transport.rs": (
        "ros-transport-bookkeeping",
        {"std-clock-now"},
        "`SystemTime::now()` fills the rmw_zenoh_cpp attachment's "
        "source-timestamp field under `SourceTimestamp::HostClock`; the "
        "module docs state that nothing in a published message is derived "
        "from it, `SourceTimestamp::Fixed` pins it for byte-exact tests, and "
        "the value reaches neither auga_core, auga_fusion nor the "
        "integration path",
    ),
    "crates/auga_io/examples/ros_publish.rs": (
        "example-binary",
        {"std-clock-now", "elapsed-read"},
        "the example bounds its publish loop by elapsed time; tests compile it, but "
        "users run it manually against a live `rmw_zenohd`. It is not part of "
        "a shipped artifact, and its output reaches neither fusion, a reference "
        "comparison nor the integration path",
    ),
    "crates/auga_bench/src/accuracy/timing.rs": (
        "bench-harness",
        {"std-clock-now", "elapsed-read"},
        "the benchmark measures latency with `time` and `Stopwatch`; wall-clock policy "
        "exempts this code. Its measured durations do not feed back into fusion "
        "or reference comparisons",
    ),
    "crates/auga_bench/src/accuracy/experiment.rs": (
        "bench-harness",
        {"elapsed-read"},
        "reads two `Stopwatch` values to report integrate/DEM stage wall time. "
        "The reported values feed neither reference comparisons nor fusion",
    ),
    "crates/auga_bench/src/capture/net.rs": (
        "bench-harness",
        {"std-clock-now", "elapsed-read"},
        "bounds a capture run by elapsed time and stamps each received frame "
        "with a monotonic receive offset; capture tooling, off every "
        "integration path",
    ),
}

# Scan Rust files under crates/; reject linked directories and skip target/.
rust_files = []
for dirpath, dirnames, filenames in os.walk(crates):
    linked_dirs = sorted(
        d for d in dirnames if os.path.islink(os.path.join(dirpath, d))
    )
    if linked_dirs:
        linked_path = os.path.relpath(
            os.path.join(dirpath, linked_dirs[0]), workspace
        )
        print(
            f"check_no_wallclock: FAIL — cannot parse {linked_path}: "
            "symlinked directory under crates/ is not traversed",
            file=sys.stderr,
        )
        sys.exit(2)
    dirnames[:] = sorted(d for d in dirnames if d != "target")
    for filename in sorted(filenames):
        if filename.endswith(".rs"):
            full = os.path.join(dirpath, filename)
            rust_files.append((os.path.relpath(full, workspace), full))
rust_files.sort()

if not rust_files:
    print(
        "check_no_wallclock: FAIL — no *.rs file under "
        f"{crates}; a guard that scans nothing must not pass",
        file=sys.stderr,
    )
    sys.exit(2)

# Read and scan each file. Unreadable or invalid UTF-8 input fails closed.
hits = {}  # rel path -> {signal -> [(lineno, text), ...]}
for rel, full in rust_files:
    try:
        with open(full, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        print(
            f"check_no_wallclock: FAIL — cannot parse {rel}: {exc}",
            file=sys.stderr,
        )
        sys.exit(2)
    for lineno, text in enumerate(lines, start=1):
        for signal, pattern in SIGNALS.items():
            if pattern.search(text):
                hits.setdefault(rel, {}).setdefault(signal, []).append(
                    (lineno, text.strip())
                )
    # Resolve chrono aliases before scanning their call sites.
    items, undecided = logical_items(lines)
    if undecided:
        print(
            "check_no_wallclock: FAIL — a `use`/`type` item did not reach its "
            "terminating `;`; the joined scan stops there, so this input is "
            "one the check could not decide:",
            file=sys.stderr,
        )
        for lineno, scanned, why in undecided:
            print(
                f"  {rel}:{lineno}: stopped at {why} after {scanned} line(s)",
                file=sys.stderr,
            )
        sys.exit(2)
    # Include nested paths, braced groups and raw identifier aliases.
    chrono_item = re.compile(r"\bchrono\b")
    chrono_alias = re.compile(r"\b(?:Utc|Local)\s+as\s+(?:r#)?([A-Za-z_]\w*)")
    foreign_now = re.compile(
        r"\b(?:Utc|Local)::now\b|\bnow_utc\s*\(|\bnow_local\s*\("
    )
    aliases = {
        match.group(1)
        for _start, joined_text, _joined_code in items
        if chrono_item.search(joined_text)
        for match in chrono_alias.finditer(joined_text)
    }
    for alias in sorted(aliases):
        alias_now = re.compile(r"\b" + re.escape(alias) + r"::now\b")
        for lineno, text in enumerate(lines, start=1):
            if alias_now.search(text) and not foreign_now.search(text):
                hits.setdefault(rel, {}).setdefault("foreign-clock-now", []).append(
                    (lineno, text.strip())
                )

    # Match aliases across joined items and avoid reporting one-line items twice.
    alias_pattern = SIGNALS["clock-alias"]
    alias_hits = hits.get(rel, {}).get("clock-alias", [])
    seen_alias_lines = {lineno for lineno, _text in alias_hits}
    for lineno, joined_text, joined_code in items:
        if lineno in seen_alias_lines:
            continue
        if not (alias_pattern.search(joined_text) or alias_pattern.search(joined_code)):
            continue
        hits.setdefault(rel, {}).setdefault("clock-alias", []).append(
            (lineno, joined_text.strip())
        )
        seen_alias_lines.add(lineno)
    if "clock-alias" in hits.get(rel, {}):
        hits[rel]["clock-alias"].sort()

# Every allowlisted path and signal must still be reachable.
scanned = {rel for rel, _ in rust_files}
stale = []
for rel, (rule, signals, _reason) in sorted(ALLOWLIST.items()):
    if rel not in scanned:
        stale.append(
            f"{rel}: allowlisted under `{rule}` but no such file is in the "
            "scanned population"
        )
        continue
    for signal in sorted(signals):
        if not hits.get(rel, {}).get(signal):
            stale.append(
                f"{rel}: allowlisted under `{rule}` for signal `{signal}`, "
                "which fires at no line of that file"
            )

if stale:
    print(
        "check_no_wallclock: FAIL — stale allowlist entries (every entry must "
        "be reachable, or the allowlist is a wish list):",
        file=sys.stderr,
    )
    for line in stale:
        print(f"  {line}", file=sys.stderr)
    sys.exit(1)

# Permit only the listed path/signal pairs.
offenders = []
permitted = 0
notes = []
for rel in sorted(hits):
    entry = ALLOWLIST.get(rel)
    for signal in sorted(hits[rel]):
        sites = hits[rel][signal]
        if entry is not None and signal in entry[1]:
            permitted += len(sites)
            notes.append(
                f"{rel}: {len(sites)} `{signal}` site(s) permitted "
                f"(`{entry[0]}`)"
            )
            continue
        for lineno, text in sites:
            offenders.append((rel, lineno, signal, text))

if offenders:
    print(
        "check_no_wallclock: FAIL — wall-clock reads outside the reviewed "
        "allowlist (wall-clock policy):",
        file=sys.stderr,
    )
    for rel, lineno, signal, text in sorted(offenders):
        print(f"  {rel}:{lineno}: [{signal}] {text}", file=sys.stderr)
    sys.exit(1)

for note in notes:
    print(f"check_no_wallclock: note — {note}")
print(
    f"check_no_wallclock: OK — {len(rust_files)} Rust files under crates/, "
    f"{permitted} wall-clock read sites, all {len(ALLOWLIST)} allowlisted "
    f"files reachable, {len(offenders)} unpermitted."
)
PY
