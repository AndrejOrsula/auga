#!/usr/bin/env bash
# Check auga_core's all-feature, all-target dependency graph for forbidden GPU,
# I/O, ML and async crates: cubecl*, burn*, tokio, rerun*, retina, rusty_h264,
# zune-*, wgpu, cudarc, *-sys and *_sys. blake3 is allowed; the native-deps
# check validates its `pure`-feature exception for upstream `cc`.
# Usage: ./scripts/check_core_purity.sh [WORKSPACE_DIR] (default: repository root).
# Requires a complete, current lockfile; Cargo metadata resolves offline.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="${1:-"$(dirname -- "$script_dir")"}"
manifest="$workspace_dir/Cargo.toml"

if [[ ! -f "$manifest" ]]; then
    echo "check_core_purity: no Cargo.toml at $workspace_dir" >&2
    exit 2
fi

metadata_json="$(mktemp "${TMPDIR:-/tmp}/auga-core-purity-metadata.XXXXXX")"
trap 'rm -f "$metadata_json"' EXIT

# Clear RUSTC_WRAPPER so metadata does not depend on a local compiler wrapper.
RUSTC_WRAPPER= cargo metadata --format-version 1 --all-features --offline --manifest-path "$manifest" >"$metadata_json"

python3 - "$metadata_json" <<'PY'
import json
import sys
from collections import deque

# The core crate's forbidden dependency list.
EXACT = {"tokio", "retina", "rusty_h264", "wgpu", "cudarc"}
PREFIXES = ("cubecl", "burn", "rerun", "zune-")
SYS_SUFFIXES = ("-sys", "_sys")


def violation(name):
    """The reason `name` is forbidden in auga_core's tree, or None."""
    if name in EXACT:
        return "on the core dependency denylist"
    for prefix in PREFIXES:
        if name.startswith(prefix):
            return f"matches forbidden pattern `{prefix}*`"
    for suffix in SYS_SUFFIXES:
        if name.endswith(suffix):
            return f"`*{suffix}` native-binding crate"
    return None


with open(sys.argv[1], encoding="utf-8") as fh:
    md = json.load(fh)

packages = {pkg["id"]: pkg for pkg in md["packages"]}
roots = [pkg["id"] for pkg in md["packages"] if pkg["name"] == "auga_core"]
if len(roots) != 1:
    print(
        f"check_core_purity: expected exactly one `auga_core` package, found {len(roots)}",
        file=sys.stderr,
    )
    sys.exit(2)

nodes = {node["id"]: node for node in (md.get("resolve") or {}).get("nodes") or []}
if roots[0] not in nodes:
    # Fail closed: without resolve data there is no tree to prove clean.
    print("check_core_purity: no resolve node for auga_core in cargo metadata", file=sys.stderr)
    sys.exit(2)

# Walk all dependency kinds reachable from auga_core.
seen = {roots[0]}
queue = deque([roots[0]])
while queue:
    for dep in nodes.get(queue.popleft(), {}).get("deps") or []:
        pkg_id = dep["pkg"]
        if pkg_id not in seen:
            seen.add(pkg_id)
            queue.append(pkg_id)

offenders = []
for pkg_id in seen:
    pkg = packages.get(pkg_id)
    if pkg is None:
        continue
    reason = violation(pkg["name"])
    if reason:
        offenders.append((pkg["name"], pkg["version"], reason))

if offenders:
    print(
        "check_core_purity: FAIL — forbidden crates in auga_core's dependency tree:",
        file=sys.stderr,
    )
    for name, version, reason in sorted(offenders):
        print(f"  {name} v{version}: {reason}", file=sys.stderr)
    sys.exit(1)

print(
    f"check_core_purity: OK — {len(seen)} packages in auga_core's tree; "
    "none matches the core dependency denylist."
)
PY
