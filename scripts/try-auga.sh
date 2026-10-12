#!/usr/bin/env bash
# try-auga.sh — try the whole recording path on this machine, no lab needed.
#
# Starts a SYNTHETIC Motive on loopback (crates/auga_cli/examples/
# loopback_motive.rs), records it with `auga run` (live panel on a terminal),
# writes the `auga inspect` text and HTML reports, then replays the session
# twice and checks both exports are byte-identical.
#
# Runs the deterministic synthetic session through the software path.
#
# Usage: scripts/try-auga.sh [OUT_DIR] [SECONDS]
#   OUT_DIR  where the take and reports go (default: a new /tmp/auga-try.*)
#   SECONDS  length of the synthetic take, 1 to 3600 (default 30)
# Environment: CARGO_TARGET_DIR (default /tmp/auga-try-target).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:-$(mktemp -d /tmp/auga-try.XXXXXX)}"
seconds="${2:-30}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/auga-try-target}"
# Cargo builds from the repository root; a relative directory means the
# caller's directory, as everywhere else on this command line.
case "$CARGO_TARGET_DIR" in
  /*) ;;
  *) CARGO_TARGET_DIR="$PWD/$CARGO_TARGET_DIR" ;;
esac
case "$seconds" in
  ''|*[!0-9]*) echo "try-auga: SECONDS must be a whole number from 1 to 3600" >&2; exit 2 ;;
esac
seconds="${seconds#"${seconds%%[!0]*}"}" # drop leading zeros
case "$seconds" in
  ''|?????*) echo "try-auga: SECONDS must be between 1 and 3600" >&2; exit 2 ;;
esac
if [ "$seconds" -lt 1 ] || [ "$seconds" -gt 3600 ]; then
  echo "try-auga: SECONDS must be between 1 and 3600" >&2
  exit 2
fi
mkdir -p "$out"
set -o noclobber
for f in demo.toml demo.augases demo.html replay1.augaexp replay2.augaexp loopback_motive.log; do
  if [ -e "$out/$f" ] || [ -L "$out/$f" ]; then
    echo "try-auga: $out/$f exists; choose a new OUT_DIR" >&2
    exit 1
  fi
done

echo "== building (release) into $CARGO_TARGET_DIR"
(cd "$root" && cargo build --release -q -p auga_cli --bin auga --example loopback_motive)
bin="$CARGO_TARGET_DIR/release"

echo "== starting the synthetic Motive (loopback 127.0.0.2)"
"$bin/examples/loopback_motive" --config-out "$out/demo.toml" --seconds "$seconds" >"$out/loopback_motive.log" 2>&1 &
sim=$!
cleanup() {
  local pid="$sim"
  local wait_status=0
  [ -n "$pid" ] || return 0
  if kill -0 "$pid" 2>/dev/null; then
    if ! kill "$pid" 2>/dev/null && kill -0 "$pid" 2>/dev/null; then
      echo "try-auga: could not stop simulator PID $pid" >&2
      return 1
    fi
  fi
  if wait "$pid" 2>/dev/null; then
    wait_status=0
  else
    wait_status=$?
  fi
  sim=
  if kill -0 "$pid" 2>/dev/null; then
    echo "try-auga: simulator PID $pid remains after wait (status $wait_status)" >&2
    return 1
  fi
}
trap cleanup EXIT
for _ in $(seq 1 100); do
  [ -s "$out/demo.toml" ] && break
  if ! kill -0 "$sim" 2>/dev/null; then
    cat "$out/loopback_motive.log" >&2
    exit 1
  fi
  sleep 0.1
done
[ -s "$out/demo.toml" ] || { echo "try-auga: simulator wrote no config" >&2; exit 1; }

echo "== recording ${seconds} s with auga run"
set +e
"$bin/auga" run --config "$out/demo.toml" --output "$out/demo.augases"
run_status=$?
set -e
if [ "$run_status" -eq 0 ]; then
  if wait "$sim"; then
    sim_status=0
  else
    sim_status=$?
    echo "try-auga: simulator exited with status $sim_status" >&2
    sim=
    exit "$sim_status"
  fi
  sim=
else
  if ! cleanup; then
    echo "try-auga: simulator cleanup failed after auga run status $run_status" >&2
  fi
fi
trap - EXIT
if [ ! -f "$out/demo.augases" ]; then
  echo "try-auga: auga run wrote no session (exit $run_status)" >&2
  if [ "$run_status" -ne 0 ]; then
    exit "$run_status"
  fi
  exit 1
fi

echo "== inspecting"
"$bin/auga" inspect --session "$out/demo.augases" --html "$out/demo.html"

echo "== replaying twice"
"$bin/auga" replay --session "$out/demo.augases" --output "$out/replay1.augaexp" >/dev/null
"$bin/auga" replay --session "$out/demo.augases" --output "$out/replay2.augaexp" >/dev/null
if cmp -s "$out/replay1.augaexp" "$out/replay2.augaexp"; then
  echo "replay: the two exports are byte-identical ($(wc -c <"$out/replay1.augaexp") bytes)"
else
  echo "replay: the two exports DIFFER" >&2
  exit 1
fi

echo
echo "Done (synthetic loopback, not Motive). auga run exited $run_status."
echo "Open the report:  xdg-open $out/demo.html"
exit "$run_status"
