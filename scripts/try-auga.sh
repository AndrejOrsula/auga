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
  ''|*[!0123456789]*) echo "try-auga: SECONDS must be a whole number from 1 to 3600" >&2; exit 2 ;;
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
# The start time (field 22 of /proc/<pid>/stat, clock ticks since boot) of
# the process now holding PID $1. The command name (field 2) may contain
# spaces and parentheses, so fields are counted after its last ')'.
proc_start_time() {
  local stat
  local -a fields
  IFS= read -r stat 2>/dev/null <"/proc/$1/stat" || return 1
  read -r -a fields <<<"${stat##*) }"
  [ "${#fields[@]}" -ge 20 ] || return 1
  case "${fields[19]}" in
    ''|*[!0123456789]*) return 1 ;;
  esac
  printf '%s\n' "${fields[19]}"
}
# Once the simulator exits, bash reaps it and its PID can be reused by an
# unrelated process. Prefer the /proc start time; when /proc cannot be read,
# use Bash's own child-job table as the identity check before each signal.
sim_start="$(proc_start_time "$sim")" || sim_start=
sim_is_ours() {
  local now
  if [ -n "$sim_start" ]; then
    if now="$(proc_start_time "$1")"; then
      [ "$now" = "$sim_start" ]
      return
    fi
  fi
  # /proc is unreadable (or unavailable). jobs -p is Bash's record of child
  # jobs started by this shell. Use it afresh for every signal.
  local job
  while IFS= read -r job; do
    [ "$job" = "$1" ] && return 0
  done < <(jobs -p)
  return 1
}
sim_exited() {
  ! kill -0 "$1" 2>/dev/null
}
# Polls up to $2 times (default 20), 0.1 s apart, for the simulator to exit.
poll_sim_exit() {
  local pid="$1" polls="${2:-20}" count
  for ((count = 0; count < polls; count++)); do
    sim_exited "$pid" && return 0
    sleep 0.1
  done
  sim_exited "$pid"
}
# After a complete take the simulator keeps streaming a tail of 2 x rate
# frames, one frame period apart (crates/auga_cli/examples/loopback_motive.rs):
# two seconds at any rate, longer on a loaded host. Wait for the tail plus
# two seconds of margin before signalling it.
sim_tail_polls=40
# The signal this script last delivered to the simulator, if any.
sim_signalled=
signal_sim() {
  local signal="$1" pid="$sim"
  if ! sim_is_ours "$pid"; then
    echo "try-auga: cannot verify simulator PID $pid before $signal; refusing signal" >&2
    return 1
  fi
  if kill "-$signal" "$pid" 2>/dev/null; then
    sim_signalled="$signal"
  elif ! sim_exited "$pid"; then
    echo "try-auga: could not send $signal to simulator PID $pid" >&2
    return 1
  fi
}
# Reaps the simulator into $sim_status, first waiting up to $1 polls
# (default 20) for it to exit by itself.
finish_simulator() {
  local pid="$sim" grace="${1:-20}" wait_status
  [ -n "$pid" ] || return 0

  # Never use wait as a timeout mechanism: first observe exit for a bounded
  # interval, then escalate, polling after each signal before calling wait.
  if ! poll_sim_exit "$pid" "$grace"; then
    if ! signal_sim TERM; then return 1; fi
    if ! poll_sim_exit "$pid"; then
      if ! signal_sim KILL; then return 1; fi
      if ! poll_sim_exit "$pid"; then
        echo "try-auga: simulator PID $pid remains after KILL" >&2
        return 1
      fi
    fi
  fi
  if wait "$pid" 2>/dev/null; then
    wait_status=0
  else
    wait_status=$?
  fi
  # 143 = 128 + SIGTERM: the simulator ended on this script's own cleanup
  # TERM, which is expected. Any other nonzero status, including a TERM from
  # elsewhere or a KILL after TERM went unanswered, is still a failure.
  if [ "$wait_status" -eq 143 ] && [ "$sim_signalled" = TERM ]; then
    echo "try-auga: the simulator was still streaming; stopped it with TERM"
    wait_status=0
  fi
  sim_status=$wait_status
  sim=
  return 0
}
cleanup() {
  [ -n "$sim" ] || return 0
  finish_simulator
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
  if ! finish_simulator "$sim_tail_polls"; then
    echo "try-auga: simulator cleanup failed" >&2
    exit 1
  fi
  if [ "$sim_status" -ne 0 ]; then
    echo "try-auga: simulator exited with status $sim_status" >&2
    exit "$sim_status"
  fi
else
  if ! cleanup; then
    echo "try-auga: simulator cleanup failed after auga run status $run_status" >&2
    exit 1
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
