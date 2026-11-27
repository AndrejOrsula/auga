#!/usr/bin/env bash
# Record synthetic motion on loopback, inspect it and compare two replays.
# Poses supply no terrain measurements or live-take evidence.
# Usage: scripts/try-auga.sh [OUT_DIR] [SECONDS] (default: temp dir, 30 s; 1–3600)
# CARGO_TARGET_DIR defaults to /tmp/auga-try-target.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:-$(mktemp -d /tmp/auga-try.XXXXXX)}"
seconds="${2:-30}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/auga-try-target}"
# Resolve the caller's build path before changing directories.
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

echo "Building demo"
(cd "$root" && cargo build --release -q -p auga_cli --bin auga --example loopback_motive)
bin="$CARGO_TARGET_DIR/release"

echo "Starting simulator"
"$bin/examples/loopback_motive" --config-out "$out/demo.toml" --seconds "$seconds" >"$out/loopback_motive.log" 2>&1 &
sim=$!
# Field 22 is the start time. Skip the command name, which can contain spaces or parentheses.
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
# A PID can be reused. Verify process identity before each signal.
sim_start="$(proc_start_time "$sim")" || sim_start=
sim_is_ours() {
  local now
  if [ -n "$sim_start" ]; then
    if now="$(proc_start_time "$1")"; then
      [ "$now" = "$sim_start" ]
      return
    fi
  fi
  # Fall back to the shell's current child-job table when /proc is unreadable.
  local job
  while IFS= read -r job; do
    [ "$job" = "$1" ] && return 0
  done < <(jobs -p)
  return 1
}
sim_exited() {
  ! kill -0 "$1" 2>/dev/null
}
poll_sim_exit() {
  local pid="$1" polls="${2:-20}" count
  for ((count = 0; count < polls; count++)); do
    sim_exited "$pid" && return 0
    sleep 0.1
  done
  sim_exited "$pid"
}
# loopback_motive streams two more seconds. Allow two extra seconds under load.
sim_tail_polls=40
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
finish_simulator() {
  local pid="$sim" grace="${1:-20}" wait_status
  [ -n "$pid" ] || return 0

  # Wait only after exit is confirmed.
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
  # Accept 143 only for our own TERM. Keep external signals and KILL as failures.
  if [ "$wait_status" -eq 143 ] && [ "$sim_signalled" = TERM ]; then
    echo "try-auga: stopped the streaming simulator with TERM"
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

echo "Recording: ${seconds} s"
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

echo "Inspecting"
"$bin/auga" inspect --session "$out/demo.augases" --html "$out/demo.html"

echo "Comparing replays"
"$bin/auga" replay --session "$out/demo.augases" --output "$out/replay1.augaexp" >/dev/null
"$bin/auga" replay --session "$out/demo.augases" --output "$out/replay2.augaexp" >/dev/null
if cmp -s "$out/replay1.augaexp" "$out/replay2.augaexp"; then
  echo "replay: exports match byte for byte ($(wc -c <"$out/replay1.augaexp") bytes)"
else
  echo "replay: the exports differ" >&2
  exit 1
fi

echo
echo "Run status: $run_status"
echo "HTML report: $out/demo.html"
exit "$run_status"
