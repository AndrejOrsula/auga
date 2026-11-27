#!/usr/bin/env bash
# Test wall-clock scanning and allowlist failures in a temporary workspace copy; runs no Cargo command.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname -- "$script_dir")"
check="$script_dir/check_no_wallclock.sh"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/auga-no-wallclock-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

fail() {
    echo "test_check_no_wallclock: FAIL — $1" >&2
    exit 1
}

new_copy() {
    copy="$tmp/$1"
    mkdir -p "$copy"
    cp "$repo_root/Cargo.toml" "$copy/"
    cp -r "$repo_root/crates" "$copy/"
}

inject() {
    local copy="$1" rel="$2"
    shift 2
    printf '%s\n' "$@" >>"$copy/$rel"
}

run_check() { # run_check COPY_DIR -> $rc, $out
    rc=0
    out="$("$check" "$1" 2>&1)" || rc=$?
}

permitted_count() {
    sed -n 's/.*Rust files under crates\/, \([0-9][0-9]*\) wall-clock read sites.*/\1/p' <<<"$out"
}

# --- Scenario 0: the untouched copy must pass, with its notes ---------------
new_copy "clean"
run_check "$copy"
[[ $rc -eq 0 ]] || fail "check rejected the clean workspace copy: $out"
grep -q "check_no_wallclock: OK — " <<<"$out" || fail "clean pass without the OK line: $out"
for f in crates/auga_io/src/mocap/transport.rs crates/auga_io/src/ros/transport.rs \
         crates/auga_io/examples/ros_publish.rs crates/auga_bench/src/accuracy/timing.rs \
         crates/auga_bench/src/accuracy/experiment.rs crates/auga_bench/src/capture/net.rs \
         crates/auga_cli/src/publish_replay.rs crates/auga_cli/tests/publish_replay.rs; do
    grep -q "note — $f" <<<"$out" || fail "clean pass without a note for $f: $out"
done
clean_permitted="$(permitted_count)"
[[ -n "$clean_permitted" ]] || fail "could not parse the permitted-site count out of: $out"

# --- Scenario 1: signal std-clock-now, `Instant::now` -----------------------
new_copy "instant-now"
inject "$copy" crates/auga_core/src/lib.rs 'fn injected_instant() { let _t = std::time::Instant::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unpermitted Instant::now in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"
grep -q "std-clock-now" <<<"$out" || fail "failure did not name signal std-clock-now: $out"

# --- Scenario 2: signal std-clock-now, `SystemTime::now` --------------------
new_copy "systemtime-now"
inject "$copy" crates/auga_fusion/src/lib.rs 'fn injected_systemtime() { let _t = SystemTime::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unpermitted SystemTime::now in auga_fusion did not exit exactly 1 (rc=$rc): $out"
grep -q "crates/auga_fusion/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"
grep -q "std-clock-now" <<<"$out" || fail "failure did not name signal std-clock-now: $out"

# --- Scenario 3: signal elapsed-read ----------------------------------------
new_copy "elapsed"
inject "$copy" crates/auga_core/src/lib.rs 'fn injected_elapsed(start: &Instant) -> u128 { start.elapsed().as_nanos() }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unpermitted .elapsed() read in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "elapsed-read" <<<"$out" || fail "failure did not name signal elapsed-read: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 4: signal clock-alias (the read no other signal matches) ------
new_copy "alias"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::Instant as Tick;' \
    'fn injected_alias() { let _t = Tick::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an aliased clock import in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 5: signal foreign-clock-now -----------------------------------
new_copy "foreign"
inject "$copy" crates/auga_core/src/lib.rs 'fn injected_chrono() { let _t = Utc::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unpermitted Utc::now in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "failure did not name signal foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 6: out-of-class control — none of these is a clock READ -------
new_copy "out-of-class"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::Duration;' \
    'use std::time::UNIX_EPOCH;' \
    'fn injected_duration() -> Duration { Duration::from_secs(60) }' \
    'fn injected_binding(elapsed: u64) -> u64 { elapsed + 1 }' \
    'fn injected_sleep() { std::thread::sleep(Duration::from_millis(1)); }' \
    '/// A doc line mentioning std::time and the word elapsed.'
run_check "$copy"
[[ $rc -eq 0 ]] || fail "check flagged an out-of-class construct (Duration / std::time import / a binding named elapsed / sleep): $out"
[[ "$(permitted_count)" == "$clean_permitted" ]] || fail "out-of-class injection moved the permitted-site count: $out"

# --- Scenario 7: an allowlist entry permitting an otherwise-caught site -----
new_copy "allowlisted-extra"
inject "$copy" crates/auga_io/src/mocap/transport.rs 'fn injected_mocap_hook() { let _t = Instant::now(); }'
run_check "$copy"
[[ $rc -eq 0 ]] || fail "check rejected an extra Instant::now in the allowlisted receive boundary: $out"
got="$(permitted_count)"
[[ "$got" == "$((clean_permitted + 1))" ]] ||
    fail "permitted-site count did not rise by exactly 1 (clean $clean_permitted, got $got): $out"

# --- Scenario 8: the allowlist is per SIGNAL, not per file ------------------
new_copy "wrong-signal"
inject "$copy" crates/auga_io/src/ros/transport.rs \
    'fn injected_elapsed(start: &Instant) -> u128 { start.elapsed().as_nanos() }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an .elapsed() read in a file allowlisted for std-clock-now only did not exit exactly 1 (rc=$rc): $out"
grep -q "elapsed-read" <<<"$out" || fail "failure did not name signal elapsed-read: $out"
grep -q "crates/auga_io/src/ros/transport.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 9: stale allowlist — path present, signal dead ----------------
new_copy "stale-signal"
: >"$copy/crates/auga_bench/src/accuracy/experiment.rs"
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an allowlist entry whose signal fires nowhere did not exit exactly 1 (rc=$rc): $out"
grep -q "stale allowlist" <<<"$out" || fail "failure did not say the allowlist is stale: $out"
grep -q "crates/auga_bench/src/accuracy/experiment.rs" <<<"$out" || fail "stale failure did not name the file: $out"
grep -q "elapsed-read" <<<"$out" || fail "stale failure did not name the dead signal: $out"

# --- Scenario 10: stale allowlist — path gone -------------------------------
new_copy "stale-path"
rm -f "$copy/crates/auga_bench/src/capture/net.rs"
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an allowlist entry naming a deleted file did not exit exactly 1 (rc=$rc): $out"
grep -q "no such file" <<<"$out" || fail "stale failure did not report the missing path: $out"
grep -q "crates/auga_bench/src/capture/net.rs" <<<"$out" || fail "stale failure did not name the path: $out"

# --- Scenario 11: unparsable input, exit code exactly 2 ---------------------
new_copy "unparsable"
printf '// \xff\xfe not utf-8\n' >"$copy/crates/auga_core/src/injected_binary.rs"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "unparsable *.rs did not fail closed with exit 2 (rc=$rc): $out"
grep -q "cannot parse" <<<"$out" || fail "unparsable failure did not say so: $out"

# --- Scenario 12: no crates/ directory, exit code exactly 2 -----------------
new_copy "no-crates"
rm -rf "$copy/crates"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "a workspace with no crates/ did not fail closed with exit 2 (rc=$rc): $out"
grep -q "no crates/ directory" <<<"$out" || fail "missing-crates failure did not say so: $out"

# --- Scenario 13: crates/ present but empty, exit code exactly 2 ------------
new_copy "no-rust"
rm -rf "$copy/crates"
mkdir -p "$copy/crates/placeholder"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "a crates/ tree with no *.rs did not fail closed with exit 2 (rc=$rc): $out"
grep -q "no \*.rs file under" <<<"$out" || fail "empty-population failure did not say so: $out"

# --- Scenario 14: no Cargo.toml, exit code exactly 2 ------------------------
new_copy "no-manifest"
rm -f "$copy/Cargo.toml"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "a directory with no Cargo.toml did not fail closed with exit 2 (rc=$rc): $out"
grep -q "no Cargo.toml at" <<<"$out" || fail "missing-manifest failure did not say so: $out"

# --- Scenario 15: signal clock-alias, the `type` alternative ----------------
new_copy "type-alias"
inject "$copy" crates/auga_core/src/lib.rs \
    'type Tick = std::time::Instant;' \
    'fn injected_type_alias() { let _t = Tick::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a 'type' clock alias in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 16: the alias on a CONTINUATION line of a multi-line group ----
new_copy "alias-multiline"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::{' \
    '    Duration as Dur, Instant as Tick, SystemTime as Wall, TryFromFloatSecsError as SecsError,' \
    '    UNIX_EPOCH as EpochStart,' \
    '};' \
    'pub fn host_drift_ns(deadline: Tick, budget_secs: f64) -> Result<u128, SecsError> {' \
    '    let now = Tick::now();' \
    '    let wall = Wall::now();' \
    '    let since_epoch = wall.duration_since(EpochStart).unwrap_or(Dur::ZERO);' \
    '    let budget = Dur::try_from_secs_f64(budget_secs)?;' \
    '    Ok(deadline.saturating_duration_since(now).as_nanos()' \
    '        + since_epoch.as_nanos()' \
    '        + budget.as_nanos())' \
    '}'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "aliases on a continuation line of a multi-line use group did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 17: signal foreign-clock-now, the `Local` alternative ---------
new_copy "foreign-local"
inject "$copy" crates/auga_core/src/lib.rs 'fn injected_chrono_local() { let _t = Local::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unpermitted Local::now in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "failure did not name signal foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 18: signal foreign-clock-now, the `time` crate's `now_utc` ----
new_copy "foreign-now-utc"
inject "$copy" crates/auga_core/src/lib.rs 'fn injected_time_utc() { let _t = OffsetDateTime::now_utc(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unpermitted now_utc() in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "failure did not name signal foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 19: signal foreign-clock-now, the `time` crate's `now_local` --
new_copy "foreign-now-local"
inject "$copy" crates/auga_core/src/lib.rs 'fn injected_time_local() { let _t = OffsetDateTime::now_local().unwrap(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unpermitted now_local() in auga_core did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "failure did not name signal foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 20: signal elapsed-read with whitespace before the paren ------
new_copy "elapsed-space"
inject "$copy" crates/auga_core/src/lib.rs \
    'fn injected_elapsed_ws(start: &SomeClock) -> u128 { start.elapsed ().as_nanos() }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an .elapsed () read with a space did not exit exactly 1 (rc=$rc): $out"
grep -q "elapsed-read" <<<"$out" || fail "failure did not name signal elapsed-read: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 21: `target` components are not source ------------------------
new_copy "target-skip"
mkdir -p "$copy/crates/auga_core/target/debug/build/generated"
printf 'fn generated() { let _t = std::time::Instant::now(); }\n' \
    >"$copy/crates/auga_core/target/debug/build/generated/out.rs"
run_check "$copy"
[[ $rc -eq 0 ]] || fail "a build artifact under crates/auga_core/target/ was scanned as source: $out"
[[ "$(permitted_count)" == "$clean_permitted" ]] || fail "a file under target/ moved the permitted-site count: $out"

# --- Scenario 22: unreadable input — the OSError arm, exit code exactly 2 ---
new_copy "unreadable"
ln -s ./no_such_target_file "$copy/crates/auga_core/src/injected_dangling.rs"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "an unreadable *.rs did not fail closed with exit 2 (rc=$rc): $out"
grep -q "cannot parse" <<<"$out" || fail "unreadable failure did not say so: $out"

# --- Scenario 23: a `type` alias split after its `=` ------------------------
new_copy "type-alias-split"
inject "$copy" crates/auga_core/src/lib.rs \
    'pub type MonotonicReadingSourceForTheIntegrationPathAndItsGoldens =' \
    '    std::time::Instant;' \
    'fn injected_split_type_alias() {' \
    '    let _t = MonotonicReadingSourceForTheIntegrationPathAndItsGoldens::now();' \
    '}'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a type clock alias split after its = did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 24: a `;` inside a trailing comment must not end the item -----
new_copy "alias-comment-semicolon"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::{ // keep this group sorted; rustfmt will rewrap it' \
    '    Duration as Dur, Instant as Tick, SystemTime as Wall,' \
    '};' \
    'fn injected_commented_group(d: Dur) { let _ = (Tick::now(), Wall::now(), d); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a ; inside a trailing comment ended the use item early (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 25: a `;` inside a BLOCK comment must not end the item -------
new_copy "alias-block-comment-semicolon"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::{' \
    '    /* keep this group sorted; rustfmt rewraps it otherwise */' \
    '    Duration as Dur, Instant as Tick, SystemTime as Wall,' \
    '};' \
    'fn injected_block_comment_group(d: Dur) { let _ = (Tick::now(), Wall::now(), d); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a ; inside a /* */ comment ended the use item early (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 26: a block comment SPANNING two lines ------------------------
new_copy "alias-block-comment-multiline"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::{' \
    '    /* keep this group sorted' \
    '       or rustfmt; rewraps it otherwise */' \
    '    Duration as Dur, Instant as Tick, SystemTime as Wall,' \
    '};' \
    'fn injected_multiline_comment_group(d: Dur) { let _ = (Tick::now(), Wall::now(), d); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a block comment spanning two lines hid the aliases below it (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 27: a NESTED block comment, the `;` after the inner close -----
new_copy "alias-block-comment-nested"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::{' \
    '    /* sorted /* by hand */ ; do not rewrap */' \
    '    Duration as Dur, Instant as Tick, SystemTime as Wall,' \
    '};' \
    'fn injected_nested_comment_group(d: Dur) { let _ = (Tick::now(), Wall::now(), d); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a nested block comment released a ; and ended the item early (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 28: an attribute on the same line as its `use` ---------------
new_copy "alias-same-line-attribute"
inject "$copy" crates/auga_core/src/lib.rs \
    '/// Host-clock compatibility shim.' \
    '#[rustfmt::skip]' \
    'pub mod injected_host_compat {' \
    '    #[cfg(unix)] use std::time::Instant as Tick;' \
    '    /// Bounds an integration step by host elapsed time.' \
    '    #[cfg(unix)] pub fn drift_ns(deadline: Tick) -> u128 {' \
    '        let now = Tick::now();' \
    '        deadline.saturating_duration_since(now).as_nanos()' \
    '    }' \
    '}'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an alias behind a same-line attribute did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 29: an attributed MULTI-LINE group, alias on a continuation ---
new_copy "alias-attributed-group"
inject "$copy" crates/auga_core/src/lib.rs \
    '#[rustfmt::skip]' \
    'pub mod injected_host_compat_group {' \
    '    #[cfg(unix)] use std::time::{' \
    '        Duration as Dur,' \
    '        Instant as Tick,' \
    '    };' \
    '    #[cfg(unix)] pub fn drift_ns(deadline: Tick, budget: Dur) -> u128 {' \
    '        let now = Tick::now();' \
    '        deadline.saturating_duration_since(now).as_nanos() + budget.as_nanos()' \
    '    }' \
    '}'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an alias on a continuation line of an attributed group did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 30: an item longer than ITEM_MAX_LINES fails CLOSED ----------
new_copy "item-over-bound"
{
    printf 'pub use std::time::{\n'
    for i in $(seq 0 69); do printf '    Duration as DurationAliasNumber%03d,\n' "$i"; done
    printf '    Instant as Tick,\n};\n'
    printf 'pub fn injected_over_bound(deadline: Tick) -> u128 {\n'
    printf '    let now = Tick::now();\n'
    printf '    deadline.saturating_duration_since(now).as_nanos()\n}\n'
} >>"$copy/crates/auga_core/src/lib.rs"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "a use item longer than ITEM_MAX_LINES did not fail closed with exit 2 (rc=$rc): $out"
grep -q "could not decide" <<<"$out" || fail "the over-bound failure did not say the check could not decide: $out"
grep -q "ITEM_MAX_LINES bound" <<<"$out" || fail "the over-bound failure did not name the bound it stopped at: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "the over-bound failure did not name the file: $out"

# --- Scenario 31: an item that reaches END OF FILE unterminated ------------
new_copy "item-unterminated"
printf 'use std::time::{\n    Duration as Dur,\n    Instant as Tick,\n' \
    >"$copy/crates/auga_core/src/injected_truncated.rs"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "an item running to end of file did not fail closed with exit 2 (rc=$rc): $out"
grep -q "end of file" <<<"$out" || fail "the unterminated failure did not say end of file: $out"
grep -q "crates/auga_core/src/injected_truncated.rs:1:" <<<"$out" || fail "the unterminated failure did not name the file and line: $out"

# --- Scenario 32: one offending item is reported ONCE, not twice -----------
new_copy "alias-reported-once"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::{Duration as Dur, Instant as Tick, SystemTime as Wall};' \
    'fn injected_once(d: Dur) { let _ = (Tick::now(), Wall::now(), d); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a one-line aliased group did not exit exactly 1 (rc=$rc): $out"
alias_lines="$(grep -c "clock-alias" <<<"$out")"
[[ "$alias_lines" -eq 1 ]] ||
    fail "one aliased item was reported $alias_lines times, not once — the raw pass and the joined pass both reported it: $out"

# --- Scenario 33: an attribute on the same line as a `type` alias ----------
new_copy "type-alias-same-line-attribute"
inject "$copy" crates/auga_core/src/lib.rs \
    '#[rustfmt::skip]' \
    'pub mod injected_host_compat_type {' \
    '    #[cfg(unix)] type Tick = std::time::Instant;' \
    '    #[cfg(unix)] pub fn drift_ns(deadline: Tick) -> u128 {' \
    '        let now = Tick::now();' \
    '        deadline.saturating_duration_since(now).as_nanos()' \
    '    }' \
    '}'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an attributed type clock alias did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 34: a SystemTime `use` alias STANDING ALONE ------------------
new_copy "systemtime-use-alias-alone"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::SystemTime as Wall;' \
    'fn injected_wall_alias() -> Wall { Wall::now() }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a lone SystemTime use alias did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 35: a SystemTime `type` alias STANDING ALONE -----------------
new_copy "systemtime-type-alias-alone"
inject "$copy" crates/auga_core/src/lib.rs \
    'type Wall = std::time::SystemTime;' \
    'fn injected_wall_type_alias() -> Wall { Wall::now() }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a lone SystemTime type alias did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "failure did not name signal clock-alias: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "failure did not name the file: $out"

# --- Scenario 36: an `as` that renames a NON-clock member ------------------
new_copy "non-clock-as-in-same-item"
inject "$copy" crates/auga_core/src/lib.rs \
    'use std::time::{Instant, Duration as D};' \
    'fn injected_non_clock_alias(deadline: Instant, budget: D) -> (Instant, D) { (deadline, budget) }'
run_check "$copy"
[[ $rc -eq 0 ]] || fail "an as that renames a non-clock member did not exit exactly 0 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" && fail "the check named clock-alias on an item whose as renames Duration: $out"
sites="$(permitted_count)"
[[ "$sites" == "$clean_permitted" ]] ||
    fail "the non-clock alias moved the permitted-site count from $clean_permitted to $sites: $out"

# --- Scenario 37: an unreadable allowlisted mocap source -------------------
new_copy "mocap-permission"
chmod 000 "$copy/crates/auga_io/src/mocap/transport.rs"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "an unreadable allowlisted mocap source did not fail closed with exit 2 (rc=$rc): $out"
grep -q "cannot parse" <<<"$out" || fail "unreadable mocap source did not report cannot parse: $out"
grep -q "crates/auga_io/src/mocap/transport.rs" <<<"$out" || fail "unreadable mocap source did not name the path: $out"

# --- Scenario 38: an unallowlisted nearby mocap source ---------------------
new_copy "mocap-nearby"
cp "$copy/crates/auga_io/src/mocap/transport.rs" "$copy/crates/auga_io/src/mocap/transport-nearby.rs"
inject "$copy" crates/auga_io/src/mocap/transport-nearby.rs 'fn injected_nearby_hook() { let _t = Instant::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a nearby unallowlisted mocap source did not exit exactly 1 (rc=$rc): $out"
grep -q "std-clock-now" <<<"$out" || fail "nearby mocap source failure did not name std-clock-now: $out"
grep -q "crates/auga_io/src/mocap/transport-nearby.rs:" <<<"$out" ||
    fail "nearby mocap source failure did not name the path: $out"

# --- Scenario 39: an unallowed signal in the allowlisted mocap source ------
new_copy "mocap-unallowed"
inject "$copy" crates/auga_io/src/mocap/transport.rs \
    'use std::time::Instant as MocapTick;' \
    'fn injected_mocap_alias() { let _t = MocapTick::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unallowed mocap signal did not exit exactly 1 (rc=$rc): $out"
grep -q "clock-alias" <<<"$out" || fail "unallowed mocap signal failure did not name clock-alias: $out"
grep -q "crates/auga_io/src/mocap/transport.rs:" <<<"$out" ||
    fail "unallowed mocap signal failure did not name the path: $out"

# --- Scenario 40: the new mocap allowlist entry is stale -------------------
new_copy "mocap-stale"
: > "$copy/crates/auga_io/src/mocap/transport.rs"
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an emptied allowlisted mocap source did not exit exactly 1 (rc=$rc): $out"
grep -q "stale" <<<"$out" || fail "emptied mocap allowlist entry did not report stale: $out"
grep -q "crates/auga_io/src/mocap/transport.rs" <<<"$out" ||
    fail "emptied mocap allowlist entry did not name the path: $out"
grep -q "elapsed-read\|std-clock-now" <<<"$out" || fail "emptied mocap allowlist entry did not name its signal: $out"

# --- Scenario 41: nearby CLI path remains unallowlisted --------------------
new_copy "cli-nearby"
cp "$copy/crates/auga_cli/src/publish_replay.rs" "$copy/crates/auga_cli/src/publish_replay-nearby.rs"
inject "$copy" crates/auga_cli/src/publish_replay-nearby.rs 'fn injected_nearby_hook() { let _t = Instant::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "a nearby unallowlisted CLI source did not exit exactly 1 (rc=$rc): $out"
grep -q "std-clock-now" <<<"$out" || fail "nearby CLI source failure did not name std-clock-now: $out"
grep -q "crates/auga_cli/src/publish_replay-nearby.rs:" <<<"$out" ||
    fail "nearby CLI source failure did not name the path: $out"

# --- Scenario 42: the CLI source permits only its named signal -------------
new_copy "cli-unallowed"
inject "$copy" crates/auga_cli/src/publish_replay.rs \
    'fn injected_elapsed(start: &Instant) -> u128 { start.elapsed().as_nanos() }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an unallowed CLI replay signal did not exit exactly 1 (rc=$rc): $out"
grep -q "elapsed-read" <<<"$out" || fail "unallowed CLI replay signal failure did not name elapsed-read: $out"
grep -q "crates/auga_cli/src/publish_replay.rs:" <<<"$out" ||
    fail "unallowed CLI replay signal failure did not name the path: $out"

# --- Scenario 43: the CLI replay allowlist entry is stale ------------------
new_copy "cli-stale"
: > "$copy/crates/auga_cli/src/publish_replay.rs"
run_check "$copy"
[[ $rc -eq 1 ]] || fail "an emptied allowlisted CLI replay source did not exit exactly 1 (rc=$rc): $out"
grep -q "stale" <<<"$out" || fail "emptied CLI replay entry did not report stale: $out"
grep -q "crates/auga_cli/src/publish_replay.rs" <<<"$out" || fail "emptied CLI replay entry did not name the path: $out"
grep -q "std-clock-now" <<<"$out" || fail "emptied CLI replay entry did not name its signal: $out"

# --- Scenario 44: symlinked source directory fails closed ------------------
new_copy "symlinked-directory"
mkdir -p "$copy/outside"
printf 'fn hidden() { let _ = std::time::Instant::now(); }\n' >"$copy/outside/hidden.rs"
ln -s "$copy/outside" "$copy/crates/auga_core/src/linked"
run_check "$copy"
[[ $rc -eq 2 ]] || fail "a symlinked directory under crates/ did not fail closed with exit exactly 2 (rc=$rc): $out"
grep -q "symlinked directory under crates/ is not traversed" <<<"$out" ||
    fail "symlinked-directory failure did not explain the closed traversal: $out"
grep -q "crates/auga_core/src/linked" <<<"$out" || fail "symlinked-directory failure did not name the path: $out"

# --- Scenario 45: UFCS Instant::elapsed is a clock read --------------------
new_copy "elapsed-ufcs"
inject "$copy" crates/auga_core/src/lib.rs \
    'fn injected_elapsed_ufcs(start: &std::time::Instant) { let _ = std::time::Instant::elapsed(start); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "UFCS Instant::elapsed did not exit exactly 1 (rc=$rc): $out"
grep -q "elapsed-read" <<<"$out" || fail "UFCS elapsed failure did not name elapsed-read: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "UFCS elapsed failure did not name the file: $out"

# --- Scenario 46: a chrono clock alias resolves at its use site -------------
new_copy "chrono-aliased-utc"
inject "$copy" crates/auga_core/src/lib.rs \
    'use chrono::Utc as Clock;' \
    'fn injected_aliased_utc() { let _ = Clock::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "aliased chrono::Utc::now did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "aliased chrono failure did not name foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "aliased chrono failure did not name the file: $out"

# --- Scenario 47: a chrono clock alias through a nested path ----------------
new_copy "chrono-nested-alias"
inject "$copy" crates/auga_core/src/lib.rs \
    'use chrono::offset::Utc as Clock;' \
    'fn injected_nested_utc() { let _ = Clock::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "nested-path chrono::offset::Utc alias did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "nested-path chrono alias failure did not name foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "nested-path chrono alias failure did not name the file: $out"

# --- Scenario 48: a chrono clock alias as a later braced-group member -------
new_copy "chrono-grouped-alias"
inject "$copy" crates/auga_core/src/lib.rs \
    'use chrono::{DateTime, Local as Wall};' \
    'fn injected_grouped_local() { let _ = Wall::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "grouped chrono::{DateTime, Local as Wall} alias did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "grouped chrono alias failure did not name foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" || fail "grouped chrono alias failure did not name the file: $out"

# --- Scenario 49: a chrono clock alias written as a raw identifier ----------
new_copy "chrono-raw-alias"
inject "$copy" crates/auga_core/src/lib.rs \
    'use chrono::Utc as r#Clock;' \
    'fn injected_raw_utc() { let _ = r#Clock::now(); }'
run_check "$copy"
[[ $rc -eq 1 ]] || fail "raw-identifier chrono alias r#Clock did not exit exactly 1 (rc=$rc): $out"
grep -q "foreign-clock-now" <<<"$out" || fail "raw-identifier chrono alias failure did not name foreign-clock-now: $out"
grep -q "crates/auga_core/src/lib.rs:" <<<"$out" ||
    fail "raw-identifier chrono alias failure did not name the file: $out"

item_max=$(grep -oE '^ITEM_MAX_LINES = [0-9]+' "$check" | grep -oE '[0-9]+$' || true)
[[ "$item_max" == "64" ]] ||
    fail "this banner says 64 while check_no_wallclock.sh sets ITEM_MAX_LINES to ${item_max:-nothing readable} — the bound moved and the self-report did not"
self_src="${BASH_SOURCE[0]}"
scenarios=$(grep -cE '^# --- Scenario [0-9]+' "$self_src")
scenario_ids=$(grep -oE '^# --- Scenario [0-9]+' "$self_src" | grep -oE '[0-9]+$' | sort -n | paste -sd ' ' -)
expected_ids=$(for ((id = 0; id < scenarios; id++)); do printf '%s\n' "$id"; done | paste -sd ' ' -)
rc0=$(grep -cE '^\[\[ \$rc -eq 0 \]\]' "$self_src")
rc1=$(grep -cE '^\[\[ \$rc -eq 1 \]\]' "$self_src")
rc2=$(grep -cE '^\[\[ \$rc -eq 2 \]\]' "$self_src")
runs=$(grep -cE '^run_check "' "$self_src")
partition=$((rc0 + rc1 + rc2))
[[ "$scenario_ids" == "$expected_ids" ]] ||
    fail "scenario IDs are not the unique complete set 0 through $((scenarios - 1)): found [${scenario_ids:-none}]"
[[ "$partition" -eq "$scenarios" ]] ||
    fail "the exit-code partition covers $partition scenarios and this file delimits $scenarios — the partition and the enumeration moved apart"
[[ "$runs" -eq "$scenarios" ]] ||
    fail "this file delimits $scenarios scenarios and calls run_check $runs times — the bridge from the delimiter census to the run is broken"

echo "test_check_no_wallclock: OK — $scenarios scenarios ($rc0 pass, $rc1 violation, $rc2 fail-closed)."
