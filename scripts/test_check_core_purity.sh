#!/usr/bin/env bash
# Test core-purity rules with local injected crates in temporary workspace copies; exit 0 means all scenarios pass.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname -- "$script_dir")"
check="$script_dir/check_core_purity.sh"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/auga-core-purity-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

fail() {
    echo "test_check_core_purity: FAIL — $1" >&2
    exit 1
}

# Give each scenario a separate manifest copy.
make_copy() {
    local dst="$1"
    mkdir -p "$dst"
    cp "$repo_root/Cargo.toml" "$repo_root/Cargo.lock" "$repo_root/rust-toolchain.toml" "$dst/"
    # Build output is in the workspace-root target/, outside crates/.
    cp -r "$repo_root/crates" "$dst/"
}

# make_fake_crate DIR NAME — a minimal path crate with the given name.
make_fake_crate() {
    local dir="$1" name="$2"
    mkdir -p "$dir/src"
    : >"$dir/src/lib.rs"
    printf '[package]\nname = "%s"\nversion = "0.0.0"\nedition = "2021"\n' "$name" >"$dir/Cargo.toml"
}

# inject_dep COPY_DIR MEMBER NAME — add a local path dependency to the
# copied member manifest, then update metadata offline. This keeps the
# existing locked versions; regenerating the lockfile would re-resolve the
# graph and reject the yanked `wide` 1.6.0 version.
inject_dep() {
    local copy="$1" member="$2" name="$3"
    make_fake_crate "$copy/vendor/$name" "$name"
    printf '\n[dependencies.%s]\npath = "../../vendor/%s"\n' "$name" "$name" >>"$copy/crates/$member/Cargo.toml"
    (cd "$copy" && RUSTC_WRAPPER= cargo metadata --format-version 1 --offline >/dev/null)
}

# inject_transitive_dep COPY_DIR MEMBER WRAPPER FORBIDDEN — inject a path
# dependency on WRAPPER into MEMBER, with WRAPPER depending on FORBIDDEN.
# This proves the guard walks beyond direct manifest dependencies.
inject_transitive_dep() {
    local copy="$1" member="$2" wrapper="$3" forbidden="$4"
    make_fake_crate "$copy/vendor/$forbidden" "$forbidden"
    make_fake_crate "$copy/vendor/$wrapper" "$wrapper"
    printf '\n[dependencies.%s]\npath = "../%s"\n' "$forbidden" "$forbidden" >>"$copy/vendor/$wrapper/Cargo.toml"
    printf '\n[dependencies.%s]\npath = "../../vendor/%s"\n' "$wrapper" "$wrapper" >>"$copy/crates/$member/Cargo.toml"
    (cd "$copy" && RUSTC_WRAPPER= cargo metadata --format-version 1 --offline >/dev/null)
}

run_guard() { # Save the guard's exit code in $rc and combined output in $out.
    rc=0
    out="$("$check" "$1" 2>&1)" || rc=$?
}

expect_clean() {
    local label="$1"
    [[ $rc -eq 0 ]] || fail "$label: guard exited $rc: $out"
    grep -q "check_core_purity: OK" <<<"$out" || fail "$label: guard omitted its OK line: $out"
}

expect_violation() {
    local label="$1" crate="$2"
    [[ $rc -eq 1 ]] || fail "$label: expected exit 1, got $rc: $out"
    grep -q "$crate" <<<"$out" || fail "$label: guard did not name $crate: $out"
}

# Count executed scenario bodies and compare them with the numbered
# delimiters, so removing a scenario also breaks this check.
scenarios_run=0
scenario_mark() { scenarios_run=$((scenarios_run + 1)); }
scenarios_declared=$(grep -cE '^# --- Scenario [0-9]+' "${BASH_SOURCE[0]}")

# --- Scenario 0: the untouched copy must pass (blake3 not a false positive) -
scenario_mark
copy="$tmp/clean"
make_copy "$copy"
run_guard "$copy"
expect_clean "clean workspace copy"

# --- Scenario 1: exact-name rule (`tokio` in auga_core) ---------------------
scenario_mark
copy="$tmp/tokio-in-core"
make_copy "$copy"
inject_dep "$copy" "auga_core" "tokio"
run_guard "$copy"
expect_violation "tokio in auga_core" "tokio"

# --- Scenario 2: prefix rule (`cubecl*`) ------------------------------------
scenario_mark
copy="$tmp/cubecl"
make_copy "$copy"
inject_dep "$copy" "auga_core" "cubecl-runtime"
run_guard "$copy"
expect_violation "cubecl-runtime in auga_core" "cubecl-runtime"

# --- Scenario 3: suffix rule (`*-sys`) --------------------------------------
scenario_mark
copy="$tmp/sys"
make_copy "$copy"
inject_dep "$copy" "auga_core" "injected-fake-sys"
run_guard "$copy"
expect_violation "*-sys crate in auga_core" "injected-fake-sys"

# --- Scenario 4: scope control (`tokio` in auga_io must NOT trip it) --------
scenario_mark
copy="$tmp/tokio-in-io"
make_copy "$copy"
inject_dep "$copy" "auga_io" "tokio"
run_guard "$copy"
expect_clean "tokio outside auga_core's tree"

# --- Scenario 5: transitive forbidden dependency (`tokio`) ------------------
scenario_mark
copy="$tmp/transitive-tokio"
make_copy "$copy"
inject_transitive_dep "$copy" "auga_core" "injected-wrapper" "tokio"
run_guard "$copy"
expect_violation "transitive tokio in auga_core" "tokio"

[[ "$scenarios_run" -eq "$scenarios_declared" ]] ||
    fail "this test ran $scenarios_run scenarios and delimits $scenarios_declared — a scenario body was deleted or a delimiter was added without its body"
echo "test_check_core_purity: OK: $scenarios_run scenarios passed: clean, exact-name, prefix, *-sys, scope, transitive."
