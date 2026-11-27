#!/usr/bin/env bash
# Test native-dependency rules with synthetic metadata and temporary workspace copies; exit 0 means all scenarios pass.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname -- "$script_dir")"
check="$script_dir/check_no_native_deps.sh"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/auga-native-deps-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

fail() {
    echo "test_check_no_native_deps: FAIL — $1" >&2
    exit 1
}

# Compare stdout and stderr for synthetic one-package cases. Stderr must be
# empty; stdout must contain the expected note and full summary, each with one
# trailing newline. This catches extra text, embedded newlines and summary
# changes. Update the copied note here and in the guard together.
EXPECTED_OK_SUMMARY_ONE_PACKAGE='check_no_native_deps: OK — 1 packages, no *-sys, `links` or native build-tool crates.'

expect_note_exact() {
    local key="$1" expected="$2"
    if [[ -n "$out_e" ]]; then
        fail "the guard wrote to STDERR on the $key scenario, which a passing
  run must not do. This is not a claim about the note: the note assertions
  below have not run yet. Stderr:
$out_e"
    fi
    if ! cmp -s "$guard_out_file" <(printf '%s\n%s\n' "$expected" "$EXPECTED_OK_SUMMARY_ONE_PACKAGE"); then
        fail "the guard's STDOUT bytes for $key are not exactly the reviewed
  note and one-package OK summary, each followed by one newline. Extra or
  missing trailing newlines fail this comparison.
  Expected:
$(printf '%s\n%s\n' "$expected" "$EXPECTED_OK_SUMMARY_ONE_PACKAGE")  Actual:
$(cat "$guard_out_file")"
    fi
}

# Give each manifest scenario its own workspace copy.
make_copy() {
    local dst="$1"
    mkdir -p "$dst"
    cp "$repo_root/Cargo.toml" "$repo_root/Cargo.lock" "$repo_root/rust-toolchain.toml" "$dst/"
    # The crate tree is a small source-only skeleton (build artifacts live in
    # the workspace-root target/, which is not under crates/).
    cp -r "$repo_root/crates" "$dst/"
}

# make_fake_crate DIR NAME [EXTRA_MANIFEST_LINES...]
make_fake_crate() {
    local dir="$1" name="$2"
    shift 2
    mkdir -p "$dir/src"
    printf 'fn main() {}\n' >"$dir/build.rs"
    : >"$dir/src/lib.rs"
    {
        printf '[package]\nname = "%s"\nversion = "0.0.0"\nedition = "2021"\n' "$name"
        printf '%s\n' "$@"
    } >"$dir/Cargo.toml"
}

# Add a local path dependency and update metadata offline. Keep locked versions;
# generate-lockfile would re-resolve and fail on yanked `wide` 1.6.0.
inject_dep() {
    local copy="$1" name="$2"
    printf '\n[dependencies.%s]\npath = "../../vendor/%s"\n' "$name" "$name" >>"$copy/crates/auga_io/Cargo.toml"
    (cd "$copy" && RUSTC_WRAPPER= cargo metadata --format-version 1 --offline >/dev/null)
}

# Keep stderr separate for the exact-output check. Failure-path scenarios
# inspect combined output for diagnostics; $rc always holds the guard status.
guard_out_file="$tmp/.guard.stdout"
guard_err_file="$tmp/.guard.stderr"
_capture() {
    rc=0
    "$@" >"$guard_out_file" 2>"$guard_err_file" || rc=$?
    out_e="$(cat "$guard_err_file")"
    out="$(cat "$guard_out_file" "$guard_err_file")"
}

run_guard() { # run_guard COPY_DIR -> $rc, $out, $out_e
    _capture "$check" "$1"
}

# run_guard_meta METADATA_JSON -> the same, with the guard pointed at the
# repository root and fed synthetic metadata through its documented hook.
# `env` rather than a bare assignment prefix, so nothing leaks into a later
# scenario that must run the guard WITHOUT the hook.
run_guard_meta() {
    _capture env AUGA_NATIVE_DEPS_METADATA_JSON="$1" "$check" "$repo_root"
}

# Count executed scenario bodies and compare with their source delimiters.
scenarios_run=0
scenario_mark() { scenarios_run=$((scenarios_run + 1)); }
scenarios_declared=$(grep -cE '^# --- Scenario [0-9]+' "${BASH_SOURCE[0]}")

# --- Scenario 0: the untouched copy must pass -------------------------------
scenario_mark
copy="$tmp/clean"
make_copy "$copy"
run_guard "$copy"
[[ $rc -eq 0 ]] || fail "guard rejected the clean workspace copy: $out"

# --- Scenario 1: *-sys name rule --------------------------------------------
scenario_mark
copy="$tmp/sys-name"
make_copy "$copy"
make_fake_crate "$copy/vendor/injected-fake-sys" "injected-fake-sys"
inject_dep "$copy" "injected-fake-sys"
run_guard "$copy"
[[ $rc -ne 0 ]] || fail "guard passed despite injected-fake-sys"
grep -q "injected-fake-sys" <<<"$out" || fail "guard failed without naming injected-fake-sys: $out"

# --- Scenario 2: links rule (no -sys suffix) --------------------------------
scenario_mark
copy="$tmp/links"
make_copy "$copy"
make_fake_crate "$copy/vendor/injected-native-glue" "injected-native-glue" \
    'links = "injectednativeglue"' 'build = "build.rs"'
inject_dep "$copy" "injected-native-glue"
run_guard "$copy"
[[ $rc -ne 0 ]] || fail "guard passed despite links-key crate"
grep -q "injected-native-glue" <<<"$out" || fail "guard failed without naming injected-native-glue: $out"

# --- Scenario 3: native build-tool rule (`cc` build-dependency) -------------
scenario_mark
copy="$tmp/build-tool"
make_copy "$copy"
make_fake_crate "$copy/vendor/cc" "cc"          # local stub, no registry needed
make_fake_crate "$copy/vendor/injected-vendored" "injected-vendored" '[build-dependencies.cc]' 'path = "../cc"'
inject_dep "$copy" "injected-vendored"
run_guard "$copy"
[[ $rc -ne 0 ]] || fail "guard passed despite cc build-dependency"
grep -q "injected-vendored" <<<"$out" || fail "guard failed without naming injected-vendored: $out"

# --- Scenario 4: blake3 allowlist, positive path (real workspace) -----------
# The real workspace must pass and report blake3's `pure` exception.
scenario_mark
run_guard "$repo_root"
[[ $rc -eq 0 ]] || fail "guard rejected the real workspace (blake3 with pure): $out"
grep -q "blake3" <<<"$out" || fail "guard passed without the blake3 allowlist note: $out"
grep -q "pure" <<<"$out" || fail "allowlist note does not mention the pure condition: $out"

# --- Scenario 5: blake3 allowlist, negative path (synthetic metadata) -------
# Without resolved `pure`, blake3's `cc` finding must fail. A *-sys control
# confirms the name rule remains active in the same metadata.
scenario_mark
synthetic="$tmp/blake3-no-pure-metadata.json"
cat >"$synthetic" <<'JSON'
{
  "packages": [
    {
      "name": "blake3",
      "version": "1.8.6",
      "id": "registry+https://github.com/rust-lang/crates.io-index#blake3@1.8.6",
      "links": null,
      "dependencies": [
        { "name": "cc", "kind": "build", "optional": false }
      ]
    },
    {
      "name": "control-fake-sys",
      "version": "0.0.0",
      "id": "path+file:///dev/null#control-fake-sys@0.0.0",
      "links": null,
      "dependencies": []
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#blake3@1.8.6",
        "features": ["std"]
      },
      {
        "id": "path+file:///dev/null#control-fake-sys@0.0.0",
        "features": []
      }
    ]
  }
}
JSON
run_guard_meta "$synthetic"
[[ $rc -ne 0 ]] || fail "guard passed although blake3 lacks the pure feature: $out"
grep -q "blake3 v1.8.6: build-depends on native build tooling: cc" <<<"$out" ||
    fail "guard failed without naming blake3's cc build-dep: $out"
grep -q "control-fake-sys" <<<"$out" || fail "guard failed without naming the *-sys control package: $out"

# --- Scenario 6: new unlisted *-sys crate in the cubecl subtree -------------
# An unlisted crate must still fail while listed `js-sys` remains admitted.
scenario_mark
synthetic="$tmp/cubecl-new-sys-metadata.json"
cat >"$synthetic" <<'JSON'
{
  "packages": [
    {
      "name": "js-sys",
      "version": "0.3.103",
      "id": "registry+https://github.com/rust-lang/crates.io-index#js-sys@0.3.103",
      "links": null,
      "dependencies": []
    },
    {
      "name": "cubecl-imaginary-sys",
      "version": "0.1.0",
      "id": "registry+https://github.com/rust-lang/crates.io-index#cubecl-imaginary-sys@0.1.0",
      "links": null,
      "dependencies": []
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#js-sys@0.3.103",
        "features": []
      },
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#cubecl-imaginary-sys@0.1.0",
        "features": []
      }
    ]
  }
}
JSON
run_guard_meta "$synthetic"
[[ $rc -ne 0 ]] || fail "guard passed although cubecl-imaginary-sys is not allowlisted: $out"
grep -q "cubecl-imaginary-sys" <<<"$out" || fail "guard failed without naming cubecl-imaginary-sys: $out"
grep -q "js-sys v0.3.103: \*-sys name suppressed" <<<"$out" && fail "allowlist note printed on a failing run (notes only print on success): $out"

# The positive half of the same proof: with only the listed crate present the
# guard passes AND prints its allowlist note.
synthetic="$tmp/cubecl-listed-only-metadata.json"
cat >"$synthetic" <<'JSON'
{
  "packages": [
    {
      "name": "js-sys",
      "version": "0.3.103",
      "id": "registry+https://github.com/rust-lang/crates.io-index#js-sys@0.3.103",
      "links": null,
      "dependencies": []
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#js-sys@0.3.103",
        "features": []
      }
    ]
  }
}
JSON
run_guard_meta "$synthetic"
[[ $rc -eq 0 ]] || fail "guard rejected the listed-crates-only resolve: $out"
grep -q "js-sys v0.3.103: \*-sys name suppressed" <<<"$out" ||
    fail "guard passed without the js-sys allowlist note: $out"

# --- Scenario 7: listed name-rule crate GAINING a cc build-dep --------------
# A native build tool withdraws the name-rule exception and triggers rule 3.
scenario_mark
synthetic="$tmp/cubecl-listed-gains-cc-metadata.json"
cat >"$synthetic" <<'JSON'
{
  "packages": [
    {
      "name": "js-sys",
      "version": "0.3.103",
      "id": "registry+https://github.com/rust-lang/crates.io-index#js-sys@0.3.103",
      "links": null,
      "dependencies": [
        { "name": "cc", "kind": "build", "optional": false }
      ]
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#js-sys@0.3.103",
        "features": []
      }
    ]
  }
}
JSON
run_guard_meta "$synthetic"
[[ $rc -ne 0 ]] || fail "guard passed although js-sys gained a cc build-dep: $out"
grep -q "js-sys v0.3.103: crate name follows the \*-sys native-binding convention" <<<"$out" ||
    fail "guard did not withdraw the name-rule suppression for js-sys with cc: $out"
grep -q "js-sys v0.3.103: build-depends on native build tooling: cc" <<<"$out" ||
    fail "guard did not flag js-sys's cc build-dep: $out"
# Run the guard on synthetic metadata supplied through its test hook.
synth() {
    local f="$tmp/$1.json"
    cat >"$f"
    run_guard_meta "$f"
}

# pkg NAME VERSION LINKS_JSON BUILD_DEPS_JSON -> one `packages` + one
# `resolve.nodes` entry, so every scenario below is one line of JSON per crate.
pkg() {
    printf '{"name":"%s","version":"%s","id":"registry+x#%s@%s","links":%s,"dependencies":%s}' \
        "$1" "$2" "$1" "$2" "$3" "$4"
}
node() { printf '{"id":"registry+x#%s@%s","features":[]}' "$1" "$2"; }
doc() { # doc PKGS_JSON NODES_JSON
    printf '{"packages":[%s],"resolve":{"nodes":[%s]}}' "$1" "$2"
}
CC='[{"name":"cc","kind":"build","optional":false}]'
CMAKE='[{"name":"cmake","kind":"build","optional":false}]'
CC_CMAKE='[{"name":"cc","kind":"build","optional":false},{"name":"cmake","kind":"build","optional":false}]'
NODEPS='[]'

# --- Scenario 8: zenoh-foreign-target-binding (core-foundation-sys) ---------
# The positive case checks the reason for the Apple-only dependency path.
scenario_mark
synth cfs-ok <<JSON
$(doc "$(pkg core-foundation-sys 0.8.7 null "$NODEPS")" "$(node core-foundation-sys 0.8.7)")
JSON
[[ $rc -eq 0 ]] || fail "guard rejected the allowlisted core-foundation-sys: $out"
grep -q 'core-foundation-sys v0.8.7: \*-sys name suppressed by the allowlist (zenoh-foreign-target-binding' <<<"$out" ||
    fail "guard passed without the core-foundation-sys allowlist note: $out"
# Check the full reason clause for its Apple-only dependency path.
grep -qF 'all dependency paths require `cfg(target_vendor = "apple")`' <<<"$out" ||
    fail "the zenoh-foreign-target-binding reason does not state the Apple-only dependency path: $out"
# Reject reasons that falsely claim this crate compiles native objects on
# every configured target.
grep -F 'core-foundation-sys' <<<"$out" | grep -q 'every target this workspace builds' &&
    fail "the zenoh-foreign-target-binding reason claims the crate is built on every target: $out"
grep -F 'core-foundation-sys' <<<"$out" | grep -q 'compiles' &&
    fail "the zenoh-foreign-target-binding reason claims something is compiled for this crate: $out"
# And the structural check, which needs no phrase list at all.
expect_note_exact 'core-foundation-sys v0.8.7' \
    'check_no_native_deps: note — core-foundation-sys v0.8.7: *-sys name suppressed by the allowlist (zenoh-foreign-target-binding: all dependency paths require `cfg(target_vendor = "apple")`, `build = false`, no `links` key and no native build tool declared; configured exception)'
# Adding a native tool must withdraw the name-rule exception.
synth cfs-cmake <<JSON
$(doc "$(pkg core-foundation-sys 0.8.7 null "$CMAKE")" "$(node core-foundation-sys 0.8.7)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed although core-foundation-sys gained a cmake build-dep: $out"
grep -q 'core-foundation-sys v0.8.7: crate name follows the \*-sys native-binding convention' <<<"$out" ||
    fail "the name-rule suppression was not withdrawn for core-foundation-sys with cmake: $out"
grep -q 'core-foundation-sys v0.8.7: build-depends on native build tooling: cmake' <<<"$out" ||
    fail "guard did not flag core-foundation-sys's cmake build-dep: $out"

# --- Scenario 9: zenoh-sys-name-false-positive (pnet_sys) -------------------
# Positive. The reason string must NOT claim a foreign target: pnet_sys IS
# built here, and that distinction is the whole reason this class exists
# separately from scenario 8's.
scenario_mark
synth pnet-ok <<JSON
$(doc "$(pkg pnet_sys 0.35.0 null "$NODEPS")" "$(node pnet_sys 0.35.0)")
JSON
[[ $rc -eq 0 ]] || fail "guard rejected the allowlisted pnet_sys: $out"
grep -q 'pnet_sys v0.35.0: \*-sys name suppressed by the allowlist (zenoh-sys-name-false-positive' <<<"$out" ||
    fail "guard passed without the pnet_sys allowlist note: $out"
# The reason string itself is checked, not a substring a negation of it also
# satisfies: `built on this target` alone is contained in `never built on
# this target`, so the anchor is the whole clause the class rests on, and a
# second check asserts the note does not talk about a foreign target at all.
# Reject the contradictory claim that this on-target binding is foreign.
grep -qF 'built on this target (`zenoh-util -> pnet_datalink` under `cfg(unix)`), but a pure-Rust libc binding' <<<"$out" ||
    fail "the pnet_sys reason does not state how it is built on this target: $out"
grep 'pnet_sys' <<<"$out" | grep -q 'foreign' && fail "the pnet_sys note claims a foreign target, which is false: $out"
grep -q 'pnet_sys .*zenoh-foreign-target-binding' <<<"$out" &&
    fail "pnet_sys was filed under the foreign-target class, which is false: $out"
# Compare the complete note so contradictory or extra claims cannot be
# appended while preserving the required clause.
expect_note_exact 'pnet_sys v0.35.0' \
    'check_no_native_deps: note — pnet_sys v0.35.0: *-sys name suppressed by the allowlist (zenoh-sys-name-false-positive: built on this target (`zenoh-util -> pnet_datalink` under `cfg(unix)`), but a pure-Rust libc binding: no `build.rs`, no `links` key, no native build tool and no `#[link]` attribute; configured exception)'
# Negative: same fail-closed condition.
synth pnet-cc <<JSON
$(doc "$(pkg pnet_sys 0.35.0 null "$CC")" "$(node pnet_sys 0.35.0)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed although pnet_sys gained a cc build-dep: $out"
grep -q 'pnet_sys v0.35.0: crate name follows the \*-sys native-binding convention' <<<"$out" ||
    fail "the name-rule suppression was not withdrawn for pnet_sys with cc: $out"
grep -q 'pnet_sys v0.35.0: build-depends on native build tooling: cc' <<<"$out" ||
    fail "guard did not flag pnet_sys's cc build-dep: $out"

# --- Scenario 10: zenoh-links-no-native-object (defmt) ----------------------
scenario_mark
synth defmt-ok <<JSON
$(doc "$(pkg defmt 1.1.1 '"defmt"' "$NODEPS")" "$(node defmt 1.1.1)")
JSON
[[ $rc -eq 0 ]] || fail "guard rejected the allowlisted defmt: $out"
grep -q 'defmt v1.1.1: `links = "defmt"` suppressed by the allowlist (zenoh-links-no-native-object' <<<"$out" ||
    fail "guard passed without the defmt allowlist note: $out"
# The class LABEL above is not the reason. This crate is admitted because its
# build script compiles nothing, and that claim is what future maintainers would
# edit, so it is anchored here too -- the FIRST of the three checks the
# summary line below claims for all four classes.
grep -qF 'the build script writes a linker script into OUT_DIR and compiles nothing' <<<"$out" ||
    fail "the zenoh-links-no-native-object reason does not state that the build script compiles nothing: $out"
# Reject reasons that falsely claim this build script compiles or links a
# native object.
grep -F 'defmt v1.1.1' <<<"$out" | grep -q 'compiles and links' &&
    fail "the zenoh-links-no-native-object reason claims the build script compiles and links: $out"
grep -F 'defmt v1.1.1' <<<"$out" | grep -qF '`cc` build-dep' &&
    fail "the zenoh-links-no-native-object reason claims a cc build-dependency, which the class forbids: $out"
# And the structural check, which needs no phrase list at all.
expect_note_exact 'defmt v1.1.1' \
    'check_no_native_deps: note — defmt v1.1.1: `links = "defmt"` suppressed by the allowlist (zenoh-links-no-native-object: the build script writes a linker script into OUT_DIR and compiles nothing; no build-dependency of any kind is declared; configured exception)'
# Negative A: the exact `links` value is pinned. Replacing the comparison with
# a bare membership test fails this half.
synth defmt-relinked <<JSON
$(doc "$(pkg defmt 1.1.1 '"defmt2"' "$NODEPS")" "$(node defmt 1.1.1)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed although defmt's links value changed: $out"
grep -q 'defmt v1.1.1: declares `links = "defmt2"` (links a native library)' <<<"$out" ||
    fail "guard did not flag defmt's changed links value: $out"
# Negative B: the no-native-build-tool condition on the links class.
synth defmt-cc <<JSON
$(doc "$(pkg defmt 1.1.1 '"defmt"' "$CC")" "$(node defmt 1.1.1)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed although defmt gained a cc build-dep: $out"
grep -q 'defmt v1.1.1: declares `links = "defmt"` (links a native library)' <<<"$out" ||
    fail "the links suppression was not withdrawn for defmt with cc: $out"
grep -q 'defmt v1.1.1: build-depends on native build tooling: cc' <<<"$out" ||
    fail "guard did not flag defmt's cc build-dep: $out"

# --- Scenario 11: zenoh-foreign-target-build-tool (iana-time-zone-haiku) ----
scenario_mark
synth haiku-ok <<JSON
$(doc "$(pkg iana-time-zone-haiku 0.1.2 null "$CC")" "$(node iana-time-zone-haiku 0.1.2)")
JSON
[[ $rc -eq 0 ]] || fail "guard rejected the allowlisted iana-time-zone-haiku: $out"
grep -q 'iana-time-zone-haiku v0.1.2: build-dep on cc suppressed by the allowlist (zenoh-foreign-target-build-tool' <<<"$out" ||
    fail "guard passed without the iana-time-zone-haiku allowlist note: $out"
# Check the full target condition and reject a contradictory claim; the
# crate name alone is not sufficient evidence.
grep -qF 'reachable only under `cfg(target_os = "haiku")`, a target this workspace never builds' <<<"$out" ||
    fail "the zenoh-foreign-target-build-tool reason does not name the Haiku target condition: $out"
grep 'iana-time-zone-haiku' <<<"$out" | grep -q 'every target this workspace builds' &&
    fail "the zenoh-foreign-target-build-tool reason claims the crate is built on every target: $out"
# Compare the full note so an unsupported extra target claim also fails.
expect_note_exact 'iana-time-zone-haiku v0.1.2' \
    'check_no_native_deps: note — iana-time-zone-haiku v0.1.2: build-dep on cc suppressed by the allowlist (zenoh-foreign-target-build-tool: the C++ it compiles is reachable only under `cfg(target_os = "haiku")`, a target this workspace never builds; configured exception)'
# Negative A: the mapped tool set. Widening `tools <= mapped` to `tools & mapped`
# fails this half.
synth haiku-cmake <<JSON
$(doc "$(pkg iana-time-zone-haiku 0.1.2 null "$CC_CMAKE")" "$(node iana-time-zone-haiku 0.1.2)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed although iana-time-zone-haiku gained cmake beside cc: $out"
grep -q 'iana-time-zone-haiku v0.1.2: build-depends on native build tooling: cc, cmake' <<<"$out" ||
    fail "guard did not name BOTH tools for iana-time-zone-haiku: $out"
# Negative B: the no-`links` condition. Deleting `and not links` fails this
# half, because the cc finding would stay suppressed.
synth haiku-links <<JSON
$(doc "$(pkg iana-time-zone-haiku 0.1.2 '"tz_haiku"' "$CC")" "$(node iana-time-zone-haiku 0.1.2)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed although iana-time-zone-haiku gained a links key: $out"
grep -q 'iana-time-zone-haiku v0.1.2: declares `links = "tz_haiku"` (links a native library)' <<<"$out" ||
    fail "guard did not flag iana-time-zone-haiku's links key: $out"
grep -q 'iana-time-zone-haiku v0.1.2: build-depends on native build tooling: cc' <<<"$out" ||
    fail "the build-tool suppression was not withdrawn for a links-carrying iana-time-zone-haiku: $out"
# This exact-name exception does not match either `*-sys` suffix. A renamed
# crate loses the exception, and `cc` remains subject to the build-tool rule.

# --- Scenario 12: a NEW unlisted *-sys crate in the zenoh subtree -----------
# Unlisted names remain subject to the rules.
scenario_mark
synth zenoh-new-sys <<JSON
$(doc "$(pkg pnet_sys 0.35.0 null "$NODEPS"),$(pkg zenoh-imaginary-sys 1.10.0 null "$NODEPS")" "$(node pnet_sys 0.35.0),$(node zenoh-imaginary-sys 1.10.0)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed although zenoh-imaginary-sys is not allowlisted: $out"
grep -q 'zenoh-imaginary-sys v1.10.0: crate name follows the \*-sys native-binding convention' <<<"$out" ||
    fail "guard failed without naming zenoh-imaginary-sys: $out"

# --- Scenario 13: `ring` has no exception -------------------------------
# A crate with both a `links` key and a native build tool must trigger both
# independent checks.
scenario_mark
synth ring-must-trip <<JSON
$(doc "$(pkg ring 0.17.14 '"ring_core_0_17_14_"' "$CC")" "$(node ring 0.17.14)")
JSON
[[ $rc -ne 0 ]] || fail "guard passed on ring 0.17.14; the native dependency policy has no exception for it: $out"
grep -q 'ring v0.17.14: declares `links = "ring_core_0_17_14_"` (links a native library)' <<<"$out" ||
    fail "guard did not flag ring's links key: $out"
grep -q 'ring v0.17.14: build-depends on native build tooling: cc' <<<"$out" ||
    fail "guard did not flag ring's cc build-dep: $out"

[[ "$scenarios_run" -eq "$scenarios_declared" ]] ||
    fail "this test ran $scenarios_run scenarios and delimits $scenarios_declared — a scenario body was deleted or a delimiter was added without its body"
echo "test_check_no_native_deps: OK — $scenarios_run scenarios; all native-dependency rules and exception conditions passed. Exact note checks match the guard output."
