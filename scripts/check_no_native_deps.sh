#!/usr/bin/env bash
# Check all-feature/all-target metadata for `-sys`/`_sys` names, `links`, and
# build-dependencies cc, cmake, pkg-config, vcpkg, system-deps or bindgen.
# Cannot detect raw `#[link]` or arbitrary build scripts. Exceptions fail
# closed: bindings require no native tools; `links` values are exact; loaders
# allow only pkg-config; Haiku C++ is target/tool-specific; blake3's `cc`
# exception requires resolved feature `pure`. Other changes fail.
# Usage: ./scripts/check_no_native_deps.sh [WORKSPACE_DIR] (default: repo root).
# Resolves offline; requires a complete lockfile. AUGA_NATIVE_DEPS_METADATA_JSON
# injects synthetic metadata for tests only; leave unset for normal checks.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="${1:-"$(dirname -- "$script_dir")"}"
manifest="$workspace_dir/Cargo.toml"

if [[ ! -f "$manifest" ]]; then
    echo "check_no_native_deps: no Cargo.toml at $workspace_dir" >&2
    exit 2
fi

metadata_json="$(mktemp "${TMPDIR:-/tmp}/auga-native-deps-metadata.XXXXXX")"
trap 'rm -f "$metadata_json"' EXIT

if [[ -n "${AUGA_NATIVE_DEPS_METADATA_JSON:-}" ]]; then
    # Test-only path (see header): parse the supplied synthetic metadata.
    cp -- "$AUGA_NATIVE_DEPS_METADATA_JSON" "$metadata_json"
else
    # Clear RUSTC_WRAPPER so metadata does not depend on a local compiler
    # wrapper.
    RUSTC_WRAPPER= cargo metadata --format-version 1 --all-features --offline --manifest-path "$manifest" \
        >"$metadata_json"
fi

python3 - "$metadata_json" <<'PY'
import json
import sys

NATIVE_BUILD_TOOLS = {"cc", "cmake", "pkg-config", "vcpkg", "system-deps", "bindgen"}

with open(sys.argv[1], encoding="utf-8") as fh:
    md = json.load(fh)

# Read each package's resolved features from this metadata. Missing resolve
# data gives an empty set, so blake3 stays an offender unless `pure` is proven.
resolved_features = {
    node["id"]: set(node.get("features") or [])
    for node in (md.get("resolve") or {}).get("nodes") or []
}


def allowlisted_build_tools(pkg, tools):
    """The subset of `tools` suppressed by the allowlist (header).

    blake3, rule 3, `cc` only, when resolved features include `pure`.
    In that configuration its build script does not compile assembly or C.
    """
    if pkg["name"] == "blake3" and "pure" in resolved_features.get(pkg["id"], set()):
        return {"cc"} & tools
    return set()


# Narrow exceptions for dependency metadata false positives. Every exception
# is limited to named packages, named signals and structural conditions.
CUBECL_FOREIGN_TARGET_BINDINGS = {
    "dirs-sys",
    "glutin_wgl_sys",
    "jni-sys",
    "js-sys",
    "ndk-sys",
    "renderdoc-sys",
    "web-sys",
    "windows-sys",
}
# reason class: links-uniqueness — rule 2 only, exact `links` value pinned,
# and ONLY while the crate declares no native build tool at all.
CUBECL_LINKS_UNIQUENESS = {
    "embassy-time-driver": "embassy-time",
    "prettyplease": "prettyplease02",
    "wasm-bindgen-shared": "wasm_bindgen",
}
# reason class: dlopen-loader-pkgconfig — admitted by name+reason: the
# mapped rule set only ("name" = rule 1; "pkg-config" = that one rule-3
# build-tool). Any other native build tool on these crates still trips.
CUBECL_DLOPEN_PKGCONFIG = {
    "wayland-sys": {"name", "pkg-config"},
    "khronos-egl": {"pkg-config"},
}
# Zenoh transport exceptions use the same fail-closed conditions. `ring` is
# deliberately absent: the configured feature set does not resolve it.
#
# reason class: zenoh-foreign-target-binding — rule 1 (name) only, and ONLY
# while the crate declares no native build tool at all.
ZENOH_FOREIGN_TARGET_BINDINGS = {
    "core-foundation-sys": (
        "all dependency paths require `cfg(target_vendor = \"apple\")`, "
        "`build = false`, no `links` key and no native build tool declared"
    ),
}
# reason class: zenoh-sys-name-false-positive — rule 1 (name) only, and ONLY
# while the crate declares no native build tool at all. Distinct from the
# class above in REASON, not in rule: these crates ARE built on this target.
ZENOH_SYS_NAME_FALSE_POSITIVES = {
    "pnet_sys": (
        "built on this target (`zenoh-util -> pnet_datalink` under "
        "`cfg(unix)`), but a pure-Rust libc binding: no `build.rs`, no "
        "`links` key, no native build tool and no `#[link]` attribute"
    ),
}
# reason class: zenoh-links-no-native-object — rule 2 only, exact `links`
# value pinned, and ONLY while the crate declares no native build tool at
# all.
ZENOH_LINKS_NO_NATIVE_OBJECT = {
    "defmt": (
        "defmt",
        "the build script writes a linker script into OUT_DIR and compiles "
        "nothing; no build-dependency of any kind is declared",
    ),
}
# reason class: zenoh-foreign-target-build-tool — rule 3 only, the mapped
# tool set only, and ONLY while the crate declares no `links` key and does
# not carry a `*-sys` name.
ZENOH_FOREIGN_TARGET_BUILD_TOOL = {
    "iana-time-zone-haiku": (
        {"cc"},
        "the C++ it compiles is reachable only under "
        "`cfg(target_os = \"haiku\")`, a target this workspace never builds",
    ),
}


allowlisted_notes = []
offenders = []
for pkg in md["packages"]:
    name = pkg["name"]
    reasons = []
    tools = {
        dep["name"]
        for dep in pkg.get("dependencies", [])
        if dep.get("kind") == "build" and dep["name"] in NATIVE_BUILD_TOOLS
    }

    if name.endswith("-sys") or name.endswith("_sys"):
        if name in CUBECL_FOREIGN_TARGET_BINDINGS and not tools:
            allowlisted_notes.append(
                f"{name} v{pkg['version']}: *-sys name suppressed by the "
                "allowlist (foreign-target-binding, no native build tool declared; "
                "documented exception)"
            )
        elif name in CUBECL_DLOPEN_PKGCONFIG and "name" in CUBECL_DLOPEN_PKGCONFIG[name]:
            allowlisted_notes.append(
                f"{name} v{pkg['version']}: *-sys name suppressed by the "
                "allowlist (dlopen-loader-pkgconfig; documented exception)"
            )
        elif name in ZENOH_FOREIGN_TARGET_BINDINGS and not tools:
            allowlisted_notes.append(
                f"{name} v{pkg['version']}: *-sys name suppressed by the "
                "allowlist (zenoh-foreign-target-binding: "
                f"{ZENOH_FOREIGN_TARGET_BINDINGS[name]}; configured exception)"
            )
        elif name in ZENOH_SYS_NAME_FALSE_POSITIVES and not tools:
            allowlisted_notes.append(
                f"{name} v{pkg['version']}: *-sys name suppressed by the "
                "allowlist (zenoh-sys-name-false-positive: "
                f"{ZENOH_SYS_NAME_FALSE_POSITIVES[name]}; configured exception)"
            )
        else:
            reasons.append("crate name follows the *-sys native-binding convention")

    links = pkg.get("links")
    if links:
        if CUBECL_LINKS_UNIQUENESS.get(name) == links and not tools:
            allowlisted_notes.append(
                f'{name} v{pkg["version"]}: `links = "{links}"` suppressed by the '
                "allowlist (links-uniqueness, no native build tool "
                "declared; documented exception)"
            )
        elif (
            name in ZENOH_LINKS_NO_NATIVE_OBJECT
            and ZENOH_LINKS_NO_NATIVE_OBJECT[name][0] == links
            and not tools
        ):
            allowlisted_notes.append(
                f'{name} v{pkg["version"]}: `links = "{links}"` suppressed by the '
                "allowlist (zenoh-links-no-native-object: "
                f"{ZENOH_LINKS_NO_NATIVE_OBJECT[name][1]}; configured exception)"
            )
        else:
            reasons.append(f'declares `links = "{links}"` (links a native library)')

    allowed = allowlisted_build_tools(pkg, tools)
    if allowed:
        allowlisted_notes.append(
            f"{name} v{pkg['version']}: build-dep on {', '.join(sorted(allowed))} "
            "suppressed by the allowlist (`pure` resolved; see header)"
        )
    if (
        name in ZENOH_FOREIGN_TARGET_BUILD_TOOL
        and not links
        and not (name.endswith("-sys") or name.endswith("_sys"))
    ):
        mapped, why = ZENOH_FOREIGN_TARGET_BUILD_TOOL[name]
        if tools and tools <= mapped:
            allowed = allowed | tools
            allowlisted_notes.append(
                f"{name} v{pkg['version']}: build-dep on {', '.join(sorted(tools))} "
                "suppressed by the allowlist "
                f"(zenoh-foreign-target-build-tool: {why}; "
                "configured exception)"
            )
    if name in CUBECL_DLOPEN_PKGCONFIG and "pkg-config" in CUBECL_DLOPEN_PKGCONFIG[name]:
        pkgconf = {"pkg-config"} & tools
        if pkgconf:
            allowed = allowed | pkgconf
            allowlisted_notes.append(
                f"{name} v{pkg['version']}: build-dep on pkg-config suppressed by "
                "the allowlist (dlopen-loader-pkgconfig; documented exception)"
            )
    tools = sorted(tools - allowed)
    if tools:
        reasons.append(
            "build-depends on native build tooling: " + ", ".join(tools)
        )
    if reasons:
        offenders.append((name, pkg["version"], reasons))

if offenders:
    print("check_no_native_deps: FAIL — native (C/C++) dependencies in the workspace graph (native dependency policy):", file=sys.stderr)
    for name, version, reasons in sorted(offenders):
        for reason in reasons:
            print(f"  {name} v{version}: {reason}", file=sys.stderr)
    sys.exit(1)

for note in allowlisted_notes:
    print(f"check_no_native_deps: note — {note}")
print(f"check_no_native_deps: OK — {len(md['packages'])} packages, no *-sys, `links` or native build-tool crates.")
PY
