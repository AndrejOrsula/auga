#![allow(clippy::unwrap_used, reason = "tests may panic on a failed contract")]

use std::process::Command;

/// Runs the compiled `auga` binary with `args`.
fn auga(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_auga"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn config_schema_prints_documented_fields_and_ranges() {
    let output = auga(&["config", "schema"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    // A documented field with its full path, type and unit…
    assert!(stdout.contains("map.voxel: f64 [m]"), "{stdout}");
    assert!(stdout.contains("voxel edge length"), "{stdout}");
    // …and its range and default.
    assert!(stdout.contains("min 0.001"), "{stdout}");
    assert!(stdout.contains("max 1.0"), "{stdout}");
    assert!(stdout.contains("default 0.01"), "{stdout}");
}

#[test]
fn unknown_subcommand_fails_with_nonzero_exit() {
    let output = auga(&["frobnicate"]);
    assert!(!output.status.success());
    assert!(!output.stderr.is_empty());
}
