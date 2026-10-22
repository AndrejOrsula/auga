//! End-to-end input-bound checks for `natnet_capture`.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::Command;

use auga_bench::capture::container::MAX_CONTAINER_BYTES;

/// Removes the test directory even when an assertion fails.
struct Cleanup(PathBuf);

impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fresh_dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "natnet-capture-input-bounds-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir(&path).expect("create input-bound test directory");
    path
}

fn sanitize_args(full: &Path, subset: &Path, manifest: &Path) -> Vec<String> {
    ["sanitize", "--full"]
        .into_iter()
        .map(str::to_owned)
        .chain([
            full.display().to_string(),
            "--subset".to_owned(),
            subset.display().to_string(),
            "--manifest".to_owned(),
            manifest.display().to_string(),
            "--first-frames".to_owned(),
            "1".to_owned(),
        ])
        .collect()
}

#[test]
fn sanitize_refuses_sparse_input_over_container_limit() {
    let root = fresh_dir();
    let _cleanup = Cleanup(root.clone());
    let full = root.join("oversized.aucap");
    let subset = root.join("subset.aucap");
    let manifest = root.join("manifest.txt");

    // `set_len` creates a sparse file on supported Unix filesystems. Metadata
    // rejects it before reading or allocating its 1 GiB+1 logical bytes.
    let file = std::fs::File::create(&full).expect("create sparse oversized input");
    file.set_len(MAX_CONTAINER_BYTES + 1)
        .expect("size sparse input past the format cap");

    let output = Command::new(env!("CARGO_BIN_EXE_natnet_capture"))
        .args(sanitize_args(&full, &subset, &manifest))
        .output()
        .expect("run natnet_capture sanitize");
    assert!(
        !output.status.success(),
        "oversized input accepted: {output:?}"
    );
    assert!(
        output.stdout.is_empty(),
        "oversized input produced output: {output:?}"
    );
    let stderr = String::from_utf8(output.stderr).expect("stderr is UTF-8");
    assert!(stderr.contains(&full.display().to_string()), "{stderr}");
    assert!(
        stderr.contains(&format!("limit {MAX_CONTAINER_BYTES} bytes")),
        "{stderr}"
    );
    assert!(!subset.exists(), "subset output exists after refusal");
    assert!(!manifest.exists(), "manifest output exists after refusal");
}
