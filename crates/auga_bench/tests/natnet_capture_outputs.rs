//! Output-path safety for the `natnet_capture` process.
#![cfg(unix)]

use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use auga_bench::capture::container::encode_container;

fn fresh_dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "natnet-capture-output-{}-{:?}",
        std::process::id(),
        thread::current().id()
    ));
    std::fs::create_dir(&path).expect("create output-test directory");
    path
}

/// Returns false only when `mkfifo` is unavailable; other failures fail the test.
fn make_fifo(path: &Path) -> bool {
    match Command::new("mkfifo").arg(path).status() {
        Ok(status) => {
            assert!(
                status.success(),
                "mkfifo failed for {}: {status}",
                path.display()
            );
            true
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => panic!("cannot run mkfifo: {error}"),
    }
}

fn run_promptly(args: &[&str]) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_natnet_capture"))
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn natnet_capture");
    // A bounded number of 10 ms polls, at least 3 s in all, rather than a
    // clock deadline: scripts/check_no_wallclock.sh admits no clock read
    // here, and sleeping reads none.
    for _ in 0..300 {
        if child.try_wait().expect("poll natnet_capture").is_some() {
            return child
                .wait_with_output()
                .expect("collect natnet_capture output");
        }
        thread::sleep(Duration::from_millis(10));
    }
    child.kill().expect("kill blocked natnet_capture");
    let _ = child.wait();
    panic!("natnet_capture blocked opening an existing FIFO");
}

fn capture_args(output: &Path) -> Vec<String> {
    [
        "capture",
        "--iface",
        "127.0.0.1",
        "--mode",
        "unicast",
        "--endpoint",
        "127.0.0.1:1510",
        "--data-port",
        "1511",
        "--duration-s",
        "1",
        "--max-packets",
        "1",
        "--max-bytes",
        "1",
        "--out",
    ]
    .into_iter()
    .map(str::to_owned)
    .chain([output.display().to_string()])
    .collect()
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
fn capture_and_sanitize_refuse_every_fifo_output_promptly() {
    let root = fresh_dir();
    let capture_out = root.join("capture");
    let capture_sidecar = root.join("capture-sidecar.sha256");
    let full = root.join("full.aucap");
    let subset = root.join("subset");
    let subset_sidecar = root.join("subset-sidecar.sha256");
    let manifest = root.join("manifest");
    let manifest_sidecar = root.join("manifest-sidecar.sha256");
    let paths = [
        capture_out.clone(),
        capture_sidecar.clone(),
        subset.clone(),
        subset_sidecar.clone(),
        manifest.clone(),
        manifest_sidecar.clone(),
    ];
    if !make_fifo(&capture_out) {
        std::fs::remove_dir_all(root).expect("remove output-test directory");
        return;
    }
    for path in &paths[1..] {
        assert!(make_fifo(path), "mkfifo disappeared while test was running");
    }
    std::fs::write(
        &full,
        encode_container(&[]).expect("encode empty input capture"),
    )
    .expect("write valid full capture");

    let mut runs = vec![capture_args(&capture_out)];
    let capture_to_sidecar = capture_args(&root.join("capture-sidecar"));
    assert_eq!(
        root.join("capture-sidecar")
            .with_file_name("capture-sidecar.sha256"),
        capture_sidecar
    );
    runs.push(capture_to_sidecar);
    runs.push(sanitize_args(&full, &subset, &root.join("manifest-unused")));
    runs.push(sanitize_args(
        &full,
        &root.join("subset-sidecar"),
        &root.join("manifest-unused"),
    ));
    runs.push(sanitize_args(&full, &root.join("subset-unused"), &manifest));
    runs.push(sanitize_args(
        &full,
        &root.join("subset-unused-2"),
        &root.join("manifest-sidecar"),
    ));

    for args in &runs {
        let argv: Vec<&str> = args.iter().map(String::as_str).collect();
        let output = run_promptly(&argv);
        assert!(!output.status.success(), "{args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{args:?}: {output:?}");
        let stderr = String::from_utf8(output.stderr).expect("stderr is UTF-8");
        assert!(stderr.contains("already exists"), "{args:?}: {stderr}");
    }

    for path in paths {
        assert!(
            std::fs::symlink_metadata(&path)
                .expect("FIFO remains present")
                .file_type()
                .is_fifo(),
            "{} changed type",
            path.display()
        );
    }
    std::fs::remove_dir_all(root).expect("remove output-test directory");
}
