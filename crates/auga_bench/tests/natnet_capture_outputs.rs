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
        println!("SKIP (mkfifo not found): FIFO output assertions did not run");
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

/// Returns `None` only when `sha256sum` is not installed.
fn sha256sum_check(dir: &Path, sidecar: &Path) -> Option<std::process::Output> {
    match Command::new("sha256sum")
        .args(["--check", "--strict"])
        .arg(sidecar)
        .current_dir(dir)
        .output()
    {
        Ok(output) => Some(output),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => panic!("cannot run sha256sum: {error}"),
    }
}

#[test]
fn sanitize_sidecars_name_plain_and_escaped_basenames_for_sha256sum() {
    use auga_bench::capture::sha256::{hex, sha256};

    let root = fresh_dir();
    let full = root.join("full.aucap");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/natnet_synthetic/multicast_synthetic.aucap"),
        &full,
    )
    .expect("copy the committed synthetic capture");
    // A legal Unix basename holding a backslash and a newline, and a plain one.
    let subset = root.join("sub\\set\nnext.aucap");
    let manifest = root.join("manifest.txt");

    // No FIFO is involved, so wait for completion without `run_promptly`'s
    // bound: four synchronised writes can outlast it on a loaded machine.
    let output = Command::new(env!("CARGO_BIN_EXE_natnet_capture"))
        .args(sanitize_args(&full, &subset, &manifest))
        .output()
        .expect("run natnet_capture sanitize");
    assert!(output.status.success(), "{output:?}");

    let subset_digest = hex(&sha256(&std::fs::read(&subset).expect("read subset")));
    let manifest_digest = hex(&sha256(&std::fs::read(&manifest).expect("read manifest")));
    let subset_sidecar = root.join("sub\\set\nnext.aucap.sha256");
    let manifest_sidecar = root.join("manifest.txt.sha256");
    // GNU's escaped form, spelled out: leading `\`, then `\\` and `\n`.
    assert_eq!(
        std::fs::read_to_string(&subset_sidecar).expect("read subset sidecar"),
        format!("\\{subset_digest}  sub\\\\set\\nnext.aucap\n")
    );
    assert_eq!(
        std::fs::read_to_string(&manifest_sidecar).expect("read manifest sidecar"),
        format!("{manifest_digest}  manifest.txt\n")
    );

    // Carriage returns mid-name and at the end. GNU sha256sum 9.4 escapes
    // both as `\r`; a raw trailing one is dropped by `sha256sum -c`.
    let cr_subset = root.join("mid\rcr.aucap");
    let cr_manifest = root.join("end\r");
    let output = Command::new(env!("CARGO_BIN_EXE_natnet_capture"))
        .args(sanitize_args(&full, &cr_subset, &cr_manifest))
        .output()
        .expect("run natnet_capture sanitize with carriage-return names");
    assert!(output.status.success(), "{output:?}");

    let cr_subset_digest = hex(&sha256(
        &std::fs::read(&cr_subset).expect("read carriage-return subset"),
    ));
    let cr_manifest_digest = hex(&sha256(
        &std::fs::read(&cr_manifest).expect("read carriage-return manifest"),
    ));
    let cr_subset_sidecar = root.join("mid\rcr.aucap.sha256");
    let cr_manifest_sidecar = root.join("end\r.sha256");
    // GNU's escaped form, spelled out: leading `\`, then `\r` as two characters.
    assert_eq!(
        std::fs::read_to_string(&cr_subset_sidecar).expect("read carriage-return subset sidecar"),
        format!("\\{cr_subset_digest}  mid\\rcr.aucap\n")
    );
    assert_eq!(
        std::fs::read_to_string(&cr_manifest_sidecar)
            .expect("read carriage-return manifest sidecar"),
        format!("\\{cr_manifest_digest}  end\\r\n")
    );

    for (sidecar, expect) in [
        (&subset_sidecar, "\\sub\\\\set\\nnext.aucap: OK\n"),
        (&manifest_sidecar, "manifest.txt: OK\n"),
        (&cr_subset_sidecar, "\\mid\\rcr.aucap: OK\n"),
        (&cr_manifest_sidecar, "\\end\\r: OK\n"),
    ] {
        let Some(check) = sha256sum_check(&root, sidecar) else {
            eprintln!("sha256sum is not installed; skipping the `sha256sum -c` run");
            break;
        };
        let stdout = String::from_utf8_lossy(&check.stdout);
        assert_eq!(stdout, expect, "{}: {check:?}", sidecar.display());
        assert!(check.status.success(), "{}: {check:?}", sidecar.display());
    }
    std::fs::remove_dir_all(root).expect("remove output-test directory");
}
