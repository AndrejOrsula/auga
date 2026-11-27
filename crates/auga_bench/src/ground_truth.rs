//! [`auga_core::ground_truth`] defines the format. This module handles file
//! I/O, which `auga_core` does not perform. [`load`] reads the
//! bytes and passes them to [`GroundTruthFile::parse`] for validation.
//!
//! # Scope
//!
//! This module only loads and parses artifacts. It does not calculate RMS,
//! MAE, p95, bias, cell-state breakdowns, or observability fractions. Those
//! metrics belong to the accuracy evaluator, which reports observability and
//! σ_gt with headline scores.

use std::fmt;
use std::io::Read;
use std::path::Path;

use auga_core::ground_truth::{GroundTruthError, GroundTruthFile};

/// Why a ground-truth artifact could not be loaded from a path.
///
/// Both arms name the path: a harness pointed at the wrong file must say
/// which file, not only that something was wrong.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LoadError {
    /// The file could not be read.
    Read {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        message: String,
    },
    /// The bytes were read but are not a ground-truth artifact this build
    /// reads.
    Format {
        /// The path that failed.
        path: String,
        /// Why the format was refused.
        source: GroundTruthError,
    },
}

/// Largest ground-truth artifact read from disk (64 MiB).
const MAX_GROUND_TRUTH_BYTES: u64 = 64 * 1024 * 1024;

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, message } => {
                write!(f, "cannot read ground-truth artifact {path}: {message}")
            }
            Self::Format { path, source } => {
                write!(f, "ground-truth artifact {path}: {source}")
            }
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { .. } => None,
            Self::Format { source, .. } => Some(source),
        }
    }
}

/// Loads a ground-truth artifact from `path`.
///
/// Reads at most 64 MiB plus one byte as UTF-8 text and parses it with
/// [`GroundTruthFile::parse`] — so an oversized, truncated, foreign or
/// wrong-version file is refused by name rather than half-read.
///
/// # Errors
///
/// [`LoadError::Read`] if the file cannot be read (absent, unreadable, not
/// UTF-8) or exceeds 64 MiB; [`LoadError::Format`] if its contents are not
/// a ground-truth artifact of the version this build reads.
pub fn load(path: &Path) -> Result<GroundTruthFile, LoadError> {
    let path_string = path.display().to_string();
    let mut text = String::new();
    std::fs::File::open(path)
        .map_err(|error| LoadError::Read {
            path: path_string.clone(),
            message: error.to_string(),
        })?
        .take(MAX_GROUND_TRUTH_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|error| LoadError::Read {
            path: path_string.clone(),
            message: error.to_string(),
        })?;
    if text.len() > MAX_GROUND_TRUTH_BYTES as usize {
        return Err(LoadError::Read {
            path: path_string,
            message: format!("artifact exceeds the {MAX_GROUND_TRUTH_BYTES}-byte limit"),
        });
    }
    GroundTruthFile::parse(&text).map_err(|source| LoadError::Format {
        path: path.display().to_string(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::{LoadError, MAX_GROUND_TRUTH_BYTES, load};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEMP_FILE: AtomicUsize = AtomicUsize::new(0);

    struct TempFile(PathBuf);

    impl TempFile {
        fn create() -> Self {
            loop {
                let id = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir()
                    .join(format!("auga-ground-truth-{}-{id}.tmp", std::process::id()));
                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                {
                    Ok(file) => {
                        drop(file);
                        return Self(path);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(error) => panic!("cannot create test file {}: {error}", path.display()),
                }
            }
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn load_read_error_names_path() {
        let file = TempFile::create();
        std::fs::remove_file(file.path()).expect("remove reserved test file");

        let error = load(file.path()).expect_err("absent artifact must fail to read");
        assert!(matches!(
            error,
            LoadError::Read { path, .. } if path == file.path().display().to_string()
        ));
    }

    #[test]
    fn load_format_error_names_path() {
        let file = TempFile::create();
        std::fs::write(file.path(), "not a ground-truth artifact")
            .expect("write invalid ground-truth artifact");

        let error = load(file.path()).expect_err("invalid artifact must fail to parse");
        assert!(matches!(
            error,
            LoadError::Format { path, .. } if path == file.path().display().to_string()
        ));
    }

    #[test]
    fn load_rejects_artifacts_over_the_bounded_read_limit() {
        let file = TempFile::create();
        std::fs::write(file.path(), vec![b' '; MAX_GROUND_TRUTH_BYTES as usize + 1])
            .expect("write oversized ground-truth artifact");

        let error = load(file.path()).expect_err("oversized artifact must be refused");
        match error {
            LoadError::Read { message, .. } => {
                assert!(
                    message.contains(&format!("exceeds the {MAX_GROUND_TRUTH_BYTES}-byte limit")),
                    "{message}"
                );
            }
            other => panic!("expected bounded-read error, got {other:?}"),
        }
    }
}
