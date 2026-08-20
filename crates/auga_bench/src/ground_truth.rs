//! The format itself is [`auga_core::ground_truth`]; this module is only the
//! filesystem half the core deliberately does not carry. [`load`] reads the bytes and hands them to
//! [`GroundTruthFile::parse`], which owns every judgement about what the
//! file means.

use std::fmt;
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
/// Reads the whole file as UTF-8 text and parses it with
/// [`GroundTruthFile::parse`] — so a truncated, foreign or wrong-version
/// file is refused by name rather than half-read.
///
/// # Errors
///
/// [`LoadError::Read`] if the file cannot be read (absent, unreadable, not
/// UTF-8); [`LoadError::Format`] if its contents are not a ground-truth
/// artifact of the version this build reads.
pub fn load(path: &Path) -> Result<GroundTruthFile, LoadError> {
    let text = std::fs::read_to_string(path).map_err(|error| LoadError::Read {
        path: path.display().to_string(),
        message: error.to_string(),
    })?;
    GroundTruthFile::parse(&text).map_err(|source| LoadError::Format {
        path: path.display().to_string(),
        source,
    })
}
