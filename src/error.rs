//! Typed error definitions for the least-perimeter redistricting solver.

use std::fmt;
use std::path::PathBuf;

/// Convenience result alias using [`SolverError`].
pub type Result<T> = std::result::Result<T, SolverError>;

/// Errors returned by graph loading, configuration validation, solving, and I/O routines.
#[derive(Debug)]
pub enum SolverError {
    /// Filesystem or stream I/O failure.
    Io {
        /// Optional filesystem path associated with the error.
        path: Option<PathBuf>,
        /// Underlying `std::io::Error`.
        source: std::io::Error,
    },
    /// Malformed `graph.txt` input file.
    InvalidGraphFormat {
        /// 1-based line number where parsing failed (`0` for structural errors).
        line: usize,
        /// Human-readable description of the parse error.
        message: String,
    },
    /// Malformed GEOID list or `metadata.json` file.
    InvalidGeoidsFormat {
        /// Human-readable description of the parse error.
        message: String,
    },
    /// Unrecognized boundary-length metric identifier.
    InvalidMetric(String),
    /// Unrecognized Rule 3 whole-county threshold mode.
    InvalidRule3Threshold(String),
    /// Invalid solver configuration parameters.
    InvalidConfig(String),
    /// Invalid command-line arguments.
    InvalidCli(String),
    /// No legal districting plan was found under the active rules.
    NoFeasiblePlan(String),
    /// Post-solve validation failed (e.g., length mismatch or invalid district index).
    ValidationFailed(String),
}

impl SolverError {
    /// Wraps a [`std::io::Error`] with the path that triggered it.
    #[must_use]
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                path: Some(p),
                source,
            } => write!(f, "I/O error at '{}': {source}", p.display()),
            Self::Io { path: None, source } => write!(f, "I/O error: {source}"),
            Self::InvalidGraphFormat { line: 0, message } => {
                write!(f, "invalid graph format: {message}")
            }
            Self::InvalidGraphFormat { line, message } => {
                write!(f, "invalid graph format at line {line}: {message}")
            }
            Self::InvalidGeoidsFormat { message } => {
                write!(f, "invalid GEOIDs format: {message}")
            }
            Self::InvalidMetric(raw) => write!(
                f,
                "invalid metric '{raw}': expected one of 'dra_geod', 'dra_hav', or 'tiger_geod'"
            ),
            Self::InvalidRule3Threshold(raw) => write!(
                f,
                "invalid Rule 3 threshold '{raw}': expected 'target' or 'min_pop'"
            ),
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::InvalidCli(msg) => write!(f, "invalid CLI arguments: {msg}"),
            Self::NoFeasiblePlan(msg) => write!(f, "no feasible plan found: {msg}"),
            Self::ValidationFailed(msg) => write!(f, "plan validation failed: {msg}"),
        }
    }
}

impl std::error::Error for SolverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<std::io::Error> for SolverError {
    fn from(source: std::io::Error) -> Self {
        Self::Io { path: None, source }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn error_display_and_source() {
        let io_err = SolverError::io(
            "missing.txt",
            std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        );
        assert!(io_err.to_string().contains("missing.txt"));
        assert!(io_err.source().is_some());

        let metric_err = SolverError::InvalidMetric("bad".to_string());
        assert!(metric_err.to_string().contains("dra_geod"));
        assert!(metric_err.source().is_none());

        let graph_err = SolverError::InvalidGraphFormat {
            line: 7,
            message: "expected integer".to_string(),
        };
        assert!(graph_err.to_string().contains("line 7"));
    }
}
