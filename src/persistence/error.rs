/// Error type for persistence operations.
///
/// Distinguishes between filesystem errors, serialization errors,
/// unsupported format versions, invalid snapshot contents, invalid
/// collection configuration, and collection reconstruction failures.
#[derive(Debug)]
pub enum PersistenceError {
    /// Underlying filesystem I/O error.
    Io {
        /// The underlying I/O error source.
        source: std::io::Error,
        /// Description of what operation was being performed.
        operation: String,
    },
    /// Serialization or deserialization error.
    Serialize {
        /// The underlying serialization error source.
        source: serde_json::Error,
        /// Description of what operation was being performed.
        operation: String,
    },
    /// The snapshot format version is not supported.
    UnsupportedVersion {
        /// The format version found in the snapshot.
        found: u32,
        /// The minimum supported version.
        minimum: u32,
        /// The maximum supported version.
        maximum: u32,
    },
    /// The snapshot contents are invalid or malformed.
    InvalidSnapshot {
        /// Description of the invalid aspect.
        reason: String,
    },
    /// The collection configuration is invalid for reconstruction.
    InvalidConfiguration {
        /// Description of the configuration problem.
        reason: String,
    },
    /// Collection reconstruction failed.
    Reconstruction {
        /// Description of the failure reason.
        reason: String,
    },
    /// The collection name does not match between snapshot and expected.
    NameMismatch {
        /// The name stored in the snapshot.
        stored: String,
        /// The expected name.
        expected: String,
    },
    /// The vector dimension does not match between snapshot and expected.
    DimensionMismatch {
        /// The dimension stored in the snapshot.
        stored: usize,
        /// The expected dimension.
        expected: usize,
    },
    /// Duplicate vector IDs found in the snapshot.
    DuplicateVectorId {
        /// The duplicate vector ID.
        id: u64,
    },
    /// Metadata validation failure.
    InvalidMetadata {
        /// Description of the metadata problem.
        reason: String,
    },
    /// Checksum mismatch for a persisted artifact (snapshot or manifest).
    ChecksumMismatch {
        /// The artifact type that failed checksum validation.
        artifact: String,
        /// The computed checksum value.
        found: String,
        /// The expected checksum value.
        expected: String,
    }
}

impl std::fmt::Display for PersistenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PersistenceError::Io { source, operation } => {
                write!(f, "Io error during {}: {}", operation, source)
            }
            PersistenceError::Serialize { source, operation } => {
                write!(f, "Serialization error during {}: {}", operation, source)
            }
            PersistenceError::UnsupportedVersion { found, minimum, maximum } => {
                write!(
                    f,
                    "Unsupported format version {} (supported: {}-{})",
                    found, minimum, maximum
                )
            }
            PersistenceError::InvalidSnapshot { reason } => {
                write!(f, "Invalid snapshot: {}", reason)
            }
            PersistenceError::InvalidConfiguration { reason } => {
                write!(f, "Invalid configuration: {}", reason)
            }
            PersistenceError::Reconstruction { reason } => {
                write!(f, "Reconstruction failed: {}", reason)
            }
            PersistenceError::NameMismatch { stored, expected } => {
                write!(
                    f,
                    "Collection name mismatch: stored '{}', expected '{}'",
                    stored, expected
                )
            }
            PersistenceError::DimensionMismatch { stored, expected } => {
                write!(
                    f,
                    "Dimension mismatch: stored {}, expected {}",
                    stored, expected
                )
            }
            PersistenceError::DuplicateVectorId { id } => {
                write!(f, "Duplicate vector ID {} in snapshot", id)
            }
            PersistenceError::InvalidMetadata { reason } => {
                write!(f, "Invalid metadata: {}", reason)
            }
            PersistenceError::ChecksumMismatch { artifact, found, expected } => {
                write!(
                    f,
                    "Checksum mismatch for {}: found '{}', expected '{}'",
                    artifact, found, expected
                )
            }
        }
    }
}

impl std::error::Error for PersistenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PersistenceError::Io { source, .. } => Some(source),
            PersistenceError::Serialize { source, .. } => Some(source),
            _ => None,
        }
    }
}

// Convenience helper to map io errors
impl From<std::io::Error> for PersistenceError {
    fn from(error: std::io::Error) -> Self {
        PersistenceError::Io {
            source: error,
            operation: "file I/O".to_string(),
        }
    }
}

// Convenience helper to map serde_json errors
impl From<serde_json::Error> for PersistenceError {
    fn from(error: serde_json::Error) -> Self {
        PersistenceError::Serialize {
            source: error,
            operation: "serialization".to_string(),
        }
    }
}