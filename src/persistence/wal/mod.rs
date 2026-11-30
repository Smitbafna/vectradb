pub mod reader;
pub mod record;
pub mod writer;

use std::path::Path;

use crate::persistence::error::PersistenceError;

/// Error type specific to WAL operations.
#[derive(Debug, Clone)]
pub enum WalError {
    /// Invalid WAL format version
    UnsupportedVersion {
        found: u32,
        minimum: u32,
        maximum: u32,
    },
    /// Corrupt WAL record
    CorruptRecord { reason: String },
    /// WAL checksum mismatch
    ChecksumMismatch {
        artifact: String,
        found: String,
        expected: String,
    },
    /// Non-monotonic sequence number
    NonMonotonicSequenceNumber { expected: u64, found: u64 },
    /// Truncated record
    TruncatedRecord { path: std::path::PathBuf },
    /// File I/O failure
    Io {
        source: std::io::Error,
        operation: String,
    },
}

impl std::fmt::Display for WalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WalError::UnsupportedVersion {
                found,
                minimum,
                maximum,
            } => {
                write!(
                    f,
                    "Unsupported WAL format version {} (supported: {}-{})",
                    found, minimum, maximum
                )
            }
            WalError::CorruptRecord { reason } => {
                write!(f, "Corrupt WAL record: {}", reason)
            }
            WalError::ChecksumMismatch {
                artifact,
                found,
                expected,
            } => {
                write!(
                    f,
                    "Checksum mismatch for {}: found '{}', expected '{}'",
                    artifact, found, expected
                )
            }
            WalError::NonMonotonicSequenceNumber { expected, found } => {
                write!(
                    f,
                    "Non-monotonic sequence number: expected {}, found {}",
                    expected, found
                )
            }
            WalError::TruncatedRecord { path } => {
                write!(f, "Truncated WAL record in {:?}", path)
            }
            WalError::Io { source, operation } => {
                write!(f, "Io error during {}: {}", operation, source)
            }
        }
    }
}

impl std::error::Error for WalError {}

/// Persistence error wrapper that can wrap WalError.
pub type WalResult<T> = Result<T, WalError>;

/// Open a WAL writer for appending records.
pub fn wal_writer_open(
    path: &Path,
) -> Result<crate::persistence::wal::writer::WalWriter, PersistenceError> {
    crate::persistence::wal::writer::WalWriter::open(path)
}

/// Open a WAL reader for sequential reading.
pub fn wal_reader_open(
    path: &Path,
) -> Result<crate::persistence::wal::reader::WalReader, PersistenceError> {
    crate::persistence::wal::reader::WalReader::open(path)
}
