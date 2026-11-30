use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use crate::persistence::error::PersistenceError;
use crate::persistence::wal::record::{WalPayload, WalRecord, WalRecordType};

/// WAL reader that sequentially reads records from an append-only file.
pub struct WalReader {
    reader: BufReader<File>,
    path: std::path::PathBuf,
    last_sequence: u64,
}

impl WalReader {
    pub fn open(path: &Path) -> Result<Self, PersistenceError> {
        let file = File::open(path).map_err(|e| PersistenceError::Io {
            source: e,
            operation: format!("open WAL file {:?}", path),
        })?;

        let reader = BufReader::new(file);

        Ok(WalReader {
            reader,
            path: path.to_path_buf(),
            last_sequence: 0,
        })
    }

    /// Read the next record from the WAL file.
    ///
    /// Returns `Ok(None)` at clean EOF.
    /// Returns `Err` for malformed records, checksum failures, or truncated records.
    /// Validates sequence number monotonicity.
    pub fn read_next(&mut self) -> Result<Option<WalRecord>, PersistenceError> {
        // Try to read the fixed header: 4 bytes format_version + 8 bytes sequence_number + 1 byte record_type = 13 bytes
        let mut header = [0u8; 13];

        let bytes_read = self.reader.read_exact(&mut header).map_err(|e| {
            // If we couldn't read the full header, check if we're at EOF
            match self.reader.fill_buf() {
                Ok(buf) if buf.is_empty() => {
                    // Clean EOF
                    return Ok(None);
                }
                _ => PersistenceError::TruncatedRecord {
                    path: self.path.clone(),
                },
            }
        })?;

        if bytes_read < 13 {
            return Ok(None); // EOF or truncated
        }

        // Parse format version (u32 LE)
        let format_version = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);

        // Parse sequence number (u64 LE)
        let sequence_number = u64::from_le_bytes([
            header[4], header[5], header[6], header[7], header[8], header[9], header[10],
            header[11],
        ]);

        // Parse record type discriminant
        let type_byte = header[12];
        let record_type = match type_byte {
            0 => WalRecordType::InsertVector,
            1 => WalRecordType::DeleteVector,
            2 => WalRecordType::UpdateMetadata,
            _ => {
                return Err(PersistenceError::InvalidRecord {
                    reason: format!("unknown record type byte: {}", type_byte),
                })
            }
        };

        // Validate sequence number monotonicity
        if sequence_number <= self.last_sequence {
            return Err(PersistenceError::NonMonotonicSequenceNumber {
                expected: self.last_sequence + 1,
                found: sequence_number,
            });
        }
        self.last_sequence = sequence_number;

        // Now read the remaining bytes: payload JSON + checksum hex string (64 chars)
        let mut remaining = Vec::new();
        self.reader
            .read_to_end(&mut remaining)
            .map_err(|e| PersistenceError::Io {
                source: e,
                operation: "read WAL record payload".to_string(),
            })?;

        if remaining.is_empty() {
            // This means we had the header but no payload/checksum - truncated record
            return Err(PersistenceError::TruncatedRecord {
                path: self.path.clone(),
            });
        }

        // The checksum is the last 64 bytes (SHA-256 hex = 64 chars)
        let checksum_len = 64usize;

        if remaining.len() < checksum_len {
            return Err(PersistenceError::TruncatedRecord {
                path: self.path.clone(),
            });
        }

        // Extract checksum (last 64 bytes)
        let checksum_bytes = &remaining[remaining.len() - checksum_len..];
        let expected_checksum = String::from_utf8_lossy(checksum_bytes)
            .trim_end()
            .to_string();

        // The payload JSON is everything before the checksum
        let payload_bytes = &remaining[..remaining.len() - checksum_len];
        let payload_str = String::from_utf8_lossy(payload_bytes);

        // Parse payload
        let payload: WalPayload = serde_json::from_str(payload_str.as_ref()).map_err(|e| {
            PersistenceError::InvalidRecord {
                reason: format!("failed to parse payload: {}", e),
            }
        })?;

        // Create the record
        let record = WalRecord {
            format_version,
            sequence_number,
            record_type,
            payload,
            checksum: expected_checksum.clone(),
        };

        // Validate checksum
        record
            .validate_checksum()
            .map_err(|e| PersistenceError::ChecksumMismatch {
                artifact: "WAL record".to_string(),
                found: e,
                expected: record.checksum.clone(),
            })?;

        // Validate format version
        if format_version != 1 {
            return Err(PersistenceError::UnsupportedVersion {
                found: format_version,
                minimum: 1,
                maximum: 1,
            });
        }

        Ok(Some(record))
    }
}

impl Drop for WalReader {
    fn drop(&mut self) {
        // Best-effort close
    }
}
