use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::persistence::error::PersistenceError;
use crate::persistence::wal::record::{WalPayload, WalRecord, WalRecordType};

/// WAL writer that appends records to an append-only file.
pub struct WalWriter {
    path: std::path::PathBuf,
    next_sequence: u64,
    writer: BufWriter<std::fs::File>,
}

impl WalWriter {
    pub fn open(path: &Path) -> Result<Self, PersistenceError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| PersistenceError::Io {
                source: e,
                operation: format!("open WAL file {:?}", path),
            })?;

        let next_sequence = 1;

        let writer = BufWriter::new(file);

        Ok(WalWriter {
            path: path.to_path_buf(),
            next_sequence,
            writer,
        })
    }

    pub fn append(&mut self, record: &WalRecord) -> Result<(), PersistenceError> {
        // Validate sequence number monotonicity
        if record.sequence_number < self.next_sequence {
            return Err(PersistenceError::NonMonotonicSequenceNumber {
                expected: self.next_sequence,
                found: record.sequence_number,
            });
        }

        // Serialize record to bytes
        let bytes = self.serialize_record(record)?;

        // Write all bytes to file
        self.writer
            .write_all(&bytes)
            .map_err(|e| PersistenceError::Io {
                source: e,
                operation: "write WAL record".to_string(),
            })?;

        // Update next_sequence
        if record.sequence_number >= self.next_sequence {
            self.next_sequence = record.sequence_number + 1;
        }

        Ok(())
    }

    fn serialize_record(&self, record: &WalRecord) -> Result<Vec<u8>, PersistenceError> {
        use sha2::{Digest, Sha256};

        let mut bytes = Vec::new();

        // Write format version (u32 LE)
        bytes.extend_from_slice(&record.format_version.to_le_bytes());

        // Write sequence number (u64 LE)
        bytes.extend_from_slice(&record.sequence_number.to_le_bytes());

        // Write record type discriminant (u8)
        let type_byte = match record.record_type {
            WalRecordType::InsertVector => 0u8,
            WalRecordType::DeleteVector => 1u8,
            WalRecordType::UpdateMetadata => 2u8,
        };
        bytes.push(type_byte);

        // Write payload as JSON
        let payload_json =
            serde_json::to_string(&record.payload).map_err(|e| PersistenceError::Serialize {
                source: e,
                operation: "serialize WAL payload".to_string(),
            })?;
        bytes.extend_from_slice(payload_json.as_bytes());

        // Compute checksum over format_version + sequence_number + record_type + payload
        // (excluding the checksum field itself)
        let mut hasher = Sha256::new();
        hasher.update(&record.format_version.to_le_bytes());
        hasher.update(&record.sequence_number.to_le_bytes());
        bytes.push(type_byte); // already added
                               // We need to re-add type byte for checksum? Actually let's just hash the bytes we've written so far minus checksum
                               // Actually, let's compute checksum before appending it
                               // The checksum covers: format_version, sequence_number, record_type, payload
                               // But we've already added type byte to bytes. Let's compute it properly.

        // Reset: compute checksum over the fields
        let mut check_hasher = Sha256::new();
        check_hasher.update(&record.format_version.to_le_bytes());
        check_hasher.update(&record.sequence_number.to_le_bytes());
        check_hasher.update(&[type_byte]);
        check_hasher.update(payload_json.as_bytes());
        let checksum = format!("{:x}", check_hasher.finalize());

        // Write checksum as string
        let checksum_bytes = checksum.as_bytes();
        bytes.extend_from_slice(checksum_bytes);

        Ok(bytes)
    }

    pub fn flush(&mut self) -> Result<(), std::io::Error> {
        self.writer.flush()
    }

    pub fn sync(&mut self) -> Result<(), std::io::Error> {
        self.writer.get_mut().sync_all()
    }
}
