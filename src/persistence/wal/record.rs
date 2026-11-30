/// WAL record types supported by the Write-Ahead Log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WalRecordType {
    /// Record of an inserted vector.
    InsertVector,
    /// Record of a deleted vector.
    DeleteVector,
    /// Record of updated vector metadata.
    UpdateMetadata,
}

/// A strongly typed payload for each WAL record type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WalPayload {
    /// Payload for an InsertVector record.
    InsertVector {
        /// The vector ID being inserted.
        vector_id: u64,
        /// The vector values.
        values: Vec<f32>,
        /// Optional metadata associated with the vector.
        metadata: Option<crate::collection::metadata::Metadata>,
    },
    /// Payload for a DeleteVector record.
    DeleteVector {
        /// The vector ID being deleted.
        vector_id: u64,
    },
    /// Payload for an UpdateMetadata record.
    UpdateMetadata {
        /// The vector ID being updated.
        vector_id: u64,
        /// The new metadata.
        metadata: crate::collection::metadata::Metadata,
    },
}

/// A versioned, checksummed WAL record.
#[derive(Debug, Clone)]
pub struct WalRecord {
    /// Format version (currently 1).
    pub format_version: u32,
    /// Monotonically increasing sequence number.
    pub sequence_number: u64,
    /// Type of record.
    pub record_type: WalRecordType,
    /// Payload containing record-specific data.
    pub payload: WalPayload,
    /// SHA-256 checksum of the deterministic JSON serialization of
    /// the fields covered by the checksum, excluding the checksum field itself.
    pub checksum: String,
}

impl WalRecord {
    /// Create a new WAL record with the given fields and compute its checksum.
    pub fn new(
        format_version: u32,
        sequence_number: u64,
        record_type: WalRecordType,
        payload: WalPayload,
    ) -> Result<Self, String> {
        let checksum =
            Self::compute_checksum(format_version, sequence_number, &record_type, &payload)?;
        Ok(Self {
            format_version,
            sequence_number,
            record_type,
            payload,
            checksum,
        })
    }

    /// Compute SHA-256 checksum over the deterministic JSON serialization
    /// of the fields covered by the checksum, excluding the checksum field itself.
    ///
    /// The checksum covers: format_version, sequence_number, record_type, and payload,
    /// serialized in that order as a JSON object without a checksum field.
    fn compute_checksum(
        format_version: u32,
        sequence_number: u64,
        record_type: &WalRecordType,
        payload: &WalPayload,
    ) -> Result<String, String> {
        use sha2::{Digest, Sha256};

        // Build a JSON payload representing the fields covered by the checksum,
        // excluding the checksum field itself.
        // We serialize as: { "format_version": ..., "sequence_number": ..., "record_type": ..., "payload": ... }
        let payload_json = serde_json::json!({
            "format_version": format_version,
            "sequence_number": sequence_number,
            "record_type": serde_json::to_value(record_type).map_err(|e| format!("serialize record_type: {}", e))?,
            "payload": serde_json::to_value(payload).map_err(|e| format!("serialize payload: {}", e))?,
        });

        let payload_str = serde_json::to_string(&payload_json)
            .map_err(|e| format!("serialize payload: {}", e))?;

        let mut hasher = Sha256::new();
        hasher.update(payload_str.as_bytes());
        let result = hasher.finalize();
        Ok(format!("{:x}", result))
    }

    /// Validate that the record's checksum is correct.
    pub fn validate_checksum(&self) -> Result<(), String> {
        let computed = Self::compute_checksum(
            self.format_version,
            self.sequence_number,
            &self.record_type,
            &self.payload,
        )?;
        if computed != self.checksum {
            return Err(format!(
                "checksum mismatch: computed '{}', expected '{}'",
                computed, self.checksum
            ));
        }
        Ok(())
    }
}

impl Default for WalRecordType {
    fn default() -> Self {
        WalRecordType::InsertVector
    }
}

impl Default for WalPayload {
    fn default() -> Self {
        WalPayload::InsertVector {
            vector_id: 0,
            values: Vec::new(),
            metadata: None,
        }
    }
}
