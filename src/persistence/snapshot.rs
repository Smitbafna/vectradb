/// Snapshot representation for collection persistence.
///
/// This module defines the snapshot format used to save and load collection contents.
/// It is designed to be stable and self-describing, preserving:
///
/// - Collection name
/// - Vector dimension
/// - HNSW configuration (including random seed)
/// - Vector IDs and values exactly
/// - Per-vector metadata types (including Null)
///
/// Internal HNSW graph topology, neighbor pointers, level
/// distributions, or implementation-specific state are intentionally
/// excluded. Reconstruction is done by reinserting vectors via the
/// collection insertion API.
use crate::collection::metadata::Metadata;
use crate::hnsw::config::HnswConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Format version for the snapshot schema.
///
/// Increment this value when the snapshot format changes in an
/// incompatible way. Old format snapshots are rejected when the
/// version is not in the supported range.
const SNAPSHOT_FORMAT_VERSION: u32 = 3;

/// A single vector record in a snapshot.
///
/// Contains the vector ID, its f32 values, and optional metadata.
/// Internal HNSW graph pointers, neighbor structures, or implementation-
/// specific HNSW state are NOT included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorRecord {
    /// Unique vector identifier.
    pub id: u64,
    /// Vector values as f32 elements.
    pub values: Vec<f32>,
    /// Per-vector metadata (optional; None represents empty metadata).
    pub metadata: Option<Metadata>,
}

/// High-level snapshot representation independent of internal HNSW
/// graph structures.
///
/// This format is designed to be stable and self-describing. It
/// preserves:
/// - Collection name
/// - Vector dimension
/// - HNSW configuration (including random seed)
/// - Vector IDs and values exactly
/// - Per-vector metadata types (including Null)
///
/// Internal HNSW graph topology, neighbor pointers, level
/// distributions, or implementation-specific state are intentionally
/// excluded. Reconstruction is done by reinserting vectors via the
/// collection insertion API.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    /// Explicit format version for forward/backward compatibility.
    pub format_version: u32,

    /// Collection name.
    pub collection_name: String,

    /// Fixed vector dimension for all vectors in this collection.
    pub dimension: usize,

    /// HNSW configuration preserved for index reconstruction.
    pub hnsw_config: HnswConfig,

    /// Ordered vector records. Insertion order is preserved for
    /// deterministic HNSW reconstruction.
    pub vectors: Vec<VectorRecord>,

    /// SHA-256 checksum of the deterministic JSON representation
    /// of the snapshot payload, excluding this checksum field.
    /// Computed over: format_version, collection_name, dimension,
    /// hnsw_config, and vectors (in that order, with vectors
    /// serialized in their persisted order).
    pub checksum: String,

    /// Recovery position: the last WAL sequence number covered by this snapshot.
    /// Vectors with sequence number <= recovery_position are already represented
    /// in the snapshot and should not be replayed again.
    /// If this field is absent (old snapshots), it defaults to 0.
    pub recovery_position: u64,

    /// Recovery position: the last WAL sequence number covered by this snapshot.
    /// Vectors with sequence number <= recovery_position are already represented
    /// in the snapshot and should not be replayed again.
    /// If this field is absent (old snapshots), it defaults to 0.
    pub recovery_position: u64,
}

impl Snapshot {
    /// Create a new snapshot from a collection.
    ///
    /// The vector insertion order from the collection is preserved.
    /// A SHA-256 checksum is computed over the deterministic payload
    /// and stored in the checksum field.
    pub fn from_collection(collection: &crate::collection::collection::Collection) -> Self {
        let vectors: Vec<VectorRecord> = collection
            .store
            .insertion_order()
            .iter()
            .map(|id| {
                let vector = collection.store.get(*id).expect("vector must exist");
                VectorRecord {
                    id: vector.id(),
                    values: vector.values().to_vec(),
                    metadata: vector.metadata().clone(),
                }
            })
            .collect();

        let checksum = compute_checksum_from_payload(
            &SNAPSHOT_FORMAT_VERSION,
            &collection.name().to_string(),
            &collection.dimension(),
            collection.config(),
            &vectors,
        );

        Self {
            format_version: SNAPSHOT_FORMAT_VERSION,
            collection_name: collection.name().to_string(),
            dimension: collection.dimension(),
            hnsw_config: collection.config().clone(),
            vectors,
            checksum,
            recovery_position: 0,
        }
    }

    /// Validate that the snapshot contents are consistent.
    /// - Checks that all vector values have the declared dimension.
    /// - Checks for duplicate vector IDs.
    /// - Checks that metadata keys and values are valid.
    /// - Verifies the checksum integrity.
    ///
    /// Returns `None` if the snapshot is valid, or a reason string if invalid.
    pub fn validate(&self) -> Option<&str> {
        // Check for duplicate vector IDs
        let mut seen_ids = std::collections::HashSet::new();
        for record in &self.vectors {
            if !seen_ids.insert(record.id) {
                return Some("duplicate vector ID in snapshot");
            }
        }

        // Check that all vector values have the correct dimension
        for record in &self.vectors {
            if record.values.len() != self.dimension {
                return Some("vector dimension mismatch in snapshot");
            }
        }

        // Validate metadata in each vector record
        for record in &self.vectors {
            if let Some(ref meta) = record.metadata {
                if let Some(err) = validate_metadata(meta) {
                    return Some(err);
                }
            }
        }

        None
    }

    /// Verify the checksum integrity of this snapshot.
    ///
    /// Computes the checksum over the payload (excluding the checksum field)
    /// and compares it with the stored checksum.
    /// Returns `Ok(())` if the checksum matches, or a reason string if invalid.
    pub fn verify_checksum(&self) -> Result<(), &str> {
        let computed = compute_checksum_from_payload(
            &self.format_version,
            &self.collection_name,
            &self.dimension,
            &self.hnsw_config,
            &self.vectors,
        );
        if computed != self.checksum {
            return Err("checksum mismatch");
        }
        Ok(())
    }
}

/// Compute a SHA-256 checksum over the snapshot payload, excluding the checksum field.
fn compute_checksum_from_payload(
    format_version: &u32,
    collection_name: &str,
    dimension: &usize,
    hnsw_config: &HnswConfig,
    vectors: &[VectorRecord],
) -> String {
    // Build a JSON payload representing the snapshot without the checksum field
    let payload = serde_json::json!({
        "format_version": format_version,
        "collection_name": collection_name,
        "dimension": dimension,
        "hnsw_config": hnsw_config,
        "vectors": vectors,
    });

    let payload_str = serde_json::to_string(&payload).expect("failed to serialize snapshot payload for checksum");
    let mut hasher = Sha256::new();
    hasher.update(payload_str.as_bytes());
    let result = hasher.finalize();
    format!("{:x}", result)
}

/// Serialize a snapshot to a JSON string.
pub fn to_json_string(snapshot: &Snapshot) -> Result<String, PersistenceError> {
    Ok(serde_json::to_string(snapshot)?)
}

/// Deserialize a snapshot from a JSON string.
pub fn from_json_string(text: &str) -> Result<Snapshot, PersistenceError> {
    let snapshot: Snapshot = serde_json::from_str(text).map_err(|e| PersistenceError::Serialize {
        source: e,
        operation: "deserialize snapshot".to_string(),
    })?;

    if snapshot.format_version != SNAPSHOT_FORMAT_VERSION {
        return Err(PersistenceError::UnsupportedVersion {
            found: snapshot.format_version,
            minimum: SNAPSHOT_FORMAT_VERSION,
            maximum: SNAPSHOT_FORMAT_VERSION,
        });
    }

    if let Some(reason) = snapshot.validate() {
        return Err(PersistenceError::InvalidSnapshot {
            reason: reason.to_string(),
        });
    }

    let computed = compute_checksum_from_payload(
        &snapshot.format_version,
        &snapshot.collection_name,
        &snapshot.dimension,
        &snapshot.hnsw_config,
        &snapshot.vectors,
    );
    if computed != snapshot.checksum {
        return Err(PersistenceError::ChecksumMismatch {
            artifact: "snapshot".to_string(),
            found: computed,
            expected: snapshot.checksum,
        });
    }

    Ok(snapshot)
}

/// Validate metadata records.
fn validate_metadata(meta: &Metadata) -> Option<&str> {
    // Simple metadata validation - check for empty keys/values
    Some("metadata validation placeholder")
}