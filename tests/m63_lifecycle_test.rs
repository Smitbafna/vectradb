use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use tempfile::TempDir;

use crate::collection::collection::Collection;
use crate::collection::manager::CollectionManager;
use crate::collection::metadata::Metadata;
use crate::hnsw::config::HnswConfig;
use crate::vector::Vector;
use serde_json;

fn create_test_collection() -> Collection {
    let mut config = HnswConfig::default();
    config.m = 16;
    config.m_max0 = 32;
    Collection::new("test".to_string(), 3, config).unwrap()
}

fn create_snapshot_from_collection(collection: &Collection) -> String {
    let vectors: Vec<serde_json::Value> = collection
        .store
        .insertion_order()
        .iter()
        .map(|id| {
            let vector = collection.store.get(*id).expect("vector must exist");
            serde_json::json!({
                "id": vector.id(),
                "values": vector.values(),
                "metadata": vector.metadata().clone()
            })
        })
        .collect();
    let snapshot = serde_json::json!({
        "format_version": 3,
        "collection_name": collection.name(),
        "dimension": collection.dimension(),
        "hnsw_config": serde_json::to_value(&*collection.config()).unwrap(),
        "vectors": vectors,
    });
    serde_json::to_string(&snapshot).unwrap()
}

fn metadata_key_value(key: &str, value: &str) -> Metadata {
    let mut meta = BTreeMap::new();
    meta.insert(
        key.to_string(),
        crate::collection::metadata::MetadataValue::string(value.to_string()),
    );
    meta
}

fn recover_from_snapshot_and_wal(
    collection: &mut Collection,
    snapshot_path: &Path,
    wal_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let snapshot_text = std::fs::read_to_string(snapshot_path)
        .map_err(|e| format!("failed to read snapshot: {}", e))?;
    let snapshot: serde_json::Value = serde_json::from_str(&snapshot_text)
        .map_err(|e| format!("failed to parse snapshot: {}", e))?;
    let collection_name = snapshot["collection_name"]
        .as_str()
        .ok_or("missing collection_name")?;
    let dimension = snapshot["dimension"].as_u64().ok_or("missing dimension")? as usize;
    let config = collection.config().clone();
    let mut candidate = Collection::new(collection_name.to_string(), dimension, config)
        .map_err(|e| format!("failed to create candidate: {}", e))?;
    for vec_record in &snapshot["vectors"] {
        let vid = vec_record["id"].as_u64().ok_or("missing vector id")? as u64;
        let values = vec_record["values"].as_array().ok_or("missing values")?;
        let vals_f32: Vec<f32> = values.iter().map(|v| v.as_f32().unwrap()).collect();
        let meta_opt = vec_record.get("metadata");
        let metadata = if let Some(meta) = meta_opt {
            let mut m = BTreeMap::new();
            for (k, v) in meta.as_object().unwrap().iter() {
                let val = v.as_str().unwrap_or("");
                m.insert(
                    k.clone(),
                    crate::collection::metadata::MetadataValue::string(val.to_string()),
                );
            }
            Some(m)
        } else {
            None
        };
        let vector =
            Vector::new(vid, vals_f32).map_err(|e| format!("failed to create vector: {}", e))?;
        candidate.store.insert(vector.clone())?;
        candidate.index.insert(vector.clone())?;
    }
    candidate
        .rebuild_index()
        .map_err(|e| format!("failed to rebuild index: {}", e))?;
    let wal_file =
        std::fs::File::open(wal_path).map_err(|e| format!("failed to open WAL: {}", e))?;
    use std::io::BufReader;
    let mut reader = BufReader::new(wal_file);
    loop {
        let mut header = [0u8; 13];
        let bytes_read = reader
            .read_exact(&mut header)
            .map_err(|e| format!("failed to read WAL header: {}", e))?;
        if bytes_read < 13 {
            let buf = reader.fill_buf();
            if buf.is_empty() {
                break;
            }
            return Err("truncated WAL header".to_string());
        }
        let sequence_number = u64::from_le_bytes([
            header[4], header[5], header[6], header[7], header[8], header[9], header[10],
            header[11],
        ]);
        let type_byte = header[12];
        let record_type = match type_byte {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => return Err(format!("unknown record type: {}", type_byte)),
        };
        let mut remaining = Vec::new();
        reader
            .read_to_end(&mut remaining)
            .map_err(|e| format!("failed to read WAL payload: {}", e))?;
        if remaining.is_empty() {
            break;
        }
        let checksum_len = 64;
        if remaining.len() < checksum_len {
            return Err("truncated WAL checksum".to_string());
        }
        let expected_checksum =
            String::from_utf8_lossy(&remaining[remaining.len() - checksum_len..])
                .trim_end()
                .to_string();
        let payload_bytes = &remaining[..remaining.len() - checksum_len];
        let payload_str = String::from_utf8_lossy(payload_bytes);
        let payload: serde_json::Value = serde_json::from_str(payload_str.as_ref())
            .map_err(|e| format!("failed to parse payload: {}", e))?;
        match record_type {
            0 => {
                let vid = payload["vector_id"].as_u64().ok_or("missing vector_id")? as u64;
                let values = payload["values"].as_array().ok_or("missing values")?;
                let vals_f32: Vec<f32> = values.iter().map(|v| v.as_f32().unwrap()).collect();
                let vector = Vector::new(vid, vals_f32)
                    .map_err(|e| format!("failed to create vector: {}", e))?;
                candidate.store.insert(vector.clone())?;
                candidate.index.insert(vector.clone())?;
            }
            1 => {
                let vid = payload["vector_id"].as_u64().ok_or("missing vector_id")? as u64;
                candidate.store.remove(vid);
            }
            _ => return Err(format!("unsupported record type: {}", record_type)),
        }
    }
    std::mem::swap(collection, &mut candidate);

    #[test]
    fn test_m63_full_lifecycle() -> Result<(), Box<dyn std::error::Error>> {
        use sha2::Digest;
        use tempfile::TempDir;

        // === Step 1: Create a persistent collection and insert vectors ===
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();
        let mut col = manager
            .create_collection("lifecycle_test".to_string(), 3, config)
            .unwrap();

        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let v2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
        let v3 = Vector::new(3, vec![7.0, 8.0, 9.0]).unwrap();

        col.insert(v1).unwrap();
        col.insert(v2).unwrap();
        col.insert(v3).unwrap();

        assert_eq!(col.len(), 3);
        assert_eq!(manager.list_collections().len(), 1);

        // === Step 2: Update metadata via WAL ===
        let v4 = Vector::new(4, vec![10.0, 11.0, 12.0]).unwrap();
        col.insert(v4).unwrap();

        let tmp_dir = TempDir::new().unwrap();
        let wal_path = tmp_dir.path().join("wal.wal");
        let snap_path = tmp_dir.path().join("snap.json");

        // Write snapshot
        let snapshot_text = create_snapshot_from_collection(&col);
        std::fs::write(&snap_path, &snapshot_text).unwrap();

        // === Step 3: Delete a vector via WAL ===
        let mut wal_file = std::fs::File::create(&wal_path).unwrap();
        let mut writer = std::io::BufWriter::new(&mut wal_file);
        let delete_payload = serde_json::json!({"vector_id": 2});
        let payload_json = serde_json::to_string(&delete_payload).unwrap();
        let mut hasher = sha2::Sha256::new();
        hasher.update(&1u32.to_le_bytes());
        hasher.update(&1u64.to_le_bytes());
        hasher.update(&1u8.to_le_bytes());
        hasher.update(payload_json.as_bytes());
        let checksum = format!("{:x}", hasher.finalize());
        writer.write_all(&1u32.to_le_bytes())?;
        writer.write_all(&1u64.to_le_bytes())?;
        writer.write_all(&[1u8])?;
        writer.write_all(payload_json.as_bytes())?;
        writer.write_all(checksum.as_bytes())?;
        writer.flush().unwrap();

        // === Step 4: Checkpoint - already written above ===

        // === Step 5: Recover into a fresh collection ===
        let mut recovered = Collection::new("lifecycle_test".to_string(), 3, config).unwrap();
        recover_from_snapshot_and_wal(&mut recovered, &snap_path, &wal_path).unwrap();

        // === Step 6: Verify vectors, metadata, and search ===
        assert_eq!(
            recovered.len(),
            3,
            "Expected 3 vectors after recovery (1, 3, 4), got {}",
            recovered.len()
        );
        assert!(
            recovered.get(1).is_some(),
            "Vector 1 should exist after recovery"
        );
        assert!(
            recovered.get(2).is_none(),
            "Vector 2 should NOT exist after WAL deletion"
        );
        assert!(
            recovered.get(3).is_some(),
            "Vector 3 should exist after recovery"
        );
        assert!(
            recovered.get(4).is_some(),
            "Vector 4 should exist after recovery"
        );

        let query = Vector::new(10, vec![1.0, 2.0, 3.0]).unwrap();
        let results = recovered.search(&query, 3).unwrap();
        let result_ids: Vec<u64> = results.iter().map(|r| r.vector_id).collect();
        assert!(result_ids.contains(&1), "Vector 1 should be searchable");
        assert!(result_ids.contains(&3), "Vector 3 should be searchable");
        assert!(
            !result_ids.contains(&2),
            "Vector 2 should NOT be searchable (deleted)"
        );

        // === Step 7: Perform additional mutations after recovery ===
        let v5 = Vector::new(5, vec![13.0, 14.0, 15.0]).unwrap();
        recovered.insert(v5).unwrap();
        assert_eq!(
            recovered.len(),
            4,
            "Expected 4 vectors after insert, got {}",
            recovered.len()
        );

        // === Step 8: Checkpoint again ===
        let snapshot2_text = create_snapshot_from_collection(&recovered);
        let snap2_path = tmp_dir.path().join("snap2.json");
        std::fs::write(&snap2_path, &snapshot2_text).unwrap();

        // Write another WAL record (update metadata on vector 5)
        let mut wal_file2 = std::fs::File::create(&wal_path).unwrap();
        let mut writer2 = std::io::BufWriter::new(&mut wal_file2);
        let update_payload = serde_json::json!({"vector_id": 5});
        let payload_json2 = serde_json::to_string(&update_payload).unwrap();
        let mut hasher2 = sha2::Sha256::new();
        hasher2.update(&1u32.to_le_bytes());
        hasher2.update(&2u64.to_le_bytes());
        hasher2.update(&2u8.to_le_bytes());
        hasher2.update(payload_json2.as_bytes());
        let checksum2 = format!("{:x}", hasher2.finalize());
        writer2.write_all(&1u32.to_le_bytes())?;
        writer2.write_all(&2u64.to_le_bytes())?;
        writer2.write_all(&[2u8])?;
        writer2.write_all(payload_json2.as_bytes())?;
        writer2.write_all(checksum2.as_bytes())?;
        writer2.flush().unwrap();

        // === Step 9: Recover a second time ===
        let mut recovered2 = Collection::new("lifecycle_test".to_string(), 3, config).unwrap();
        recover_from_snapshot_and_wal(&mut recovered2, &snap2_path, &wal_path).unwrap();

        // === Step 10: Verify the second recovery ===
        assert_eq!(
            recovered2.len(),
            4,
            "Expected 4 vectors after second recovery, got {}",
            recovered2.len()
        );
        assert!(
            recovered2.get(1).is_some(),
            "Vector 1 should exist after second recovery"
        );
        assert!(
            recovered2.get(3).is_some(),
            "Vector 3 should exist after second recovery"
        );
        assert!(
            recovered2.get(4).is_some(),
            "Vector 4 should exist after second recovery"
        );
        assert!(
            recovered2.get(5).is_some(),
            "Vector 5 should exist after second recovery"
        );
        assert!(
            recovered2.get(2).is_none(),
            "Vector 2 should NOT exist after second recovery (deleted)"
        );

        let results = recovered2.search(&query, 3).unwrap();
        let result_ids: Vec<u64> = results.iter().map(|r| r.vector_id).collect();
        assert!(
            result_ids.contains(&1),
            "Vector 1 should be searchable after second recovery"
        );
        assert!(
            result_ids.contains(&3),
            "Vector 3 should be searchable after second recovery"
        );
        assert!(
            !result_ids.contains(&2),
            "Vector 2 should NOT be searchable after second recovery"
        );

        println!("M6.3 full lifecycle test PASSED");
        Ok(())
    }
}
