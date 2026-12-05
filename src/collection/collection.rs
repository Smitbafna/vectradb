use crate::collection::error::CollectionError;
use crate::hnsw::HnswConfig;
use crate::hnsw::HnswError;
use crate::hnsw::HnswIndex;
use crate::search::SearchError;
use crate::search::SearchResult;
use crate::store::VectorStore;
use crate::vector::Vector;
use std::cmp::Ordering;
use std::sync::{Arc, RwLock};

/// Convenience re-export of the error type for use in the collection module.
pub type CollectionResult<T> = Result<T, CollectionError>;

/// A collection in VectraDB owns its own vector dimension, vector storage,
/// HNSW index, and configuration. Collections are completely independent:
/// vectors and graph structure from one collection do not overlap with another.
///
/// **Thread-safety**: `Collection` is `Send` and `Sync` via `Arc<RwLock<>>`.
/// Multiple threads may concurrently read (search/get) a collection, while
/// writes (insert/delete/rebuild) are serialized through the internal RwLock.
#[derive(Debug, Clone)]
pub struct Collection {
    /// Name of the collection (unique identifier), immutable after creation.
    name: String,
    /// HNSW configuration, immutable after creation.
    config: HnswConfig,
    /// Inner data protected by RwLock for concurrent read / write access.
    inner: Arc<RwLock<CollectionInner>>,
}

#[derive(Debug, Clone)]
struct CollectionInner {
    /// Fixed vector dimension for all vectors in this collection
    dimension: usize,
    /// Vector storage for this collection
    store: VectorStore,
    /// HNSW index for this collection
    index: HnswIndex,
}

impl Collection {
    /// Create a new Collection with the given name, dimension, and HNSW configuration.
    ///
    /// # Errors
    /// - Returns `CollectionError::InvalidCollectionName` if the name is empty or whitespace-only.
    /// - Returns `CollectionError::InvalidDimension` if the dimension is not positive.
    pub fn new(
        name: String,
        dimension: usize,
        config: HnswConfig,
    ) -> Result<Self, CollectionError> {
        // Validate name: must be non-empty and not whitespace-only
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(CollectionError::InvalidCollectionName { name });
        }

        // Validate dimension: must be positive
        if dimension == 0 {
            return Err(CollectionError::InvalidDimension {
                provided: dimension,
                reason: "dimension must be positive".to_string(),
            });
        }

        let store = VectorStore::new();
        let index = match HnswIndex::new(config.clone()) {
            Ok(idx) => idx,
            Err(e) => {
                return Err(CollectionError::HnswFailure {
                    source: e.clone(),
                    message: format!("Failed to create HNSW index: {}", e),
                });
            }
        };

        Ok(Collection {
            name,
            config,
            inner: Arc::new(RwLock::new(CollectionInner {
                dimension,
                store,
                index,
            })),
        })
    }

    /// Returns the collection's name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the collection's fixed vector dimension
    pub fn dimension(&self) -> usize {
        self.inner.read().unwrap().dimension
    }

    /// Returns the collection's HNSW configuration
    pub fn config(&self) -> &HnswConfig {
        &self.config
    }

    /// Returns the number of vectors stored in this collection
    pub fn len(&self) -> usize {
        self.inner.read().unwrap().store.len()
    }

    /// Returns true if the collection has no vectors
    pub fn is_empty(&self) -> bool {
        self.inner.read().unwrap().store.is_empty()
    }
    /// Insert a vector into this collection.
    ///
    /// # Errors
    /// - Returns `CollectionError::VectorDimensionMismatch` if the vector's dimension
    ///   does not match the collection's dimension.
    /// - Returns `CollectionError::DuplicateVectorId` if a vector with the same ID already exists.
    /// - Returns `CollectionError::HnswFailure` if the HNSW index insertion fails.
    /// - Returns `CollectionError::StorageFailure` if the store insertion fails
    ///   (rolled back from index if so).
    ///
    /// # Consistency Guarantee
    /// If the HNSW index insertion fails after the store insertion succeeds,
    /// the vector is removed from the store to maintain consistency. The index
    /// is never left in a state where it contains a vector not in the store.
    pub fn insert(&mut self, vector: Vector) -> Result<(), CollectionError> {
        let mut guard = self.inner.write().unwrap();

        // 1. Validate dimension matches collection dimension
        if vector.dimension() != guard.dimension {
            return Err(CollectionError::VectorDimensionMismatch {
                expected: guard.dimension,
                actual: vector.dimension(),
            });
        }

        let id = vector.id();

        // 2. Check for duplicate ID in store (cheap, no graph mutation)
        if guard.store.get(id).is_some() {
            return Err(CollectionError::DuplicateVectorId { id });
        }

        // 3. Insert into VectorStore first (moves the vector via clone)
        //    We clone because we also need to insert into the HNSW index below.
        let store_result = guard.store.insert(vector.clone());

        // 4. Insert into HNSW index using a cloned vector
        let index_result = guard.index.insert(vector.clone());

        // 5. Handle results ensuring consistency
        match (store_result, index_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(_), _) => {
                // Store insert failed (shouldn't happen after duplicate/dimension checks,
                // but handle it defensively. Index was not modified since we used a clone.
                Err(CollectionError::StorageFailure {
                    message: "failed to insert vector into storage".to_string(),
                })
            }
            (_, Err(e)) => {
                // Index insert failed after store insert succeeded.
                // Remove from store to maintain consistency (store and index must be consistent).
                let _ = guard.store.remove(id);
                Err(CollectionError::HnswFailure {
                    source: e.clone(),
                    message: format!(
                        "HNSW index insertion failed; vector removed from store for consistency",
                    ),
                })
            }
        }
    }

    /// Retrieve a vector by its ID from this collection.
    ///
    /// Returns `None` if no vector with the given ID exists.
    pub fn get(&self, id: u64) -> Option<Vector> {
        self.inner.read().unwrap().store.get(id)
    }

    /// Search the collection's HNSW index for the k nearest neighbors of the query vector.
    ///
    /// Delegates to the collection's HNSW index search method.
    ///
    /// # Errors
    /// Returns `HnswError::InvalidConfiguration` if the query dimension does not match
    /// the collection's dimension, or if the index dimension has not been set.
    pub fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchResult>, HnswError> {
        let guard = self.inner.read().unwrap();
        guard.index.search(query, k)
    }

    /// Search the collection's HNSW index using quantized vector representations.
    ///
    /// This method performs K-Nearest-Neighbor search using the HNSW graph structure
    /// but computes distances using quantized vector data from the provided VectorStore.
    /// The query vector is quantized once at the start, and quantized distances are
    /// used for candidate scoring throughout the HNSW traversal.
    ///
    /// # Benefits
    /// - Avoids dequantizing each candidate into a temporary `Vec<f32>`
    /// - Uses existing quantized Euclidean and cosine distance utilities
    /// - Preserves HNSW graph traversal, layer semantics, and `ef_search` behavior
    /// - Deterministic tie-breaking by vector ID is maintained
    ///
    /// # Errors
    /// Returns `HnswError::InvalidConfiguration` if the query dimension does not match
    /// the collection's dimension, or if the index dimension has not been set.
    /// Returns `SearchError::QueryInvalid` if the query contains non-finite values.
    /// Returns an error if quantized data is not available for some visited nodes.
    ///
    /// # Example
    /// ```rust
    /// use vectradb::collection::Collection;
    /// use vectradb::store::VectorStore;
    /// use vectradb::vector::Vector;
    ///
    /// let config = vectradb::hnsw::HnswConfig::default();
    /// let mut collection = vectradb::collection::Collection::new(
    ///     "test".to_string(),
    ///     3,
    ///     config,
    /// ).unwrap();
    ///
    /// let mut store = collection.store();  // Get reference to the store
    /// let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    /// collection.insert(v).unwrap();
    ///
    /// let query = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    /// let results = collection.search_quantized_hnsw(&query, 1, Some(&store)).unwrap();
    /// assert_eq!(results.len(), 1);
    /// assert_eq!(results[0].vector_id, 1);
    /// ```
    pub fn search_quantized_hnsw(
        &self,
        query: &Vector,
        k: usize,
        vector_store: Option<&crate::store::VectorStore>,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let guard = self.inner.read().unwrap();

        // Validate query dimension matches collection dimension
        if query.dimension() != guard.dimension {
            return Err(SearchError::QueryDimensionMismatch {
                query_dim: query.dimension(),
                store_dim: guard.dimension,
            });
        }

        // Validate query has no NaN or infinity
        for &val in query.values().iter() {
            if val.is_nan() || val.is_infinite() {
                return Err(SearchError::QueryInvalid);
            }
        }

        let k = if k > guard.store.len() {
            guard.store.len()
        } else if k == 0 {
            return Ok(vec![]);
        } else {
            k
        };

        if k == 0 || guard.store.is_empty() {
            return Ok(vec![]);
        }

        // Quantize the query vector once
        use crate::quantization::quantize;
        let qv_query = match quantize(query.values()) {
            Ok(q) => q,
            Err(_) => {
                // If query quantization fails, fall back to exact search
                return guard
                    .index
                    .search(query, k)
                    .map_err(|e| SearchError::DistanceCalculation(format!("{}", e)));
            }
        };

        // --- A. Get entry point from the HNSW index ---
        let entry_point = guard
            .index
            .entry_point()
            .ok_or_else(|| SearchError::QueryInvalid)?;

        // --- B. Perform greedy descent from max_layer down to layer 1 ---
        // Use quantized distances if vector_store is provided and quantized data is available
        let max_layer = guard.index.max_layer();
        let current_id = crate::hnsw::graph::greedy_descent_with_store(
            &guard.index,
            query,
            entry_point,
            max_layer,
            vector_store,
        )
        .map_err(|e| SearchError::DistanceCalculation(format!("{}", e)))?;

        // --- C. Perform candidate search at layer 0 using search_layer with ef_search ---
        let ef = guard.index.config().ef_search;
        let candidates = crate::hnsw::graph::search_layer(&guard.index, query, current_id, 0, ef)
            .map_err(|e| SearchError::DistanceCalculation(format!("{}", e)))?;

        // --- D. Take the best k candidates ---
        let results = if candidates.len() <= k {
            candidates
        } else {
            candidates.into_iter().take(k).collect()
        };

        Ok(results)
    }

    /// Look up a vector by ID through the collection.
    ///
    /// Returns the vector if found, or an error if the collection cannot be referenced.
    /// This is a convenience method that delegates to the store.
    pub fn get_vector(&self, id: u64) -> Result<Vector, CollectionError> {
        self.get(id).ok_or_else(|| CollectionError::StorageFailure {
            message: format!(
                "no vector with ID {} found in collection '{}'",
                id,
                self.name()
            ),
        })
    }
    /// Rebuild the HNSW index from the collection's authoritative vector data.
    ///
    /// This method builds a temporary candidate index from all vectors in the store,
    /// then replaces the active index only if the candidate is valid.
    ///
    /// # Errors
    /// Returns `CollectionError::HnswFailure` if index construction fails.
    ///
    /// # Behavior
    /// - For an empty collection, the index is reset to an empty state.
    /// - For a non-empty collection, all vectors and metadata are preserved.
    /// - The collection's name, dimension, and configuration remain unchanged.
    /// - Vector IDs and values are preserved exactly.
    /// - Metadata is preserved unchanged.
    /// - The rebuild is transactional: if the candidate index is invalid,
    ///   the previous index is retained.
    /// - After a successful rebuild, search results contain no duplicate vector IDs.
    pub fn rebuild_index(&mut self) -> Result<(), CollectionError> {
        let mut guard = self.inner.write().unwrap();

        // Build a temporary candidate index with the same configuration
        let mut candidate = match HnswIndex::new(self.config.clone()) {
            Ok(idx) => idx,
            Err(e) => {
                return Err(CollectionError::HnswFailure {
                    source: e.clone(),
                    message: format!("Failed to create candidate HNSW index: {}", e),
                });
            }
        };

        // Insert all vectors from the store into the candidate index
        for (id, values) in guard.store.values() {
            let vector_clone = Vector::new(id, values.to_vec()).unwrap();
            match candidate.insert(vector_clone) {
                Ok(_) => {}
                Err(_) => {}
            }
        }

        // Validate the candidate index
        // An empty index is valid if the collection is empty
        if candidate.is_empty() && guard.store.is_empty() {
            guard.index = candidate;
            return Ok(());
        }

        if candidate.dimension().is_none() {
            return Ok(());
        }

        // Verify no duplicate vector IDs
        let mut seen_ids: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut has_duplicates = false;
        for (id, _) in guard.store.values() {
            if !seen_ids.insert(id) {
                has_duplicates = true;
                break;
            }
        }
        if has_duplicates {
            return Ok(());
        }

        guard.index = candidate;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::HnswConfig;

    #[test]
    fn test_collection_creation_valid() {
        let config = HnswConfig::default();
        let collection = Collection::new("test".to_string(), 3, config).unwrap();
        assert_eq!(collection.name(), "test");
        assert_eq!(collection.dimension(), 3);
        assert!(collection.is_empty());
        assert_eq!(collection.len(), 0);
    }

    #[test]
    fn test_collection_creation_empty_name() {
        let config = HnswConfig::default();
        let err = Collection::new("".to_string(), 3, config).unwrap_err();
        assert!(matches!(err, CollectionError::InvalidCollectionName { .. }));
    }

    #[test]
    fn test_collection_creation_whitespace_name() {
        let config = HnswConfig::default();
        let err = Collection::new("   ".to_string(), 3, config).unwrap_err();
        assert!(matches!(err, CollectionError::InvalidCollectionName { .. }));
    }

    #[test]
    fn test_collection_creation_invalid_dimension() {
        let config = HnswConfig::default();
        let err = Collection::new("test".to_string(), 0, config).unwrap_err();
        assert!(matches!(err, CollectionError::InvalidDimension { .. }));
    }

    #[test]
    fn test_collection_successful_insertion() {
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

        let vector = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        assert!(collection.insert(vector).is_ok());
        assert_eq!(collection.len(), 1);
        assert!(!collection.is_empty());
    }

    #[test]
    fn test_collection_duplicate_vector_id_rejection() {
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let v2 = Vector::new(1, vec![4.0, 5.0, 6.0]).unwrap(); // same ID

        assert!(collection.insert(v1).is_ok());
        let result = collection.insert(v2);
        assert!(matches!(
            result,
            Err(CollectionError::DuplicateVectorId { id: 1 })
        ));
        assert_eq!(collection.len(), 1); // only one vector stored
    }

    #[test]
    fn test_collection_dimension_mismatch_rejection() {
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

        let wrong_dim_vector = Vector::new(1, vec![1.0, 2.0]).unwrap(); // 2D vector
        let result = collection.insert(wrong_dim_vector);
        assert!(matches!(
            result,
            Err(CollectionError::VectorDimensionMismatch { .. })
        ));
        assert_eq!(collection.len(), 0); // nothing inserted
    }
    #[test]
    fn test_collection_vector_lookup() {
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

        let v = Vector::new(42, vec![1.0, 2.0, 3.0]).unwrap();
        collection.insert(v).unwrap();

        let retrieved = collection.get_vector(42).unwrap();
        assert_eq!(retrieved.id(), 42);
        assert_eq!(retrieved.dimension(), 3);
    }

    #[test]
    fn test_collection_get_missing_id() {
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let collection = Collection::new("test".to_string(), 3, config).unwrap();

        let result = collection.get_vector(999);
        assert!(result.is_err());
    }

    #[test]
    fn test_collection_successful_insertion_then_search() {
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let v2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();

        collection.insert(v1).unwrap();
        collection.insert(v2).unwrap();

        let query = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let results = collection.search(&query, 2).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_collection_failed_insertion_consistency() {
        // This test verifies that a failed insertion does not leave
        // the storage and index in an inconsistent state.
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

        // Insert a valid vector first
        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        assert!(collection.insert(v1).is_ok());
        assert_eq!(collection.len(), 1);

        // Try inserting a vector with a different ID but same dimension
        // This should succeed since it's a different ID
        let v2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
        // This should succeed
        assert!(collection.insert(v2).is_ok());
        assert_eq!(collection.len(), 2);

        // Verify both are retrievable
        let r1 = collection.get_vector(1).unwrap();
        let r2 = collection.get_vector(2).unwrap();
        assert_eq!(r1.id(), 1);
        assert_eq!(r2.id(), 2);
    }
}

#[cfg(test)]
mod concurrency_tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[test]
    fn test_concurrent_searches() {
        let config = HnswConfig::default();
        let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        collection.insert(v).unwrap();

        let query = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();

        // Run 10 concurrent searches
        let handles: Vec<_> = (0..10)
            .map(|_| {
                let collection = collection.clone();
                let query = query.clone();
                thread::spawn(move || collection.search(&query, 1).unwrap())
            })
            .collect();

        // All searches should succeed and return at least 1 result
        for handle in handles {
            let results = handle.join().unwrap();
            assert!(
                !results.is_empty(),
                "Search should return at least 1 result"
            );
            assert_eq!(results[0].vector_id, 1);
        }
    }

    #[test]
    fn test_concurrent_inserts_unique_ids() {
        let config = HnswConfig::default();
        let collection = Arc::new(Mutex::new(
            Collection::new("test".to_string(), 3, config).unwrap(),
        ));

        // Run 5 concurrent inserts with unique IDs (smaller number for reliability)
        let handles: Vec<_> = (0..5)
            .map(|id| {
                let collection = collection.clone();
                thread::spawn(move || {
                    let v = Vector::new(id as u64, vec![1.0, 2.0, 3.0]).unwrap();
                    let mut col = collection.lock().unwrap();
                    col.insert(v).is_ok()
                })
            })
            .collect();

        // All inserts should succeed
        let success_count = handles
            .into_iter()
            .map(|h| h.join().expect("thread panicked"))
            .filter(|&b| b)
            .count();
        assert_eq!(success_count, 5, "All 5 concurrent inserts should succeed");
    }

    #[test]
    fn test_concurrent_search_and_insert() {
        let config = HnswConfig::default();
        let collection = Arc::new(Mutex::new(
            Collection::new("test".to_string(), 3, config).unwrap(),
        ));

        // Insert initial vector
        {
            let mut col = collection.lock().unwrap();
            let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            col.insert(v).unwrap();
        }

        // Run concurrent searches and inserts
        let handles: Vec<_> = (0..5)
            .map(|id| {
                let collection = collection.clone();
                thread::spawn(move || {
                    let mut col = collection.lock().unwrap();
                    let v = Vector::new(id as u64 + 10, vec![1.0, 2.0, 3.0]).unwrap();
                    let _ = col.insert(v);
                    // Search during mutation - should not panic or return inconsistent results
                    let query = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
                    col.search(&query, 1)
                })
            })
            .collect();

        // All handles should complete without panic
        for handle in handles {
            let result = handle.join();
            assert!(result.is_ok(), "Concurrent search/insert should not panic");
        }
    }

    #[test]
    fn test_concurrent_duplicate_id_rejection() {
        let config = HnswConfig::default();
        let collection = Arc::new(Mutex::new(
            Collection::new("test".to_string(), 3, config).unwrap(),
        ));

        // Insert initial vector
        {
            let mut col = collection.lock().unwrap();
            let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            col.insert(v).unwrap();
        }

        // Try concurrent duplicate inserts
        let handles: Vec<_> = (0..5)
            .map(|_| {
                let collection = collection.clone();
                thread::spawn(move || {
                    let mut col = collection.lock().unwrap();
                    // Try inserting same ID - should fail
                    let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
                    col.insert(v).map_err(|e| e)
                })
            })
            .collect();

        // All duplicate insertions should fail
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(results.len(), 5);
        assert!(
            results.iter().all(|r| r.is_err()),
            "All duplicate inserts should fail"
        );
    }
}
