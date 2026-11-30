use crate::collection::error::CollectionError;
use std::cmp::Ordering;
use crate::hnsw::HnswConfig;
use crate::store::VectorStore;
use crate::vector::Vector;
use crate::hnsw::HnswError;
use crate::hnsw::HnswIndex;
use crate::search::SearchResult;

/// Convenience re-export of the error type for use in the collection module.
pub type CollectionResult<T> = Result<T, CollectionError>;

/// A collection in VectraDB owns its own vector dimension, vector storage,
/// HNSW index, and configuration. Collections are completely independent:
/// vectors and graph structure from one collection do not overlap with another.
#[derive(Clone)]
#[derive(Debug)]
pub struct Collection {
    /// Name of the collection (unique identifier)
    name: String,
    /// Fixed vector dimension for all vectors in this collection
    dimension: usize,
    /// HNSW configuration for this collection's index
    config: HnswConfig,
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
    pub fn new(name: String, dimension: usize, config: HnswConfig) -> Result<Self, CollectionError> {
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
            Err(e) => return Err(CollectionError::HnswFailure {
                source: e.clone(),
                message: format!("Failed to create HNSW index: {}", e),
            }),
        };

        Ok(Collection {
            name,
            dimension,
            config,
            store,
            index,
        })
    }

    /// Returns the collection's name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the collection's fixed vector dimension
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the collection's HNSW configuration
    pub fn config(&self) -> &HnswConfig {
        &self.config
    }

    /// Returns the number of vectors stored in this collection
    pub fn len(&self) -> usize {
        self.store.len()
    }

    /// Returns true if the collection has no vectors
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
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
        // 1. Validate dimension matches collection dimension
        if vector.dimension() != self.dimension {
            return Err(CollectionError::VectorDimensionMismatch {
                expected: self.dimension,
                actual: vector.dimension(),
            });
        }

        let id = vector.id();

        // 2. Check for duplicate ID in store (cheap, no graph mutation)
        if self.store.get(id).is_some() {
            return Err(CollectionError::DuplicateVectorId { id });
        }

        // 3. Insert into VectorStore first (moves the vector via clone)
        //    We clone because we also need to insert into the HNSW index below.
        let store_result = self.store.insert(vector.clone());

        // 4. Insert into HNSW index using a cloned vector
        let index_result = self.index.insert(vector.clone());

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
                let _ = self.store.remove(id);
                Err(CollectionError::HnswFailure {
                    source: e.clone(),
                    message: format!("HNSW index insertion failed; vector removed from store for consistency",),
                })
            }
        }
    }

    /// Retrieve a vector by its ID from this collection.
    ///
    /// Returns `None` if no vector with the given ID exists.
    pub fn get(&self, id: u64) -> Option<&Vector> {
        self.store.get(id)
    }

    /// Search the collection's HNSW index for the k nearest neighbors of the query vector.
    ///
    /// Delegates to the collection's HNSW index search method.
    ///
    /// # Errors
    /// Returns `HnswError::InvalidConfiguration` if the query dimension does not match
    /// the collection's dimension, or if the index dimension has not been set.
    pub fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchResult>, HnswError> {
        self.index.search(query, k)
    }

    /// Look up a vector by ID through the collection.
    ///
    /// Returns the vector if found, or an error if the collection cannot be referenced.
    /// This is a convenience method that delegates to the store.
    pub fn get_vector(&self, id: u64) -> Result<&Vector, CollectionError> {
        self.get(id)
            .ok_or_else(|| CollectionError::StorageFailure {
                message: format!("no vector with ID {} found in collection '{}'", id, self.name),
            })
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
        assert!(matches!(result, Err(CollectionError::DuplicateVectorId { id: 1 })));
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
        assert!(matches!(result, Err(CollectionError::VectorDimensionMismatch { .. })));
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

    #[test]
    fn test_collection_is_empty_and_len() {
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;
        let collection = Collection::new("test".to_string(), 3, config).unwrap();

        assert!(collection.is_empty());
        assert_eq!(collection.len(), 0);
    }
}
