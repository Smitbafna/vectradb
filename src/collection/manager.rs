use crate::collection::collection::Collection;
use crate::collection::error::CollectionError;
use crate::hnsw::HnswConfig;
use crate::vector::Vector;

/// Manager that owns and multiple collections.
///
/// Collection names are unique. The manager provides operations to create,
/// retrieve, delete, and list collections. Listing collections is deterministic
/// and sorted by name.
pub struct CollectionManager {
    /// Ordered map of collection names to collections, providing deterministic
    /// iteration order sorted by name.
    collections: std::collections::BTreeMap<String, Collection>,
}

impl CollectionManager {
    /// Create a new empty CollectionManager.
    pub fn new() -> Self {
        CollectionManager {
            collections: std::collections::BTreeMap::new(),
        }
    }

    /// Create a new collection with the given name, dimension, and HNSW configuration.
    ///
    /// # Errors
    /// - Returns `CollectionError::InvalidCollectionName` if the name is empty or whitespace-only.
    /// - Returns `CollectionError::InvalidDimension` if the dimension is not positive.
    /// - Returns `CollectionError::DuplicateCollectionName` if a collection with the same name already exists.
    pub fn create_collection(
        &mut self,
        name: String,
        dimension: usize,
        config: HnswConfig,
    ) -> Result<Collection, CollectionError> {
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

        // Check for duplicate collection name
        if self.collections.contains_key(&name) {
            return Err(CollectionError::DuplicateCollectionName { name: name.clone() });
        }

        // Create the collection and insert into the manager
        let collection = Collection::new(name.clone(), dimension, config)?;
        self.collections.insert(name.clone(), collection);

        Ok(self.collections.get(&name).unwrap().clone())
    }

    /// Retrieve a collection by name (read-only).
    ///
    /// # Errors
    /// Returns `CollectionError::CollectionNotFound` if no collection with the given name exists.
    pub fn get_collection(&self, name: &str) -> Result<&Collection, CollectionError> {
        self.collections
            .get(name)
            .ok_or_else(|| CollectionError::CollectionNotFound {
                name: name.to_string(),
            })
    }

    /// Retrieve a collection by name (mutable).
    ///
    /// # Errors
    /// Returns `CollectionError::CollectionNotFound` if no collection with the given name exists.
    pub fn get_collection_mut(&mut self, name: &str) -> Result<&mut Collection, CollectionError> {
        self.collections
            .get_mut(name)
            .ok_or_else(|| CollectionError::CollectionNotFound {
                name: name.to_string(),
            })
    }

    /// Delete a collection by name.
    ///
    /// # Errors
    /// Returns `CollectionError::CollectionNotFound` if no collection with the given name exists.
    /// Deleting one collection must not affect other collections.
    pub fn delete_collection(&mut self, name: &str) -> Result<(), CollectionError> {
        if self.collections.remove(name).is_some() {
            Ok(())
        } else {
            Err(CollectionError::CollectionNotFound {
                name: name.to_string(),
            })
        }
    }

    /// List all collection names, sorted deterministically by name.
    pub fn list_collections(&self) -> Vec<String> {
        self.collections.keys().cloned().collect()
    }

    /// Returns the number of collections.
    pub fn len(&self) -> usize {
        self.collections.len()
    }

    /// Returns true if no collections exist.
    pub fn is_empty(&self) -> bool {
        self.collections.is_empty()
    }

    /// Check whether a collection with the given name exists.
    pub fn contains_collection(&self, name: &str) -> bool {
        self.collections.contains_key(name)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::HnswConfig;

    #[test]
    fn test_manager_create_and_retrieve_collection() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let collection = manager
            .create_collection("test".to_string(), 3, config)
            .unwrap();
        assert_eq!(collection.name(), "test");
        assert_eq!(collection.dimension(), 3);

        // Retrieve by name
        let retrieved = manager.get_collection("test").unwrap();
        assert_eq!(retrieved.name(), "test");
    }

    #[test]
    fn test_manager_duplicate_name_rejection() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let _ = manager
            .create_collection("test".to_string(), 3, config)
            .unwrap();
        let err = manager.create_collection("test".to_string(), 3, HnswConfig::default());
        assert!(matches!(
            err,
            Err(CollectionError::DuplicateCollectionName { .. })
        ));
    }

    #[test]
    fn test_manager_missing_collection_behavior() {
        let manager = CollectionManager::new();
        let err = manager.get_collection("nonexistent");
        assert!(matches!(
            err,
            Err(CollectionError::CollectionNotFound { .. })
        ));
    }

    #[test]
    fn test_manager_delete_collection() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        manager
            .create_collection("test".to_string(), 3, config)
            .unwrap();
        assert_eq!(manager.list_collections().len(), 1);

        let result = manager.delete_collection("test");
        assert!(result.is_ok());
        assert_eq!(manager.list_collections().len(), 0);
    }

    #[test]
    fn test_manager_deleting_one_preserves_others() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        manager
            .create_collection("collection_a".to_string(), 3, config)
            .unwrap();
        manager
            .create_collection("collection_b".to_string(), 5, HnswConfig::default())
            .unwrap();
        assert_eq!(manager.list_collections().len(), 2);

        let result = manager.delete_collection("collection_a");
        assert!(result.is_ok());
        assert_eq!(manager.list_collections().len(), 1);
        assert_eq!(manager.list_collections()[0], "collection_b");
    }

    #[test]
    fn test_manager_deterministic_listing() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        manager
            .create_collection("zebra".to_string(), 3, config)
            .unwrap();
        manager
            .create_collection("alpha".to_string(), 3, HnswConfig::default())
            .unwrap();
        manager
            .create_collection("middle".to_string(), 3, HnswConfig::default())
            .unwrap();

        let names = manager.list_collections();
        assert_eq!(names.len(), 3);
        assert_eq!(names[0], "alpha");
        assert_eq!(names[1], "middle");
        assert_eq!(names[2], "zebra");
    }

    #[test]
    fn test_manager_two_collections_different_dimensions() {
        let mut manager = CollectionManager::new();
        let config_a = HnswConfig::default();
        let config_b = HnswConfig::default();

        let mut col_a = manager
            .create_collection("dim3".to_string(), 3, config_a)
            .unwrap();
        let mut col_b = manager
            .create_collection("dim5".to_string(), 5, config_b)
            .unwrap();

        assert_eq!(col_a.dimension(), 3);
        assert_eq!(col_b.dimension(), 5);
        assert_eq!(manager.list_collections().len(), 2);
    }

    #[test]
    fn test_manager_same_vector_id_allowed_in_separate_collections() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let mut col_a = manager
            .create_collection("col_a".to_string(), 3, config)
            .unwrap();
        let mut col_b = manager
            .create_collection("col_b".to_string(), 3, HnswConfig::default())
            .unwrap();

        // Same vector ID in different collections should be allowed
        let v = Vector::new(42, vec![1.0, 2.0, 3.0]).unwrap();
        col_a.insert(v.clone()).unwrap();
        col_b.insert(v).unwrap(); // same ID, different collection

        assert_eq!(col_a.len(), 1);
        assert_eq!(col_b.len(), 1);
    }

    #[test]
    fn test_manager_create_with_empty_name_fails() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let err = manager.create_collection("".to_string(), 3, config);
        assert!(matches!(
            err,
            Err(CollectionError::InvalidCollectionName { .. })
        ));
    }

    #[test]
    fn test_manager_create_with_whitespace_name_fails() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let err = manager.create_collection("   ".to_string(), 3, config);
        assert!(matches!(
            err,
            Err(CollectionError::InvalidCollectionName { .. })
        ));
    }

    #[test]
    fn test_manager_create_with_invalid_dimension_fails() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let err = manager.create_collection("test".to_string(), 0, HnswConfig::default());
        assert!(matches!(err, Err(CollectionError::InvalidDimension { .. })));
    }

    #[test]
    fn test_manager_get_collection_mut() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let collection = manager
            .create_collection("test".to_string(), 3, config)
            .unwrap();
        let mutable = manager.get_collection_mut("test").unwrap();
        // Modify the collection through the mutable reference
        assert_eq!(mutable.name(), "test");
    }

    #[test]
    fn test_manager_collection_isolation_same_vector_id() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let mut col_a = manager
            .create_collection("col_a".to_string(), 3, config)
            .unwrap();
        let mut col_b = manager
            .create_collection("col_b".to_string(), 3, HnswConfig::default())
            .unwrap();

        let v = Vector::new(42, vec![1.0, 2.0, 3.0]).unwrap();
        col_a.insert(v.clone()).unwrap();
        col_b.insert(v).unwrap();

        assert_eq!(col_a.len(), 1);
        assert_eq!(col_b.len(), 1);
    }

    #[test]
    fn test_manager_collection_isolation_independent_contents() {
        let mut manager = CollectionManager::new();
        let config_a = HnswConfig::default();
        let config_b = HnswConfig::default();

        let mut col_a = manager
            .create_collection("col_a".to_string(), 3, config_a)
            .unwrap();
        let mut col_b = manager
            .create_collection("col_b".to_string(), 3, config_b)
            .unwrap();

        let v_a = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let v_b = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
        col_a.insert(v_a.clone()).unwrap();
        col_b.insert(v_b.clone()).unwrap();

        // Each collection only has its own vector
        assert_eq!(col_a.get(1), None);
        assert_eq!(col_a.get(2), None);
        assert_eq!(col_b.get(1), None);
        assert_eq!(col_b.get(2), None);
        assert_eq!(col_a.get(1), Some(v_a.clone()));
        assert_eq!(col_b.get(2), Some(v_b.clone()));
    }

    #[test]
    fn test_manager_collection_isolation_different_dimensions() {
        let mut manager = CollectionManager::new();
        let config_3 = HnswConfig::default();
        let config_5 = HnswConfig::default();

        let mut col_3 = manager
            .create_collection("dim3".to_string(), 3, config_3)
            .unwrap();
        let mut col_5 = manager
            .create_collection("dim5".to_string(), 5, config_5)
            .unwrap();

        // Verify dimensions
        assert_eq!(col_3.dimension(), 3);
        assert_eq!(col_5.dimension(), 5);

        // Try inserting wrong dimension into col_3 - should fail
        let wrong_dim = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let result = col_3.insert(wrong_dim);
        assert!(matches!(
            result,
            Err(CollectionError::VectorDimensionMismatch { .. })
        ));
        assert_eq!(col_3.len(), 0);

        // Insert correct dimension into col_5
        let v_5 = Vector::new(1, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        col_5.insert(v_5).unwrap();
        assert_eq!(col_5.len(), 1);
    }

    #[test]
    fn test_manager_collection_isolation_hnsw_config_differ() {
        let mut manager = CollectionManager::new();
        let config_m16 = HnswConfig::default();
        let mut config_m8 = HnswConfig::default();
        config_m8.m = 8;
        config_m8.m_max0 = 16;

        let mut col_m16 = manager
            .create_collection("m16".to_string(), 3, config_m16)
            .unwrap();
        let mut col_m8 = manager
            .create_collection("m8".to_string(), 3, config_m8)
            .unwrap();

        // Both have dimension 3 but different HNSW configs
        assert_eq!(col_m16.config().m, 16);
        assert_eq!(col_m8.config().m, 8);
    }

    #[test]
    fn test_manager_collection_isolation_insert_one_preserves_other() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let mut col_a = manager
            .create_collection("col_a".to_string(), 3, config)
            .unwrap();
        let mut col_b = manager
            .create_collection("col_b".to_string(), 3, HnswConfig::default())
            .unwrap();

        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        col_a.insert(v).unwrap();

        // col_b should still be empty
        assert_eq!(col_a.len(), 1);
        assert_eq!(col_b.len(), 0);
        assert!(col_b.is_empty());
    }

    #[test]
    fn test_manager_collection_isolation_delete_one_preserves_other() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        manager
            .create_collection("col_a".to_string(), 3, config)
            .unwrap();
        manager
            .create_collection("col_b".to_string(), 3, HnswConfig::default())
            .unwrap();

        // Delete col_a
        let result = manager.delete_collection("col_a");
        assert!(result.is_ok());
        assert_eq!(manager.list_collections().len(), 1);
        assert_eq!(manager.list_collections()[0], "col_b");

        // col_b should still exist and be operational
        let retrieved = manager.get_collection("col_b").unwrap();
        assert_eq!(retrieved.name(), "col_b");
    }

    #[test]
    fn test_manager_collection_isolation_recreate_deleted() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        // Create and delete a collection
        manager
            .create_collection("temp".to_string(), 3, config)
            .unwrap();
        assert_eq!(manager.list_collections().len(), 1);
        manager.delete_collection("temp").unwrap();
        assert_eq!(manager.list_collections().len(), 0);

        // Recreate with same name - should work and start empty
        let mut recreated = manager
            .create_collection("temp".to_string(), 3, HnswConfig::default())
            .unwrap();
        assert_eq!(recreated.name(), "temp");
        assert_eq!(recreated.len(), 0);
        assert!(recreated.is_empty());

        // Should be able to add vectors to the recreated collection
        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        assert!(recreated.insert(v).is_ok());
        assert_eq!(recreated.len(), 1);
    }

    #[test]
    fn test_manager_lifecycle_empty_creation() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        // Create empty collection
        let col = manager
            .create_collection("empty".to_string(), 3, config)
            .unwrap();
        assert!(col.is_empty());
        assert_eq!(col.len(), 0);
    }

    #[test]
    fn test_manager_lifecycle_insert_then_retrieve() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let mut col = manager
            .create_collection("test".to_string(), 3, config)
            .unwrap();
        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        col.insert(v).unwrap();

        // Retrieve and verify
        let retrieved = manager.get_collection("test").unwrap();
        assert_eq!(retrieved.len(), 1);
        let got = retrieved.get(1);
        assert!(got.is_some());
        assert_eq!(got.unwrap().id(), 1);
    }

    #[test]
    fn test_manager_lifecycle_search_through_collection() {
        let mut manager = CollectionManager::new();
        let mut config = HnswConfig::default();
        config.m = 16;
        config.m_max0 = 32;

        let mut col = manager
            .create_collection("searchable".to_string(), 3, config)
            .unwrap();

        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let v2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
        col.insert(v1).unwrap();
        col.insert(v2).unwrap();

        let query = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let results = col.search(&query, 2).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_manager_lifecycle_delete_unknown_name() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let result = manager.delete_collection("unknown");
        assert!(matches!(
            result,
            Err(CollectionError::CollectionNotFound { .. })
        ));
    }

    #[test]
    fn test_manager_lifecycle_duplicate_creation_rejection() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        manager
            .create_collection("dup".to_string(), 3, config)
            .unwrap();

        let err = manager.create_collection("dup".to_string(), 3, HnswConfig::default());
        assert!(matches!(
            err,
            Err(CollectionError::DuplicateCollectionName { .. })
        ));
    }

    #[test]
    fn test_manager_lifecycle_manager_unchanged_after_failed_operation() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        // Failed creation should not modify the manager
        let err = manager.create_collection("".to_string(), 3, config);
        assert!(matches!(
            err,
            Err(CollectionError::InvalidCollectionName { .. })
        ));
        assert_eq!(manager.list_collections().len(), 0);

        let err = manager.create_collection("test".to_string(), 0, HnswConfig::default());
        assert!(matches!(err, Err(CollectionError::InvalidDimension { .. })));
        assert_eq!(manager.list_collections().len(), 0);

        let err = manager.create_collection("test".to_string(), 3, HnswConfig::default());
        assert!(matches!(
            err,
            Err(CollectionError::DuplicateCollectionName { .. })
        ));
        assert_eq!(manager.list_collections().len(), 0);
    }
}
