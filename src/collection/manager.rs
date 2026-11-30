use crate::collection::collection::Collection;
use crate::collection::error::CollectionError;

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
        self.collections.insert(name, collection);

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
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::config::HnswConfig;

    #[test]
    fn test_manager_create_and_retrieve_collection() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let collection = manager.create_collection("test".to_string(), 3, config).unwrap();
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

        let _ = manager.create_collection("test".to_string(), 3, config).unwrap();
        let err = manager.create_collection("test".to_string(), 3, config);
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

        manager.create_collection("test".to_string(), 3, config).unwrap();
        assert_eq!(manager.list_collections().len(), 1);

        let result = manager.delete_collection("test");
        assert!(result.is_ok());
        assert_eq!(manager.list_collections().len(), 0);
    }

    #[test]
    fn test_manager_deleting_one_preserves_others() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        manager.create_collection("collection_a".to_string(), 3, config).unwrap();
        manager.create_collection("collection_b".to_string(), 5, config).unwrap();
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

        manager.create_collection("zebra".to_string(), 3, config).unwrap();
        manager.create_collection("alpha".to_string(), 3, config).unwrap();
        manager.create_collection("middle".to_string(), 3, config).unwrap();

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

        let col_a = manager.create_collection("dim3".to_string(), 3, config_a).unwrap();
        let col_b = manager.create_collection("dim5".to_string(), 5, config_b).unwrap();

        assert_eq!(col_a.dimension(), 3);
        assert_eq!(col_b.dimension(), 5);
        assert_eq!(manager.list_collections().len(), 2);
    }

    #[test]
    fn test_manager_same_vector_id_allowed_in_separate_collections() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let col_a = manager.create_collection("col_a".to_string(), 3, config).unwrap();
        let col_b = manager.create_collection("col_b".to_string(), 3, config).unwrap();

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

        let err = manager.create_collection("test".to_string(), 0, config);
        assert!(matches!(
            err,
            Err(CollectionError::InvalidDimension { .. })
        ));
    }

    #[test]
    fn test_manager_get_collection_mut() {
        let mut manager = CollectionManager::new();
        let config = HnswConfig::default();

        let collection = manager.create_collection("test".to_string(), 3, config).unwrap();
        let mutable = manager.get_collection_mut("test").unwrap();
        // Modify the collection through the mutable reference
        assert_eq!(mutable.name(), "test");
    }
}
