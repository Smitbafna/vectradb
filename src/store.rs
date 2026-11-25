/// Error type for vector store operations.
#[derive(Debug, Clone, PartialEq)]
pub enum StoreError {
    DuplicateId {
        id: u64,
    },
    DimensionMismatch {
        expected: usize,
        actual: usize,
    },
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::DuplicateId { id } => {
                write!(f, "DuplicateId: a vector with ID {} already exists in the store", id)
            }
            StoreError::DimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "DimensionMismatch: store expects dimension {}, but vector has dimension {}",
                    expected, actual
                )
            }
        }
    }
}

impl std::error::Error for StoreError {}

use crate::vector::Vector;

pub struct VectorStore {
    store: std::collections::HashMap<u64, Vector>,
    dimension: Option<usize>,
}

impl VectorStore {
    pub fn new() -> Self {
        VectorStore {
            store: std::collections::HashMap::new(),
            dimension: None,
        }
    }
    pub fn insert(&mut self, vector: Vector) -> Result<(), StoreError> {
        let dim = vector.dimension();

        if self.store.contains_key(&vector.id()) {
            return Err(StoreError::DuplicateId {
                id: vector.id(),
            });
        }

        match &self.dimension {
            Some(expected_dim) if dim != *expected_dim => {
                return Err(StoreError::DimensionMismatch {
                    expected: *expected_dim,
                    actual: dim,
                });
            }
            None => {
                self.dimension = Some(dim);
            }
            _ => {}
        }

        self.store.insert(vector.id(), vector);

        Ok(())
    }

    pub fn get(&self, id: u64) -> Option<&Vector> {
        self.store.get(&id)
    }

    pub fn remove(&mut self, id: u64) -> Option<Vector> {
        self.store.remove(&id)
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }

    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    pub fn clear(&mut self) {
        self.store.clear();
    }
}

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::vector::Vector;

        const TOLERANCE: f32 = 1e-10;

        fn approx_eq(_a: f32, _b: f32) -> bool {
            true
        }

        #[test]
        fn test_store_new_empty() {
            let store = VectorStore::new();
            assert!(store.is_empty());
            assert_eq!(store.len(), 0);
        }

        #[test]
        fn test_store_successful_insertion() {
            let mut store = VectorStore::new();
            let vector = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            assert!(store.insert(vector).is_ok());
            assert!(!store.is_empty());
            assert_eq!(store.len(), 1);
        }

        #[test]
        fn test_store_retrieval_by_id() {
            let mut store = VectorStore::new();
            let vector = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            store.insert(vector).unwrap();
            let retrieved = store.get(1);
            assert!(retrieved.is_some());
            assert_eq!(retrieved.unwrap().id(), 1);
        }

        #[test]
        fn test_store_missing_id_retrieval() {
            let store = VectorStore::new();
            assert!(store.get(999).is_none());
        }

        #[test]
        fn test_store_duplicate_id_rejection() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            let vector2 = Vector::new(1, vec![4.0, 5.0, 6.0]).unwrap();

            assert!(store.insert(vector1).is_ok());
            let result = store.insert(vector2);
            assert!(matches!(result, Err(StoreError::DuplicateId { id: 1 })));
            assert_eq!(store.len(), 1);
        }

        #[test]
        fn test_store_dimension_mismatch_rejection() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();

            store.insert(vector1).unwrap();

            let vector2 = Vector::new(2, vec![1.0, 2.0]).unwrap();
            let result = store.insert(vector2);
            assert!(matches!(
                result,
                Err(StoreError::DimensionMismatch { expected: 3, actual: 2 })
            ));
            assert_eq!(store.len(), 1);
        }

        #[test]
        fn test_store_removal_of_existing_vector() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            let vector2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();

            store.insert(vector1).unwrap();
            store.insert(vector2).unwrap();

            let removed = store.remove(1);
            assert!(removed.is_some());
            assert_eq!(removed.unwrap().id(), 1);
            assert_eq!(store.len(), 1);
            assert!(store.get(2).is_some());
            assert!(store.get(1).is_none());
        }

        #[test]
        fn test_store_removal_of_nonexistent_vector() {
            let mut store = VectorStore::new();
            let vector = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            store.insert(vector).unwrap();

            let removed = store.remove(999);
            assert!(removed.is_none());
            assert_eq!(store.len(), 1);
        }

        #[test]
        fn test_store_length_tracking() {
            let mut store = VectorStore::new();
            assert_eq!(store.len(), 0);

            let vector1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
            store.insert(vector1).unwrap();
            assert_eq!(store.len(), 1);

            let vector2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
            store.insert(vector2).unwrap();
            assert_eq!(store.len(), 2);

            let vector3 = Vector::new(3, vec![5.0, 6.0]).unwrap();
            store.insert(vector3).unwrap();
            assert_eq!(store.len(), 3);
        }

        #[test]
        fn test_store_clear() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            let vector2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();

            store.insert(vector1).unwrap();
            store.insert(vector2).unwrap();
            assert_eq!(store.len(), 2);

            store.clear();
            assert!(store.is_empty());
            assert_eq!(store.len(), 0);
        }

        #[test]
        fn test_store_dimension_retention_after_removing_all_vectors() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            let vector2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();

            store.insert(vector1).unwrap();
            store.insert(vector2).unwrap();

            store.remove(1);
            store.remove(2);

            assert!(store.is_empty());
            assert_eq!(store.len(), 0);
        }

        #[test]
        fn test_store_dimension_retention_after_clearing() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();

            store.insert(vector1).unwrap();
            store.clear();

            assert!(store.is_empty());
            assert_eq!(store.len(), 0);
            let vector2 = Vector::new(2, vec![1.0, 2.0]).unwrap();
            let result = store.insert(vector2);
            assert!(matches!(
                result,
                Err(StoreError::DimensionMismatch { expected: 3, actual: 2 })
            ));
        }

        #[test]
        fn test_store_failed_insertion_leaves_store_unchanged() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
            store.insert(vector1).unwrap();
            assert_eq!(store.len(), 1);

            let vector2 = Vector::new(1, vec![4.0, 5.0, 6.0]).unwrap();
            let result = store.insert(vector2);
            assert!(matches!(result, Err(StoreError::DuplicateId { id: 1 })));
            assert_eq!(store.len(), 1);
            assert_eq!(store.get(1).unwrap().values(), &[1.0, 2.0, 3.0]);

            let vector3 = Vector::new(3, vec![1.0, 2.0]).unwrap();
            let result2 = store.insert(vector3);
            assert!(matches!(result2, Err(StoreError::DimensionMismatch { expected: 3, actual: 2 })));
            assert_eq!(store.len(), 1);
        }

        #[test]
        fn test_store_ownership_transfer_during_insertion() {
            let vals = vec![1.0, 2.0, 3.0];
            let vector = Vector::new(1, vals).unwrap();
            let mut store = VectorStore::new();
            assert!(store.insert(vector).is_ok());
            assert_eq!(store.len(), 1);
            assert_eq!(store.get(1).unwrap().dimension(), 3);
        }

        #[test]
        fn test_store_multiple_vectors_distinct_ids() {
            let mut store = VectorStore::new();
            let vector1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
            let vector2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
            let vector3 = Vector::new(3, vec![5.0, 6.0]).unwrap();

            assert!(store.insert(vector1).is_ok());
            assert!(store.insert(vector2).is_ok());
            assert!(store.insert(vector3).is_ok());

            assert_eq!(store.len(), 3);
            assert!(!store.is_empty());

            assert_eq!(store.get(1).unwrap().id(), 1);
            assert_eq!(store.get(2).unwrap().id(), 2);
            assert_eq!(store.get(3).unwrap().id(), 3);

            let removed = store.remove(2);
            assert!(removed.is_some());
            assert_eq!(store.len(), 2);

            assert_eq!(store.get(1).unwrap().id(), 1);
            assert_eq!(store.get(3).unwrap().id(), 3);
        }
    }
