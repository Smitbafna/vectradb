/// Error type for search operations.
#[derive(Debug, Clone, PartialEq)]
pub enum SearchError {
    /// The query vector dimension does not match the store's dimension.
    QueryDimensionMismatch {
        /// Query vector's dimension.
        query_dim: usize,
        /// Store's dimension.
        store_dim: usize,
    },
    /// The query vector contains invalid values (NaN or infinity).
    QueryInvalid,
    /// Distance calculation error.
    DistanceCalculation(String),
}

/// A search result containing a vector ID and its computed distance.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    /// The vector ID.
    pub vector_id: u64,
    /// The computed distance.
    pub distance: f32,
}

/// Distance metric for KNN search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    Euclidean,
    Cosine,
}

use std::cmp::Ordering;
use crate::store::VectorStore;

fn compute_euclidean(query: &[f32], stored_values: &[f32]) -> Result<f32, SearchError> {
    use crate::distance::euclidean_distance;
    euclidean_distance(query, stored_values)
        .map_err(|e| SearchError::DistanceCalculation(format!("{}", e)))
}

fn compute_cosine(query: &[f32], stored_values: &[f32]) -> Result<f32, SearchError> {
    use crate::distance::cosine_similarity;
    let similarity = cosine_similarity(query, stored_values)
        .map_err(|e| SearchError::DistanceCalculation(format!("{}", e)))?;
    Ok(1.0 - similarity)
}

/// Performs exact K-Nearest-Neighbor search over the vector store using exhaustive linear scanning.
///
/// # Algorithm
/// Exhaustive linear scan: iterates over every stored vector, computes the selected distance,
/// and returns the k nearest candidates ordered by ascending distance with deterministic
/// tie-breaking by ascending vector ID.
///
/// # Time Complexity
/// O(n · d) where n = number of stored vectors and d = vector dimension.
///
/// # Space Complexity
/// O(n) for storing all distance/ID pairs before selection.
pub fn knn_search(
    store: &VectorStore,
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
) -> Result<Vec<SearchResult>, SearchError> {
    // If k is zero, return empty result
    if k == 0 {
        return Ok(vec![]);
    }

    // Validate query dimension matches store dimension
    let store_dim = store.dimension();
    if let Some(dim) = store_dim {
        if query.len() != dim {
            return Err(SearchError::QueryDimensionMismatch {
                query_dim: query.len(),
                store_dim: dim,
            });
        }
    }

    // Validate query has no NaN or infinity
    for &val in query.iter() {
        if val.is_nan() || val.is_infinite() {
            return Err(SearchError::QueryInvalid);
        }
    }

    let num_vectors = store.len();

    // If store is empty, return empty result
    if num_vectors == 0 {
        return Ok(vec![]);
    }

    // If k exceeds the number of stored vectors, adjust k
    let k = if k > num_vectors { num_vectors } else { k };

    // Compute distance for every stored vector
    let mut results: Vec<SearchResult> = Vec::with_capacity(num_vectors);

    for stored in store.values() {
        let values = stored.values();
        let distance = match metric {
            DistanceMetric::Euclidean => compute_euclidean(query, values)?,
            DistanceMetric::Cosine => compute_cosine(query, values)?,
        };

        results.push(SearchResult {
            vector_id: stored.id(),
            distance,
        });
    }

    // Sort by ascending distance, then by ascending vector ID for deterministic tie-breaking
    results.sort_by(|a, b| {
        match a.distance.partial_cmp(&b.distance) {
            Some(Ordering::Equal) => a.vector_id.cmp(&b.vector_id),
            Some(other) => other,
            None => Ordering::Equal,
        }
    });

    // Return at most k results
    results.truncate(k);
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::VectorStore;
    use crate::vector::Vector;

    const TOLERANCE: f32 = 1e-10;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < TOLERANCE
    }

    #[test]
    fn test_knn_search_empty_store() {
        let store = VectorStore::new();
        let query = vec![1.0, 2.0, 3.0];
        let result = knn_search(&store, &query, 5, DistanceMetric::Euclidean);
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_knn_search_k_zero() {
        let mut store = VectorStore::new();
        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        store.insert(v).unwrap();
        let query = vec![1.0, 2.0, 3.0];
        let result = knn_search(&store, &query, 0, DistanceMetric::Euclidean);
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_knn_search_k_eq_one() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let v2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
        let v3 = Vector::new(3, vec![1.0, 1.0, 1.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();
        store.insert(v3).unwrap();

        let query = vec![1.0, 2.0, 3.0];
        let result = knn_search(&store, &query, 1, DistanceMetric::Euclidean);
        let result = result.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].vector_id, 1);
    }

    #[test]
    fn test_knn_search_k_greater_than_store() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let v2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();

        let query = vec![0.0, 0.0];
        let result = knn_search(&store, &query, 10, DistanceMetric::Euclidean);
        let result = result.unwrap();
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_knn_search_k_eq_store_size() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let v2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();

        let query = vec![0.0, 0.0];
        let result = knn_search(&store, &query, 2, DistanceMetric::Euclidean);
        let result = result.unwrap();
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_knn_search_euclidean_ordering() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let v2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
        let v3 = Vector::new(3, vec![1.0, 0.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();
        store.insert(v3).unwrap();

        let query = vec![0.0, 0.0];
        let result = knn_search(&store, &query, 3, DistanceMetric::Euclidean);
        let result = result.unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result[0].vector_id, 1);
        assert!((result[0].distance - 0.0).abs() < TOLERANCE);
        assert_eq!(result[1].vector_id, 3);
        assert!((result[1].distance - 1.0).abs() < TOLERANCE);
        assert_eq!(result[2].vector_id, 2);
        assert!((result[2].distance - 5.0).abs() < TOLERANCE);
    }

    #[test]
    fn test_knn_search_cosine_ordering() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 0.0]).unwrap();
        let v2 = Vector::new(2, vec![0.0, 1.0]).unwrap();
        let v3 = Vector::new(3, vec![1.0, 1.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();
        store.insert(v3).unwrap();

        let query = vec![1.0, 0.0];
        let result = knn_search(&store, &query, 3, DistanceMetric::Cosine);
        let result = result.unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result[0].vector_id, 1);
        assert!((result[0].distance - 0.0).abs() < TOLERANCE);
        assert_eq!(result[1].vector_id, 3);
        let expected_dist = 1.0f32 - 1.0f32 / (2.0f32.sqrt());
        assert!((result[1].distance - expected_dist).abs() < TOLERANCE);
        assert_eq!(result[2].vector_id, 2);
        assert!((result[2].distance - 1.0).abs() < TOLERANCE);
    }

    #[test]
    fn test_knn_search_correct_distances_euclidean() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let v2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();

        let query = vec![0.0, 0.0];
        let result = knn_search(&store, &query, 2, DistanceMetric::Euclidean);
        let result = result.unwrap();
        // Results sorted by ascending distance: v1 (distance 0), v2 (distance 5)
        assert!((result[0].distance - 0.0).abs() < TOLERANCE);
        assert_eq!(result[0].vector_id, 1);
        assert!((result[1].distance - 5.0).abs() < TOLERANCE);
        assert_eq!(result[1].vector_id, 2);
    }

    #[test]
    fn test_knn_search_correct_distances_cosine() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        store.insert(v1).unwrap();

        let query = vec![1.0, 2.0, 3.0];
        let result = knn_search(&store, &query, 1, DistanceMetric::Cosine);
        let result = result.unwrap();
        // cosine_similarity = 1.0, so distance = 0.0
        assert!((result[0].distance - 0.0).abs() < TOLERANCE);
        assert_eq!(result[0].vector_id, 1);
    }

    #[test]
    fn test_knn_search_ascending_distance_ordering() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let v2 = Vector::new(2, vec![1.0, 3.0]).unwrap();
        let v3 = Vector::new(3, vec![1.0, 4.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();
        store.insert(v3).unwrap();

        let query = vec![1.0, 2.0];
        let result = knn_search(&store, &query, 3, DistanceMetric::Euclidean);
        let result = result.unwrap();
        assert_eq!(result[0].vector_id, 1);
        assert_eq!(result[1].vector_id, 2);
        assert_eq!(result[2].vector_id, 3);
    }

    #[test]
    fn test_knn_search_tie_breaking_by_vector_id() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 0.0]).unwrap();
        let v2 = Vector::new(2, vec![0.0, 1.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();

        let query = vec![0.0, 0.0];
        let result = knn_search(&store, &query, 2, DistanceMetric::Euclidean);
        let result = result.unwrap();
        assert_eq!(result[0].vector_id, 1);
        assert_eq!(result[1].vector_id, 2);
    }

    #[test]
    fn test_knn_search_query_dimension_mismatch() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        store.insert(v1).unwrap();

        let query = vec![1.0, 2.0];
        let result = knn_search(&store, &query, 1, DistanceMetric::Euclidean);
        assert!(result.is_err());
        match result.unwrap_err() {
            SearchError::QueryDimensionMismatch { query_dim, store_dim } => {
                assert_eq!(query_dim, 2);
                assert_eq!(store_dim, 3);
            }
            other => panic!("Expected QueryDimensionMismatch, got {:?}", other),
        }
    }

    #[test]
    fn test_knn_search_nan_query() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        store.insert(v1).unwrap();

        let query = vec![f32::NAN, 2.0];
        let result = knn_search(&store, &query, 1, DistanceMetric::Euclidean);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), SearchError::QueryInvalid);
    }

    #[test]
    fn test_knn_search_inf_query() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        store.insert(v1).unwrap();

        let query = vec![f32::INFINITY, 2.0];
        let result = knn_search(&store, &query, 1, DistanceMetric::Euclidean);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), SearchError::QueryInvalid);
    }

    #[test]
    fn test_knn_search_zero_vector_cosine() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        store.insert(v1).unwrap();

        let query = vec![0.0, 0.0];
        let result = knn_search(&store, &query, 1, DistanceMetric::Cosine);
        assert!(result.is_err());
    }

    #[test]
    fn test_knn_search_store_integrity() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let v2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();

        let query = vec![0.0, 0.0];
        let _ = knn_search(&store, &query, 2, DistanceMetric::Euclidean);

        assert_eq!(store.len(), 2);
        assert_eq!(store.get(1).unwrap().values(), &[1.0, 2.0]);
        assert_eq!(store.get(2).unwrap().values(), &[3.0, 4.0]);
    }

    #[test]
    fn test_knn_search_repeated_searches_produce_identical_results() {
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let v2 = Vector::new(2, vec![3.0, 4.0]).unwrap();
        let v3 = Vector::new(3, vec![5.0, 6.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();
        store.insert(v3).unwrap();

        let query = vec![1.0, 2.0];
        let result1 = knn_search(&store, &query, 2, DistanceMetric::Euclidean).unwrap();
        let result2 = knn_search(&store, &query, 2, DistanceMetric::Euclidean).unwrap();
        assert_eq!(result1, result2);
    }
}
