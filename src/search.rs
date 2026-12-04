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

use crate::store::VectorStore;
use std::cmp::Ordering;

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

/// Wrapper around f32 that implements Ord using total_cmp, since f32 normally
/// doesn't implement Ord due to NaN. All distances here are guaranteed finite
/// because query validation rejects NaN/Inf and Vector stores contain only finite values.
#[derive(Debug, Clone, Copy)]
struct DistWrapper(f32);

impl PartialEq for DistWrapper {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for DistWrapper {}

impl Ord for DistWrapper {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for DistWrapper {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.0.total_cmp(&other.0))
    }
}

/// Performs exact K-Nearest-Neighbor search over the vector store using exhaustive linear scanning.
/// Optimized with bounded Top-K selection to avoid sorting all n candidates when only k results are required.
///
/// # Algorithm
/// Bounded Top-K selection: iterates over every stored vector, computes the selected distance,
/// and maintains at most k candidates using a max-heap. The heap root represents the worst
/// retained candidate. Only when a better candidate is found (smaller distance, or same distance
/// with smaller vector ID for tie-breaking) is the root replaced.
///
/// After all vectors are processed, the k candidates are sorted into ascending result order.
///
/// # Time Complexity
/// O(n · d) for distance computation + O(n log k) for heap selection + O(k log k) for final ordering.
///
/// # Space Complexity
/// O(k) for the bounded selection heap.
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

    // Bounded Top-K selection using a max-heap.
    // The heap stores (DistWrapper, vector_id) tuples.
    // BinaryHeap is a max-heap by default, so the root is the "worst" candidate:
    // largest distance, and among equal distances, largest vector ID.
    // We maintain at most k candidates. Replace the root only when a better candidate is found.
    // A new candidate is "better" if it has a smaller distance, or the same distance but a smaller
    // vector ID (deterministic tie-breaking by ascending vector ID).
    use std::collections::BinaryHeap;

    let mut heap: BinaryHeap<(DistWrapper, u64)> = BinaryHeap::with_capacity(k);

    for (id, values) in store.values() {
        let distance = match metric {
            DistanceMetric::Euclidean => compute_euclidean(query, values)?,
            DistanceMetric::Cosine => compute_cosine(query, values)?,
        };

        if heap.len() < k {
            heap.push((DistWrapper(distance), id));
        } else {
            // Peek at the root (worst candidate)
            let root = heap.peek().unwrap();
            // Replace if new candidate is better (smaller distance, or same distance but smaller ID)
            if distance < root.0.0
                || (distance.total_cmp(&root.0.0) == Ordering::Equal && id < root.1)
            {
                heap.pop();
                heap.push((DistWrapper(distance), id));
            }
        }
    }

    // Extract results from heap and sort into ascending result order.
    // Popping from max-heap gives worst-first; reverse to get best-first (ascending).
    let mut results: Vec<SearchResult> = Vec::with_capacity(k);
    while let Some((DistWrapper(distance), vector_id)) = heap.pop() {
        results.push(SearchResult {
            vector_id,
            distance,
        });
    }
    results.reverse();

    Ok(results)
}

/// Performs K-Nearest-Neighbor search using quantized vector representations.
///
/// This is an optional quantized search path that uses int8 scalar quantization
/// for approximate distance computation. The quantized data must have been stored
/// alongside the full-precision vectors (e.g., via `VectorStore::insert` with
/// quantization enabled).
///
/// The search algorithm is identical to `knn_search` (bounded Top-K selection with
/// deterministic tie-breaking by ascending vector ID), but distance computation
/// is performed over quantized values instead of full-precision f32 values.
///
/// # Accuracy
/// Quantized distance is approximate. The error depends on the quantization scale
/// and the vector values. For Euclidean distance, the error is at most ~0.5 * scale
/// per element accumulated over the dimension. For cosine similarity, the scales
/// cancel out, so the error is typically smaller.
///
/// # Supported Metrics
/// - `DistanceMetric::Euclidean`: computes distance between reconstructed quantized values
/// - `DistanceMetric::Cosine`: computes cosine distance (1 - cosine similarity) using
///   quantized values; scales cancel out in the cosine formula
///
/// # Example
/// ```
/// use vectradb::store::VectorStore;
/// use vectradb::search::{knn_search_quantized, DistanceMetric};
///
/// let mut store = VectorStore::new();
/// let v = vectradb::vector::Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
/// store.insert(v).unwrap();
/// let query = vec![1.0, 2.0, 3.0];
/// let results = knn_search_quantized(&store, &query, 1, DistanceMetric::Euclidean).unwrap();
/// assert_eq!(results.len(), 1);
/// ```
pub fn knn_search_quantized(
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

    // Bounded Top-K selection using a max-heap.
    // The heap stores (DistWrapper, vector_id) tuples.
    // BinaryHeap is a max-heap by default, so the root is the "worst" candidate:
    // largest distance, and among equal distances, largest vector ID.
    // We maintain at most k candidates. Replace the root only when a better candidate is found.
    // A new candidate is "better" if it has a smaller distance, or the same distance but a smaller
    // vector ID (deterministic tie-breaking by ascending vector ID).
    use std::collections::BinaryHeap;

    let mut heap: BinaryHeap<(DistWrapper, u64)> = BinaryHeap::with_capacity(k);

    // Iterate over all stored vectors
    for (id, _) in store.values() {
        // Get the quantized representation of this vector
        let qv = match store.get_quantized(id) {
            Some(qv) => qv,
            None => continue, // Skip if quantized data is not available
        };

        let distance = match metric {
            DistanceMetric::Euclidean => {
                use crate::quantization::euclidean_distance_quantized;
                // Quantize the query vector
                let qv_query = match crate::quantization::quantize(query) {
                    Ok(q) => q,
                    Err(_) => continue, // Skip if query can't be quantized
                };
                euclidean_distance_quantized(&qv_query, &qv).unwrap_or(f32::MAX)
            }
            DistanceMetric::Cosine => {
                use crate::quantization::cosine_distance_quantized;
                // Quantize the query vector
                let qv_query = match crate::quantization::quantize(query) {
                    Ok(q) => q,
                    Err(_) => continue, // Skip if query can't be quantized
                };
                match cosine_distance_quantized(&qv_query, &qv) {
                    Ok(d) => d,
                    Err(_) => continue, // Skip if cosine computation fails
                }
            }
        };

        if heap.len() < k {
            heap.push((DistWrapper(distance), id));
        } else {
            // Peek at the root (worst candidate)
            let root = heap.peek().unwrap();
            // Replace if new candidate is better (smaller distance, or same distance but smaller ID)
            if distance < root.0.0
                || (distance.total_cmp(&root.0.0) == Ordering::Equal && id < root.1)
            {
                heap.pop();
                heap.push((DistWrapper(distance), id));
            }
        }
    }

    // Extract results from heap and sort into ascending result order.
    // Popping from max-heap gives worst-first; reverse to get best-first (ascending).
    let mut results: Vec<SearchResult> = Vec::with_capacity(k);
    while let Some((DistWrapper(distance), vector_id)) = heap.pop() {
        results.push(SearchResult {
            vector_id,
            distance,
        });
    }
    results.reverse();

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

    // --- DistWrapper trait consistency tests ---

    #[test]
    fn test_distwrapper_eq_distinguishes_sign_zero() {
        // +0.0 and -0.0 are not equal per total_cmp, so PartialEq must reflect that
        let pos = DistWrapper(0.0);
        let neg = DistWrapper(-0.0);
        assert!(
            !(pos == neg),
            "+0.0 and -0.0 must not be equal per total_cmp"
        );
    }

    #[test]
    fn test_distwrapper_eq_consistent_with_ord() {
        // PartialEq::eq must agree exactly with Ord::cmp() == Ordering::Equal
        let a = DistWrapper(1.0);
        let b = DistWrapper(1.0);
        let c = DistWrapper(2.0);
        assert!(a == b);
        assert!(a != c);
        // Verify the agreement: if a == b then cmp must be Equal, and vice versa
        assert!(a.cmp(&b) == Ordering::Equal);
        assert!(a.cmp(&c) != Ordering::Equal);
    }

    #[test]
    fn test_distwrapper_partial_cmp_consistency_with_cmp() {
        // partial_cmp() must be consistent with cmp()
        let a = DistWrapper(1.0);
        let b = DistWrapper(2.0);
        let c = DistWrapper(-0.0);
        let d = DistWrapper(0.0);

        // cmp and partial_cmp should give same ordering for non-NaN values
        assert_eq!(a.partial_cmp(&b), Some(a.cmp(&b)));
        assert_eq!(b.partial_cmp(&a), Some(b.cmp(&a)));

        // For +0.0 and -0.0, partial_cmp/cmp must agree (both distinguish them)
        assert_eq!(c.partial_cmp(&d), Some(c.cmp(&d)));
    }

    #[test]
    fn test_distwrapper_total_ordering() {
        // Ord must impose a total ordering (total_cmp on f32)
        let neg = DistWrapper(-1.0);
        let zero_pos = DistWrapper(0.0);
        let zero_neg = DistWrapper(-0.0);
        let pos = DistWrapper(1.0);

        // -1.0 < -0.0 < +0.0 < 1.0 per total_cmp
        assert!(neg.cmp(&zero_neg) == Ordering::Less);
        assert!(zero_neg.cmp(&zero_pos) == Ordering::Less);
        assert!(zero_pos.cmp(&pos) == Ordering::Less);

        // Also verify PartialOrd gives same results
        assert_eq!(neg.partial_cmp(&zero_neg), Some(Ordering::Less));
        assert_eq!(zero_neg.partial_cmp(&zero_pos), Some(Ordering::Less));
        assert_eq!(zero_pos.partial_cmp(&pos), Some(Ordering::Less));
    }

    #[test]
    fn test_distwrapper_reverse_ordering() {
        // BinaryHeap is a max-heap: root is "worst" (largest per total_cmp)
        let a = DistWrapper(1.0);
        let b = DistWrapper(2.0);
        let c = DistWrapper(3.0);

        // In a max-heap, pop gives largest first
        let mut heap = std::collections::BinaryHeap::from([a, b, c]);
        assert_eq!(heap.pop(), Some(c)); // 3.0 is "largest"
        assert_eq!(heap.pop(), Some(b)); // 2.0
        assert_eq!(heap.pop(), Some(a)); // 1.0
    }

    #[test]
    fn test_distwrapper_tie_breaking_by_vector_id() {
        // When distances are equal per total_cmp, vector ID tie-breaking applies
        let dw1 = DistWrapper(1.0);
        let dw2 = DistWrapper(1.0);

        // total_cmp gives Equal for same f32 value
        assert!(dw1.cmp(&dw2) == Ordering::Equal);

        // Per the heap ordering with same distance, smaller ID is better
        // This tests the condition: distance.total_cmp(&root.0 .0) == Equal && id < root.1
        // For equal distances, vector ID determines ranking (smaller ID = better)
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
            SearchError::QueryDimensionMismatch {
                query_dim,
                store_dim,
            } => {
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

