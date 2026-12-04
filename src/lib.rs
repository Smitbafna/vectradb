/// VectraDB — vector distance and similarity primitives.
pub mod distance;
pub mod quantization;

#[cfg(test)]
mod correctness_test {
    use super::*;
    use crate::search::{DistanceMetric, SearchResult, knn_search};
    use crate::store::VectorStore;
    use crate::vector::Vector;

    // Duplicate essential logic from benches/benchmark.rs full_sort_knn
    fn full_sort_knn_reference(
        store: &VectorStore,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Vec<SearchResult> {
        use std::cmp::Ordering;
        let nv = store.len();
        if k == 0 || nv == 0 {
            return vec![];
        }
        let kk = if k > nv { nv } else { k };
        let mut r: Vec<(f32, u64)> = Vec::with_capacity(nv);
        for (id, values) in store.values() {
            let d = match metric {
                DistanceMetric::Euclidean => {
                    use crate::distance::euclidean_distance;
                    euclidean_distance(query, values).unwrap_or(f32::MAX)
                }
                DistanceMetric::Cosine => {
                    use crate::distance::cosine_similarity;
                    1.0 - cosine_similarity(query, values).unwrap_or(-1.0)
                }
            };
            r.push((d, id));
        }
        r.sort_by(|a, b| match a.0.partial_cmp(&b.0) {
            Some(_Equal) => a.1.cmp(&b.1),
            Some(o) => o,
            None => Ordering::Equal,
        });
        let mut o = Vec::with_capacity(kk);
        for i in 0..kk {
            let (di, vi) = r[i];
            o.push(SearchResult {
                vector_id: vi,
                distance: di,
            });
        }
        o
    }

    #[test]
    fn test_correctness_minimal() {
        // Small test case
        let mut store = VectorStore::new();
        let v1 = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let v2 = Vector::new(2, vec![1.0, 0.0]).unwrap();
        let v3 = Vector::new(3, vec![0.0, 1.0]).unwrap();
        store.insert(v1).unwrap();
        store.insert(v2).unwrap();
        store.insert(v3).unwrap();

        let query = vec![0.0, 0.0];
        let k = 2;

        // Test knn_search
        let bounded = knn_search(&store, &query, k, DistanceMetric::Euclidean).unwrap();
        println!("knn_search k=2 Euclidean: {:?}", bounded);

        // Test full_sort_knn reference
        let full = full_sort_knn_reference(&store, &query, k, DistanceMetric::Euclidean);
        println!("full_sort_knn k=2 Euclidean: {:?}", full);

        // Compare
        assert_eq!(full.len(), bounded.len());
        for i in 0..full.len() {
            assert_eq!(
                full[i].vector_id, bounded[i].vector_id,
                "ID mismatch at {}: full={}, bounded={}",
                i, full[i].vector_id, bounded[i].vector_id
            );
            let dist_diff = (full[i].distance - bounded[i].distance).abs();
            assert!(
                dist_diff < 1e-10,
                "Distance mismatch at {}: full={}, bounded={}",
                i,
                full[i].distance,
                bounded[i].distance
            );
        }
    }
}
pub mod collection;
pub mod error;
pub mod hnsw;
pub mod search;
pub mod store;
pub mod vector;
