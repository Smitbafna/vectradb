use crate::hnsw::{HnswConfig, HnswIndex, XorShift64};
use crate::search::{knn_search, DistanceMetric, SearchResult};
use crate::store::VectorStore;
use crate::vector::Vector;
use std::collections::HashSet;
use std::time::Instant;

/// Configuration for a single evaluation run.
#[derive(Debug, Clone)]
pub struct EvaluationConfig {
    pub dataset_size: usize,
    pub dimension: usize,
    pub num_queries: usize,
    pub k: usize,
    pub ef_search: usize,
    pub m: usize,
    pub m_max0: usize,
    pub ef_construction: usize,
    pub seed: u64,
    pub metric: DistanceMetric,
}

/// Results of a single evaluation run.
#[derive(Debug, Clone)]
pub struct EvaluationResults {
    pub recall_at_k: f32,
    pub query_latency_p50_us: f64,
    pub query_latency_p95_us: f64,
    pub build_time_ms: f64,
    pub throughput_qps: f64,
    pub node_count: usize,
    pub total_edges: usize,
    pub config: EvaluationConfig,
}

fn generate_deterministic_dataset(
    dataset_size: usize,
    dimension: usize,
    seed: u64,
) -> Vec<Vector> {
    let mut rng = XorShift64::new(seed);
    let mut vectors = Vec::with_capacity(dataset_size);
    for i in 0..dataset_size {
        let mut values = Vec::with_capacity(dimension);
        for _ in 0..dimension {
            let u64 = rng.next_u64();
            let f64 = (u64 as f64) * (1.0 / (1u64 << 52) as f64);
            let mapped = f64 * 2.0 - 1.0;
            values.push(mapped as f32);
        }
        let vector_id = (i as u64) + 1;
        vectors.push(Vector::new(vector_id, values).unwrap());
    }
    vectors
}

fn generate_deterministic_queries(
    num_queries: usize,
    dimension: usize,
    query_seed: u64,
) -> Vec<Vector> {
    let seed = if query_seed == 0 { query_seed + 1_u64 } else { query_seed };
    let mut rng = XorShift64::new(seed);
    let mut queries = Vec::with_capacity(num_queries);
    for i in 0..num_queries {
        let mut values = Vec::with_capacity(dimension);
        for _ in 0..dimension {
            let u64 = rng.next_u64();
            let f64 = (u64 as f64) * (1.0 / (1u64 << 52) as f64);
            let mapped = f64 * 2.0 - 1.0;
            values.push(mapped as f32);
        }
        let vector_id = (i as u64) + 10000;
        queries.push(Vector::new(vector_id, values).unwrap());
    }
    queries
}

/// Compute Recall@k for a single query comparison.
///
/// Recall@k = |intersection(HNSW_top_k, exact_top_k)| / k
/// Each vector ID is counted at most once to prevent inflation from duplicate IDs.
fn compute_recall_at_k(
    hnsw_results: &[SearchResult],
    exact_results: &[SearchResult],
    k: usize,
    dataset_size: usize,
) -> f32 {
    if hnsw_results.is_empty() || exact_results.is_empty() {
        return 0.0;
    }
    let exact_ids: HashSet<u64> = exact_results.iter().map(|r| r.vector_id).collect();
    // Track seen IDs to prevent inflation from duplicate HNSW results
    let mut seen_ids: HashSet<u64> = HashSet::new();
    let mut hits = 0;
    for result in hnsw_results {
        if !seen_ids.contains(&result.vector_id) && exact_ids.contains(&result.vector_id) {
            hits += 1;
            seen_ids.insert(result.vector_id);
        }
    }
    let denominator = k.min(dataset_size);
    if denominator == 0 { return 0.0; }
    hits as f32 / denominator as f32
}

fn run_exact_knn(
    store: &VectorStore,
    query: &Vector,
    k: usize,
    metric: DistanceMetric,
) -> Result<Vec<SearchResult>, String> {
    knn_search(store, query.values(), k, metric).map_err(|e| match e {
        crate::search::SearchError::QueryDimensionMismatch { query_dim, store_dim } => {
            format!("Exact KNN error: query dim {} store dim {}", query_dim, store_dim)
        }
        crate::search::SearchError::QueryInvalid => "Exact KNN error: query has invalid values".to_string(),
        crate::search::SearchError::DistanceCalculation(s) => format!("Exact KNN error: {}", s),
    })
}

fn run_hnsw_search(
    index: &HnswIndex,
    query: &Vector,
    k: usize,
) -> Result<Vec<SearchResult>, String> {
    index.search(query, k).map_err(|e| format!("HNSW search error: {}", e))
}

pub fn evaluate(config: EvaluationConfig) -> EvaluationResults {
    let dataset = generate_deterministic_dataset(config.dataset_size, config.dimension, config.seed);

    let mut store = VectorStore::new();
    for vector in &dataset {
        store.insert(vector.clone()).unwrap();
    }

    let config_hnsw = HnswConfig::new(config.m, config.m_max0, config.ef_construction, config.ef_search).unwrap();
    let mut index = HnswIndex::new(config_hnsw).unwrap();

    let build_start = Instant::now();
    for vector in &dataset {
        index.insert(vector.clone()).unwrap();
    }
    let build_elapsed = build_start.elapsed();
    let build_time_ms = build_elapsed.as_secs_f64() * 1000.0;
    let node_count = index.len();

    let mut total_edges: usize = 0;
    for i in 0..node_count {
        if let Ok(node) = index.get_node((i + 1) as u64) {
            for layer in 0..=node.max_layer {
                if let Ok(neighbors) = index.get_neighbors((i + 1) as u64, layer) {
                    total_edges += neighbors.len();
                }
            }
        }
    }

    let queries = generate_deterministic_queries(config.num_queries, config.dimension, config.seed);

    let _ = run_hnsw_search(&index, &queries[0], config.k);
    let _ = run_exact_knn(&store, &queries[0], config.k, config.metric);

    let mut recall_scores: Vec<f32> = Vec::with_capacity(config.num_queries);
    let mut latencies_us: Vec<f64> = Vec::with_capacity(config.num_queries);

    for query in &queries {
        let exact_results = run_exact_knn(&store, query, config.k, config.metric);
        let exact_ok = match exact_results {
            Ok(r) => r,
            Err(_) => { recall_scores.push(0.0); latencies_us.push(0.0); continue; }
        };

        let start = Instant::now();
        let hnsw_results = run_hnsw_search(&index, query, config.k);
        let latency_us = start.elapsed().as_micros() as f64;
        let hnsw_ok = match hnsw_results {
            Ok(r) => r,
            Err(_) => { recall_scores.push(0.0); latencies_us.push(latency_us); continue; }
        };

        let recall = compute_recall_at_k(&hnsw_ok, &exact_ok, config.k, config.dataset_size);
        recall_scores.push(recall);
        latencies_us.push(latency_us);
    }

    let mean_recall: f32 = if recall_scores.is_empty() {
        0.0
    } else {
        let sum: f32 = recall_scores.iter().sum();
        sum / recall_scores.len() as f32
    };

    let mut sorted_latencies: Vec<f64> = latencies_us.clone();
    sorted_latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50_idx = ((sorted_latencies.len() as f64) * 0.50).floor() as usize;
    let p95_idx = ((sorted_latencies.len() as f64) * 0.95).floor() as usize;
    let p50_idx = p50_idx.min(sorted_latencies.len() - 1);
    let p95_idx = p95_idx.min(sorted_latencies.len() - 1);
    let query_latency_p50_us = sorted_latencies[p50_idx];
    let query_latency_p95_us = sorted_latencies[p95_idx];

    let throughput_qps = if latencies_us.is_empty() {
        0.0
    } else {
        let total_time_secs: f64 = latencies_us.iter().sum::<f64>() / 1_000_000.0;
        if total_time_secs > 0.0 { config.num_queries as f64 / total_time_secs } else { 0.0 }
    };

    EvaluationResults {
        recall_at_k: mean_recall,
        query_latency_p50_us,
        query_latency_p95_us,
        build_time_ms,
        throughput_qps,
        node_count,
        total_edges,
        config,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_structure() {
        let config = EvaluationConfig {
            dataset_size: 100,
            dimension: 64,
            num_queries: 10,
            k: 10,
            ef_search: 20,
            m: 16,
            m_max0: 32,
            ef_construction: 40,
            seed: 42,
            metric: DistanceMetric::Euclidean,
        };
        assert_eq!(config.dataset_size, 100);
        assert_eq!(config.dimension, 64);
        assert_eq!(config.k, 10);
        assert_eq!(config.ef_search, 20);
        assert_eq!(config.m, 16);
    }

    #[test]
    fn test_results_structure() {
        let config = EvaluationConfig {
            dataset_size: 50,
            dimension: 32,
            num_queries: 5,
            k: 5,
            ef_search: 10,
            m: 16,
            m_max0: 32,
            ef_construction: 40,
            seed: 42,
            metric: DistanceMetric::Euclidean,
        };
        let results = EvaluationResults {
            recall_at_k: 0.85,
            query_latency_p50_us: 12.5,
            query_latency_p95_us: 45.0,
            build_time_ms: 200.0,
            throughput_qps: 25.0,
            node_count: 50,
            total_edges: 800,
            config,
        };
        assert_eq!(results.recall_at_k, 0.85);
        assert_eq!(results.node_count, 50);
        assert_eq!(results.total_edges, 800);
    }

    #[test]
    fn test_compute_recall_at_k_exact_match() {
        // HNSW results exactly match expected top-k -> recall 1.0
        let hnsw_results = [
            SearchResult { vector_id: 1, distance: 0.1 },
            SearchResult { vector_id: 2, distance: 0.2 },
            SearchResult { vector_id: 3, distance: 0.3 },
        ];
        let exact_results = [
            SearchResult { vector_id: 1, distance: 0.15 },
            SearchResult { vector_id: 2, distance: 0.25 },
            SearchResult { vector_id: 3, distance: 0.35 },
        ];
        let recall = compute_recall_at_k(&hnsw_results, &exact_results, 3, 100);
        assert_eq!(recall, 1.0);
    }

    #[test]
    fn test_compute_recall_at_k_partial_overlap() {
        // Partial overlap: 2 out of 3 in top-k match -> recall 2/3
        let hnsw_results = [
            SearchResult { vector_id: 1, distance: 0.1 },
            SearchResult { vector_id: 2, distance: 0.2 },
            SearchResult { vector_id: 3, distance: 0.5 },
        ];
        let exact_results = [
            SearchResult { vector_id: 1, distance: 0.15 },
            SearchResult { vector_id: 2, distance: 0.3 },
            SearchResult { vector_id: 4, distance: 0.4 },
        ];
        let recall = compute_recall_at_k(&hnsw_results, &exact_results, 3, 100);
        assert!((recall - 2.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_recall_at_k_no_overlap() {
        // No overlap -> recall 0.0
        let hnsw_results = [
            SearchResult { vector_id: 1, distance: 0.1 },
            SearchResult { vector_id: 2, distance: 0.2 },
            SearchResult { vector_id: 3, distance: 0.3 },
        ];
        let exact_results = [
            SearchResult { vector_id: 4, distance: 0.15 },
            SearchResult { vector_id: 5, distance: 0.25 },
            SearchResult { vector_id: 6, distance: 0.35 },
        ];
        let recall = compute_recall_at_k(&hnsw_results, &exact_results, 3, 100);
        assert_eq!(recall, 0.0);
    }

    #[test]
    fn test_compute_recall_at_k_empty_expected() {
        // Empty expected results -> recall 0.0
        let hnsw_results = [
            SearchResult { vector_id: 1, distance: 0.1 },
            SearchResult { vector_id: 2, distance: 0.2 },
        ];
        let exact_results: Vec<SearchResult> = Vec::new();
        let recall = compute_recall_at_k(&hnsw_results, &exact_results, 2, 100);
        assert_eq!(recall, 0.0);
    }

    #[test]
    fn test_compute_recall_at_k_k_gt_dataset() {
        // k greater than dataset size uses dataset_size as denominator
        let hnsw_results = [
            SearchResult { vector_id: 1, distance: 0.1 },
            SearchResult { vector_id: 2, distance: 0.2 },
            SearchResult { vector_id: 3, distance: 0.3 },
        ];
        let exact_results = [
            SearchResult { vector_id: 1, distance: 0.15 },
            SearchResult { vector_id: 2, distance: 0.25 },
        ];
        // k=5, dataset_size=3, denominator = min(5, 3) = 3
        // 2 hits out of 3 -> recall 2/3
        let recall = compute_recall_at_k(&hnsw_results, &exact_results, 5, 3);
        assert!((recall - 2.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_recall_at_k_duplicate_ids() {
        // Duplicate IDs in HNSW results should not inflate recall
        // hnsw has [v1, v1, v2] but v1 should only count once
        let hnsw_results = [
            SearchResult { vector_id: 1, distance: 0.1 },
            SearchResult { vector_id: 1, distance: 0.15 }, // duplicate
            SearchResult { vector_id: 2, distance: 0.2 },
        ];
        let exact_results = [
            SearchResult { vector_id: 1, distance: 0.15 },
            SearchResult { vector_id: 2, distance: 0.25 },
        ];
        // k=3, denominator = min(3, 100) = 3, unique hits = {v1, v2} = 2
        let recall = compute_recall_at_k(&hnsw_results, &exact_results, 3, 100);
        assert!((recall - 2.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_recall_at_k_deterministic() {
        // Repeated evaluation with identical inputs should give same result
        let hnsw_results = [
            SearchResult { vector_id: 1, distance: 0.1 },
            SearchResult { vector_id: 2, distance: 0.2 },
            SearchResult { vector_id: 3, distance: 0.3 },
        ];
        let exact_results = [
            SearchResult { vector_id: 1, distance: 0.15 },
            SearchResult { vector_id: 2, distance: 0.25 },
            SearchResult { vector_id: 4, distance: 0.35 },
        ];
        let recall1 = compute_recall_at_k(&hnsw_results, &exact_results, 3, 100);
        let recall2 = compute_recall_at_k(&hnsw_results, &exact_results, 3, 100);
        assert_eq!(recall1, recall2);
    }

                println!("Total edges: {}", first.total_edges);
                println!("Dataset: {} vectors, {} dimensions", first.config.dataset_size, first.config.dimension);
                println!("Queries: {}", first.config.num_queries);
                println!("k: {}", first.config.k);
            }
            println!("|---|---|---|---|---|");

            all_results.push(results);

        // Basic assertions
        assert!(!all_results.is_empty());
        assert_eq!(all_results.len(), 4); // 4 ef_search values}
    }
}

pub fn run_evaluation_matrix(
    dataset_sizes: &[usize],
    dimensions: &[usize],
    k_values: &[usize],
    ef_search_values: &[usize],
    num_queries: usize,
    m: usize,
    m_max0: usize,
    ef_construction: usize,
    seed: u64,
) -> Vec<EvaluationResults> {
    let mut all_results = Vec::new();

    for &ds in dataset_sizes {
        for &dim in dimensions {
            for &k in k_values {
                for &ef_search in ef_search_values {
                    let config = EvaluationConfig {
                        dataset_size: ds, dimension: dim, num_queries, k, ef_search, m, m_max0, ef_construction, seed, metric: DistanceMetric::Euclidean,
                    };
                    println!("Evaluating: dataset={}, dim={}, k={}, ef_search={}", ds, dim, k, ef_search);
                    let results = evaluate(config);
                    all_results.push(results.clone());
                    println!("  Recall@k: {:.4}, p50: {:.2} us, p95: {:.2} us, build: {:.2} ms", results.recall_at_k, results.query_latency_p50_us, results.query_latency_p95_us, results.build_time_ms);
                }
            }
        }
    }
    all_results
}
