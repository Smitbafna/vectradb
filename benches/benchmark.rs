use criterion::{Criterion, black_box, criterion_group, criterion_main};

use vectradb::{
    search::SearchResult,
    search::{DistanceMetric, knn_search},
    store::VectorStore,
    vector::Vector,
};

struct Xorshift64 {
    state: u64,
}
impl Xorshift64 {
    fn seed(seed: u64) -> Self {
        let state = if seed == 0 { 123456789u64 } else { seed };
        Xorshift64 { state }
    }
    fn gen_range(&mut self, range: std::ops::Range<f32>) -> f32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        let f = (x as f32) / (u64::MAX as f32 + 1.0);
        range.start + (range.end - range.start) * f
    }
}

fn generate_dataset(n: usize, d: usize, seed: u64) -> Vec<Vector> {
    let mut rng = Xorshift64::seed(seed);
    let mut vectors = Vec::with_capacity(n);
    for i in 0..n {
        let values: Vec<f32> = (0..d).map(|_| rng.gen_range(0.0..1.0)).collect();
        vectors.push(Vector::new((i as u64) + 1, values).unwrap());
    }
    vectors
}

fn generate_queries(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Xorshift64::seed(seed + 1);
    (0..n)
        .map(|_| (0..d).map(|_| rng.gen_range(0.0..1.0)).collect())
        .collect()
}

fn full_sort_euclidean(query: &[f32], stored_values: &[f32]) -> f32 {
    use vectradb::distance::euclidean_distance;
    euclidean_distance(query, stored_values).unwrap_or(f32::MAX)
}

fn full_sort_cosine(query: &[f32], stored_values: &[f32]) -> f32 {
    use vectradb::distance::cosine_similarity;
    let similarity = cosine_similarity(query, stored_values).unwrap_or(-1.0);
    1.0 - similarity
}

fn full_sort_knn(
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
                use vectradb::distance::euclidean_distance;
                euclidean_distance(query, values).unwrap_or(f32::MAX)
            }
            DistanceMetric::Cosine => {
                use vectradb::distance::cosine_similarity;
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

fn verify_correctness(
    store: &VectorStore,
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
) -> bool {
    let full = full_sort_knn(store, query, k, metric);
    let bounded = knn_search(store, query, k, metric).unwrap_or_else(|_| vec![]);
    if full.len() != bounded.len() {
        eprintln!(
            "  Length mismatch: full={}, bounded={}",
            full.len(),
            bounded.len()
        );
        return false;
    }
    for i in 0..full.len() {
        if full[i].vector_id != bounded[i].vector_id {
            eprintln!(
                "  Result[{}] ID mismatch: full={}, bounded={}",
                i, full[i].vector_id, bounded[i].vector_id
            );
            return false;
        }
        if !((full[i].distance - bounded[i].distance).abs() < 1e-10) {
            eprintln!(
                "  Result[{}] distance mismatch: full={}, bounded={}",
                i, full[i].distance, bounded[i].distance
            );
            return false;
        }
    }
    true
}

fn configure(c: &mut Criterion) {
    let n_values = [1000, 10000, 50000];
    let d_values = [64, 128, 384, 768];
    let k_values = [1, 5, 10, 50, 100];
    let dataset_seed = 42;
    let query_seed = 123;
    for &n in &n_values {
        for &d in &d_values {
            let dataset = generate_dataset(n, d, dataset_seed);
            let queries = generate_queries(n, d, query_seed);
            let mut store = VectorStore::new();
            for vec in &dataset {
                store.insert(vec.clone()).unwrap();
            }
            for &k in &k_values {
                let query = &queries[0];
                let correctness = verify_correctness(&store, query, k, DistanceMetric::Euclidean);
                if !correctness {
                    eprintln!(
                        "  Correctness verification FAILED for n={} d={} k={:?}",
                        n,
                        d,
                        DistanceMetric::Euclidean
                    );
                }
                let id_str = format!("full-sort-euclidean-{}-{}-{}", n, d, k);
                c.bench_function(&id_str, |b| {
                    b.iter(|| {
                        let _ = black_box(knn_search(
                            &store,
                            &queries[0],
                            k,
                            DistanceMetric::Euclidean,
                        ));
                    });
                });
                let correctness2 = verify_correctness(&store, query, k, DistanceMetric::Cosine);
                if !correctness2 {
                    eprintln!(
                        "  Correctness verification FAILED for n={} d={} k={:?}",
                        n,
                        d,
                        DistanceMetric::Cosine
                    );
                }
                let id_str2 = format!("full-sort-cosine-{}-{}-{}", n, d, k);
                c.bench_function(&id_str2, |b| {
                    b.iter(|| {
                        let _ =
                            black_box(knn_search(&store, &queries[0], k, DistanceMetric::Cosine));
                    });
                });
            }
        }
    }
}

criterion_group!(benches, configure);
criterion_main!(benches);
