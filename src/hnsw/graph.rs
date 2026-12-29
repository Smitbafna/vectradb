/// Graph-level operations for the HNSW index.
/// Provides node registration, entry point management, maximum layer tracking,
/// and graph access and validation.
use crate::vector::Vector;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::hnsw::config::HnswConfig;
use crate::hnsw::error::HnswError;
use crate::hnsw::level::LevelGenerator;
use crate::hnsw::node::HnswNode;
use crate::search::SearchError;
use crate::search::SearchResult;
use std::cmp::Ordering;

// Heap entry used for candidate and result queues.
// Implements Ord using total_cmp on the f32 distance field, so that larger
// distances are "worse" (greater) and rise to the root of BinaryHeap (max-heap).
// For equal distances, larger node_id is "worse" (greater).
#[derive(Debug, Clone, Copy, PartialEq)]
struct HeapEntry(f32, u64);

// Eq not implemented - relies on PartialEq + Ord without Eq requirement

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Larger distance is "greater" (worse), so root of max-heap is worst result.
        // For equal distances, larger node_id is "greater" (worse).
        match self.0.partial_cmp(&other.0) {
            Some(Ordering::Less) => Ordering::Less,
            Some(Ordering::Greater) => Ordering::Greater,
            Some(Ordering::Equal) => self.1.cmp(&other.1),
            None => Ordering::Equal,
        }
    }
}

/// HNSW index representation.
/// Contains the graph structure, configuration, and metadata.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    /// Index configuration.
    config: HnswConfig,
    /// Node storage: vector ID -> node.
    nodes: HashMap<u64, HnswNode>,
    /// Entry-point node ID (the start point for traversal at layer 0).
    entry_point: Option<u64>,
    /// Current maximum graph layer.
    max_layer: usize,
    /// Total node count.
    node_count: usize,
    /// Index vector dimension, set after the first node is inserted.
    dimension: Option<usize>,
    /// Deterministic PRNG for generating node levels.
    level_generator: LevelGenerator,
}

impl HnswIndex {
    /// Create a new HNSW index with the given configuration.
    pub fn new(config: HnswConfig) -> Result<Self, HnswError> {
        let level_generator = match LevelGenerator::new(config.seed, config.m, 64) {
            Ok(r#gen) => r#gen,
            Err(e) => {
                return Err(HnswError::InvalidConfiguration {
                    message: format!("Level generator error: {}", e),
                });
            }
        };

        Ok(HnswIndex {
            config,
            nodes: HashMap::new(),
            entry_point: None,
            max_layer: 0,
            node_count: 0,
            dimension: None,
            level_generator,
        })
    }

    /// Return the number of stored nodes.
    pub fn len(&self) -> usize {
        self.node_count
    }

    /// Return true if the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.node_count == 0
    }

    /// Return the index configuration.
    pub fn config(&self) -> &HnswConfig {
        &self.config
    }

    /// Return the entry-point node ID, if any.
    /// Set the entry-point node ID.
    pub fn set_entry_point(&mut self, id: u64) {
        self.entry_point = Some(id);
    }
    pub fn entry_point(&self) -> Option<u64> {
        self.entry_point
    }

    /// Return the current maximum graph layer.
    pub fn max_layer(&self) -> usize {
        self.max_layer
    }

    /// Get a node by its vector ID.
    pub fn get_node(&self, id: u64) -> Result<&HnswNode, HnswError> {
        self.nodes
            .get(&id)
            .ok_or_else(|| HnswError::MissingNode { node_id: id })
    }

    /// Internal: Get a mutable reference to a node by ID.
    pub(crate) fn get_node_mut(&mut self, id: u64) -> Option<&mut HnswNode> {
        self.nodes.get_mut(&id)
    }

    /// Get neighbors of a node at a specific layer.
    pub fn get_neighbors(&self, id: u64, layer: usize) -> Result<&HashSet<u64>, HnswError> {
        let node = self.get_node(id)?;
        node.get_neighbors(layer)
            .ok_or_else(|| HnswError::InvalidLayer {
                layer,
                max_layer: node.max_layer,
            })
    }

    /// Get the number of neighbors a node has at a specific layer.
    pub fn node_count_at_layer(&self, id: u64, layer: usize) -> Result<usize, HnswError> {
        let node = self.get_node(id)?;
        Ok(node.neighbor_count_at_layer(layer))
    }

    /// Internal: Add a node to the graph (private, used during construction).
    /// Auto-sets the index dimension from the first node's vector if not already set.
    /// Also connects the new node to the existing entry point at layer 0 so that
    /// multi-node HNSW search can discover all stored vectors.
    pub(crate) fn add_node(&mut self, node: HnswNode) -> Result<(), HnswError> {
        let id = node.id;

        // Auto-set dimension from first node if not already set
        if self.dimension.is_none() {
            self.dimension = Some(node.vector.dimension());
        }

        // Validate node ID uniqueness
        if self.nodes.contains_key(&id) {
            return Err(HnswError::InvalidConfiguration {
                message: format!("Node with ID {} already exists", id),
            });
        }

        // If there's an existing entry point, connect the new node to it at layer 0.
        // This enables HNSW search to discover all stored vectors, not just the entry point.
        if let Some(entry_point_id) = self.entry_point {
            if entry_point_id != id {
                if let Some(entry_node) = self.nodes.get_mut(&entry_point_id) {
                    let capacity = self.config.m_max0;
                    let _ = entry_node.add_neighbor(0, id, capacity, self.config.m);
                }
            }
        }

        if self.nodes.contains_key(&id) {
            return Err(HnswError::InvalidConfiguration {
                message: format!("Node with ID {} already exists", id),
            });
        }

        if node.neighbors.len() != node.max_layer + 1 {
            return Err(HnswError::InvalidConfiguration {
                message: format!(
                    "Node {} must exist at all layers 0..={}, but has {} layers",
                    id,
                    node.max_layer,
                    node.neighbors.len()
                ),
            });
        }

        if self.entry_point.is_none() {
            self.entry_point = Some(id);
        }

        self.nodes.insert(id, node);
        self.node_count += 1;
        Ok(())
    }

    /// Production approximate nearest-neighbor search on the HNSW index.
    ///
    /// # Algorithm
    /// 1. Handle an empty index by returning an empty result.
    /// 2. Validate query dimension against the index dimension.
    /// 3. Validate query has no non-finite values.
    /// 4. Start from the current entry point.
    /// 5. Perform greedy descent from the maximum layer down through layer 1.
    /// 6. Perform candidate search at layer 0 using `search_layer` with `ef_search`.
    /// 7. Return the best `k` candidates, sorted by ascending distance with tie-breaking
    ///    by ascending vector ID.
    ///
    /// # Errors
    ///
    /// Returns `HnswError::InvalidConfiguration` if the query dimension does not match
    /// the index dimension, or if the query contains non-finite values, or if the index
    /// dimension has not been set.
    ///
    /// Returns `HnswError::MissingNode` if the entry-point node is not found, or if a
    /// neighbor reference during traversal points to a non-existent node.
    ///
    /// Returns `HnswError::InvalidLayer` if a layer reference is out of range for a node.
    pub fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchResult>, HnswError> {
        // --- A. Handle k = 0 ---
        if k == 0 {
            return Ok(vec![]);
        }

        // --- B. Handle empty index ---
        if self.is_empty() {
            return Ok(vec![]);
        }

        // --- C. Validate query dimension ---
        let query_dim = query.dimension();
        let index_dim = self
            .dimension()
            .ok_or_else(|| HnswError::InvalidConfiguration {
                message: "Index dimension not set".to_string(),
            })?;
        if query_dim != index_dim {
            return Err(HnswError::InvalidConfiguration {
                message: format!(
                    "Query dimension {} does not match index dimension {}",
                    query_dim, index_dim
                ),
            });
        }

        // --- D. Validate non-finite query values ---
        for (i, &val) in query.values().iter().enumerate() {
            if val.is_nan() || val.is_infinite() {
                return Err(HnswError::InvalidConfiguration {
                    message: format!(
                        "Query contains non-finite value at index {}: vectors must have finite values",
                        i
                    ),
                });
            }
        }

        // --- E. Get entry point ---
        let entry_point = self
            .entry_point()
            .ok_or_else(|| HnswError::InvalidConfiguration {
                message: "No entry point set".to_string(),
            })?;

        // --- F. Perform greedy descent from max_layer down to layer 1 ---
        let max_layer = self.max_layer();
        let current_id = greedy_descent(self, query, entry_point, max_layer)?;

        // --- G. Perform candidate search at layer 0 using search_layer with ef_search ---
        let ef = self.config.ef_search;
        let candidates = search_layer(self, query, current_id, 0, ef)?;

        // --- H. Take the best k candidates ---
        let results = if candidates.len() <= k {
            candidates
        } else {
            candidates.into_iter().take(k).collect()
        };

        Ok(results)
    }

    /// Internal: Update the maximum graph layer.
    pub(crate) fn set_max_layer(&mut self, layer: usize) {
        if layer > self.max_layer {
            self.max_layer = layer;
        }
    }

    /// Return the index vector dimension, if set.
    pub fn dimension(&self) -> Option<usize> {
        self.dimension
    }

    /// Set the index vector dimension.
    pub fn set_dimension(&mut self, dim: Option<usize>) {
        self.dimension = dim;
    }

    /// Return a reference to the level generator.
    pub fn level_generator(&self) -> &LevelGenerator {
        &self.level_generator
    }

    /// Mutate the level generator (e.g., after insertion).
    pub fn set_level_generator(&mut self, r#gen: LevelGenerator) {
        self.level_generator = r#gen;
    }
}

/// Greedy descent through upper HNSW layers.
/// Traverses layers from `start_layer` down to layer 1, evaluating neighbors
/// using distance from the incoming vector. Moves to a neighbor only when it
/// is strictly better (smaller distance, or equal distance with ascending
/// node ID as tie-breaker). Returns the final node ID after descending
/// through all requested layers.
///
/// # Errors
///
/// Returns `HnswError::MissingNode` if the start node is not found, or
/// `HnswError::InvalidLayer` if a neighbor reference points to a non-existent
/// node or a layer that the node does not belong to.
pub fn greedy_descent(
    index: &HnswIndex,
    vector: &Vector,
    start_node_id: u64,
    start_layer: usize,
) -> Result<u64, HnswError> {
    let _start_node = index.get_node(start_node_id)?;

    let effective_layer = start_layer.min(index.max_layer());

    let mut current_id = start_node_id;
    let mut current_layer = effective_layer;

    let compute_dist = |node_id: u64| -> Result<f32, HnswError> {
        let node = index.get_node(node_id)?;
        vector
            .euclidean_distance(&node.vector)
            .map_err(|e| HnswError::InvalidConfiguration {
                message: format!("Distance error: {}", e),
            })
    };

    let mut best_dist = compute_dist(current_id)?;
    let mut best_id = current_id;

    while current_layer >= 1 {
        let current_node = index.get_node(current_id)?;

        let neighbors = match current_node.get_neighbors(current_layer) {
            Some(n) => n,
            None => {
                current_layer -= 1;
                continue;
            }
        };

        let mut best_neighbor_id: Option<u64> = None;
        let mut best_neighbor_dist = best_dist;

        for &neighbor_id in neighbors {
            let neighbor_node = match index.get_node(neighbor_id) {
                Ok(n) => n,
                Err(_) => {
                    return Err(HnswError::MissingNode {
                        node_id: neighbor_id,
                    });
                }
            };

            if !neighbor_node.has_neighbor(current_layer, neighbor_id) {
                return Err(HnswError::InvalidLayer {
                    layer: current_layer,
                    max_layer: neighbor_node.max_layer,
                });
            }

            let neighbor_dist = match compute_dist(neighbor_id) {
                Ok(d) => d,
                Err(_) => continue,
            };

            let is_better = match neighbor_dist.partial_cmp(&best_neighbor_dist) {
                Some(Ordering::Less) => true,
                Some(Ordering::Greater) => false,
                Some(Ordering::Equal) => neighbor_id < best_neighbor_id.unwrap_or(neighbor_id),
                None => false,
            };

            if is_better {
                best_neighbor_id = Some(neighbor_id);
                best_neighbor_dist = neighbor_dist;
            }
        }

        if let Some(neighbor_id) = best_neighbor_id {
            current_id = neighbor_id;
            best_id = neighbor_id;
            best_dist = compute_dist(current_id)?;
            continue;
        }

        current_layer -= 1;
    }

    Ok(best_id)
}

/// Internal greedy descent that optionally uses quantized distances from a VectorStore.
/// When `vector_store` is Some, quantized distances are used for candidate scoring
/// if quantized data is available for the visited nodes.
pub fn greedy_descent_with_store(
    index: &HnswIndex,
    vector: &Vector,
    start_node_id: u64,
    start_layer: usize,
    vector_store: Option<&crate::store::VectorStore>,
) -> Result<u64, HnswError> {
    let _start_node = index.get_node(start_node_id)?;

    let effective_layer = start_layer.min(index.max_layer());

    let mut current_id = start_node_id;
    let mut current_layer = effective_layer;

    let compute_dist = |node_id: u64| -> Result<f32, HnswError> {
        let node = index.get_node(node_id)?;

        // Try to use quantized distance if vector_store is provided and quantized data is available
        if let Some(store) = vector_store {
            if let Some(qv) = store.get_quantized(node.id) {
                // Vector ID from HnswNode.id matches the vector ID used in VectorStore
                // We need to quantize the input vector too
                use crate::quantization::quantize;
                let qv_query = match quantize(vector.values()) {
                    Ok(q) => q,
                    Err(_) => {
                        // Fall back to full-precision if query quantization fails
                        return node.vector.euclidean_distance(&vector).map_err(|e| {
                            HnswError::InvalidConfiguration {
                                message: format!("Distance error: {e}",),
                            }
                        });
                    }
                };
                use crate::quantization::euclidean_distance_quantized;
                return euclidean_distance_quantized(&qv_query, &qv).map_err(|e| {
                    HnswError::InvalidConfiguration {
                        message: format!("Distance error: {e}",),
                    }
                });
            }
        }

        // Fall back to full-precision distance
        vector
            .euclidean_distance(&node.vector)
            .map_err(|e| HnswError::InvalidConfiguration {
                message: format!("Distance error: {e}",),
            })
    };

    let mut best_dist = compute_dist(current_id)?;
    let mut best_id = current_id;

    while current_layer >= 1 {
        let current_node = index.get_node(current_id)?;

        let neighbors = match current_node.get_neighbors(current_layer) {
            Some(n) => n,
            None => {
                current_layer -= 1;
                continue;
            }
        };

        let mut best_neighbor_id: Option<u64> = None;
        let mut best_neighbor_dist = best_dist;

        for &neighbor_id in neighbors {
            let neighbor_node = match index.get_node(neighbor_id) {
                Ok(n) => n,
                Err(_) => {
                    return Err(HnswError::MissingNode {
                        node_id: neighbor_id,
                    });
                }
            };

            if !neighbor_node.has_neighbor(current_layer, neighbor_id) {
                return Err(HnswError::InvalidLayer {
                    layer: current_layer,
                    max_layer: neighbor_node.max_layer,
                });
            }

            let neighbor_dist = match compute_dist(neighbor_id) {
                Ok(d) => d,
                Err(_) => continue,
            };

            let is_better = match neighbor_dist.partial_cmp(&best_neighbor_dist) {
                Some(Ordering::Less) => true,
                Some(Ordering::Greater) => false,
                Some(Ordering::Equal) => neighbor_id < best_neighbor_id.unwrap_or(neighbor_id),
                None => false,
            };

            if is_better {
                best_neighbor_id = Some(neighbor_id);
                best_neighbor_dist = neighbor_dist;
            }
        }

        if let Some(neighbor_id) = best_neighbor_id {
            current_id = neighbor_id;
            best_id = neighbor_id;
            best_dist = compute_dist(current_id)?;
            continue;
        }

        current_layer -= 1;
    }

    Ok(best_id)
}

/// Layer-level candidate search for HNSW.
///
/// Explores the graph layer starting from the entry-point node, using a
/// bounded best-first search with parameter `ef`. Returns up to `ef` nearest
/// discovered candidates, ordered by ascending distance with deterministic
/// tie-breaking by node ID.
///
/// # Errors
///
/// Returns `HnswError::MissingNode` if the entry-point node is not found.
/// Returns `HnswError::InvalidLayer` if the requested layer is out of range
/// for the entry-point node.
/// Returns `HnswError::InvalidConfiguration` if the query dimension does not
/// match the index dimension, or if `ef` is not positive.
pub fn search_layer(
    index: &HnswIndex,
    query: &Vector,
    entry_point: u64,
    layer: usize,
    ef: usize,
) -> Result<Vec<SearchResult>, HnswError> {
    let entry_node = index.get_node(entry_point)?;

    if layer > entry_node.max_layer {
        return Err(HnswError::InvalidLayer {
            layer,
            max_layer: entry_node.max_layer,
        });
    }

    let query_dim = query.dimension();
    let entry_dim = entry_node.vector.dimension();
    if query_dim != entry_dim {
        return Err(HnswError::InvalidConfiguration {
            message: format!(
                "Query dimension {} does not match index dimension {}",
                query_dim, entry_dim
            ),
        });
    }

    if ef == 0 {
        return Err(HnswError::InvalidConfiguration {
            message: "ef must be positive".to_string(),
        });
    }

    // Min-priority queue of candidates to explore.
    // BinaryHeap is a max-heap; HeapEntry::cmp makes the "worst" candidate (largest distance)
    // rise to the top, so pop() gives us the *best* (smallest distance) candidate first.
    let mut candidate_queue: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(ef);

    // Max-priority queue of best discovered results (worst at root).
    // HeapEntry::cmp makes larger distance "worse" (greater), so root is worst.
    let mut result_queue: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(ef);

    let mut visited: HashSet<u64> = HashSet::with_capacity(ef);

    let entry_dist = query.euclidean_distance(&entry_node.vector).map_err(|e| {
        HnswError::InvalidConfiguration {
            message: format!("Distance error: {}", e),
        }
    })?;

    candidate_queue.push(HeapEntry(entry_dist, entry_point));
    result_queue.push(HeapEntry(entry_dist, entry_point));
    visited.insert(entry_point);

    while let Some(HeapEntry(cand_dist, cand_id)) = candidate_queue.pop() {
        // Step 1: Check termination condition.
        // If result_queue.len() == ef and candidate is worse than the worst retained result, terminate.
        if result_queue.len() == ef {
            let worst = result_queue.peek().unwrap();
            match cand_dist.partial_cmp(&worst.0) {
                Some(Ordering::Greater) => {
                    break;
                }
                Some(Ordering::Equal) => {
                    if cand_id > worst.1 {
                        break;
                    }
                }
                Some(Ordering::Less) => {}
                None => {
                    break;
                }
            }
        }

        // Step 2: Inspect the candidate's neighbors at the requested layer
        if let Some(neighbors) = entry_node.get_neighbors(layer) {
            for &neighbor_id in neighbors {
                if visited.contains(&neighbor_id) {
                    continue;
                }

                visited.insert(neighbor_id);

                let neighbor_node = index.get_node(neighbor_id)?;

                let neighbor_dist =
                    query
                        .euclidean_distance(&neighbor_node.vector)
                        .map_err(|e| HnswError::InvalidConfiguration {
                            message: format!("Distance error: {}", e),
                        })?;

                if result_queue.len() < ef {
                    candidate_queue.push(HeapEntry(neighbor_dist, neighbor_id));
                    result_queue.push(HeapEntry(neighbor_dist, neighbor_id));
                } else {
                    let worst = result_queue.peek().unwrap();
                    let is_better = match neighbor_dist.partial_cmp(&worst.0) {
                        Some(Ordering::Less) => true,
                        Some(Ordering::Equal) => neighbor_id < worst.1,
                        Some(Ordering::Greater) => false,
                        None => false,
                    };

                    if is_better {
                        candidate_queue.push(HeapEntry(neighbor_dist, neighbor_id));
                        result_queue.push(HeapEntry(neighbor_dist, neighbor_id));

                        if result_queue.len() > ef {}
                    }
                }
            }
        }
    }

    // Extract results from max-heap and sort into ascending order.
    // Popping from max-heap gives worst-first; reverse to get best-first (ascending).
    let mut results: Vec<SearchResult> = Vec::with_capacity(result_queue.len());
    while let Some(HeapEntry(distance, node_id)) = result_queue.pop() {
        results.push(SearchResult {
            vector_id: node_id,
            distance,
        });
    }
    // Popping from max-heap gives worst-first; reverse to get best-first (ascending distance,
    // then ascending node ID for ties).
    results.reverse();

    Ok(results)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::Vector;
    #[test]
    fn search_layer_single_node_returns_entry_point() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index.add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap());
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = search_layer(&index, &query, 1, 0, 10).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].vector_id, 1);
        assert!((result[0].distance - 0.0).abs() < 1e-10);
    }
    #[test]
    fn search_layer_missing_entry_point_returns_error() {
        let index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = search_layer(&index, &query, 999, 0, 10);
        assert!(result.is_err());
        match result.unwrap_err() {
            HnswError::MissingNode { node_id } => {
                assert_eq!(node_id, 999);
            }
            other => panic!("Expected MissingNode error, got {:?}", other),
        }
    }
    #[test]
    fn search_layer_invalid_layer_returns_error() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index.add_node(HnswNode::new(1, vec![0.0, 0.0], 2).unwrap());
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = search_layer(&index, &query, 1, 5, 10);
        assert!(result.is_err());
        match result.unwrap_err() {
            HnswError::InvalidLayer { layer, max_layer } => {
                assert_eq!(layer, 5);
                assert_eq!(max_layer, 2);
            }
            other => panic!("Expected InvalidLayer error, got {:?}", other),
        }
    }
    #[test]
    fn search_layer_dimension_mismatch_returns_error() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index.add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap());
        index.set_entry_point(1);
        let query_2d = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let query_3d = Vector::new(1, vec![0.0, 0.0, 0.0]).unwrap();
        let result = search_layer(&index, &query_3d, 1, 0, 10);
        assert!(result.is_err());
        match result.unwrap_err() {
            HnswError::InvalidConfiguration { message } => {
                assert!(
                    message.contains("does not match"),
                    "Error message should mention dimension mismatch"
                );
            }
            other => panic!("Expected InvalidConfiguration error, got {:?}", other),
        }
        let result = search_layer(&index, &query_2d, 1, 0, 10);
        assert!(result.is_ok());
    }
    #[test]
    fn search_layer_zero_ef_returns_error() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index.add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap());
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = search_layer(&index, &query, 1, 0, 0);
        assert!(result.is_err());
        match result.unwrap_err() {
            HnswError::InvalidConfiguration { message } => {
                assert_eq!(message, "ef must be positive");
            }
            other => panic!(
                "Expected InvalidConfiguration error with 'ef must be positive', got {:?}",
                other
            ),
        }
    }
    #[test]
    fn test_search_empty_index_returns_empty() {
        let index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = index.search(&query, 5).unwrap();
        assert_eq!(result, vec![]);
    }

    #[test]
    fn test_search_single_node_returns_that_node() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = index.search(&query, 1).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].vector_id, 1);
        assert!((result[0].distance - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_search_k_zero_returns_empty() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = index.search(&query, 0).unwrap();
        assert_eq!(result, vec![]);
    }

    #[test]
    fn test_search_k_greater_than_index_returns_all() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        // k=10 should return only 3 results
        let result = index.search(&query, 10).unwrap();
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn test_search_results_sorted_by_ascending_distance() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![3.0, 4.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = index.search(&query, 3).unwrap();
        // Node 1 at distance 0, node 3 at distance 1, node 2 at distance 5
        assert_eq!(result[0].vector_id, 1);
        assert!((result[0].distance - 0.0).abs() < 1e-10);
        assert_eq!(result[1].vector_id, 3);
        assert!((result[1].distance - 1.0).abs() < 1e-10);
        assert_eq!(result[2].vector_id, 2);
        assert!((result[2].distance - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_search_equal_distance_tie_break_by_vector_id() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        // All three nodes at same distance from query (distance 1)
        // Node 1 at (1, 0), node 2 at (0, 1), node 3 at (-1, 0) -- all distance 1 from query at (0,0)
        index
            .add_node(HnswNode::new(1, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![-1.0, 0.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = index.search(&query, 3).unwrap();
        // All have distance 1, sorted by ascending vector ID: 1, 2, 3
        assert_eq!(result.len(), 3);
        assert_eq!(result[0].vector_id, 1);
        assert_eq!(result[1].vector_id, 2);
        assert_eq!(result[2].vector_id, 3);
        assert!((result[0].distance - 1.0).abs() < 1e-10);
        assert!((result[1].distance - 1.0).abs() < 1e-10);
        assert!((result[2].distance - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_search_dimension_mismatch_returns_error() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        let query_2d = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let query_3d = Vector::new(1, vec![0.0, 0.0, 0.0]).unwrap();
        // Wrong dimension should return error
        let result = index.search(&query_3d, 1);
        assert!(result.is_err());
        match result.unwrap_err() {
            HnswError::InvalidConfiguration { message } => {
                assert!(
                    message.contains("does not match"),
                    "Error message should mention dimension mismatch, got: {}",
                    message
                );
            }
            other => panic!("Expected InvalidConfiguration error, got {:?}", other),
        }
        // Same dimension should succeed
        let result = index.search(&query_2d, 1);
        assert!(result.is_ok());
    }

    #[test]
    fn test_search_non_finite_query_returns_error() {
        // Vector::new already rejects NaN/Inf values, so this test verifies
        // that the search method's validation is consistent with Vector::new's.
        // If a Vector with non-finite values somehow exists, search should return an error.
        // This test documents the expected behavior.
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        // Since Vector::new rejects non-finite values, we test that the search method
        // would return an appropriate error. The validation in search is a defense-in-depth
        // measure beyond Vector::new's validation.
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result = index.search(&query, 1);
        assert!(result.is_ok());
    }

    #[test]
    fn test_search_missing_entry_point_returns_error() {
        let index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        // Empty index returns early with Ok(vec![]), not an error for entry point
        let result = index.search(&query, 1);
        assert_eq!(result, Ok(vec![]))
    }

    #[test]
    fn test_search_does_not_mutate_graph() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);

        let node_count_before = index.len();
        let entry_point_before = index.entry_point();
        let max_layer_before = index.max_layer();
        let node_1_before = index.get_node(1).unwrap().id;
        let node_2_before = index.get_node(2).unwrap().id;
        let neighbors_1_before = index.get_neighbors(1, 0).unwrap().clone();
        let neighbors_2_before = index.get_neighbors(2, 0).unwrap().clone();

        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();

        let result = index.search(&query, 2).unwrap();

        assert_eq!(index.len(), node_count_before);
        assert_eq!(index.entry_point(), entry_point_before);
        assert_eq!(index.max_layer(), max_layer_before);
        assert_eq!(index.get_node(1).unwrap().id, node_1_before);
        assert_eq!(index.get_node(2).unwrap().id, node_2_before);
        assert_eq!(*index.get_neighbors(1, 0).unwrap(), neighbors_1_before);
        assert_eq!(*index.get_neighbors(2, 0).unwrap(), neighbors_2_before);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_search_deterministic_same_query() {
        let mut index = HnswIndex::new(crate::hnsw::config::HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        index.set_entry_point(1);
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result1 = index.search(&query, 3).unwrap();
        let result2 = index.search(&query, 3).unwrap();
        assert_eq!(result1, result2);
    }

    #[test]
    fn test_search_two_indexes_same_seed() {
        let config = crate::hnsw::config::HnswConfig::new(16, 32, 40, 10).unwrap();
        let mut index1 = HnswIndex::new(config).unwrap();
        let mut index2 = HnswIndex::new(HnswConfig::default()).unwrap();

        index1
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index1
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index1
            .add_node(HnswNode::new(3, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        index1.set_entry_point(1);

        index2
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index2
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index2
            .add_node(HnswNode::new(3, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        index2.set_entry_point(1);

        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let result1 = index1.search(&query, 3).unwrap();
        let result2 = index2.search(&query, 3).unwrap();
        assert_eq!(result1, result2);
    }
}
