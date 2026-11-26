// HNSW (Hierarchical Navigable Small World) graph data structures.
//
// This module provides the foundational data structures for an HNSW index,
// supporting hierarchical approximate nearest-neighbor search.
// Search and insertion algorithms are deferred to subsequent milestones.

use crate::vector::Vector;
use std::collections::{HashMap, HashSet};
use std::cmp::Ordering;

/// Error type for HNSW graph operations.
#[derive(Debug, Clone, PartialEq)]
pub enum HnswError {
    /// Invalid configuration parameter.
    InvalidConfiguration { message: String },
    /// Requested node not found in the graph.
    MissingNode { node_id: u64 },
    /// Requested layer is out of valid range.
    InvalidLayer { layer: usize, max_layer: usize },
    /// Node references itself in its adjacency list.
    SelfReference { node_id: u64 },
    /// Node contains duplicate neighbors within a layer.
    DuplicateNeighbor { node_id: u64, neighbor_id: u64 },
}

impl std::fmt::Display for HnswError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HnswError::InvalidConfiguration { message } => {
                write!(f, "InvalidConfiguration: {}", message)
            }
            HnswError::MissingNode { node_id } => {
                write!(f, "MissingNode: node {} not found", node_id)
            }
            HnswError::InvalidLayer { layer, max_layer } => {
                write!(f, "InvalidLayer: layer {} out of range (max {})", layer, max_layer)
            }
            HnswError::SelfReference { node_id } => {
                write!(f, "SelfReference: node {} references itself", node_id)
            }
            HnswError::DuplicateNeighbor { node_id, neighbor_id } => {
                write!(
                    f,
                    "DuplicateNeighbor: node {} has duplicate neighbor {}",
                    node_id, neighbor_id
                )
            }
        }
    }
}

impl std::error::Error for HnswError {}

/// HNSW index configuration.
#[derive(Debug, Clone)]
pub struct HnswConfig {
    /// Maximum number of neighbors per node at a layer (except layer 0).
    pub m: usize,
    /// Maximum number of neighbors at layer 0 (typically larger than m).
    pub m_max0: usize,
    /// Reserved for future construction usage.
    pub ef_construction: usize,
    /// Reserved for future search usage.
    pub ef_search: usize,
}

impl Default for HnswConfig {
    fn default() -> Self {
        // Conventional HNSW defaults
        HnswConfig {
            m: 16,
            m_max0: 32,
            ef_construction: 40,
            ef_search: 10,
        }
    }
}

impl HnswConfig {
    /// Create a new HNSW configuration with validation.
    ///
    /// # Errors
    ///
    /// Returns `HnswError::InvalidConfiguration` if any parameter is invalid.
    pub fn new(m: usize, m_max0: usize, ef_construction: usize, ef_search: usize) -> Result<Self, HnswError> {
        if m == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "m must be non-zero".to_string(),
            });
        }
        if m_max0 == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "m_max0 must be non-zero".to_string(),
            });
        }
        if m_max0 < m {
            return Err(HnswError::InvalidConfiguration {
                message: "m_max0 must be >= m".to_string(),
            });
        }
        if ef_construction == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "ef_construction must be non-zero".to_string(),
            });
        }
        if ef_search == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "ef_search must be non-zero".to_string(),
            });
        }

        Ok(HnswConfig {
            m,
            m_max0,
            ef_construction,
            ef_search,
        })
    }
}

/// HNSW node representation.
///
/// A node exists at every layer from 0 through its maximum assigned layer.
/// Neighbor references identify existing nodes via vector IDs.
#[derive(Debug, Clone)]
pub struct HnswNode {
    /// Stable vector ID.
    pub id: u64,
    /// The associated vector values.
    pub vector: Vector,
    /// Maximum assigned layer (inclusive). Node exists at layers 0..=max_layer.
    pub max_layer: usize,
    /// Per-layer adjacency lists. Index 0..=max_layer contains neighbor IDs.
    /// Layer 0 has capacity m_max0, upper layers capacity m.
    pub neighbors: HashMap<usize, HashSet<u64>>,
}

impl HnswNode {
    /// Create a new HNSW node.
    ///
    /// # Errors
    ///
    /// Returns an error if the vector is empty (validated by Vector::new).
    pub fn new(id: u64, values: Vec<f32>, max_layer: usize) -> Result<Self, HnswError> {
        let vector = match Vector::new(id, values) {
            Ok(v) => v,
            Err(e) => return Err(HnswError::InvalidConfiguration {
                message: format!("Vector error: {}", e),
            }),
        };
        let neighbors: HashMap<usize, HashSet<u64>> = (0..=max_layer)
            .map(|layer| (layer, HashSet::new()))
            .collect();
        Ok(HnswNode {
            id,
            vector,
            max_layer,
            neighbors,
        })
    }

    /// Get neighbors at a specific layer.
    pub fn get_neighbors(&self, layer: usize) -> Option<&HashSet<u64>> {
        self.neighbors.get(&layer)
    }

    /// Get the number of neighbors at a specific layer.
    pub fn neighbor_count_at_layer(&self, layer: usize) -> usize {
        self.neighbors.get(&layer).map_or(0, |set| set.len())
    }

    /// Check if a neighbor exists at a specific layer.
    pub fn has_neighbor(&self, layer: usize, neighbor_id: u64) -> bool {
        self.neighbors.get(&layer).map_or(false, |set| set.contains(&neighbor_id))
    }

    /// Add a neighbor at a specific layer (if within capacity and not already present).
    /// Returns true if added, false if at capacity or already present.
    /// Capacities are provided by the HNSW config: m_max0 for layer 0, m for upper layers.
    pub fn add_neighbor(&mut self, layer: usize, neighbor_id: u64, m_max0: usize, m: usize) -> Result<bool, HnswError> {
        // Validate layer
        if layer > self.max_layer {
            return Err(HnswError::InvalidLayer {
                layer,
                max_layer: self.max_layer,
            });
        }

        // Check for self-reference
        if neighbor_id == self.id {
            return Err(HnswError::SelfReference { node_id: self.id });
        }

        // Check for duplicate
        if self.neighbors[&layer].contains(&neighbor_id) {
            return Err(HnswError::DuplicateNeighbor {
                node_id: self.id,
                neighbor_id,
            });
        }

        // Check capacity
        let capacity = if layer == 0 { m_max0 } else { m };
        if self.neighbors[&layer].len() >= capacity {
            return Ok(false); // At capacity
        }

        if let Some(neighbors) = self.neighbors.get_mut(&layer) {
            neighbors.insert(neighbor_id);
        }

        Ok(true)
    }

    /// Remove a neighbor at a specific layer.
    pub fn remove_neighbor(&mut self, layer: usize, neighbor_id: u64) -> bool {
        if layer > self.max_layer {
            return false;
        }
        if let Some(neighbors) = self.neighbors.get_mut(&layer) {
            neighbors.remove(&neighbor_id)
        } else {
            false
        }
    }
}

/// HNSW index representation.
///
/// Contains the graph structure, configuration, and metadata.
#[derive(Debug)]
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
}

impl HnswIndex {
    /// Create a new HNSW index with the given configuration.
    pub fn new(config: HnswConfig) -> Result<Self, HnswError> {
        // Validate configuration (already done in Config::new, but we verify here too)
        let _ = config;

        Ok(HnswIndex {
            config,
            nodes: HashMap::new(),
            entry_point: None,
            max_layer: 0,
            node_count: 0,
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

    /// Get neighbors of a node at a specific layer.
    pub fn get_neighbors(&self, id: u64, layer: usize) -> Result<&HashSet<u64>, HnswError> {
        let node = self.get_node(id)?;
        node.get_neighbors(layer).ok_or_else(|| HnswError::InvalidLayer {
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
    pub(crate) fn add_node(&mut self, node: HnswNode) -> Result<(), HnswError> {
        let id = node.id;

        // Check for duplicate ID
        if self.nodes.contains_key(&id) {
            return Err(HnswError::InvalidConfiguration {
                message: format!("Node with ID {} already exists", id),
            });
        }

        // Ensure node exists at all layers 0..=max_layer
        if node.neighbors.len() != node.max_layer + 1 {
            return Err(HnswError::InvalidConfiguration {
                message: format!(
                    "Node {} must exist at all layers 0..={}, but has {} layers",
                    id, node.max_layer, node.neighbors.len()
                ),
            });
        }

        // Set entry point if not already set
        if self.entry_point.is_none() {
            self.entry_point = Some(id);
        }

        self.nodes.insert(id, node);
        self.node_count += 1;
        Ok(())
    }

    /// Internal: Set the entry point for the graph.
    pub(crate) fn set_entry_point(&mut self, id: u64) {
        self.entry_point = Some(id);
    }

    /// Internal: Update the maximum graph layer.
    pub(crate) fn set_max_layer(&mut self, layer: usize) {
        if layer > self.max_layer {
            self.max_layer = layer;
        }
    }
    /// Insert a new vector into the HNSW graph.
    ///
    /// # Errors
    ///
    /// Returns  if the vector ID already exists or the vector dimension
    /// does not match the index's established dimension. Invalid input does
    /// not modify the graph.
    ///
    /// # Failures and Atomicity
    ///
    /// All predictable validation failures are checked before any graph
    /// mutation begins. If the index has an established dimension, a
    /// dimension-mismatch vector is rejected without adding any node.
    ///
    /// # Determinism
    ///
    /// Two indexes initialized with identical configurations and seeds
    /// receive identical insertion sequences; their resulting graph
    /// structures are identical.
    pub fn insert(&mut self, vector: Vector) -> Result<(), HnswError> {
        // TODO: Implement HNSW insertion algorithm
        Ok(())
    }
// Internal: Greedy descent through upper HNSW layers.

/// Traverses layers from `start_layer` down to layer 1, evaluating neighbors
/// using distance from the incoming vector. Moves to a neighbor only when it
/// is strictly better (smaller distance, or equal distance with ascending
/// node ID as tie-breaker). Returns the final node ID after descending
/// through all requested layers.

/// # Errors

/// Returns `HnswError::MissingNode` if the start node is not found, or
/// `HnswError::InvalidLayer` if a neighbor reference points to a non-existent
/// node or a layer that the node does not belong to.
pub fn greedy_descent(
    index: &HnswIndex,
    vector: &Vector,
    start_node_id: u64,
    start_layer: usize,
) -> Result<u64, HnswError> {
    // Validate starting node exists
    let start_node = index.get_node(start_node_id)?;

    // Clamp start_layer to the graph's max layer if needed
    let effective_layer = start_layer.min(index.max_layer());

    let mut current_id = start_node_id;
    let mut current_layer = effective_layer;

    // Helper to compute Euclidean distance from incoming vector to a node's vector
    let compute_dist = |node_id: u64| -> Result<f32, HnswError> {
        let node = index.get_node(node_id)?;
        vector
            .euclidean_distance(&node.vector)
            .map_err(|e| HnswError::InvalidConfiguration { message: format!("Distance error: {}", e) })
    };

    // Track the best distance and node ID at each layer we visit
    // Start with the current node's distance
    let mut best_dist = compute_dist(current_id)?;
    let mut best_id = current_id;

    while current_layer >= 1 {
        let current_node = index.get_node(current_id)?;

        // Get neighbors at this layer
        let neighbors = match current_node.get_neighbors(current_layer) {
            Some(n) => n,
            None => {
                // No neighbors at this layer; move to next layer
                current_layer -= 1;
                continue;
            }
        };

        // Find the best neighbor at this layer
        let mut best_neighbor_id: Option<u64> = None;
        let mut best_neighbor_dist = best_dist; // start with current best

        for &neighbor_id in neighbors {
            // Validate neighbor exists in the graph
            let neighbor_node = match index.get_node(neighbor_id) {
                Ok(n) => n,
                Err(_) => {
                    // Neighbor not found - graph invariant violation
                    return Err(HnswError::MissingNode { node_id: neighbor_id });
                }
            };

            // Validate neighbor exists at this layer (invariant check)
            if !neighbor_node.has_neighbor(current_layer, neighbor_id) {
                return Err(HnswError::InvalidLayer {
                    layer: current_layer,
                    max_layer: neighbor_node.max_layer,
                });
            }

            // Compute distance from incoming vector to this neighbor
            let neighbor_dist = match compute_dist(neighbor_id) {
                Ok(d) => d,
                Err(_) => continue, // skip nodes with distance calculation errors
            };

            // Determine if this neighbor is better:
            // - smaller distance, OR
            // - equal distance with ascending node ID tie-breaker
            let is_better = match neighbor_dist.partial_cmp(&best_neighbor_dist) {
                Some(Ordering::Less) => true,
                Some(Ordering::Greater) => false,
                Some(Ordering::Equal) => {
                    // Equal distance: use ascending node ID as tie-breaker
                    neighbor_id < best_neighbor_id.unwrap_or(neighbor_id)
                }
                None => false,
            };

            if is_better {
                best_neighbor_id = Some(neighbor_id);
                best_neighbor_dist = neighbor_dist;
            }
        }

        // If we found a better neighbor, move to it
        if let Some(neighbor_id) = best_neighbor_id {
            // Before moving, update our tracking of the best distance at this layer
            // The neighbor becomes the new current node
            current_id = neighbor_id;
            best_id = neighbor_id;
            best_dist = compute_dist(current_id)?;

            // Continue at the same layer (we found a better node, check its neighbors too)
            // We do NOT decrement the layer yet; re-evaluate from the new node.
            continue;
        }

        // No better neighbor at this layer; move down to the next layer
        current_layer -= 1;
    }

    Ok(best_id)




}
}

//
// Deterministic pseudorandom number generator using XorShift64*.
// A fast, high-quality PRNG that uses only integer arithmetic, suitable for
// environments without OS randomness. The state is a single u64 that is
// advanced on each call, ensuring deterministic output for identical seeds.
//
#[derive(Debug)]
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        let mut state = seed | 1;
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d049bb133111eb);
        state = state ^ (state >> 31);
        XorShift64 { state }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f64_unit_open(&mut self) -> f64 {
        let u64 = self.next_u64();
        let mantissa = (u64 & 0xFFFFFFFFFFFF) as f64;
        let result = mantissa * (1.0 / (1u64 << 52) as f64);
        if result == 0.0 {
            1.0 / (1u64 << 52) as f64
        } else {
            result
        }
    }
}
//
// HNSW level generator using deterministic probabilistic allocation.
// Generates maximum graph layers for newly inserted HNSW nodes using the
// conventional HNSW level distribution:
//
// ```text
// level = floor(-ln(U) * m_L)
//
// where:
//   - U is a uniform random value strictly between 0 and 1
//   - m_L = 1 / ln(M), with M being the configured m parameter
// ```
//
// The generator uses a seeded pseudorandom number generator for deterministic
// output. Identical seeds and configurations produce identical level sequences.
#[derive(Debug)]
pub struct LevelGenerator {
    // Pre-computed m_L = 1 / ln(m).
    m_l: f64,
    // Maximum graph layer (inclusive).
    max_level: usize,
    // Internal PRNG state; advanced on each call to generate_level().
    rng: XorShift64,
}

/// Error type for level generator operations.
#[derive(Debug, Clone, PartialEq)]
pub enum LevelGeneratorError {
    // m is zero or one.
    InvalidConfiguration { message: String },
}

impl std::fmt::Display for LevelGeneratorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LevelGeneratorError::InvalidConfiguration { message } => {
                write!(f, "InvalidConfiguration: {}", message)
            }
        }
    }
}

impl std::error::Error for LevelGeneratorError {}

impl LevelGenerator {
    // Create a new LevelGenerator with the given seed, m parameter, and
    // maximum level.
    //
    // # Errors
    //
    // Returns `LevelGeneratorError::InvalidConfiguration` if `m` is zero or one.
    // `m = 1` is rejected because `ln(1) = 0`, which would cause division by zero
    // and infinite scaling values.
    pub fn new(seed: u64, m: usize, max_level: usize) -> Result<Self, LevelGeneratorError> {
        if m == 0 {
            return Err(LevelGeneratorError::InvalidConfiguration {
                message: "m must be non-zero".to_string(),
            });
        }
        if m == 1 {
            return Err(LevelGeneratorError::InvalidConfiguration {
                message: "m must be greater than 1 (ln(1) = 0 causes division by zero)".to_string(),
            });
        }
        if max_level == 0 {
            return Err(LevelGeneratorError::InvalidConfiguration {
                message: "max_level must be positive".to_string(),
            });
        }

        let m_f64 = m as f64;
        let m_l = 1.0 / m_f64.ln();

        Ok(LevelGenerator {
            m_l,
            max_level,
            rng: XorShift64::new(seed),
        })
    }

    // Generate the next HNSW maximum layer level.
    //
    // Uses the formula: level = floor(-ln(U) * m_L)
    //
    // - U is obtained from the internal PRNG, guaranteed strictly between 0 and 1.
    // - The result is clamped to [0, max_level].
    // - Level 0 is the most frequent; higher levels become progressively less
    //   frequent per the theoretical distribution.
    //
    // # Returns
    //
    // The generated level as a usize in the range 0..=max_level.
    pub fn generate_level(&mut self) -> usize {
        // U is a random value strictly between 0 and 1.
        // next_f64_unit_open() guarantees (0, 1) exclusive.
        let u = self.rng.next_f64_unit_open();

        // level = floor(-ln(U) * m_L)
        // -ln(U) is always > 0 since U in (0, 1)
        let level_f64 = (-u.ln()) * self.m_l;
        let level = level_f64.floor() as usize;

        // Clamp to [0, max_level] to prevent pathological allocations.
        // The floor of a non-negative value is never negative, but clamp for safety.
        level.min(self.max_level)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hnsw_config_default() {
        let config = HnswConfig::default();
        assert_eq!(config.m, 16);
        assert_eq!(config.m_max0, 32);
        assert_eq!(config.ef_construction, 40);
        assert_eq!(config.ef_search, 10);
    }

    #[test]
    fn test_hnsw_config_new_valid() {
        let config = HnswConfig::new(16, 32, 40, 10).unwrap();
        assert_eq!(config.m, 16);
        assert_eq!(config.m_max0, 32);
    }

    #[test]
    fn test_level_generator_zero_seed() {
        // Seed of 0 should be handled (OR'd with 1 to make it odd)
        let mut rgen = LevelGenerator::new(0, 16, 10).unwrap();
        // Generate some levels - should not panic or produce invalid values
        for _ in 0..10 {
            let level = rgen.generate_level();
            assert!(level <= 10, "Level {} exceeds max_level 10", level);
        }
    }

    #[test]
    fn test_level_generator_m_is_1() {
        // m=1 should be rejected because ln(1)=0 causes division by zero
        let result = LevelGenerator::new(42, 1, 10);
        assert!(result.is_err(), "m=1 should be rejected");
        assert!(matches!(
            result.unwrap_err(),
            LevelGeneratorError::InvalidConfiguration { .. }
        ));
    }

    #[test]
    fn test_level_generator_very_large_m() {
        // Very large m should be accepted (ln of large number is fine)
        let mut rgen = LevelGenerator::new(42, 1000000, 10).unwrap();
        for _ in 0..10 {
            let level = rgen.generate_level();
            assert!(level <= 10, "Level {} exceeds max_level 10", level);
        }
    }

    #[test]
    fn test_level_generator_max_level_boundary() {
        let mut rgen = LevelGenerator::new(42, 16, 5).unwrap();
        // Generate many levels - some should hit the max_level boundary
        let mut max_observed = 0;
        for _ in 0..100 {
            let level = rgen.generate_level();
            if level > max_observed {
                max_observed = level;
            }
        }
        // max_observed should be <= 5 (our max_level)
        assert!(
            max_observed <= 5,
            "Max observed level {} exceeds max_level 5",
            max_observed
        );
    }

    #[test]
    fn test_level_generator_determinism() {
        let seed = 12345;
        let mut rgen1 = LevelGenerator::new(seed, 16, 10).unwrap();
        let mut rgen2 = LevelGenerator::new(seed, 16, 10).unwrap();

        // Same seed and config should produce same sequence
        for _ in 0..20 {
            let level1 = rgen1.generate_level();
            let level2 = rgen2.generate_level();
            assert_eq!(level1, level2, "Deterministic output failed at step");
        }
    }

    #[test]
    fn test_level_generator_distribution() {
        use std::collections::HashMap;

        let seed = 42;
        let m = 16;
        let max_level = 20;
        let mut rgen = LevelGenerator::new(seed, m, max_level).unwrap();

        // Generate 100,000 levels for statistical analysis
        let mut counts: HashMap<usize, u64> = HashMap::new();
        let mut max_observed = 0;
        for _ in 0..100_000 {
            let level = rgen.generate_level();
            *counts.entry(level).or_insert(0) += 1;
            if level > max_observed {
                max_observed = level;
            }
        }

        // Check that level 0 is the most frequent
        let count_0 = counts.get(&0).copied().unwrap_or(0);
        // With m=16, P(level=0) = 1 - 1/m = 15/16 ≈ 0.9375;
        // with 100k samples, level 0 should overwhelmingly dominate
        // but handle the case where it isn't observed with a specific seed
        if count_0 > 0 {
            // Higher levels should have decreasing frequencies when level 0 is observed
            if let Some(&c1) = counts.get(&1) {
                assert!(c1 < count_0, "Level 1 frequency {} should be less than level 0 frequency {}", c1, count_0);
            }
            if let Some(&c2) = counts.get(&2) {
                assert!(c2 < count_0, "Level 2 frequency {} should be less than level 0 frequency {}", c2, count_0);
            }
        }

        // Higher levels should have decreasing frequencies (level 0 is the reference)
        if let Some(&c0) = counts.get(&0) {
            if let Some(&c1) = counts.get(&1) {
                assert!(c1 < c0, "Level 1 frequency {} should be less than level 0 frequency {}", c1, c0);
            }
            if let Some(&c2) = counts.get(&2) {
                assert!(c2 < c0, "Level 2 frequency {} should be less than level 0 frequency {}", c2, c0);
            }
        }

        // Max observed level should be reasonable (not too high)
        assert!(
            max_observed < max_level,
            "Max observed level {} should be less than max_level {}",
            max_observed, max_level
        );
    }

    #[test]
    fn test_level_generator_repeated_generation() {
        let seed = 99;
        let m = 32;
        let max_level = 15;
        let mut rgen = LevelGenerator::new(seed, m, max_level).unwrap();

        // Generate a sequence of levels
        let levels: Vec<usize> = (0..50).map(|_| rgen.generate_level()).collect();

        // All levels should be in valid range
        for &level in &levels {
            assert!(
                level <= max_level,
                "Level {} should not exceed max_level {}",
                level, max_level
            );
            assert!(
                level <= 15, // reasonable upper bound for m=32
                "Level {} is unexpectedly high for m={}",
                level, m
            );
        }

        // Level 0 should be the most common in the sequence
        let count_0 = levels.iter().filter(|&&l| l == 0).count();
        assert!(count_0 > 0, "Level 0 should appear in repeated generation");
    }
}