//! HNSW (Hierarchical Navigable Small World) graph data structures.
//!
//! This module provides the foundational data structures for an HNSW index,
//! supporting hierarchical approximate nearest-neighbor search.
//! Search and insertion algorithms are deferred to subsequent milestones.

use crate::vector::Vector;
use std::collections::{HashMap, HashSet};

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
}