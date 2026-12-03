/// HNSW node representation.
///
/// A node exists at every layer from 0 through its maximum assigned layer.
/// Neighbor references identify existing nodes via vector IDs.
#[derive(Debug, Clone)]
pub struct HnswNode {
    /// Stable vector ID.
    pub id: u64,
    /// The associated vector values.
    pub vector: crate::vector::Vector,
    /// Maximum assigned layer (inclusive). Node exists at layers 0..=max_layer.
    pub max_layer: usize,
    /// Per-layer adjacency lists. Index 0..=max_layer contains neighbor IDs.
    /// Layer 0 has capacity m_max0, upper layers capacity m.
    pub neighbors: std::collections::HashMap<usize, std::collections::HashSet<u64>>,
}

impl HnswNode {
    /// Create a new HNSW node.
    ///
    /// # Errors
    ///
    /// Returns an error if the vector is empty (validated by Vector::new).
    pub fn new(
        id: u64,
        values: Vec<f32>,
        max_layer: usize,
    ) -> Result<Self, crate::hnsw::error::HnswError> {
        let vector = match crate::vector::Vector::new(id, values) {
            Ok(v) => v,
            Err(e) => {
                return Err(crate::hnsw::error::HnswError::InvalidConfiguration {
                    message: format!("Vector error: {}", e),
                });
            }
        };
        let neighbors: std::collections::HashMap<usize, std::collections::HashSet<u64>> = (0
            ..=max_layer)
            .map(|layer| (layer, std::collections::HashSet::new()))
            .collect();
        Ok(HnswNode {
            id,
            vector,
            max_layer,
            neighbors,
        })
    }

    /// Get neighbors at a specific layer.
    pub fn get_neighbors(&self, layer: usize) -> Option<&std::collections::HashSet<u64>> {
        self.neighbors.get(&layer)
    }

    /// Get the number of neighbors at a specific layer.
    pub fn neighbor_count_at_layer(&self, layer: usize) -> usize {
        self.neighbors.get(&layer).map_or(0, |set| set.len())
    }

    /// Check if a neighbor exists at a specific layer.
    pub fn has_neighbor(&self, layer: usize, neighbor_id: u64) -> bool {
        self.neighbors
            .get(&layer)
            .map_or(false, |set| set.contains(&neighbor_id))
    }

    /// Add a neighbor at a specific layer (if within capacity and not already present).
    ///
    /// Returns true if added, false if at capacity or already present.
    /// Capacities are provided by the HNSW config: m_max0 for layer 0, m for upper layers.
    pub fn add_neighbor(
        &mut self,
        layer: usize,
        neighbor_id: u64,
        m_max0: usize,
        m: usize,
    ) -> Result<bool, crate::hnsw::error::HnswError> {
        // Validate layer
        if layer > self.max_layer {
            return Err(crate::hnsw::error::HnswError::InvalidLayer {
                layer,
                max_layer: self.max_layer,
            });
        }

        // Check for self-reference
        if neighbor_id == self.id {
            return Err(crate::hnsw::error::HnswError::SelfReference { node_id: self.id });
        }

        // Check for duplicate
        if self.neighbors[&layer].contains(&neighbor_id) {
            return Err(crate::hnsw::error::HnswError::DuplicateNeighbor {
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
