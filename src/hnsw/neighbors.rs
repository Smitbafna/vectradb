/// Neighbor-related operations and distance-based neighbor handling.
use crate::vector::Vector;
use crate::hnsw::error::HnswError;
use crate::hnsw::HnswNode;

/// Operations for managing neighbors in the HNSW graph.
impl HnswNode {
    /// Add a neighbor at a specific layer using the HNSW configuration capacities.
    ///
    /// Returns `true` if the neighbor was added, `false` if at capacity,
    /// or an `HnswError` if validation fails.
    pub fn add_neighbor_with_config(
        &mut self,
        layer: usize,
        neighbor_id: u64,
        config: &crate::hnsw::config::HnswConfig,
    ) -> Result<bool, HnswError> {
        let m_max0 = config.m_max0;
        let m = config.m;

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
}