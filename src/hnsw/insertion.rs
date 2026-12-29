use crate::hnsw::config::HnswConfig;
use crate::hnsw::error::HnswError;
use crate::hnsw::graph::HnswIndex;
use crate::hnsw::graph::greedy_descent;
use crate::hnsw::graph::search_layer;
use crate::hnsw::level::LevelGenerator;
use crate::hnsw::neighbors::select_neighbors_heuristic;
use crate::hnsw::node::HnswNode;
/// Insertion-related operations for the HNSW index.
use crate::vector::Vector;

impl HnswIndex {
    pub fn insert(&mut self, vector: Vector) -> Result<(), HnswError> {
        let vector_id = vector.id();
        let vector_dim = vector.dimension();

        // --- A. Initial validation: dimension check before graph mutation ---
        if let Some(ref existing_dim) = self.dimension() {
            if vector_dim != *existing_dim {
                return Err(HnswError::InvalidConfiguration {
                    message: format!(
                        "Vector dimension {} does not match index dimension {}",
                        vector_dim, existing_dim
                    ),
                });
            }
        }

        // --- B. Generate the new node's level ---
        // Clone the persistent level generator before mutation; do not commit yet.
        let mut gen_clone = self.level_generator().clone();
        let new_node_level = gen_clone.generate_level();

        // --- C. Create the new node ---
        let mut new_node = match HnswNode::new(vector_id, vector.values().to_vec(), new_node_level)
        {
            Ok(n) => n,
            Err(e) => return Err(e),
        };

        // --- D. Handle empty index (first node insertion) ---
        if self.is_empty() {
            self.set_entry_point(vector_id);
            self.set_max_layer(new_node_level);
            self.set_dimension(Some(vector_dim));
            self.add_node(new_node)?;
            self.set_level_generator(gen_clone);
            return Ok(());
        }

        // --- E. Non-empty insertion ---
        // Greedy descent from the current entry point through layers above the new node's level.
        let entry_point = self.entry_point().unwrap_or(vector_id);
        let mut current_id = greedy_descent(self, &vector, entry_point, new_node_level)?;

        // --- F. Layer candidate search and connection ---
        // Descend from the new node's level (capped at current max layer) down to layer 0.
        let max_layer = self.max_layer();
        let start_layer = new_node_level.min(max_layer);

        for layer in (0..=start_layer).rev() {
            // Use the previous layer's search result as the next layer's entry point.
            let ef = self.config().ef_construction;
            let query = Vector::new(vector_id, vector.values().to_vec()).unwrap();
            let candidates = search_layer(&self, &query, current_id, layer, ef)?;

            // Extract candidate node IDs from search results for the heuristic.
            let candidate_ids: Vec<u64> = candidates.iter().map(|c| c.vector_id).collect();

            // Select neighbors using the diversity heuristic.
            let m = self.config().m;
            let m_max0 = self.config().m_max0;
            let neighbor_count = if layer == 0 { m_max0 } else { m };
            let selected =
                select_neighbors_heuristic(&self, &query, &candidate_ids, neighbor_count)?;

            // Connect the new node bidirectionally to selected neighbors.
            // Layer 0 respects m_max0; upper layers respect m.
            let neighbor_ids: Vec<u64> = selected.iter().copied().collect();
            for &neighbor_id in &neighbor_ids {
                let _ = new_node.add_neighbor(layer, neighbor_id, m_max0, m);
            }

            // For the next (lower) layer, use the first selected neighbor as the entry point
            // if we haven't reached layer 0 yet, or keep current_id if at layer 0.
            if layer > 0 {
                current_id = selected.first().copied().unwrap_or(vector_id);
            }
        }

        // --- G. Update metadata if the new node's level exceeds the old maximum ---
        let old_max_layer = max_layer;
        if new_node_level > old_max_layer {
            self.set_entry_point(vector_id);
            self.set_max_layer(new_node_level);
        }

        // --- G. Update metadata if the new node's level exceeds the old maximum ---
        let old_max_layer = max_layer;
        if new_node_level > old_max_layer {
            self.set_entry_point(vector_id);
            self.set_max_layer(new_node_level);
        }

        // --- I. Ensure the entry point is connected to the new node at layer 0 ---
        // This maintains the HNSW invariant that the entry point can discover all nodes.
        // This is needed because the non-empty insertion path only connects the new node
        // to selected neighbors, but not necessarily back to the entry point.
        if let Some(entry_point_id) = self.entry_point() {
            if entry_point_id != vector_id {
                let m = self.config().m;
                let m_max0 = self.config().m_max0;
                if let Some(entry_node) = self.get_node_mut(entry_point_id) {
                    let _ = entry_node.add_neighbor(0, vector_id, m_max0, m);
                }
            }
        }

        // --- J. Add the new node to the index ---
        // The non-empty insertion path establishes connections through the layer loop,
        // but must also register the new node in the index's node storage.
        // Use add_node (pub(crate)) which handles entry-point connection, dimension,
        // and node storage consistently.
        self.add_node(new_node)?;

        // --- H. Commit the cloned level generator ---
        self.set_level_generator(gen_clone);

        Ok(())
    }
}
