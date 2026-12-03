use crate::hnsw::HnswIndex;
use crate::hnsw::HnswNode;
use crate::hnsw::error::HnswError;
/// Neighbor-related operations and distance-based neighbor handling.
use crate::vector::Vector;
use std::cmp::Ordering;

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

/// Select a diverse subset of candidate nodes using the HNSW neighbor selection heuristic.
///
/// The algorithm:
/// 1. Validates each candidate node exists and has compatible vector dimensions.
/// 2. Calculates the Euclidean distance from the query vector to each candidate.
/// 3. Sorts candidates by ascending distance, breaking ties by ascending node ID.
/// 4. Applies a diversity heuristic: processing from nearest to farthest,
///    a candidate is accepted only if no already-selected neighbor is closer
///    to it than the query vector is to it (i.e., `distance(c, s) >= distance(query, c)`).
/// 5. Stops when the maximum neighbor count is reached.
///
/// # Errors
///
/// - `HnswError::MissingNode` if any candidate ID does not exist in the index.
/// - `HnswError::InvalidConfiguration` if any candidate has a dimension mismatch
///   with the query vector.
pub fn select_neighbors_heuristic(
    index: &HnswIndex,
    query: &Vector,
    candidates: &[u64],
    max_count: usize,
) -> Result<Vec<u64>, HnswError> {
    // Edge case: empty candidate list
    if candidates.is_empty() {
        return Ok(vec![]);
    }

    // Edge case: zero max count
    if max_count == 0 {
        return Ok(vec![]);
    }

    // Validate all candidates exist and compute their distances to the query
    let mut candidate_dists: Vec<(u64, f32)> = Vec::with_capacity(candidates.len());
    let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();

    for &cand_id in candidates {
        // Validate candidate node exists
        let node = index.get_node(cand_id)?;

        // Validate compatible vector dimensions
        let query_dim = query.dimension();
        let node_dim = node.vector.dimension();
        if query_dim != node_dim {
            return Err(HnswError::InvalidConfiguration {
                message: format!(
                    "Query dimension {} does not match candidate {} dimension {}",
                    query_dim, cand_id, node_dim
                ),
            });
        }

        // Calculate distance from query to candidate
        let dist = query.euclidean_distance(&node.vector).map_err(|e| {
            HnswError::InvalidConfiguration {
                message: format!("Distance error: {}", e),
            }
        })?;

        // Skip duplicate candidate IDs
        if seen.contains(&cand_id) {
            continue;
        }
        seen.insert(cand_id);

        candidate_dists.push((cand_id, dist));
    }

    // Sort by ascending distance, breaking ties by ascending node ID
    candidate_dists.sort_by(|a, b| match a.1.partial_cmp(&b.1) {
        Some(Ordering::Less) => Ordering::Less,
        Some(Ordering::Greater) => Ordering::Greater,
        Some(Ordering::Equal) => a.0.cmp(&b.0),
        None => Ordering::Equal,
    });

    // Apply the diversity heuristic
    let mut selected: Vec<u64> = Vec::with_capacity(max_count);

    for &(cand_id, cand_dist) in &candidate_dists {
        // Stop if we have enough neighbors
        if selected.len() >= max_count {
            break;
        }

        // Check diversity: candidate must not be closer to any already-selected
        // neighbor than the query is to the candidate
        // i.e., reject if distance(c, s) < distance(query, c)
        let mut accepted = true;
        for &selected_id in &selected {
            // Get the selected node
            let selected_node = index.get_node(selected_id)?;

            // Get the candidate node to compute distance(c, s)
            let candidate_node = index.get_node(cand_id)?;

            // Calculate distance between candidate and selected neighbor: distance(c, s)
            let c_s_dist = candidate_node
                .vector
                .euclidean_distance(&selected_node.vector)
                .map_err(|e| HnswError::InvalidConfiguration {
                    message: format!("Distance error: {}", e),
                })?;

            // Reject if any selected neighbor is closer to c than query is to c
            if c_s_dist < cand_dist {
                accepted = false;
                break;
            }
        }

        if accepted {
            selected.push(cand_id);
        }
    }

    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::config::HnswConfig;
    use crate::vector::Vector;

    const TOLERANCE: f32 = 1e-10;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < TOLERANCE
    }

    #[test]
    fn test_select_neighbors_heuristic_empty_candidates() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[];
        let result = select_neighbors_heuristic(&index, &query, candidates, 5).unwrap();
        assert_eq!(result, vec![]);
    }

    #[test]
    fn test_select_neighbors_heuristic_single_candidate() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1];
        let result = select_neighbors_heuristic(&index, &query, candidates, 5).unwrap();
        assert_eq!(result, vec![1]);
    }

    #[test]
    fn test_select_neighbors_heuristic_zero_max_count() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1];
        let result = select_neighbors_heuristic(&index, &query, candidates, 0).unwrap();
        assert_eq!(result, vec![]);
    }

    #[test]
    fn test_select_neighbors_heuristic_max_count_limits() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1, 2, 3];
        let result = select_neighbors_heuristic(&index, &query, candidates, 2).unwrap();
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_select_neighbors_heuristic_nearest_first() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        // Candidates at distances 1, 2, 3 from query, all diverse enough to be accepted
        // Node 1 at (1, 0) - distance 1 from query
        // Node 2 at (0, 2) - distance 2 from query, pairwise with node 1: sqrt(5) > 2
        // Node 3 at (-2, 0) - distance 3 from query, pairwise with node 1: 3, pairwise with node 2: sqrt(8) > 3
        index
            .add_node(HnswNode::new(1, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![0.0, 2.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![-2.0, 0.0], 0).unwrap())
            .unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1, 2, 3];
        // Sorted by distance: 1 (dist 1), 2 (dist 2), 3 (dist 3)
        // Diversity check: all pairwise distances > respective cand_dists, so all accepted
        let result = select_neighbors_heuristic(&index, &query, candidates, 5).unwrap();
        assert_eq!(result, vec![1, 2, 3]);
    }

    #[test]
    fn test_select_neighbors_heuristic_equal_distances_node_id_tiebreak() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        // All three candidates at same distance from query (distance 1)
        // Node 1 at (1, 0), Node 2 at (0, 1), Node 3 at (-1, 0) -- all distance 1 from query at (0,0)
        index
            .add_node(HnswNode::new(1, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![-1.0, 0.0], 0).unwrap())
            .unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1, 2, 3];
        // All have distance 1 from query. Sorted by ascending distance (all 1), then by ascending node ID: 1, 2, 3
        let result = select_neighbors_heuristic(&index, &query, candidates, 3).unwrap();
        // Diversity check: distance between any two candidates is sqrt(2) > 1, so all should be accepted
        assert_eq!(result, vec![1, 2, 3]);
    }

    #[test]
    fn test_select_neighbors_heuristic_duplicate_candidates() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1, 1];
        let result = select_neighbors_heuristic(&index, &query, candidates, 5).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result, vec![1]);
    }

    #[test]
    fn test_select_neighbors_heuristic_missing_candidate_returns_error() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[999];
        let result = select_neighbors_heuristic(&index, &query, candidates, 5);
        assert!(result.is_err());
    }

    #[test]
    fn test_select_neighbors_heuristic_dimension_mismatch_returns_error() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        let query_2d = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let query_3d = Vector::new(1, vec![0.0, 0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1];
        let result = select_neighbors_heuristic(&index, &query_3d, candidates, 5);
        assert!(result.is_err());
        let result = select_neighbors_heuristic(&index, &query_2d, candidates, 5);
        assert!(result.is_ok());
    }

    #[test]
    fn test_select_neighbors_heuristic_deterministic_across_runs() {
        let mut index = HnswIndex::new(HnswConfig::default()).unwrap();
        index
            .add_node(HnswNode::new(1, vec![0.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(2, vec![1.0, 0.0], 0).unwrap())
            .unwrap();
        index
            .add_node(HnswNode::new(3, vec![0.0, 1.0], 0).unwrap())
            .unwrap();
        let query = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let candidates: &[u64] = &[1, 2, 3];
        let result1 = select_neighbors_heuristic(&index, &query, candidates, 5).unwrap();
        let result2 = select_neighbors_heuristic(&index, &query, candidates, 5).unwrap();
        assert_eq!(result1, result2);
    }
}
