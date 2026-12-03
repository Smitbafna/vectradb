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
                write!(
                    f,
                    "InvalidLayer: layer {} out of range (max {})",
                    layer, max_layer
                )
            }
            HnswError::SelfReference { node_id } => {
                write!(f, "SelfReference: node {} references itself", node_id)
            }
            HnswError::DuplicateNeighbor {
                node_id,
                neighbor_id,
            } => {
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
