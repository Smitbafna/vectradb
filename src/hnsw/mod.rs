pub use crate::hnsw::config::HnswConfig;
pub use crate::hnsw::error::HnswError;
pub use crate::hnsw::graph::HnswIndex;
pub use crate::hnsw::graph::greedy_descent;
pub use crate::hnsw::level::XorShift64;
pub use crate::hnsw::level::{LevelGenerator, LevelGeneratorError};
/// HNSW (Hierarchical Navigable Small World) graph data structures.
///
/// This module provides the foundational data structures for an HNSW index,
/// supporting hierarchical approximate nearest-neighbor search.
///
/// # Public API
///
/// - `HnswError` - Error type for HNSW operations
/// - `HnswConfig` - Configuration for HNSW index
/// - `HnswNode` - Node representation in the HNSW graph
/// - `HnswIndex` - The HNSW index structure
/// - `greedy_descent` - Greedy descent traversal algorithm
/// - `LevelGenerator` - Deterministic level generation
/// - `LevelGeneratorError` - Error type for level generator
/// - `XorShift64` - Pseudorandom number generator
pub use crate::hnsw::node::HnswNode;

mod config;
mod error;
pub mod graph;
mod insertion;
mod level;
mod neighbors;
mod node;
#[cfg(test)]
pub mod tests;
