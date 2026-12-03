/// Error types for collection operations.
#[derive(Debug, Clone, PartialEq)]
pub enum CollectionError {
    /// The provided collection name is empty or contains only whitespace.
    InvalidCollectionName {
        /// The invalid name that was provided.
        name: String,
    },
    /// The provided dimension is invalid (not positive).
    InvalidDimension {
        /// The provided dimension value.
        provided: usize,
        /// Reason for rejection.
        reason: String,
    },
    /// A collection with this name already exists.
    DuplicateCollectionName {
        /// The name that already exists.
        name: String,
    },
    /// A requested collection was not found.
    CollectionNotFound {
        /// The name of the collection that was not found.
        name: String,
    },
    /// The vector's dimension does not match the collection's dimension.
    VectorDimensionMismatch {
        /// The collection's expected dimension.
        expected: usize,
        /// The vector's actual dimension.
        actual: usize,
    },
    /// A vector with this ID already exists in the collection.
    DuplicateVectorId {
        /// The vector ID that already exists.
        id: u64,
    },
    /// An underlying HNSW index failure.
    HnswFailure {
        /// The underlying HNSW error source.
        source: crate::hnsw::HnswError,
        /// Human-readable description.
        message: String,
    },
    /// An underlying storage failure.
    StorageFailure {
        /// Human-readable description of the failure.
        message: String,
    },
}

impl std::fmt::Display for CollectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CollectionError::InvalidCollectionName { name } => {
                write!(
                    f,
                    "InvalidCollectionName: collection name must be non-empty, got: '{}'",
                    name
                )
            }
            CollectionError::InvalidDimension { provided, reason } => {
                write!(
                    f,
                    "InvalidDimension: provided dimension {} is {}",
                    provided, reason
                )
            }
            CollectionError::DuplicateCollectionName { name } => {
                write!(
                    f,
                    "DuplicateCollectionName: a collection named '{}' already exists",
                    name
                )
            }
            CollectionError::CollectionNotFound { name } => {
                write!(
                    f,
                    "CollectionNotFound: no collection named '{}' exists",
                    name
                )
            }
            CollectionError::VectorDimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "VectorDimensionMismatch: collection expects dimension {}, vector has dimension {}",
                    expected, actual
                )
            }
            CollectionError::DuplicateVectorId { id } => {
                write!(
                    f,
                    "DuplicateVectorId: a vector with ID {} already exists in this collection",
                    id
                )
            }
            CollectionError::HnswFailure { message, .. } => {
                write!(f, "HnswFailure: {}", message)
            }
            CollectionError::StorageFailure { message } => {
                write!(f, "StorageFailure: {}", message)
            }
        }
    }
}

impl std::error::Error for CollectionError {}
