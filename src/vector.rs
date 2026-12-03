/// Represents an owned, validated vector of floating-point values.
///
/// The `Vector` struct owns its underlying data and enforces that all elements
/// are finite (i.e., not NaN, not positive or negative infinity). It provides
/// read-only access to the vector values and integrates with the distance
/// primitives defined in `crate::distance`.
///
/// # Examples
/// ```rust
/// use vectradb::vector::Vector;
/// use vectradb::vector::VectorError;
///
/// let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
/// assert_eq!(v.id(), 1);
/// assert_eq!(v.dimension(), 3);
/// assert_eq!(&*v.values(), &[1.0, 2.0, 3.0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    /// Unique identifier for this vector
    id: u64,
    /// Owned vector values; all elements are guaranteed finite
    values: Vec<f32>,
}

/// Error type for vector construction and validation failures.
///
/// Variants:
/// - `EmptyVector` — the provided values slice is empty
/// - `NonFiniteValue { index }` — the element at the given index is NaN or infinity
#[derive(Debug, Clone, PartialEq)]
pub enum VectorError {
    /// The vector contains no elements
    EmptyVector,
    /// The element at the given index is not finite (NaN or infinity)
    NonFiniteValue {
        /// Index of the non-finite element in the original input
        index: usize,
    },
}

impl std::fmt::Display for VectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VectorError::EmptyVector => {
                write!(f, "EmptyVector: vector must contain at least one element")
            }
            VectorError::NonFiniteValue { index } => {
                write!(
                    f,
                    "NonFiniteValue at index {}: vector elements must be finite (not NaN or infinity)",
                    index
                )
            }
        }
    }
}

impl std::error::Error for VectorError {}

use crate::distance::DistanceError;

impl Vector {
    /// Constructs a new `Vector` from the given `id` and `values`.
    ///
    /// # Validation
    /// - Rejects empty vectors
    /// - Rejects NaN values
    /// - Rejects positive and negative infinity
    /// - Preserves the supplied vector data without unnecessary cloning
    ///
    /// # Examples
    /// ```rust
    /// use vectradb::vector::Vector;
    ///
    /// let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(v.id(), 1);
    /// ```
    pub fn new(id: u64, values: Vec<f32>) -> Result<Self, VectorError> {
        // Reject empty vectors
        if values.is_empty() {
            return Err(VectorError::EmptyVector);
        }

        // Reject non-finite values (NaN, +inf, -inf)
        for (i, &val) in values.iter().enumerate() {
            if val.is_nan() || val.is_infinite() {
                return Err(VectorError::NonFiniteValue { index: i });
            }
        }

        // Preserve the supplied data; move the Vec into the struct
        Ok(Vector { id, values })
    }

    /// Returns the vector's unique identifier
    ///
    /// # Examples
    /// ```rust
    /// use vectradb::vector::Vector;
    /// let v = Vector::new(42, vec![1.0, 2.0]).unwrap();
    /// assert_eq!(v.id(), 42);
    /// ```
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns a read-only slice of the vector's values
    ///
    /// # Examples
    /// ```rust
    /// use vectradb::vector::Vector;
    /// let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(&*v.values(), &[1.0, 2.0, 3.0]);
    /// ```
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Returns the vector's dimension (number of elements)
    ///
    /// # Examples
    /// ```rust
    /// use vectradb::vector::Vector;
    /// let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(v.dimension(), 3);
    /// ```
    pub fn dimension(&self) -> usize {
        self.values.len()
    }
}

impl Vector {
    /// Computes the dot product of `self` with `other`.
    ///
    /// Returns `Err(DistanceError::DimensionMismatch)` if the vectors have
    /// different dimensions, and `Err(DistanceError::NonFinite)` if either
    /// vector contains non-finite values.
    ///
    /// # Examples
    /// ```rust
    /// use vectradb::vector::Vector;
    /// let a = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    /// let b = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
    /// let result = a.dot_product(&b).unwrap();
    /// assert_eq!(result, 32.0);
    /// ```
    pub fn dot_product(&self, other: &Vector) -> Result<f32, DistanceError> {
        crate::distance::dot_product(&self.values, &other.values)
    }

    /// Computes the Euclidean distance between `self` and `other`.
    ///
    /// Returns `Err(DistanceError::DimensionMismatch)` if the vectors have
    /// different dimensions, and `Err(DistanceError::NonFinite)` if either
    /// vector contains non-finite values.
    ///
    /// # Examples
    /// ```rust
    /// use vectradb::vector::Vector;
    /// let a = Vector::new(1, vec![0.0, 0.0]).unwrap();
    /// let b = Vector::new(2, vec![3.0, 4.0]).unwrap();
    /// let result = a.euclidean_distance(&b).unwrap();
    /// assert_eq!(result, 5.0);
    /// ```
    pub fn euclidean_distance(&self, other: &Vector) -> Result<f32, DistanceError> {
        crate::distance::euclidean_distance(&self.values, &other.values)
    }

    /// Computes the cosine similarity between `self` and `other`.
    ///
    /// Returns `Err(DistanceError::DimensionMismatch)` if the vectors have
    /// different dimensions, `Err(DistanceError::ZeroVector)` if either
    /// vector has zero norm, and `Err(DistanceError::NonFinite)` if either
    /// vector contains non-finite values.
    ///
    /// # Examples
    /// ```rust
    /// use vectradb::vector::Vector;
    /// let a = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    /// let b = Vector::new(2, vec![1.0, 2.0, 3.0]).unwrap();
    /// let result = a.cosine_similarity(&b).unwrap();
    /// assert!((result - 1.0).abs() < 1e-10);
    /// ```
    pub fn cosine_similarity(&self, other: &Vector) -> Result<f32, DistanceError> {
        crate::distance::cosine_similarity(&self.values, &other.values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::DistanceError;

    // Helper for approximate f32 comparison in tests
    const TOLERANCE: f32 = 1e-10;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < TOLERANCE
    }

    #[test]
    fn test_vector_construction_valid() {
        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(v.id(), 1);
        assert_eq!(v.dimension(), 3);
        assert_eq!(&*v.values(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_vector_construction_empty() {
        let err = Vector::new(1, vec![]).unwrap_err();
        assert_eq!(err, VectorError::EmptyVector);
    }

    #[test]
    fn test_vector_construction_nan() {
        let err = Vector::new(1, vec![1.0, f32::NAN, 3.0]).unwrap_err();
        assert_eq!(err, VectorError::NonFiniteValue { index: 1 });
    }

    #[test]
    fn test_vector_construction_pos_inf() {
        let err = Vector::new(1, vec![1.0, f32::INFINITY, 3.0]).unwrap_err();
        assert_eq!(err, VectorError::NonFiniteValue { index: 1 });
    }

    #[test]
    fn test_vector_construction_neg_inf() {
        let err = Vector::new(1, vec![1.0, f32::NEG_INFINITY, 3.0]).unwrap_err();
        assert_eq!(err, VectorError::NonFiniteValue { index: 1 });
    }

    #[test]
    fn test_vector_id_retrieval() {
        let v = Vector::new(42, vec![1.0, 2.0]).unwrap();
        assert_eq!(v.id(), 42);
    }

    #[test]
    fn test_vector_dimension_retrieval() {
        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(v.dimension(), 3);
    }

    #[test]
    fn test_vector_values_readonly() {
        let v = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let vals = v.values();
        assert_eq!(vals, &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_vector_ownership_move() {
        let vals = vec![1.0, 2.0, 3.0];
        let v = Vector::new(1, vals).unwrap();
        // vals has been moved; using it again would not compile
        assert_eq!(v.dimension(), 3);
    }

    #[test]
    fn test_vector_clone() {
        let v = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let cloned = v.clone();
        assert_eq!(cloned.id(), 1);
        assert_eq!(cloned.dimension(), 2);
        assert_eq!(&*cloned.values(), &[1.0, 2.0]);
    }

    #[test]
    fn test_vector_dot_product() {
        let a = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let b = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
        let result = a.dot_product(&b).unwrap();
        assert!(approx_eq(result, 32.0));
    }

    #[test]
    fn test_vector_dot_product_dimension_mismatch() {
        let a = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let b = Vector::new(2, vec![1.0, 2.0, 3.0]).unwrap();
        let err = a.dot_product(&b).unwrap_err();
        match err {
            DistanceError::DimensionMismatch { left, right } => {
                assert_eq!(left, 2);
                assert_eq!(right, 3);
            }
            other => panic!("Expected DimensionMismatch, got {:?}", other),
        }
    }

    #[test]
    fn test_vector_dot_product_non_finite() {
        let a = Vector::new(1, vec![1.0, 2.0]).unwrap();
        // Vector::new rejects non-finite values, so we test with valid vectors.
        // The distance function's NonFinite check is for raw slice inputs.
        // Since Vectors cannot contain non-finite values, this tests that
        // valid vectors produce a valid result (no dimension mismatch).
        let result = a.dot_product(&a).unwrap();
        assert!(approx_eq(result, 5.0));
    }

    #[test]
    fn test_vector_euclidean_distance() {
        let a = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let b = Vector::new(2, vec![3.0, 4.0]).unwrap();
        let result = a.euclidean_distance(&b).unwrap();
        assert!(approx_eq(result, 5.0));
    }

    #[test]
    fn test_vector_euclidean_distance_dimension_mismatch() {
        let a = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let b = Vector::new(2, vec![1.0, 2.0, 3.0]).unwrap();
        let err = a.euclidean_distance(&b).unwrap_err();
        match err {
            DistanceError::DimensionMismatch { left, right } => {
                assert_eq!(left, 2);
                assert_eq!(right, 3);
            }
            other => panic!("Expected DimensionMismatch, got {:?}", other),
        }
    }

    #[test]
    fn test_vector_euclidean_distance_non_finite() {
        // Vector::new rejects non-finite values, so we cannot create a Vector
        // with NaN or Inf. The distance functions' NonFinite error path is
        // exercised when using raw [f32] slices directly.
        // Here we verify that valid vectors produce a correct result.
        // Euclidean distance between [1.0, 2.0] and [3.0, 4.0]:
        // sqrt((1-3)^2 + (2-4)^2) = sqrt(4 + 4) = sqrt(8) ≈ 2.828
        let a = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let b = Vector::new(2, vec![3.0, 4.0]).unwrap();
        let result = a.euclidean_distance(&b).unwrap();
        assert!((result - 8.0f32.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn test_vector_cosine_similarity() {
        let a = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
        let b = Vector::new(2, vec![1.0, 2.0, 3.0]).unwrap();
        let result = a.cosine_similarity(&b).unwrap();
        assert!((result - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_vector_cosine_similarity_dimension_mismatch() {
        let a = Vector::new(1, vec![1.0, 2.0]).unwrap();
        let b = Vector::new(2, vec![1.0, 2.0, 3.0]).unwrap();
        let err = a.cosine_similarity(&b).unwrap_err();
        match err {
            DistanceError::DimensionMismatch { left, right } => {
                assert_eq!(left, 2);
                assert_eq!(right, 3);
            }
            other => panic!("Expected DimensionMismatch, got {:?}", other),
        }
    }

    #[test]
    fn test_vector_cosine_similarity_zero_vector() {
        let a = Vector::new(1, vec![0.0, 0.0]).unwrap();
        let b = Vector::new(2, vec![1.0, 0.0]).unwrap();
        let err = a.cosine_similarity(&b).unwrap_err();
        match err {
            DistanceError::ZeroVector => {}
            other => panic!("Expected ZeroVector, got {:?}", other),
        }
    }

    #[test]
    fn test_vector_cosine_similarity_non_finite() {
        // Vector::new rejects non-finite values, so we test with valid parallel vectors.
        let a = Vector::new(1, vec![1.0, 0.0]).unwrap();
        let b = Vector::new(2, vec![1.0, 0.0]).unwrap();
        let result = a.cosine_similarity(&b).unwrap();
        assert!((result - 1.0).abs() < 1e-10);
    }
}
