/// Error type for distance computation failures.
#[derive(Debug, PartialEq)]
pub enum DistanceError {
    /// The input vectors have different lengths.
    DimensionMismatch {
        left: usize,
        right: usize,
    },
    /// A zero-norm vector was encountered (typically in cosine similarity).
    ZeroVector,
    /// Input contained a non-finite floating-point value (NaN or Inf).
    NonFinite,
}

impl std::fmt::Display for DistanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DistanceError::DimensionMismatch { left, right } => {
                write!(f, "DimensionMismatch: left has {} dimensions, right has {}", left, right)
            }
            DistanceError::ZeroVector => write!(f, "ZeroVector: input vector has zero norm"),
            DistanceError::NonFinite => write!(f, "NonFinite: input contained NaN or infinity"),
        }
    }
}

impl std::error::Error for DistanceError {}

/// Compute the dot product of two vectors.
///
/// The dot product is defined as Σ(aᵢ · bᵢ) for i = 0 .. n-1.
/// Intermediate calculations are accumulated in f64 to reduce numerical error.
///
/// # Errors
///
/// - `DimensionMismatch` if `a` and `b` have different lengths.
/// - `NonFinite` if any element of `a` or `b` is NaN or infinity.
///
/// # Examples
///
/// ```
/// use vectradb::distance::dot_product;
/// assert_eq!(dot_product(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
/// ```
pub fn dot_product(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    if a.len() != b.len() {
        return Err(DistanceError::DimensionMismatch {
            left: a.len(),
            right: b.len(),
        });
    }

    // Check for non-finite values
    for &x in a.iter() {
        if x.is_nan() || x.is_infinite() {
            return Err(DistanceError::NonFinite);
        }
    }
    for &x in b.iter() {
        if x.is_nan() || x.is_infinite() {
            return Err(DistanceError::NonFinite);
        }
    }

    let mut sum: f64 = 0.0;
    for i in 0..a.len() {
        sum += (a[i] as f64) * (b[i] as f64);
    }

    Ok(sum as f32)
}

/// Compute the Euclidean distance between two vectors.
///
/// The Euclidean distance is defined as √Σ((aᵢ - bᵢ)²) for i = 0 .. n-1.
/// Intermediate squared differences are accumulated in f64 to reduce numerical error.
///
/// # Errors
///
/// - `DimensionMismatch` if `a` and `b` have different lengths.
/// - `NonFinite` if any element of `a` or `b` is NaN or infinity.
///
/// # Examples
///
/// ```
/// use vectradb::distance::euclidean_distance;
/// assert_eq!(euclidean_distance(&[0.0, 0.0], &[3.0, 4.0]).unwrap(), 5.0);
/// ```
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    if a.len() != b.len() {
        return Err(DistanceError::DimensionMismatch {
            left: a.len(),
            right: b.len(),
        });
    }

    // Check for non-finite values
    for &x in a.iter() {
        if x.is_nan() || x.is_infinite() {
            return Err(DistanceError::NonFinite);
        }
    }
    for &x in b.iter() {
        if x.is_nan() || x.is_infinite() {
            return Err(DistanceError::NonFinite);
        }
    }

    let mut sum: f64 = 0.0;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
    }

    Ok(sum.sqrt() as f32)
}

/// Compute the cosine similarity between two vectors.
///
/// Cosine similarity is defined as (a · b) / (‖a‖ ‖b‖), where ‖·‖ denotes
/// the Euclidean norm. Intermediate calculations are accumulated in f64 to
/// reduce numerical error.
///
/// # Errors
///
/// - `DimensionMismatch` if `a` and `b` have different lengths.
/// - `NonFinite` if any element of `a` or `b` is NaN or infinity.
/// - `ZeroVector` if either vector has zero norm.
///
/// # Examples
///
/// ```
/// use vectradb::distance::cosine_similarity;
/// assert!(cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]).unwrap() > 0.9);
/// ```
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    if a.len() != b.len() {
        return Err(DistanceError::DimensionMismatch {
            left: a.len(),
            right: b.len(),
        });
    }

    // Check for non-finite values
    for &x in a.iter() {
        if x.is_nan() || x.is_infinite() {
            return Err(DistanceError::NonFinite);
        }
    }
    for &x in b.iter() {
        if x.is_nan() || x.is_infinite() {
            return Err(DistanceError::NonFinite);
        }
    }

    // Compute norm of a (accumulate in f64)
    let mut norm_a_sq: f64 = 0.0;
    for &x in a.iter() {
        let v = x as f64;
        norm_a_sq += v * v;
    }
    let norm_a = norm_a_sq.sqrt();

    // Compute norm of b (accumulate in f64)
    let mut norm_b_sq: f64 = 0.0;
    for &x in b.iter() {
        let v = x as f64;
        norm_b_sq += v * v;
    }
    let norm_b = norm_b_sq.sqrt();

    // Zero-norm check
    if norm_a == 0.0 || norm_b == 0.0 {
        return Err(DistanceError::ZeroVector);
    }

    // Compute dot product
    let mut dot: f64 = 0.0;
    for i in 0..a.len() {
        dot += (a[i] as f64) * (b[i] as f64);
    }

    let similarity = dot / (norm_a * norm_b);
    Ok(similarity as f32)
}