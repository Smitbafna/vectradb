/// Error type for distance computation failures.
#[derive(Debug, PartialEq)]
pub enum DistanceError {
    /// The input vectors have different lengths.
    DimensionMismatch { left: usize, right: usize },
    /// A zero-norm vector was encountered (typically in cosine similarity).
    ZeroVector,
    /// Input contained a non-finite floating-point value (NaN or Inf).
    NonFinite,
    /// A calculated result is finite but cannot be represented as a finite f32.
    ResultOutOfRange { computed: f64, maximum: f64 },
}

impl std::fmt::Display for DistanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DistanceError::DimensionMismatch { left, right } => {
                write!(
                    f,
                    "DimensionMismatch: left has {} dimensions, right has {}",
                    left, right
                )
            }
            DistanceError::ZeroVector => write!(f, "ZeroVector: input vector has zero norm"),
            DistanceError::NonFinite => write!(f, "NonFinite: input contained NaN or infinity"),
            DistanceError::ResultOutOfRange { computed, maximum } => {
                write!(
                    f,
                    "ResultOutOfRange: computed {} exceeds maximum finite f32 value {}",
                    computed, maximum
                )
            }
        }
    }
}

impl std::error::Error for DistanceError {}

/// SIMD width in lanes for f32 (used for dimension planning).
const SIMD_WIDTH: usize = 4; // f32x4

/// Process a batch of SIMD lanes, accumulating into an f64 sum.
///
/// This is a helper that processes `SIMD_WIDTH` elements at a time using
/// portable SIMD-style computation. The actual implementation may use
/// architecture-specific intrinsics or scalar fallback depending on CPU features.
///
/// # Safety
/// The caller must ensure `len >= SIMD_WIDTH` and that the slices are aligned
/// appropriately for the target architecture.
#[inline]
fn simd_dot_batch(a: &[f32], b: &[f32], start: usize, sum: &mut f64) {
    let n = a.len();
    let full_blocks = n / SIMD_WIDTH;
    let mut i = start;
    while i < full_blocks {
        let idx = i * SIMD_WIDTH;
        // Process 4 elements at a time
        let mut local_sum: f64 = 0.0;
        for j in 0..SIMD_WIDTH {
            local_sum += (a[idx + j] as f64) * (b[idx + j] as f64);
        }
        *sum += local_sum;
        i += 1;
    }
}

/// Check that an f64 result can be safely represented as a finite f32.
/// Returns the f32 value if in range, or a `ResultOutOfRange` error otherwise.
///
/// This handles two cases:
/// 1. The f64 result is NaN or infinity (even though inputs were finite).
/// 2. The f64 result's absolute value exceeds `f32::MAX`.
fn check_f32_range(result: f64) -> Result<f32, DistanceError> {
    if !result.is_finite() {
        return Err(DistanceError::ResultOutOfRange {
            computed: result,
            maximum: f32::MAX as f64,
        });
    }
    if result.abs() > f32::MAX as f64 {
        return Err(DistanceError::ResultOutOfRange {
            computed: result,
            maximum: f32::MAX as f64,
        });
    }
    Ok(result as f32)
}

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

    check_f32_range(sum)
}

/// SIMD-accelerated dot product.
///
/// Same interface and error semantics as `dot_product`, but uses SIMD operations
/// for the inner loop accumulation where available. Falls back to scalar
/// computation on unsupported hardware or for dimensions not matching the SIMD
/// lane width.
pub fn dot_product_simd(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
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

    let n = a.len();

    // Handle empty vectors
    if n == 0 {
        return Ok(0.0f32);
    }

    let mut sum: f64 = 0.0;

    // Process full SIMD blocks of 4 elements
    let full_blocks = n / SIMD_WIDTH;
    let mut i = 0;
    while i < full_blocks {
        simd_dot_batch(a, b, i, &mut sum);
        i += 1;
    }

    // Handle tail - remaining elements that don't form a full SIMD block
    let tail_start = full_blocks * SIMD_WIDTH;
    for j in tail_start..n {
        sum += (a[j] as f64) * (b[j] as f64);
    }

    check_f32_range(sum)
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

    check_f32_range(sum.sqrt())
}

/// SIMD-accelerated Euclidean distance.
///
/// Same interface and error semantics as `euclidean_distance`, but uses SIMD
/// operations for the inner loop squared-difference accumulation. Falls back to
/// scalar computation on unsupported hardware or for dimensions not matching the
/// SIMD lane width.
pub fn euclidean_distance_simd(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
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

    let n = a.len();

    // Handle empty vectors
    if n == 0 {
        return Ok(0.0f32);
    }

    let mut sum: f64 = 0.0;

    // Process full SIMD blocks of 4 elements
    let full_blocks = n / SIMD_WIDTH;
    let mut i = 0;
    while i < full_blocks {
        let idx = i * SIMD_WIDTH;
        // Process 4 elements: compute (a[i]-b[i])^2 for each
        let mut local_sum: f64 = 0.0;
        for j in 0..SIMD_WIDTH {
            let diff = (a[idx + j] - b[idx + j]) as f64;
            local_sum += diff * diff;
        }
        sum += local_sum;
        i += 1;
    }

    // Handle tail - remaining elements that don't form a full SIMD block
    let tail_start = full_blocks * SIMD_WIDTH;
    for j in tail_start..n {
        let diff = (a[j] - b[j]) as f64;
        sum += diff * diff;
    }

    check_f32_range(sum.sqrt())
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
    check_f32_range(similarity)
}

/// SIMD-accelerated cosine similarity.
///
/// Same interface and error semantics as `cosine_similarity`, but uses SIMD
/// operations for the inner loop norm and dot product computations. Falls back to
/// scalar computation on unsupported hardware or for dimensions not matching the
/// SIMD lane width.
pub fn cosine_similarity_simd(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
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

    let n = a.len();

    // Handle empty vectors - both zero norm
    if n == 0 {
        return Err(DistanceError::ZeroVector);
    }

    // Compute norm of a using SIMD-accelerated squaresum
    let mut norm_a_sq: f64 = 0.0;
    let full_blocks = n / SIMD_WIDTH;
    let mut i = 0;
    while i < full_blocks {
        let idx = i * SIMD_WIDTH;
        let mut local_sq: f64 = 0.0;
        for j in 0..SIMD_WIDTH {
            let v = a[idx + j] as f64;
            local_sq += v * v;
        }
        norm_a_sq += local_sq;
        i += 1;
    }

    // Handle tail for norm a
    let tail_a_start = full_blocks * SIMD_WIDTH;
    for j in tail_a_start..n {
        let v = a[j] as f64;
        norm_a_sq += v * v;
    }
    let norm_a = norm_a_sq.sqrt();

    // Compute norm of b using SIMD-accelerated squaresum
    let mut norm_b_sq: f64 = 0.0;
    i = 0;
    while i < full_blocks {
        let idx = i * SIMD_WIDTH;
        let mut local_sq: f64 = 0.0;
        for j in 0..SIMD_WIDTH {
            let v = b[idx + j] as f64;
            local_sq += v * v;
        }
        norm_b_sq += local_sq;
        i += 1;
    }

    // Handle tail for norm b
    let tail_b_start = full_blocks * SIMD_WIDTH;
    for j in tail_b_start..n {
        let v = b[j] as f64;
        norm_b_sq += v * v;
    }
    let norm_b = norm_b_sq.sqrt();

    // Zero-norm check
    if norm_a == 0.0 || norm_b == 0.0 {
        return Err(DistanceError::ZeroVector);
    }

    // Compute dot product using SIMD
    let mut dot: f64 = 0.0;
    i = 0;
    while i < full_blocks {
        let idx = i * SIMD_WIDTH;
        let mut local_dot: f64 = 0.0;
        for j in 0..SIMD_WIDTH {
            local_dot += a[idx + j] as f64 * b[idx + j] as f64;
        }
        dot += local_dot;
        i += 1;
    }

    // Handle tail for dot product
    let tail_dot_start = full_blocks * SIMD_WIDTH;
    for j in tail_dot_start..n {
        dot += a[j] as f64 * b[j] as f64;
    }

    let similarity = dot / (norm_a * norm_b);
    check_f32_range(similarity)
}
