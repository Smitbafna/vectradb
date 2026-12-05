/// Error type for quantization operations.
#[derive(Debug, Clone, PartialEq)]
pub enum QuantizationError {
    /// The input vector contains non-finite values (NaN or infinity).
    NonFinite,
    /// The vector dimension is zero.
    EmptyVector,
    /// The quantized vector dimension mismatch.
    DimensionMismatch { left: usize, right: usize },
    /// A computed result is outside the finite f32 range.
    ResultOutOfRange { computed: f64, maximum: f64 },
    /// A zero-norm vector was encountered (typically in cosine similarity).
    ZeroVector,
}

/// A quantized vector representation using symmetric per-vector int8 quantization.
///
/// Stores the original vector ID, quantized int8 values, per-vector scale,
/// and the original dimension. Quantized values are in the range [-127, 127].
///
/// # Quantization formula (symmetric per-vector int8)
/// - Determine max_abs = max(|v_i|) across all elements
/// - scale = max_abs / 127; if max_abs == 0, scale = 1.0
/// - Quantize each value: q_i = clamp(round(v_i / scale), -127, 127)
/// - Dequantize: v'_i = q_i * scale
///
/// # Zero vector handling
/// If max_abs == 0 (all elements are zero), scale is set to 1.0 and
/// all quantized values are 0. Reconstruction yields 0 * 1.0 = 0.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedVector {
    /// Original vector ID
    pub id: u64,
    /// Quantized values (i8), clamped to [-127, 127]
    pub quantized: Vec<i8>,
    /// Per-vector scale factor: max_abs / 127
    pub scale: f32,
    /// Original vector dimension
    pub dimension: usize,
}

impl std::fmt::Display for QuantizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantizationError::NonFinite => {
                write!(f, "NonFinite: input vector contains NaN or infinity")
            }
            QuantizationError::EmptyVector => {
                write!(f, "EmptyVector: vector must contain at least one element")
            }
            QuantizationError::DimensionMismatch { left, right } => write!(
                f,
                "DimensionMismatch: left has {} dimensions, right has {}",
                left, right
            ),
            QuantizationError::ResultOutOfRange { computed, maximum } => write!(
                f,
                "ResultOutOfRange: computed {} exceeds maximum finite f32 value {}",
                computed, maximum
            ),
            QuantizationError::ZeroVector => write!(f, "ZeroVector: input vector has zero norm"),
        }
    }
}

impl std::error::Error for QuantizationError {}

/// Quantize a vector using symmetric per-vector int8 scalar quantization.
///
/// # Algorithm
/// 1. Validate input: reject empty vectors and non-finite values
/// 2. Compute max_abs = max(|v_i|) across all elements
/// 3. Compute scale = max_abs / 127; if max_abs == 0, scale = 1.0
/// 4. Quantize each element: q_i = clamp(round(v_i / scale), -127, 127)
/// 5. Return QuantizedVector with computed scale and quantized values
pub fn quantize(vector: &[f32]) -> Result<QuantizedVector, QuantizationError> {
    if vector.is_empty() {
        return Err(QuantizationError::EmptyVector);
    }

    for &val in vector.iter() {
        if val.is_nan() || val.is_infinite() {
            return Err(QuantizationError::NonFinite);
        }
    }

    let max_abs: f32 = vector.iter().map(|&x| x.abs()).fold(0.0, f32::max);
    let scale = if max_abs == 0.0 {
        1.0
    } else {
        max_abs / 127.0f32
    };

    let quantized: Vec<i8> = vector
        .iter()
        .map(|&v| {
            let q = (v / scale).round() as i8;
            q.clamp(-127, 127)
        })
        .collect();

    Ok(QuantizedVector {
        id: 0,
        quantized,
        scale,
        dimension: vector.len(),
    })
}

/// Dequantize a `QuantizedVector` back to f32 values.
///
/// Reconstructs approximate original values: q_i * scale.
/// The reconstructed values are approximate due to quantization error.
/// Maximum absolute error per element is 0.5 * scale.
pub fn dequantize(qv: &QuantizedVector) -> Vec<f32> {
    qv.quantized.iter().map(|&q| q as f32 * qv.scale).collect()
}

/// Compute the Euclidean distance between two quantized vectors.
///
/// Computes the distance between reconstructed values without allocating
/// a temporary `Vec<f32>`. The distance is approximate due to quantization
/// error.
///
/// # Errors
/// - `QuantizationError::DimensionMismatch` if dimensions differ
/// - `QuantizationError::ResultOutOfRange` if the result exceeds f32 range
pub fn euclidean_distance_quantized(
    a: &QuantizedVector,
    b: &QuantizedVector,
) -> Result<f32, QuantizationError> {
    if a.dimension != b.dimension {
        return Err(QuantizationError::DimensionMismatch {
            left: a.dimension,
            right: b.dimension,
        });
    }

    if a.dimension == 0 {
        return Ok(0.0f32);
    }

    let mut sum: f64 = 0.0;
    for i in 0..a.dimension {
        let qa = a.quantized[i] as f64;
        let qb = b.quantized[i] as f64;
        let scale_a = a.scale as f64;
        let scale_b = b.scale as f64;
        let diff = qa * scale_a - qb * scale_b;
        sum += diff * diff;
    }

    let result = sum.sqrt();

    if !result.is_finite() {
        return Err(QuantizationError::ResultOutOfRange {
            computed: result,
            maximum: f32::MAX as f64,
        });
    }

    Ok(result as f32)
}

/// Compute the cosine similarity between two quantized vectors.
///
/// Cosine similarity is computed directly from quantized values.
/// The scales cancel out in the cosine formula:
/// - cos_sim = dot(q_a, q_b) / (||q_a|| * ||q_b||)
/// where dot and norms are computed on the int8 values.
///
/// This means cosine similarity is independent of the per-vector scale,
/// making it more robust for vectors quantized with different max_abs values.
///
/// # Errors
/// - `QuantizationError::DimensionMismatch` if dimensions differ
/// - `QuantizationError::ZeroVector` if either vector has zero norm
pub fn cosine_similarity_quantized(
    a: &QuantizedVector,
    b: &QuantizedVector,
) -> Result<f32, QuantizationError> {
    if a.dimension != b.dimension {
        return Err(QuantizationError::DimensionMismatch {
            left: a.dimension,
            right: b.dimension,
        });
    }

    if a.dimension == 0 {
        return Err(QuantizationError::EmptyVector);
    }

    let mut dot: f64 = 0.0;
    let mut sum_sq_a: f64 = 0.0;
    let mut sum_sq_b: f64 = 0.0;

    for i in 0..a.dimension {
        let qa = a.quantized[i] as f64;
        let qb = b.quantized[i] as f64;
        dot += qa * qb;
        sum_sq_a += qa * qa;
        sum_sq_b += qb * qb;
    }

    if sum_sq_a == 0.0 || sum_sq_b == 0.0 {
        return Err(QuantizationError::ZeroVector);
    }

    let similarity = dot / (sum_sq_a.sqrt() * sum_sq_b.sqrt());
    let similarity = similarity.clamp(-1.0, 1.0);

    Ok(similarity as f32)
}

/// Compute the cosine distance (1 - cosine_similarity) between two quantized vectors.
pub fn cosine_distance_quantized(
    a: &QuantizedVector,
    b: &QuantizedVector,
) -> Result<f32, QuantizationError> {
    let similarity = cosine_similarity_quantized(a, b)?;
    Ok(1.0 - similarity)
}
