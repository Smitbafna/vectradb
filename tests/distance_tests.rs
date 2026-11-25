//! Integration tests for vector distance primitives.
//!
//! Run with: `cargo test --test distance_tests`

use vectradb::distance::{dot_product, euclidean_distance, cosine_similarity, DistanceError};

/// Tolerance for floating-point comparisons.
const TOLERANCE: f32 = 1e-10;

/// Helper to assert approximate equality with tolerance.
fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < TOLERANCE
}

#[test]
fn test_dot_product_basic() {
    let result = dot_product(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap();
    assert!(approx_eq(result, 32.0));
}

#[test]
fn test_dot_product_empty() {
    let result = dot_product(&[], &[]).unwrap();
    assert!(approx_eq(result, 0.0));
}

#[test]
fn test_dot_product_dimension_mismatch() {
    let err = dot_product(&[1.0, 2.0], &[1.0, 2.0, 3.0]).unwrap_err();
    assert_eq!(
        err,
        DistanceError::DimensionMismatch {
            left: 2,
            right: 3
        }
    );
}

#[test]
fn test_dot_product_non_finite() {
    let err = dot_product(&[1.0, f32::NAN], &[1.0, 2.0]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
}

#[test]
fn test_dot_product_negative_values() {
    let result = dot_product(&[-1.0, -2.0], &[3.0, 4.0]).unwrap();
    assert!(approx_eq(result, -11.0));
}

#[test]
fn test_dot_product_fractional_values() {
    let result = dot_product(&[0.5, 0.5], &[2.0, 2.0]).unwrap();
    assert!(approx_eq(result, 2.0));
}

/// **New test: dot product overflow from finite inputs.**
///
/// `dot_product(&[f32::MAX], &[f32::MAX])` computes f64 sum = (f32::MAX as f64)^2
/// which is ~1.16e77, well above f32::MAX as f64 ~3.4e38.
/// The function should return `ResultOutOfRange` rather than silently truncating.
#[test]
fn test_dot_product_overflow() {
    let err = dot_product(&[f32::MAX], &[f32::MAX]).unwrap_err();
    // The error must be ResultOutOfRange (not NonFinite, since inputs are finite).
    match err {
        DistanceError::ResultOutOfRange { computed, maximum } => {
            // computed should be > maximum (f32::MAX as f64)
            assert!(computed > maximum);
        }
        other => panic!("Expected ResultOutOfRange, got {:?}", other),
    }
}

#[test]
fn test_euclidean_distance_basic() {
    let result = euclidean_distance(&[0.0, 0.0], &[3.0, 4.0]).unwrap();
    assert!(approx_eq(result, 5.0));
}

#[test]
fn test_euclidean_distance_empty() {
    let result = euclidean_distance(&[], &[]).unwrap();
    assert!(approx_eq(result, 0.0));
}

#[test]
fn test_euclidean_distance_dimension_mismatch() {
    let err = euclidean_distance(&[1.0, 2.0], &[1.0, 2.0, 3.0]).unwrap_err();
    assert_eq!(
        err,
        DistanceError::DimensionMismatch {
            left: 2,
            right: 3
        }
    );
}

#[test]
fn test_euclidean_distance_non_finite() {
    let err = euclidean_distance(&[1.0, f32::NAN], &[1.0, 2.0]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
}

/// **New test: Euclidean distance with infinity input.**
///
/// Test that both positive and negative infinity are caught as NonFinite.
#[test]
fn test_euclidean_distance_non_finite_inf() {
    // Test that positive infinity is caught as NonFinite
    let err = euclidean_distance(&[f32::INFINITY, f32::INFINITY], &[1.0, 2.0]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
    // Test that negative infinity is caught as NonFinite
    let err = euclidean_distance(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &[1.0, 2.0]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
}

#[test]
fn test_euclidean_distance_negative_values() {
    let result = euclidean_distance(&[-3.0, -4.0], &[0.0, 0.0]).unwrap();
    assert!(approx_eq(result, 5.0));
}

/// **New test: Euclidean distance with finite inputs at the f32 boundary.**
///
/// `euclidean_distance(&[f32::MAX], &[0.0])` produces result = f32::MAX as f64,
/// which is exactly at the boundary of the `>` check, so it should return Ok.
#[test]
fn test_euclidean_distance_f32_max_boundary() {
    // &[f32::MAX], &[0.0] => diff = f32::MAX, sum_sq = (f32::MAX as f64)^2, sqrt = f32::MAX as f64
    // The check is `> f32::MAX as f64`, so exactly equal passes.
    let result = euclidean_distance(&[f32::MAX], &[0.0]).unwrap();
    assert!(approx_eq(result, f32::MAX));
}

#[test]
fn test_cosine_similarity_identical() {
    let result = cosine_similarity(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).unwrap();
    assert!((result - 1.0).abs() < TOLERANCE);
}

#[test]
fn test_cosine_similarity_orthogonal() {
    let result = cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap();
    assert!((result - 0.0).abs() < TOLERANCE);
}

#[test]
fn test_cosine_similarity_opposite() {
    let result = cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]).unwrap();
    assert!((result - (-1.0)).abs() < TOLERANCE);
}

#[test]
fn test_cosine_similarity_dimension_mismatch() {
    let err = cosine_similarity(&[1.0, 2.0], &[1.0, 2.0, 3.0]).unwrap_err();
    assert_eq!(
        err,
        DistanceError::DimensionMismatch {
            left: 2,
            right: 3
        }
    );
}

#[test]
fn test_cosine_similarity_zero_vector() {
    let err = cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]).unwrap_err();
    assert_eq!(err, DistanceError::ZeroVector);
}

#[test]
fn test_cosine_similarity_empty_vector() {
    let err = cosine_similarity(&[], &[]).unwrap_err();
    assert_eq!(err, DistanceError::ZeroVector);
}

#[test]
fn test_cosine_similarity_non_finite() {
    let err = cosine_similarity(&[1.0, f32::NAN], &[1.0, 0.0]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
}

/// **New test: Cosine similarity with infinity input.**
///
/// Infinity inputs should be caught as NonFinite, NOT as ResultOutOfRange,
/// since the check for NonFinite happens before the f64 accumulation.
#[test]
fn test_cosine_similarity_inf_input() {
    // Positive infinity (same length as second vector)
    let err = cosine_similarity(&[f32::INFINITY, f32::INFINITY], &[1.0, 0.0]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
    // Negative infinity
    let err = cosine_similarity(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &[1.0, 0.0]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
    // Infinity in the second vector (same length)
    let err = cosine_similarity(&[1.0, 0.0], &[f32::INFINITY, f32::INFINITY]).unwrap_err();
    assert_eq!(err, DistanceError::NonFinite);
}

#[test]
fn test_cosine_similarity_fractional() {
    // v1 = [1.0, 1.0], v2 = [1.0, 1.0] => cos = 1.0
    let result = cosine_similarity(&[1.0, 1.0], &[1.0, 1.0]).unwrap();
    assert!(approx_eq(result, 1.0));
}

#[test]
fn test_cosine_similarity_right_angle() {
    // 45-degree vectors
    let result = cosine_similarity(&[1.0, 0.0], &[0.70710677f32, 0.70710677f32]).unwrap();
    // cos(45°) ≈ 0.7071
    assert!((result - 0.70710677).abs() < 1e-3);
}

/// **New test: Empty vector behavior is consistent.**
///
/// - dot_product([], []) returns Ok(0.0)
/// - euclidean_distance([], []) returns Ok(0.0)
/// - cosine_similarity([], []) returns Err(ZeroVector)
#[test]
fn test_empty_vector_behavior() {
    // dot_product([], []) -> Ok(0.0)
    let result = dot_product(&[], &[]).unwrap();
    assert!(approx_eq(result, 0.0));
    // euclidean_distance([], []) -> Ok(0.0)
    let result = euclidean_distance(&[], &[]).unwrap();
    assert!(approx_eq(result, 0.0));
    // cosine_similarity([], []) -> Err(ZeroVector)
    let err = cosine_similarity(&[], &[]).unwrap_err();
    assert_eq!(err, DistanceError::ZeroVector);
}

#[test]
fn test_vector_modules_exist() {
    // Just verify the modules are publicly accessible
    let _ = dot_product(&[1.0], &[1.0]);
    let _ = euclidean_distance(&[1.0], &[1.0]);
    let _ = cosine_similarity(&[1.0], &[1.0]);
}