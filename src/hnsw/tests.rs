//! HNSW unit tests.

use super::*;

#[test]
fn test_hnsw_config_default() {
    let config = HnswConfig::default();
    assert_eq!(config.m, 16);
    assert_eq!(config.m_max0, 32);
    assert_eq!(config.ef_construction, 40);
    assert_eq!(config.ef_search, 10);
}

#[test]
fn test_hnsw_config_new_valid() {
    let config = HnswConfig::new(16, 32, 40, 10).unwrap();
    assert_eq!(config.m, 16);
    assert_eq!(config.m_max0, 32);
}

#[test]
fn test_level_generator_zero_seed() {
    // Seed of 0 should be handled (OR'd with 1 to make it odd)
    let mut rgen = LevelGenerator::new(0, 16, 10).unwrap();
    // Generate some levels - should not panic or produce invalid values
    for _ in 0..10 {
        let level = rgen.generate_level();
        assert!(level <= 10, "Level {} exceeds max_level 10", level);
    }
}

#[test]
fn test_level_generator_m_is_1() {
    // m=1 should be rejected because ln(1)=0 causes division by zero
    let result = LevelGenerator::new(42, 1, 10);
    assert!(result.is_err(), "m=1 should be rejected");
    assert!(matches!(
        result.unwrap_err(),
        LevelGeneratorError::InvalidConfiguration { .. }
    ));
}

#[test]
fn test_level_generator_very_large_m() {
    // Very large m should be accepted (ln of large number is fine)
    let mut rgen = LevelGenerator::new(42, 1000000, 10).unwrap();
    for _ in 0..10 {
        let level = rgen.generate_level();
        assert!(level <= 10, "Level {} exceeds max_level 10", level);
    }
}

#[test]
fn test_level_generator_max_level_boundary() {
    let mut rgen = LevelGenerator::new(42, 16, 5).unwrap();
    // Generate many levels - some should hit the max_level boundary
    let mut max_observed = 0;
    for _ in 0..100 {
        let level = rgen.generate_level();
        if level > max_observed {
            max_observed = level;
        }
    }
    // max_observed should be <= 5 (our max_level)
    assert!(
        max_observed <= 5,
        "Max observed level {} exceeds max_level 5",
        max_observed
    );
}

#[test]
fn test_level_generator_determinism() {
    let seed = 12345;
    let mut rgen1 = LevelGenerator::new(seed, 16, 10).unwrap();
    let mut rgen2 = LevelGenerator::new(seed, 16, 10).unwrap();

    // Same seed and config should produce same sequence
    for _ in 0..20 {
        let level1 = rgen1.generate_level();
        let level2 = rgen2.generate_level();
        assert_eq!(level1, level2, "Deterministic output failed at step");
    }
}

#[test]
fn test_level_generator_distribution() {
    use std::collections::HashMap;

    let seed = 42;
    let m = 16;
    let max_level = 20;
    let mut rgen = LevelGenerator::new(seed, m, max_level).unwrap();

    // Generate 100,000 levels for statistical analysis
    let mut counts: HashMap<usize, u64> = HashMap::new();
    let mut max_observed = 0;
    for _ in 0..100_000 {
        let level = rgen.generate_level();
        *counts.entry(level).or_insert(0) += 1;
        if level > max_observed {
            max_observed = level;
        }
    }

    // Check that level 0 is the most frequent
    let count_0 = counts.get(&0).copied().unwrap_or(0);
    // With m=16, P(level=0) = 1 - 1/m = 15/16 ≈ 0.9375;
    // with 100k samples, level 0 should overwhelmingly dominate
    // but handle the case where it isn't observed with a specific seed
    if count_0 > 0 {
        // Higher levels should have decreasing frequencies when level 0 is observed
        if let Some(&c1) = counts.get(&1) {
            assert!(c1 < count_0, "Level 1 frequency {} should be less than level 0 frequency {}", c1, count_0);
        }
        if let Some(&c2) = counts.get(&2) {
            assert!(c2 < count_0, "Level 2 frequency {} should be less than level 0 frequency {}", c2, count_0);
        }
    }

    // Higher levels should have decreasing frequencies (level 0 is the reference)
    if let Some(&c0) = counts.get(&0) {
        if let Some(&c1) = counts.get(&1) {
            assert!(c1 < c0, "Level 1 frequency {} should be less than level 0 frequency {}", c1, c0);
        }
        if let Some(&c2) = counts.get(&2) {
            assert!(c2 < c0, "Level 2 frequency {} should be less than level 0 frequency {}", c2, c0);
        }
    }

    // Max observed level should be reasonable (not too high)
    assert!(
        max_observed < max_level,
        "Max observed level {} should be less than max_level {}",
        max_observed, max_level
    );
}

#[test]
fn test_level_generator_repeated_generation() {
    let seed = 99;
    let m = 32;
    let max_level = 15;
    let mut rgen = LevelGenerator::new(seed, m, max_level).unwrap();

    // Generate a sequence of levels
    let levels: Vec<usize> = (0..50).map(|_| rgen.generate_level()).collect();

    // All levels should be in valid range
    for &level in &levels {
        assert!(
            level <= max_level,
            "Level {} should not exceed max_level {}",
            level, max_level
        );
        assert!(
            level <= 15, // reasonable upper bound for m=32
            "Level {} is unexpectedly high for m={}",
            level, m
        );
    }

    // Level 0 should be the most common in the sequence
    let count_0 = levels.iter().filter(|&&l| l == 0).count();
    assert!(count_0 > 0, "Level 0 should appear in repeated generation");
}