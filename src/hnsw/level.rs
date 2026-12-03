/// Deterministic pseudorandom number generator using XorShift64*.
///
/// A fast, high-quality PRNG that uses only integer arithmetic, suitable for
/// environments without OS randomness. The state is a single u64 that is
/// advanced on each call, ensuring deterministic output for identical seeds.
#[derive(Debug, Clone)]
pub struct XorShift64 {
    /// Internal state.
    state: u64,
}

impl XorShift64 {
    /// Create a new XorShift64 with the given seed.
    ///
    /// The seed is modified (OR'd with 1) to ensure it's odd, which provides
    /// better randomness properties.
    pub fn new(seed: u64) -> Self {
        let mut state = seed | 1;
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d049bb133111eb);
        state = state ^ (state >> 31);
        XorShift64 { state }
    }

    /// Generate the next u64 in the sequence.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Generate a random f64 in the range (0, 1) exclusive.
    pub fn next_f64_unit_open(&mut self) -> f64 {
        let u64 = self.next_u64();
        let mantissa = (u64 & 0xFFFFFFFFFFFF) as f64;
        let result = mantissa * (1.0 / (1u64 << 52) as f64);
        if result == 0.0 {
            1.0 / (1u64 << 52) as f64
        } else {
            result
        }
    }
}

/// HNSW level generator using deterministic probabilistic allocation.
///
/// Generates maximum graph layers for newly inserted HNSW nodes using the
/// conventional HNSW level distribution:
///
/// ```text
/// level = floor(-ln(U) * m_L)
///
/// where:
///   - U is a uniform random value strictly between 0 and 1
///   - m_L = 1 / ln(M), with M being the configured m parameter
/// ```
///
/// The generator uses a seeded pseudorandom number generator for deterministic
/// output. Identical seeds and configurations produce identical level sequences.
#[derive(Debug, Clone)]
pub struct LevelGenerator {
    /// Pre-computed m_L = 1 / ln(m).
    m_l: f64,
    /// Maximum graph layer (inclusive).
    max_level: usize,
    /// Internal PRNG state; advanced on each call to generate_level().
    rng: XorShift64,
}

/// Error type for level generator operations.
#[derive(Debug, Clone, PartialEq)]
pub enum LevelGeneratorError {
    /// m is zero or one.
    InvalidConfiguration { message: String },
}

impl std::fmt::Display for LevelGeneratorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LevelGeneratorError::InvalidConfiguration { message } => {
                write!(f, "InvalidConfiguration: {}", message)
            }
        }
    }
}

impl std::error::Error for LevelGeneratorError {}

impl LevelGenerator {
    /// Create a new LevelGenerator with the given seed, m parameter, and
    /// maximum level.
    ///
    /// # Errors
    ///
    /// Returns `LevelGeneratorError::InvalidConfiguration` if `m` is zero or one.
    /// `m = 1` is rejected because `ln(1) = 0`, which would cause division by zero
    /// and infinite scaling values.
    /// `max_level` must be positive.
    pub fn new(seed: u64, m: usize, max_level: usize) -> Result<Self, LevelGeneratorError> {
        if m == 0 {
            return Err(LevelGeneratorError::InvalidConfiguration {
                message: "m must be non-zero".to_string(),
            });
        }
        if m == 1 {
            return Err(LevelGeneratorError::InvalidConfiguration {
                message: "m must be greater than 1 (ln(1) = 0 causes division by zero)".to_string(),
            });
        }
        if max_level == 0 {
            return Err(LevelGeneratorError::InvalidConfiguration {
                message: "max_level must be positive".to_string(),
            });
        }

        let m_f64 = m as f64;
        let m_l = 1.0 / m_f64.ln();

        Ok(LevelGenerator {
            m_l,
            max_level,
            rng: XorShift64::new(seed),
        })
    }

    /// Generate the next HNSW maximum layer level.
    ///
    /// Uses the formula: level = floor(-ln(U) * m_L)
    ///
    /// - U is obtained from the internal PRNG, guaranteed strictly between 0 and 1.
    /// - The result is clamped to [0, max_level].
    /// - Level 0 is the most frequent; higher levels become progressively less
    ///   frequent per the theoretical distribution.
    ///
    /// # Returns
    ///
    /// The generated level as a usize in the range 0..=max_level.
    pub fn generate_level(&mut self) -> usize {
        // U is a random value strictly between 0 and 1.
        // next_f64_unit_open() guarantees (0, 1) exclusive.
        let u = self.rng.next_f64_unit_open();

        // level = floor(-ln(U) * m_L)
        // -ln(U) is always > 0 since U in (0, 1)
        let level_f64 = (-u.ln()) * self.m_l;
        let level = level_f64.floor() as usize;

        // Clamp to [0, max_level] to prevent pathological allocations.
        // The floor of a non-negative value is never negative, but clamp for safety.
        level.min(self.max_level)
    }
}
