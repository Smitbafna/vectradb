/// HNSW index configuration.
use crate::hnsw::error::HnswError;

#[derive(Debug, Clone)]
pub struct HnswConfig {
    /// Maximum number of neighbors per node at a layer (except layer 0).
    pub m: usize,
    /// Maximum number of neighbors at layer 0 (typically larger than m).
    pub m_max0: usize,
    /// Reserved for future construction usage.
    pub ef_construction: usize,
    /// Reserved for future search usage.
    pub ef_search: usize,
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        // Conventional HNSW defaults
        HnswConfig {
            m: 16,
            m_max0: 32,
            ef_construction: 40,
            ef_search: 10,
            seed: 42,
        }
    }
}

impl HnswConfig {
    /// Create a new HNSW configuration with validation.
    ///
    /// # Errors
    ///
    /// Returns `HnswError::InvalidConfiguration` if any parameter is invalid.
    pub fn new(
        m: usize,
        m_max0: usize,
        ef_construction: usize,
        ef_search: usize,
    ) -> Result<Self, HnswError> {
        if m == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "m must be non-zero".to_string(),
            });
        }
        if m_max0 == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "m_max0 must be non-zero".to_string(),
            });
        }
        if m_max0 < m {
            return Err(HnswError::InvalidConfiguration {
                message: "m_max0 must be >= m".to_string(),
            });
        }
        if ef_construction == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "ef_construction must be non-zero".to_string(),
            });
        }
        if ef_search == 0 {
            return Err(HnswError::InvalidConfiguration {
                message: "ef_search must be non-zero".to_string(),
            });
        }

        Ok(HnswConfig {
            m,
            m_max0,
            ef_construction,
            ef_search,
            seed: 42,
        })
    }
}
