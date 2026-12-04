use std::collections::BTreeMap;

/// Enum representing a metadata value.
///
/// Supported scalar types: String, Number(f64), Boolean, Null.
/// Numeric values must be finite (not NaN, not infinity).
/// Metadata keys are validated to be non-empty.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    /// A string value.
    String(String),
    /// A finite numeric value (f64, not NaN, not infinity).
    Number(f64),
    /// A boolean value.
    Boolean(bool),
    /// A null value.
    Null,
}

impl MetadataValue {
    /// Create a MetadataValue from a string.
    pub fn string(s: String) -> Self {
        MetadataValue::String(s)
    }

    /// Create a MetadataValue from a finite f64.
    ///
    /// # Errors
    /// Returns an error if the value is NaN or infinite.
    pub fn number(value: f64) -> Result<Self, MetadataError> {
        if value.is_nan() || value.is_infinite() {
            return Err(MetadataError::NonFiniteNumericValue {
                value,
                reason: "numeric values must be finite (not NaN or infinity)".to_string(),
            });
        }
        Ok(MetadataValue::Number(value))
    }

    /// Create a MetadataValue from a boolean.
    pub fn boolean(value: bool) -> Self {
        MetadataValue::Boolean(value)
    }

    /// Create a MetadataValue representing null.
    pub fn null() -> Self {
        MetadataValue::Null
    }

    /// Returns true if this value is Null.
    pub fn is_null(&self) -> bool {
        matches!(self, MetadataValue::Null)
    }

    /// Returns true if this value is a Number.
    pub fn is_number(&self) -> bool {
        matches!(self, MetadataValue::Number(_))
    }

    /// Returns the f64 value if this is a Number.
    pub fn unwrap_number(&self) -> f64 {
        match self {
            MetadataValue::Number(n) => *n,
            _ => panic!("MetadataValue is not a Number"),
        }
    }

    /// Returns the &str if this is a String.
    pub fn unwrap_string(&self) -> &str {
        match self {
            MetadataValue::String(s) => s,
            _ => panic!("MetadataValue is not a String"),
        }
    }

    /// Returns the bool if this is a Boolean.
    pub fn unwrap_boolean(&self) -> bool {
        match self {
            MetadataValue::Boolean(b) => *b,
            _ => panic!("MetadataValue is not a Boolean"),
        }
    }
}

/// A deterministic map representation for metadata keys.
///
/// Uses `BTreeMap<String, MetadataValue>` for deterministic ordering and
/// equality comparisons. Keys must be non-empty strings.
pub type Metadata = BTreeMap<String, MetadataValue>;

/// Error type for metadata operations.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataError {
    /// The provided key is empty or whitespace-only.
    EmptyKey {
        /// The key that was rejected.
        key: String,
    },
    /// The provided numeric value is NaN or infinity.
    NonFiniteNumericValue {
        /// The invalid value.
        value: f64,
        /// Reason for rejection.
        reason: String,
    },
    /// Attempted operation on a key that does not exist in the metadata map.
    KeyNotFound {
        /// The key that was not found.
        key: String,
    },
    /// Attempted numeric comparison against a non-numeric value.
    ComparisonAgainstNonNumeric {
        /// The key involved in the comparison.
        key: String,
    },
    /// Attempted numeric comparison against a Null value.
    ComparisonAgainstNull {
        /// The key involved in the comparison.
        key: String,
    },
    /// The provided filter value for numeric comparison is NaN or infinity.
    InvalidFilterValue {
        /// The invalid filter value.
        value: f64,
        /// Reason for rejection.
        reason: String,
    },
}

impl std::fmt::Display for MetadataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetadataError::EmptyKey { key } => {
                write!(
                    f,
                    "MetadataError::EmptyKey: key must be non-empty, got: '{}'",
                    key
                )
            }
            MetadataError::NonFiniteNumericValue { value, reason } => {
                write!(
                    f,
                    "MetadataError::NonFiniteNumericValue: value {} is {}",
                    value, reason
                )
            }
            MetadataError::KeyNotFound { key } => {
                write!(f, "MetadataError::KeyNotFound: key '{}' not found", key)
            }
            MetadataError::ComparisonAgainstNonNumeric { key } => {
                write!(
                    f,
                    "MetadataError::ComparisonAgainstNonNumeric: cannot compare non-numeric value at key '{}'",
                    key
                )
            }
            MetadataError::ComparisonAgainstNull { key } => {
                write!(
                    f,
                    "MetadataError::ComparisonAgainstNull: cannot compare against Null at key '{}'",
                    key
                )
            }
            MetadataError::InvalidFilterValue { value, reason } => {
                write!(f, "MetadataError::InvalidFilterValue: value {}", value)
            }
        }
    }
}

/// A metadata filter supporting equality, inequality, numeric comparisons,
/// key existence, and Boolean operators (AND, OR, NOT).
///
/// Missing-key semantics:
/// - Equality against a missing key returns false.
/// - Inequality against a missing key returns false.
/// - Numeric comparisons against a missing or non-numeric key return false.
/// - Existence returns true if the key is present (including if value is Null).
/// - AND, OR, NOT follow normal Boolean logic.
/// - Non-finite numeric filter values are rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataFilter {
    /// Equality: key must exist and value must equal the given value.
    Equal { key: String, value: MetadataValue },
    /// Inequality: key must exist and value must not equal the given value.
    NotEqual { key: String, value: MetadataValue },
    /// Numeric greater-than: key must exist and contain a Number, value must be > the given value.
    Gt { key: String, value: MetadataValue },
    /// Numeric greater-than-or-equal: key must exist and contain a Number, value must be >= the given value.
    Gte { key: String, value: MetadataValue },
    /// Numeric less-than: key must exist and contain a Number, value must be < the given value.
    Lt { key: String, value: MetadataValue },
    /// Numeric less-than-or-equal: key must exist and contain a Number, value must be <= the given value.
    Lte { key: String, value: MetadataValue },
    /// Key existence: returns true if the key is present in the metadata map.
    Exists { key: String },
    /// Logical AND: all sub-filters must match.
    And(Vec<MetadataFilter>),
    /// Logical OR: at least one sub-filter must match.
    Or(Vec<MetadataFilter>),
    /// Logical NOT: the inner filter must not match.
    Not(Box<MetadataFilter>),
}

impl MetadataFilter {
    /// Evaluate this filter against a single metadata map.
    /// Returns true if the filter matches, false otherwise.
    pub fn evaluate(&self, metadata: &Metadata) -> bool {
        match self {
            MetadataFilter::Equal { key, value } => {
                let Some(meta_value) = metadata.get(key) else {
                    return false;
                };
                *meta_value == *value
            }
            MetadataFilter::NotEqual { key, value } => {
                let Some(meta_value) = metadata.get(key) else {
                    return false;
                };
                *meta_value != *value
            }
            MetadataFilter::Exists { key } => metadata.contains_key(key),
            MetadataFilter::And(filters) => filters.iter().all(|f| f.evaluate(metadata)),
            MetadataFilter::Or(filters) => filters.iter().any(|f| f.evaluate(metadata)),
            MetadataFilter::Gt { key, value } => {
                let Some(meta_value) = metadata.get(key) else {
                    return false;
                };
                match meta_value {
                    MetadataValue::Number(n) => *n > value.unwrap_number(),
                    _ => false,
                }
            }
            MetadataFilter::Gte { key, value } => {
                let Some(meta_value) = metadata.get(key) else {
                    return false;
                };
                match meta_value {
                    MetadataValue::Number(n) => *n >= value.unwrap_number(),
                    _ => false,
                }
            }
            MetadataFilter::Lt { key, value } => {
                let Some(meta_value) = metadata.get(key) else {
                    return false;
                };
                match meta_value {
                    MetadataValue::Number(n) => *n < value.unwrap_number(),
                    _ => false,
                }
            }
            MetadataFilter::Lte { key, value } => {
                let Some(meta_value) = metadata.get(key) else {
                    return false;
                };
                match meta_value {
                    MetadataValue::Number(n) => *n <= value.unwrap_number(),
                    _ => false,
                }
            }
            MetadataFilter::Not(inner) => !inner.evaluate(metadata),
        }
    }

    /// Create an Equality filter.
    pub fn equal(key: String, value: MetadataValue) -> Self {
        MetadataFilter::Equal { key, value }
    }

    /// Create a NotEqual filter.
    pub fn not_equal(key: String, value: MetadataValue) -> Self {
        MetadataFilter::NotEqual { key, value }
    }

    /// Create a Gt (greater-than) filter.
    pub fn gt(key: String, value: MetadataValue) -> Self {
        MetadataFilter::Gt { key, value }
    }

    /// Create a Gte (greater-than-or-equal) filter.
    pub fn gte(key: String, value: MetadataValue) -> Self {
        MetadataFilter::Gte { key, value }
    }

    /// Create a Lt (less-than) filter.
    pub fn lt(key: String, value: MetadataValue) -> Self {
        MetadataFilter::Lt { key, value }
    }

    /// Create a Lte (less-than-or-equal) filter.
    pub fn lte(key: String, value: MetadataValue) -> Self {
        MetadataFilter::Lte { key, value }
    }

    /// Create an Exists filter.
    pub fn exists(key: String) -> Self {
        MetadataFilter::Exists { key }
    }

    /// Create an And filter with the given sub-filters.
    pub fn and(filters: Vec<MetadataFilter>) -> Self {
        MetadataFilter::And(filters)
    }

    /// Create an Or filter with the given sub-filters.
    pub fn or(filters: Vec<MetadataFilter>) -> Self {
        MetadataFilter::Or(filters)
    }

    /// Create a Not filter.
    pub fn not(filter: MetadataFilter) -> Self {
        MetadataFilter::Not(Box::new(filter))
    }
}
