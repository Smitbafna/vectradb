/// Error type for vector store operations.
#[derive(Debug, Clone, PartialEq)]
pub enum StoreError {
    DuplicateId { id: u64 },
    DimensionMismatch { expected: usize, actual: usize },
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::DuplicateId { id } => {
                write!(
                    f,
                    "DuplicateId: a vector with ID {} already exists in the store",
                    id
                )
            }
            StoreError::DimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "DimensionMismatch: store expects dimension {}, but vector has dimension {}",
                    expected, actual
                )
            }
        }
    }
}

impl std::error::Error for StoreError {}

use crate::vector::Vector;
use crate::quantization::{quantize, QuantizedVector};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct VectorStore {
    flat_values: Vec<f32>,
    /// Quantized i8 values stored in parallel to flat_values.
    /// Layout: slot * dimension .. (slot + 1) * dimension, same as flat_values.
    quantized_values: Vec<i8>,
    /// Per-vector scale factors, one per slot.
    /// Indexed by slot number (0 .. next_slot - 1).
    scales: Vec<f32>,
    id_to_slot: HashMap<u64, usize>,
    slot_to_id: Vec<Option<u64>>,
    dimension: Option<usize>,
    next_slot: usize,
    len: usize,
}

impl VectorStore {
    pub fn new() -> Self {
        VectorStore {
            flat_values: Vec::new(),
            quantized_values: Vec::new(),
            scales: Vec::new(),
            id_to_slot: HashMap::new(),
            slot_to_id: Vec::new(),
            dimension: None,
            next_slot: 0,
            len: 0,
        }
    }

    /// Insert a vector into the store.
    ///
    /// Returns `Err(StoreError::DuplicateId)` if a vector with the same ID
    /// already exists, or `StoreError::DimensionMismatch` if the vector's
    /// dimension does not match the store's dimension.
    ///
    /// Atomic failure: if the function returns an error, the store is unchanged.
    pub fn insert(&mut self, vector: Vector) -> Result<(), StoreError> {
        let dim = vector.dimension();

        // --- Duplicate ID check ---
        if self.id_to_slot.contains_key(&vector.id()) {
            return Err(StoreError::DuplicateId { id: vector.id() });
        }

        // --- Dimension check ---
        match &self.dimension {
            Some(expected_dim) if dim != *expected_dim => {
                return Err(StoreError::DimensionMismatch {
                    expected: *expected_dim,
                    actual: dim,
                });
            }
            None => {
                self.dimension = Some(dim);
            }
            _ => {}
        }

        // --- Ensure flat_values is large enough for the new slot.
        // This must happen regardless of whether dimension was already set,
        // because new slots always increase the required buffer size.
        let required_len = (self.next_slot + 1) * dim;
        if self.flat_values.len() < required_len {
            self.flat_values.resize(required_len, 0.0);
            // Resize quantized_values in sync
            let required_quant_len = (self.next_slot + 1) * dim;
            if self.quantized_values.len() < required_quant_len {
                self.quantized_values.resize(required_quant_len, 0);
            }
            // Resize scales in sync (one per slot)
            if self.scales.len() <= self.next_slot {
                self.scales.resize(self.next_slot + 1, 1.0f32);
            }
        }

        // --- Assign new slot (immutable index) ---
        let slot = self.next_slot;
        self.next_slot += 1;

        // --- Copy vector values into flat buffer ---
        let slot_start = slot * dim;
        for (i, &val) in vector.values().iter().enumerate() {
            self.flat_values[slot_start + i] = val;
        }

        // --- Compute and store quantization ---
        // The vector values are now in flat_values[slot_start..slot_start+dim]
        let values_slice = &self.flat_values[slot_start..slot_start + dim];
        if let Ok(qv) = quantize(values_slice) {
            // Store quantized values in the parallel buffer
            let q_slot_start = slot * dim;
            for (i, &q_val) in qv.quantized.iter().enumerate() {
                self.quantized_values[q_slot_start + i] = q_val;
            }
            // Store the scale for this slot
            self.scales[slot] = qv.scale;
        }
        // If quantize fails (should not happen as Vector::new rejects non-finite),
        // the full-precision data remains and quantized data for this slot
        // retains its previous default values.

        // --- Update slot tracking ---
        self.id_to_slot.insert(vector.id(), slot);

        if slot >= self.slot_to_id.len() {
            self.slot_to_id.resize(slot + 1, None);
        }
        self.slot_to_id[slot] = Some(vector.id());

        self.len += 1;
        Ok(())
    }

    /// Return the number of stored vectors.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return true if the store is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the stored dimension, or `None` if the store is empty.
    pub fn dimension(&self) -> Option<usize> {
        self.dimension
    }

    /// Remove a vector by ID, returning the vector if it existed.
    ///
    /// The removed vector's slot is marked as empty; the slot index is retained
    /// to preserve ID stability for future insertions.
    pub fn remove(&mut self, id: u64) -> Option<Vector> {
        let slot = self.id_to_slot.get(&id)?;
        let dim = self.dimension?;
        let vector_id = self.slot_to_id[*slot]?;
        let slot_start = *slot * dim;

        // Clone the values before marking the slot empty
        let values: Vec<f32> = self.flat_values[slot_start..slot_start + dim].to_vec();
        let vector = Vector::new(vector_id, values).ok()?;

        // Mark slot as empty
        self.slot_to_id[*slot] = None;
        self.id_to_slot.remove(&id);
        self.len -= 1;

        Some(vector)
    }

    /// Return a `Vector` by reconstructing it from the flat buffer.
    ///
    /// The returned `Vector` is newly constructed by cloning values from the
    /// contiguous buffer. This preserves the existing public API.
    pub fn get(&self, id: u64) -> Option<Vector> {
        let slot = self.id_to_slot.get(&id)?;
        let dim = self.dimension?;
        let slot_start = *slot * dim;
        let vector_id = self.slot_to_id[*slot]?;
        let values: Vec<f32> = self.flat_values[slot_start..slot_start + dim].to_vec();
        Vector::new(vector_id, values).ok()
    }

    /// Return an iterator over the stored vectors.
    ///

    /// Return the quantized representation of a vector by ID, if it exists.
    ///
    /// The returned `QuantizedVector` contains int8 values, per-vector scale,
    /// and the original dimension. The reconstructed values are approximate
    /// due to quantization error. Uses symmetric per-vector int8 scalar
    /// quantization: scale = max_abs / 127, quantized values clamped to
    /// [-127, 127].
    ///
    /// # Errors
    /// Returns `None` if no vector with the given ID exists in the store.
    pub fn get_quantized(&self, id: u64) -> Option<QuantizedVector> {
        let slot = self.id_to_slot.get(&id)?;
        let dim = self.dimension?;
        let slot_start = *slot * dim;

        // Sanity check: quantized_values buffer should be large enough
        let quantized_len = self.quantized_values.len();
        if quantized_len < slot_start + dim {
            return None;
        }

        let quantized: Vec<i8> = self.quantized_values[slot_start..slot_start + dim]
            .to_vec();
        let scale = self.scales.get(*slot).copied().unwrap_or(1.0);

        Some(QuantizedVector {
            id,
            quantized,
            scale,
            dimension: dim,
        })
    }
    /// The iterator yields `(id, &[f32])` pairs in slot order (which equals
    /// insertion order for active vectors). Each yielded `Vector` is
    /// constructed by cloning values from the flat buffer.
    ///
    /// # Note
    ///
    /// This operation clones vector values from the contiguous buffer; it is
    /// not zero-cost but preserves the existing public API. The KNN search
    /// path uses the flat buffer directly for zero-copy access.
    pub fn values(&self) -> ValuesIter<'_> {
        ValuesIter {
            store: self,
            slot_idx: 0,
        }
    }
}

pub struct ValuesIter<'a> {
    store: &'a VectorStore,
    slot_idx: usize,
}

impl<'a> Iterator for ValuesIter<'a> {
    type Item = (u64, &'a [f32]);

    fn next(&mut self) -> Option<Self::Item> {
        let dim = self.store.dimension()?;
        while self.slot_idx < self.store.slot_to_id.len() {
            let entry = self.store.slot_to_id[self.slot_idx];
            self.slot_idx += 1;
            if entry.is_some() {
                let id = entry.unwrap();
                let slot = self.slot_idx - 1;
                let start = slot * dim;
                let values: &[f32] = &self.store.flat_values[start..start + dim];
                return Some((id, values));
            }
        }
        None
    }
}
