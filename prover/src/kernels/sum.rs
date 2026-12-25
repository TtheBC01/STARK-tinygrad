//! The inner product of a column with weights in the extension field, on
//! the kernels tinygrad wrote for it.
//!
//! This is how the proof library's SIMD backend evaluates a column at a
//! point outside its domain: the point's weights are made once for a size,
//! and each column of that size is then a sum of its values times the
//! weights. The sum is the kernel's. This file hands it the column a block
//! at a time, with what was summed so far.

use std::sync::atomic::Ordering;

use super::{ArgumentJson, KernelJson, KernelPack, Wanted};

/// The fewest rows a kernel sums, as a power of two: the proof library
/// holds a column in vectors of 16 values, and a column's weights by those
/// vectors.
pub const MIN_INNER_PRODUCT_LOG_ROWS: u32 = 4;
/// The most rows a kernel sums: 2^12, which with their weights are 80 kB,
/// inside the cache a core has to itself. A longer column is summed a block
/// after another.
pub const MAX_INNER_PRODUCT_LOG_ROWS: u32 = 12;

/// A value of the extension field is four of the base field.
const COORDINATES: usize = 4;

/// The kernel: the four coordinates of the sum out, then the values, their
/// weights, and the four coordinates of what was summed before.
pub(super) type InnerProduct = unsafe extern "C" fn(*mut u32, *const u32, *const u32, *const u32);

/// What an inner product's manifest entry is, if it is one this prover can
/// launch.
pub(super) fn inner_product_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let log_rows = kernel.log_size;
    let known = (MIN_INNER_PRODUCT_LOG_ROWS..=MAX_INNER_PRODUCT_LOG_ROWS).contains(&log_rows);
    if !known || kernel.layer.is_some() {
        return Err(format!(
            "{name}: no inner product of 2^{log_rows} rows; they are of \
             2^{MIN_INNER_PRODUCT_LOG_ROWS} to 2^{MAX_INNER_PRODUCT_LOG_ROWS}, and have no layer"
        ));
    }
    let rows = 1usize << log_rows;
    let takes = [
        ArgumentJson::uint32("output", COORDINATES),
        ArgumentJson::uint32("values", rows),
        ArgumentJson::uint32("weights", COORDINATES * rows),
        ArgumentJson::uint32("carry", COORDINATES),
    ];
    if kernel.arguments != takes {
        return Err(format!(
            "{name} does not take what an inner product of 2^{log_rows} rows takes"
        ));
    }
    Ok((
        Wanted::InnerProduct(log_rows),
        format!("the inner product of 2^{log_rows} rows"),
    ))
}

impl KernelPack {
    /// Whether the pack has the inner product at every number of rows a
    /// column may need.
    pub fn has_inner_product(&self) -> bool {
        (MIN_INNER_PRODUCT_LOG_ROWS..=MAX_INNER_PRODUCT_LOG_ROWS)
            .all(|log_rows| self.inner_products.contains_key(&log_rows))
    }

    /// How many rows this pack's inner products have summed.
    pub fn inner_product_rows(&self) -> u64 {
        self.summed.load(Ordering::Relaxed)
    }

    /// The sum over the rows of `values` times `weights`, as the four
    /// coordinates of a value of the extension field, each below P.
    ///
    /// `values` is a column as the proof library's SIMD backend holds it,
    /// whole vectors of 16: a power of two of them, at least 16 values, each
    /// in `[0, P]`. `weights` is as that backend holds a column of the
    /// extension field: for each 16 rows, their first coordinates, then
    /// their second, third and fourth.
    pub fn inner_product(
        &self,
        values: &[u32],
        weights: &[u32],
    ) -> Result<[u32; COORDINATES], String> {
        let rows = values.len();
        if !rows.is_power_of_two() || rows < 1 << MIN_INNER_PRODUCT_LOG_ROWS {
            return Err(format!(
                "an inner product of {rows} rows: a power of two of them, 16 at least"
            ));
        }
        if weights.len() != COORDINATES * rows {
            return Err(format!(
                "{} weights for {rows} rows, which take {}",
                weights.len(),
                COORDINATES * rows
            ));
        }
        let log_block = rows.ilog2().min(MAX_INNER_PRODUCT_LOG_ROWS);
        let Some(&function) = self.inner_products.get(&log_block) else {
            return Err(format!(
                "the kernel pack has no inner product of 2^{log_block} rows: write the kernels \
                 again"
            ));
        };
        let block = 1usize << log_block;
        // Two places for the sum, written in turn: what a kernel writes is
        // never what it reads.
        let mut sums = [[0u32; COORDINATES]; 2];
        let mut into = 0;
        let pieces = values
            .chunks_exact(block)
            .zip(weights.chunks_exact(COORDINATES * block));
        for (values, weights) in pieces {
            let (first, second) = sums.split_at_mut(1);
            let (out, carry) = if into == 0 {
                (&mut first[0], &second[0])
            } else {
                (&mut second[0], &first[0])
            };
            // SAFETY: the kernel reads `block` values, four times as many
            // weights and four of the carry, and writes four of the output,
            // which is what its manifest said and `open` checked. The
            // slices are of those lengths, and the output is borrowed
            // uniquely and is neither of the others.
            unsafe {
                function(
                    out.as_mut_ptr(),
                    values.as_ptr(),
                    weights.as_ptr(),
                    carry.as_ptr(),
                )
            };
            into = 1 - into;
        }
        self.summed.fetch_add(rows as u64, Ordering::Relaxed);
        Ok(sums[1 - into])
    }
}
