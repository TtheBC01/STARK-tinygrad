//! A table's constraints, on the kernels tinygrad wrote for them.
//!
//! A kernel is for one constraint's **structure**: its operations, with its
//! values and constants numbered and left out (`src/symbols.rs`). It does 32
//! rows in a call: it reads the rows' values gathered into one buffer, with
//! each row's coefficient after them, and the constraint's constants, and
//! adds the constraint times the coefficient to what it is given of the
//! accumulator.
//!
//! This file hands a table's rows to its constraints' kernels a block at a
//! time: it gathers each constraint's values from the table's columns, at
//! the row or at the row a few before or after it in the table's own order,
//! and carries the accumulator's block from one kernel to the next. It does
//! no arithmetic.

use std::sync::atomic::Ordering;

use stwo::core::utils::offset_bit_reversed_circle_domain_index;

use super::secure::{copy_out, in_runs_of, order_of, Ordered};
use super::{ArgumentJson, KernelJson, KernelPack, Shared, Wanted};

/// The rows a constraint kernel does in a call, as a power of two: what the
/// proof library's SIMD backend evaluates constraints on at a time.
pub const CONSTRAINT_LOG_ROWS: u32 = 5;
const ROWS: usize = 1 << CONSTRAINT_LOG_ROWS;

/// A value of the extension field is four of the base field.
const COORDINATES: usize = 4;

/// The fewest rows a thread is started for, as a power of two. A row of a
/// table is hundreds of products.
const THREAD_LOG_ROWS: u32 = 10;

/// A structure's name: a BLAKE2s hash in hexadecimal.
const NAME_LENGTH: usize = 64;

/// A constraint's kernel, and what it reads.
#[derive(Debug)]
pub(super) struct ConstraintKernel {
    kernel: Ordered,
    /// How many values of the table it reads at a row.
    values: usize,
    /// How many constants of the base field it has.
    base: usize,
    /// How many constants of the extension field it has.
    secure: usize,
}

/// What a constraint kernel's manifest entry is, if it is one this prover
/// can launch: its structure's name, and what it reads.
pub(super) fn constraint_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    if kernel.log_size != CONSTRAINT_LOG_ROWS || kernel.layer.is_some() {
        return Err(format!(
            "{name}: a constraint's kernel is of 2^{CONSTRAINT_LOG_ROWS} rows, and has no layer"
        ));
    }
    let structure = match &kernel.structure {
        Some(structure)
            if structure.len() == NAME_LENGTH
                && structure
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) =>
        {
            structure.clone()
        }
        _ => return Err(format!("{name} does not name the structure it is of")),
    };
    // What it reads is told by its buffers' sizes: values a block's worth
    // each with the four coordinates of the rows' coefficients after them,
    // and its constants of each field if it has any.
    let refused = || format!("{name} does not take what a constraint's kernel takes");
    let size_of = |role: &str| {
        let mut found = kernel.arguments.iter().filter(|a| a.role == role);
        match (found.next(), found.next()) {
            (Some(argument), None) => Ok(Some(argument.size)),
            (None, _) => Ok(None),
            _ => Err(refused()),
        }
    };
    let values = size_of("values")?.ok_or_else(refused)?;
    if values % ROWS != 0 || values / ROWS <= COORDINATES {
        return Err(refused());
    }
    let mut takes = vec![
        ArgumentJson::uint32("carry", COORDINATES * ROWS),
        ArgumentJson::uint32("values", values),
    ];
    let secure = size_of("secure")?;
    if let Some(size) = secure {
        if size == 0 || size % COORDINATES != 0 {
            return Err(refused());
        }
        takes.push(ArgumentJson::uint32("secure", size));
    }
    let base = size_of("base")?;
    if let Some(size) = base {
        if size == 0 {
            return Err(refused());
        }
        takes.push(ArgumentJson::uint32("base", size));
    }
    let order = order_of(kernel, COORDINATES * ROWS, &takes).ok_or_else(refused)?;
    let described = format!("the constraint {structure}");
    Ok((
        Wanted::Constraint {
            structure,
            values: values / ROWS - COORDINATES,
            base: base.unwrap_or(0),
            secure: secure.unwrap_or(0) / COORDINATES,
            order,
        },
        described,
    ))
}

impl ConstraintKernel {
    pub(super) fn new(
        address: *mut std::ffi::c_void,
        values: usize,
        base: usize,
        secure: usize,
        order: Vec<u8>,
    ) -> Self {
        Self {
            kernel: Ordered::new(address, order),
            values,
            base,
            secure,
        }
    }
}

/// A value a constraint reads: a column of the table on the rows the
/// constraints are evaluated on, and how many rows of the table from each.
#[derive(Clone, Copy)]
pub struct ConstraintValue<'a> {
    /// The column's values, in bit-reversed order: as many as the
    /// accumulator has, or more, of which the first are read.
    pub column: &'a [u32],
    /// How many rows after a row, in the table's own order.
    pub offset: isize,
}

/// One constraint of a table, with what its kernel is given.
pub struct Constraint<'a> {
    /// The name of the constraint's structure.
    pub structure: &'a str,
    /// The values it reads, in the structure's order.
    pub values: Vec<ConstraintValue<'a>>,
    /// Its constants of the base field, in the structure's order.
    pub base: &'a [u32],
    /// Its constants of the extension field, four words each, in the
    /// structure's order.
    pub secure: &'a [u32],
    /// Its coefficient on each coset of the table's domain that the rows
    /// are in, in bit-reversed order.
    pub coefficients: Vec<[u32; COORDINATES]>,
}

impl KernelPack {
    /// Whether the pack has a kernel for the constraint of this structure
    /// that reads this many values and constants.
    pub fn has_constraint(
        &self,
        structure: &str,
        values: usize,
        base: usize,
        secure: usize,
    ) -> bool {
        self.constraints.get(structure).is_some_and(|kernel| {
            (kernel.values, kernel.base, kernel.secure) == (values, base, secure)
        })
    }

    /// How many constraints' kernels the pack has.
    pub fn constraint_kernels(&self) -> usize {
        self.constraints.len()
    }

    /// How many rows of constraints this pack's kernels have evaluated: a
    /// row of a table, once for each of its constraints.
    pub fn constraint_rows(&self) -> u64 {
        self.constraint_rows.load(Ordering::Relaxed)
    }

    /// Adds to `accumulator` each of `constraints` at each row, times its
    /// coefficient on the row's coset.
    ///
    /// `accumulator` is the four coordinates of a column of the extension
    /// field: a power of two of rows, 32 at least, in bit-reversed order,
    /// values in `[0, P]`. What is written is below P. The table has
    /// `2^table_log_size` rows, and the accumulator's rows are a power of
    /// two times as many: its cosets, each a run of rows. A constraint that
    /// reads another row than its own needs two cosets at least.
    pub fn accumulate_constraints(
        &self,
        constraints: &[Constraint<'_>],
        table_log_size: u32,
        accumulator: [&mut [u32]; COORDINATES],
        threads: usize,
    ) -> Result<(), String> {
        let rows = accumulator[0].len();
        if !rows.is_power_of_two() || rows < ROWS || accumulator.iter().any(|c| c.len() != rows) {
            return Err(format!(
                "constraints on {rows} rows: a power of two of them, {ROWS} at least, in each \
                 coordinate"
            ));
        }
        let log_rows = rows.ilog2();
        if table_log_size > log_rows {
            return Err(format!(
                "a table of 2^{table_log_size} rows with constraints on 2^{log_rows}: a table \
                 has no more rows than its constraints are evaluated on"
            ));
        }
        let cosets = rows >> table_log_size;
        let mut kernels = Vec::with_capacity(constraints.len());
        for constraint in constraints {
            let name = constraint.structure;
            let Some(kernel) = self.constraints.get(name) else {
                return Err(format!(
                    "the kernel pack has no kernel for the constraint {name}: write the kernels \
                     again, for this model"
                ));
            };
            if constraint.values.len() != kernel.values
                || constraint.base.len() != kernel.base
                || constraint.secure.len() != COORDINATES * kernel.secure
                || constraint.coefficients.len() != cosets
            {
                return Err(format!(
                    "the constraint {name} is not given what its kernel reads"
                ));
            }
            if constraint.values.iter().any(|v| v.column.len() < rows) {
                return Err(format!(
                    "a column of the constraint {name} is shorter than the {rows} rows"
                ));
            }
            if cosets == 1 && constraint.values.iter().any(|v| v.offset != 0) {
                return Err(format!(
                    "the constraint {name} reads another row than its own, on a single coset"
                ));
            }
            kernels.push(kernel);
        }
        let most = kernels
            .iter()
            .map(|kernel| kernel.values)
            .max()
            .unwrap_or(0);
        let out = Shared(accumulator.map(|column| column.as_mut_ptr()));
        in_runs_of(rows / ROWS, rows >> THREAD_LOG_ROWS, threads, |run| {
            // Two places for the block of the accumulator, written in turn:
            // what a kernel writes is never what it reads.
            let mut sums = [
                vec![0u32; COORDINATES * ROWS],
                vec![0u32; COORDINATES * ROWS],
            ];
            let mut gathered = vec![0u32; (most + COORDINATES) * ROWS];
            for block in run {
                let first = block * ROWS;
                for (c, column) in out.get().into_iter().enumerate() {
                    // SAFETY: the block's place in each coordinate is this
                    // thread's alone, and the columns are borrowed uniquely
                    // for the whole of this call.
                    let held = unsafe { std::slice::from_raw_parts(column.add(first), ROWS) };
                    sums[0][c * ROWS..(c + 1) * ROWS].copy_from_slice(held);
                }
                let mut held = 0;
                for (constraint, kernel) in constraints.iter().zip(&kernels) {
                    let mut places = gathered.chunks_exact_mut(ROWS);
                    for (value, into) in constraint.values.iter().zip(&mut places) {
                        if value.offset == 0 {
                            into.copy_from_slice(&value.column[first..first + ROWS]);
                        } else {
                            for (place, row) in into.iter_mut().zip(first..) {
                                *place = value.column[offset_bit_reversed_circle_domain_index(
                                    row,
                                    table_log_size,
                                    log_rows,
                                    value.offset,
                                )];
                            }
                        }
                    }
                    // After its values, the four coordinates of each row's
                    // coefficient: its coset's.
                    for (c, into) in places.take(COORDINATES).enumerate() {
                        for (place, row) in into.iter_mut().zip(first..) {
                            *place = constraint.coefficients[row >> table_log_size][c];
                        }
                    }
                    let (one, other) = sums.split_at_mut(1);
                    let (carry, into) = if held == 0 {
                        (&one[0], &mut other[0])
                    } else {
                        (&other[0], &mut one[0])
                    };
                    // The carry and the values, and then the constants of
                    // each field that the structure has.
                    let mut inputs = [
                        carry.as_ptr(),
                        gathered.as_ptr(),
                        carry.as_ptr(),
                        carry.as_ptr(),
                    ];
                    let mut reads = 2;
                    for constants in [constraint.secure, constraint.base] {
                        if !constants.is_empty() {
                            inputs[reads] = constants.as_ptr();
                            reads += 1;
                        }
                    }
                    // SAFETY: the kernel reads four blocks of the carry, a
                    // block of each of its values and of the coefficient's
                    // coordinates, and its constants, and writes four
                    // blocks, which is what its manifest said and `open`
                    // checked: the buffers were held to those lengths
                    // above, and the two sums are two buffers.
                    unsafe { kernel.kernel.call(into.as_mut_ptr(), &inputs[..reads]) };
                    held = 1 - held;
                }
                // SAFETY: as for the read of the block above.
                unsafe { copy_out(&sums[held], out.get(), first, ROWS) };
            }
        });
        self.constraint_rows
            .fetch_add((rows * constraints.len()) as u64, Ordering::Relaxed);
        Ok(())
    }
}
