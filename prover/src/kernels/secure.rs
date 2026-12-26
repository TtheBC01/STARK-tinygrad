//! FRI's quotients and folds, on the kernels tinygrad wrote for them.
//!
//! All four work on columns of the extension field, which the proof library
//! holds as four columns of the base field, a coordinate each:
//!
//! - [`KernelPack::fold`]: each pair of values folded into one, for a line
//!   of FRI and for the circle domain that is folded into the first line.
//! - [`KernelPack::accumulate_numerators`]: a sample point's columns each
//!   times a value of the extension field, summed.
//! - [`KernelPack::combine_quotients`]: each sample point's numerators over
//!   its denominator, summed, at every row.
//!
//! A kernel does a block of rows and writes the four coordinates of its
//! result one after another into one buffer. This file hands it a column a
//! block at a time, and copies what it wrote to the four columns.
//!
//! What the kernels compute is held to the proof library's own results by
//! `tests/kernels_secure.rs`, and to its proofs by the prover's tests.

use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::Ordering;

use super::blake2s::lifted;
use super::{ArgumentJson, KernelJson, KernelPack, Shared, Wanted};

/// The fewest rows a kernel here writes, as a power of two: the proof
/// library's SIMD backend does these operations only from 2^4 rows up.
pub const MIN_SECURE_LOG_ROWS: u32 = 4;

/// The rows a kernel does in a call, as powers of two, the largest first. A
/// column is done in blocks of the largest that fits it: 2^12 rows of the
/// extension field are 64 kB, inside the cache a core has to itself.
const BLOCK_LOG_ROWS: [u32; 3] = [12, 8, 4];

/// How many columns a numerators kernel adds in a call, the most first.
const NUMERATOR_COLUMNS: [usize; 3] = [16, 4, 1];

/// A value of the extension field is four of the base field.
const COORDINATES: usize = 4;

/// The values a quotient kernel takes of a sample point: see
/// `combine_quotients` in `python/tinystark/kernels.py`.
pub const QUOTIENT_CONSTANTS: usize = 10;

/// The fewest rows a thread is started for, as a power of two: some tenths
/// of a millisecond of work, against the tens of microseconds a thread
/// costs to start.
const THREAD_LOG_ROWS: u32 = 14;

/// The most buffers a kernel here reads: the numerators of sixteen columns,
/// with the carry and the coefficients.
const MAX_INPUTS: usize = 18;

/// Which fold a kernel does.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Fold {
    /// A line of FRI into the line of half its size.
    Line,
    /// A circle domain's evaluations into the first line.
    CircleIntoLine,
}

impl Fold {
    /// The twiddles a fold that writes `rows` values reads: a pair's own
    /// for a line; for a circle, the first of its line twiddles, from which
    /// the kernel makes each pair's.
    const fn twiddles(self, rows: usize) -> usize {
        match self {
            Self::Line => rows,
            Self::CircleIntoLine => rows / 2,
        }
    }
}

/// A kernel that takes its buffers in an order tinygrad chose.
pub(super) struct Ordered {
    address: Shared<*mut c_void>,
    /// Which of the buffers the driver has each of the function's is, in
    /// the function's own order.
    order: Vec<u8>,
}

impl std::fmt::Debug for Ordered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ordered")
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

type In = *const u32;
type Kernel2 = unsafe extern "C" fn(*mut u32, In, In);
type Kernel3 = unsafe extern "C" fn(*mut u32, In, In, In);
type Kernel4 = unsafe extern "C" fn(*mut u32, In, In, In, In);
type Kernel6 = unsafe extern "C" fn(*mut u32, In, In, In, In, In, In);
type Kernel8 = unsafe extern "C" fn(*mut u32, In, In, In, In, In, In, In, In);
type Kernel18 = unsafe extern "C" fn(
    *mut u32,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
    In,
);

impl Ordered {
    pub(super) fn new(address: *mut c_void, order: Vec<u8>) -> Self {
        assert!(matches!(order.len(), 2 | 3 | 4 | 6 | 8 | 18));
        Self {
            address: Shared(address),
            order,
        }
    }

    /// Launches the kernel on `inputs`, the buffers in the driver's order.
    ///
    /// # Safety
    ///
    /// The address is of a function that writes the output and reads as
    /// many buffers as `order` has, of the sizes its manifest gave. The
    /// output and every input must be valid for those sizes, and the output
    /// borrowed uniquely.
    pub(super) unsafe fn call(&self, output: *mut u32, inputs: &[In]) {
        assert_eq!(inputs.len(), self.order.len());
        // What a kernel writes is never what it reads: tinygrad wrote it to
        // be given buffers that do not overlap.
        assert!(inputs.iter().all(|&input| !std::ptr::eq(input, output)));
        let mut a = [std::ptr::null::<u32>(); MAX_INPUTS];
        for (place, &which) in self.order.iter().enumerate() {
            a[place] = inputs[usize::from(which)];
        }
        let address = self.address.get();
        // SAFETY: the caller's, with the function's type chosen by how many
        // buffers it reads, which `new` holds to these six.
        unsafe {
            match self.order.len() {
                2 => std::mem::transmute::<*mut c_void, Kernel2>(address)(output, a[0], a[1]),
                3 => std::mem::transmute::<*mut c_void, Kernel3>(address)(output, a[0], a[1], a[2]),
                4 => std::mem::transmute::<*mut c_void, Kernel4>(address)(
                    output, a[0], a[1], a[2], a[3],
                ),
                6 => std::mem::transmute::<*mut c_void, Kernel6>(address)(
                    output, a[0], a[1], a[2], a[3], a[4], a[5],
                ),
                8 => std::mem::transmute::<*mut c_void, Kernel8>(address)(
                    output, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                ),
                _ => std::mem::transmute::<*mut c_void, Kernel18>(address)(
                    output, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10],
                    a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                ),
            }
        }
    }
}

/// The order a kernel takes `takes` in, if its manifest entry writes
/// `output` values and reads each of `takes` once and nothing else.
pub(super) fn order_of(
    kernel: &KernelJson,
    output: usize,
    takes: &[ArgumentJson],
) -> Option<Vec<u8>> {
    let (first, inputs) = kernel.arguments.split_first()?;
    if *first != ArgumentJson::uint32("output", output) || inputs.len() != takes.len() {
        return None;
    }
    let mut seen = vec![false; takes.len()];
    let mut order = Vec::with_capacity(takes.len());
    for argument in inputs {
        let which = takes.iter().position(|known| known == argument)?;
        if std::mem::replace(&mut seen[which], true) {
            return None;
        }
        order.push(which as u8);
    }
    Some(order)
}

/// The rows of a kernel's manifest entry, if they are of a block this
/// prover does and the entry has no layer.
fn rows_of(kernel: &KernelJson, what: &str) -> Result<usize, String> {
    let (name, log_rows) = (&kernel.function, kernel.log_size);
    if !BLOCK_LOG_ROWS.contains(&log_rows) || kernel.layer.is_some() {
        return Err(format!(
            "{name}: no {what} of 2^{log_rows} rows; they are of 2^4, 2^8 and 2^12, and have no \
             layer"
        ));
    }
    Ok(1 << log_rows)
}

/// What a fold's manifest entry is, if it is one this prover can launch.
pub(super) fn fold_of(kernel: &KernelJson, kind: Fold) -> Result<(Wanted, String), String> {
    let rows = rows_of(kernel, "fold")?;
    let mut takes: Vec<ArgumentJson> = (0..COORDINATES)
        .map(|c| ArgumentJson::uint32(&format!("values_{c}"), 2 * rows))
        .collect();
    takes.push(ArgumentJson::uint32("twiddles", kind.twiddles(rows)));
    takes.push(ArgumentJson::uint32("alpha", COORDINATES));
    let name = &kernel.function;
    let order = order_of(kernel, COORDINATES * rows, &takes)
        .ok_or_else(|| format!("{name} does not take what a fold into {rows} rows takes"))?;
    let described = match kind {
        Fold::Line => format!("the fold of a line into {rows} rows"),
        Fold::CircleIntoLine => format!("the fold of a circle into {rows} rows"),
    };
    Ok((Wanted::Fold(kind, kernel.log_size, order), described))
}

/// What a numerators kernel's manifest entry is, if it is one this prover
/// can launch. How many columns it adds is how many it takes.
pub(super) fn numerators_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let rows = rows_of(kernel, "sum of numerators")?;
    let name = &kernel.function;
    let columns = kernel.arguments.len().saturating_sub(3);
    if !NUMERATOR_COLUMNS.contains(&columns) {
        return Err(format!(
            "{name}: no sum of {columns} columns' numerators; they are of 16, 4 and 1"
        ));
    }
    let mut takes = vec![
        ArgumentJson::uint32("carry", COORDINATES * rows),
        ArgumentJson::uint32("coefficients", COORDINATES * columns),
    ];
    takes.extend((0..columns).map(|k| ArgumentJson::uint32(&format!("column_{k}"), rows)));
    let order = order_of(kernel, COORDINATES * rows, &takes).ok_or_else(|| {
        format!("{name} does not take what a sum of {columns} columns' numerators takes")
    })?;
    Ok((
        Wanted::Numerators(kernel.log_size, columns, order),
        format!("the numerators of {columns} columns of {rows} rows"),
    ))
}

/// What a quotient kernel's manifest entry is, if it is one this prover can
/// launch.
pub(super) fn quotient_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let rows = rows_of(kernel, "quotient")?;
    let mut takes = vec![ArgumentJson::uint32("carry", COORDINATES * rows)];
    takes.extend((0..COORDINATES).map(|c| ArgumentJson::uint32(&format!("numerator_{c}"), rows)));
    takes.push(ArgumentJson::uint32("x", rows));
    takes.push(ArgumentJson::uint32("y", rows));
    takes.push(ArgumentJson::uint32("constants", QUOTIENT_CONSTANTS));
    let name = &kernel.function;
    let order = order_of(kernel, COORDINATES * rows, &takes)
        .ok_or_else(|| format!("{name} does not take what a quotient of {rows} rows takes"))?;
    Ok((
        Wanted::Quotient(kernel.log_size, order),
        format!("the quotient of {rows} rows"),
    ))
}

/// One sample point's part of the quotient.
pub struct QuotientTerm<'a> {
    /// The four coordinates of the point's accumulated numerators: a power
    /// of two of rows, as many as the quotient or fewer. With fewer, each
    /// pair of them is a run of the quotient's rows: the proof library's
    /// lifting.
    pub numerators: [&'a [u32]; COORDINATES],
    /// What the kernel takes of the point: see `combine_quotients` in
    /// `python/tinystark/kernels.py`.
    pub constants: [u32; QUOTIENT_CONSTANTS],
}

/// The block a column of `rows` rows is done in, as a power of two.
fn block_log(rows: usize) -> u32 {
    let log_rows = rows.ilog2();
    BLOCK_LOG_ROWS
        .into_iter()
        .find(|&log_block| log_block <= log_rows)
        .expect("a column of 16 rows or more")
}

/// `rows` as a number of rows a kernel here can write: a power of two, 16
/// at least.
fn checked_rows(rows: usize, what: &str) -> Result<usize, String> {
    if !rows.is_power_of_two() || rows < 1 << MIN_SECURE_LOG_ROWS {
        return Err(format!(
            "{what} of {rows} rows: a power of two of them, 16 at least"
        ));
    }
    Ok(rows)
}

/// `work` on every block, each of the threads with a run of blocks that are
/// next to one another: a thread then writes its own stretch of a column.
fn in_runs(blocks: usize, rows: usize, threads: usize, work: impl Fn(Range<usize>) + Sync) {
    in_runs_of(blocks, rows >> THREAD_LOG_ROWS, threads, work)
}

/// `work` on every block, on `most` threads at most, each with a run of
/// blocks that are next to one another.
pub(super) fn in_runs_of(
    blocks: usize,
    most: usize,
    threads: usize,
    work: impl Fn(Range<usize>) + Sync,
) {
    let threads = threads.clamp(1, most.max(1)).min(blocks);
    if threads <= 1 {
        return work(0..blocks);
    }
    std::thread::scope(|scope| {
        for thread in 0..threads {
            let run = blocks * thread / threads..blocks * (thread + 1) / threads;
            let work = &work;
            scope.spawn(move || work(run));
        }
    });
}

/// A block's four coordinates, as a kernel wrote them one after another,
/// copied to the block's place in each of the four columns.
///
/// # Safety
///
/// Each of `columns` must be valid for writes of the block at `at`, and no
/// other thread may hold that stretch.
pub(super) unsafe fn copy_out(
    wrote: &[u32],
    columns: [*mut u32; COORDINATES],
    at: usize,
    block: usize,
) {
    for (c, column) in columns.into_iter().enumerate() {
        // SAFETY: the caller's; the source is a slice of this thread's.
        unsafe {
            std::ptr::copy_nonoverlapping(wrote[c * block..].as_ptr(), column.add(at), block);
        }
    }
}

impl KernelPack {
    /// Whether the pack has every kernel of FRI's quotients and folds.
    pub fn has_secure(&self) -> bool {
        BLOCK_LOG_ROWS.into_iter().all(|log_rows| {
            self.folds.contains_key(&(Fold::Line, log_rows))
                && self.folds.contains_key(&(Fold::CircleIntoLine, log_rows))
                && self.quotients.contains_key(&log_rows)
                && NUMERATOR_COLUMNS
                    .into_iter()
                    .all(|columns| self.numerators.contains_key(&(log_rows, columns)))
        })
    }

    /// How much this pack's kernels have done of each: rows written by a
    /// fold; rows of a column added into a sum of numerators; and rows of a
    /// sample point's term added into a quotient.
    pub fn secure_rows(&self) -> (u64, u64, u64) {
        let [folded, numerators, quotients] = &self.secure_rows;
        (
            folded.load(Ordering::Relaxed),
            numerators.load(Ordering::Relaxed),
            quotients.load(Ordering::Relaxed),
        )
    }

    /// Each pair of `values` folded into one of `folded`:
    /// `(v0 + v1) + alpha (v0 - v1) t`, with `t` the pair's twiddle.
    ///
    /// `values` and `folded` are the four coordinates of a column of the
    /// extension field, values in `[0, P]`; `folded` is half as long, a
    /// power of two of at least 16 rows, and what is written to it is below
    /// P. `twiddles` are doubled, as the proof library's SIMD backend keeps
    /// them: for a line, one for each pair; for a circle, the first of its
    /// domain's line twiddles, half as many. `alpha` is below P.
    pub fn fold(
        &self,
        kind: Fold,
        values: [&[u32]; COORDINATES],
        twiddles: &[u32],
        alpha: [u32; COORDINATES],
        folded: [&mut [u32]; COORDINATES],
        threads: usize,
    ) -> Result<(), String> {
        let rows = checked_rows(folded[0].len(), "a fold")?;
        if folded.iter().any(|column| column.len() != rows)
            || values.iter().any(|column| column.len() != 2 * rows)
        {
            return Err(format!(
                "a fold into {rows} rows reads {} of each coordinate and writes {rows}",
                2 * rows
            ));
        }
        if twiddles.len() != kind.twiddles(rows) {
            return Err(format!(
                "{} twiddles for a fold into {rows} rows, which takes {}",
                twiddles.len(),
                kind.twiddles(rows)
            ));
        }
        let log_block = block_log(rows);
        let Some(kernel) = self.folds.get(&(kind, log_block)) else {
            return Err(format!(
                "the kernel pack has no fold of {kind:?} into 2^{log_block} rows: write the \
                 kernels again"
            ));
        };
        let block = 1usize << log_block;
        let per_block = kind.twiddles(block);
        let out = Shared(folded.map(|column| column.as_mut_ptr()));
        in_runs(rows / block, rows, threads, |run| {
            let mut wrote = vec![0u32; COORDINATES * block];
            for index in run {
                let (from, to) = (2 * block * index, 2 * block * (index + 1));
                let inputs = [
                    values[0][from..to].as_ptr(),
                    values[1][from..to].as_ptr(),
                    values[2][from..to].as_ptr(),
                    values[3][from..to].as_ptr(),
                    twiddles[per_block * index..per_block * (index + 1)].as_ptr(),
                    alpha.as_ptr(),
                ];
                // SAFETY: the kernel reads `2 * block` of each coordinate,
                // the block's twiddles and four of `alpha`, and writes four
                // blocks, which is what its manifest said and `open`
                // checked: the slices are of those lengths. The block's
                // place in each column is this thread's alone: the runs do
                // not meet, and the columns are borrowed uniquely for the
                // whole of this call.
                unsafe {
                    kernel.call(wrote.as_mut_ptr(), &inputs);
                    copy_out(&wrote, out.get(), block * index, block);
                }
            }
        });
        self.secure_rows[0].fetch_add(rows as u64, Ordering::Relaxed);
        Ok(())
    }

    /// `start` plus each of `columns` times its coefficient, at every row
    /// of `sums`: a sample point's numerators.
    ///
    /// `sums` are the four coordinates of the result, a power of two of at
    /// least 16 rows, and what is written is below P. Each column has that
    /// many values or more, in `[0, P]`, and its first are read.
    /// `coefficients` are a column's four each, and `start`'s four, below
    /// P.
    pub fn accumulate_numerators(
        &self,
        columns: &[&[u32]],
        coefficients: &[[u32; COORDINATES]],
        start: [u32; COORDINATES],
        sums: [&mut [u32]; COORDINATES],
        threads: usize,
    ) -> Result<(), String> {
        let rows = checked_rows(sums[0].len(), "a sum of numerators")?;
        if sums.iter().any(|column| column.len() != rows) {
            return Err("the four coordinates of a sum are of one length".into());
        }
        if columns.len() != coefficients.len() {
            return Err(format!(
                "{} columns and {} coefficients",
                columns.len(),
                coefficients.len()
            ));
        }
        if let Some(short) = columns.iter().find(|column| column.len() < rows) {
            return Err(format!(
                "a column of {} values in a sum over {rows} rows",
                short.len()
            ));
        }
        let log_block = block_log(rows);
        let block = 1usize << log_block;
        // The columns in groups a kernel takes: sixteens, then fours, then
        // ones.
        let mut groups = Vec::new();
        let mut at = 0;
        for count in NUMERATOR_COLUMNS {
            let Some(kernel) = self.numerators.get(&(log_block, count)) else {
                return Err(format!(
                    "the kernel pack has no sum of {count} columns' numerators over \
                     2^{log_block} rows: write the kernels again"
                ));
            };
            while columns.len() - at >= count {
                groups.push((kernel, at, count));
                at += count;
            }
        }
        let flat: Vec<u32> = coefficients.iter().flatten().copied().collect();
        let out = Shared(sums.map(|column| column.as_mut_ptr()));
        in_runs(rows / block, rows, threads, |run| {
            // Two places for the sum, written in turn: what a kernel writes
            // is never what it reads.
            let mut sums = [
                vec![0u32; COORDINATES * block],
                vec![0u32; COORDINATES * block],
            ];
            for index in run {
                let rows = block * index..block * (index + 1);
                for (c, value) in start.into_iter().enumerate() {
                    sums[0][c * block..(c + 1) * block].fill(value);
                }
                let mut held = 0;
                for &(kernel, at, count) in &groups {
                    let (first, second) = sums.split_at_mut(1);
                    let (carry, into) = if held == 0 {
                        (&first[0], &mut second[0])
                    } else {
                        (&second[0], &mut first[0])
                    };
                    let mut inputs = [std::ptr::null::<u32>(); MAX_INPUTS];
                    inputs[0] = carry.as_ptr();
                    inputs[1] = flat[COORDINATES * at..COORDINATES * (at + count)].as_ptr();
                    for (place, column) in columns[at..at + count].iter().enumerate() {
                        inputs[2 + place] = column[rows.clone()].as_ptr();
                    }
                    // SAFETY: the kernel reads four blocks of the carry,
                    // four coefficients for each of its columns and a block
                    // of each column, and writes four blocks, which is what
                    // its manifest said and `open` checked: the slices are
                    // of those lengths, and the two sums are two buffers.
                    unsafe { kernel.call(into.as_mut_ptr(), &inputs[..2 + count]) };
                    held = 1 - held;
                }
                // SAFETY: the block's place in each column is this thread's
                // alone, and the columns are borrowed uniquely for the
                // whole of this call.
                unsafe { copy_out(&sums[held], out.get(), rows.start, block) };
            }
        });
        self.secure_rows[1].fetch_add((rows * columns.len()) as u64, Ordering::Relaxed);
        Ok(())
    }

    /// The sum over `terms` of a sample point's numerators, less the
    /// point's first linear term times the row's `y`, over the point's
    /// denominator at the row: FRI's quotient at every row of `quotients`.
    ///
    /// `quotients` are the four coordinates of the result, a power of two
    /// of at least 16 rows, and what is written is below P. `x` and `y` are
    /// the coordinates of each row's point of the domain, in `[0, P]`.
    pub fn combine_quotients(
        &self,
        terms: &[QuotientTerm<'_>],
        x: &[u32],
        y: &[u32],
        quotients: [&mut [u32]; COORDINATES],
        threads: usize,
    ) -> Result<(), String> {
        let rows = checked_rows(quotients[0].len(), "a quotient")?;
        if quotients.iter().any(|column| column.len() != rows) || x.len() != rows || y.len() != rows
        {
            return Err(format!(
                "a quotient of {rows} rows has that many of each coordinate and of each of the \
                 domain's"
            ));
        }
        // How many of the quotient's rows each pair of a term's numerators
        // is lifted to, as a power of two.
        let mut log_ratios = Vec::with_capacity(terms.len());
        for term in terms {
            let held = term.numerators[0].len();
            let fits = held.is_power_of_two() && (2..=rows).contains(&held);
            if !fits || term.numerators.iter().any(|column| column.len() != held) {
                return Err(format!(
                    "numerators of {held} rows for a quotient of {rows}: a power of two, 2 at \
                     least and no more than the quotient"
                ));
            }
            log_ratios.push((rows / held).ilog2());
        }
        let log_block = block_log(rows);
        let Some(kernel) = self.quotients.get(&log_block) else {
            return Err(format!(
                "the kernel pack has no quotient of 2^{log_block} rows: write the kernels again"
            ));
        };
        let block = 1usize << log_block;
        let out = Shared(quotients.map(|column| column.as_mut_ptr()));
        in_runs(rows / block, rows, threads, |run| {
            let mut sums = [
                vec![0u32; COORDINATES * block],
                vec![0u32; COORDINATES * block],
            ];
            let mut lifts: [Vec<u32>; COORDINATES] = std::array::from_fn(|_| vec![0u32; block]);
            for index in run {
                let rows = block * index..block * (index + 1);
                sums[0].fill(0);
                let mut held = 0;
                for (term, &log_ratio) in terms.iter().zip(&log_ratios) {
                    let numerators: [In; COORDINATES] = if log_ratio == 0 {
                        term.numerators.map(|column| column[rows.clone()].as_ptr())
                    } else {
                        for (lift, column) in lifts.iter_mut().zip(term.numerators) {
                            for (place, row) in lift.iter_mut().zip(rows.clone()) {
                                *place = column[lifted(row, log_ratio)];
                            }
                        }
                        std::array::from_fn(|c| lifts[c].as_ptr())
                    };
                    let (first, second) = sums.split_at_mut(1);
                    let (carry, into) = if held == 0 {
                        (&first[0], &mut second[0])
                    } else {
                        (&second[0], &mut first[0])
                    };
                    let inputs = [
                        carry.as_ptr(),
                        numerators[0],
                        numerators[1],
                        numerators[2],
                        numerators[3],
                        x[rows.clone()].as_ptr(),
                        y[rows.clone()].as_ptr(),
                        term.constants.as_ptr(),
                    ];
                    // SAFETY: the kernel reads four blocks of the carry, a
                    // block of each coordinate of the numerators and of
                    // each of the domain's, and ten constants, and writes
                    // four blocks, which is what its manifest said and
                    // `open` checked: the slices and the lifted blocks are
                    // of those lengths, and the two sums are two buffers.
                    unsafe { kernel.call(into.as_mut_ptr(), &inputs) };
                    held = 1 - held;
                }
                // SAFETY: the block's place in each column is this thread's
                // alone, and the columns are borrowed uniquely for the
                // whole of this call.
                unsafe { copy_out(&sums[held], out.get(), rows.start, block) };
            }
        });
        self.secure_rows[2].fetch_add((rows * terms.len()) as u64, Ordering::Relaxed);
        Ok(())
    }
}
