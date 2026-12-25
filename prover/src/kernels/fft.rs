//! The proof library's `interpolate` and `evaluate`, the circle FFT over
//! M31 in both directions, on the layer kernels tinygrad wrote.
//!
//! A layer combines values `2^i` apart, each pair with a twiddle. A kernel
//! is one layer of a column of one size, and the pack has them for columns
//! of 2^5 to 2^14 values. This file does a column of any size with them,
//! and does no arithmetic of its own: it moves values to where a kernel
//! reads them.
//!
//! **A large column is done in pieces that fit a core's cache.** Its layers
//! are taken a group at a time, in *passes*:
//!
//! - The lowest 14 layers only combine values inside a block of 2^14, so
//!   each block is taken through all of them by the kernels of that size.
//! - The layers above combine values far apart, and their twiddles do not
//!   depend on a value's low bits. Up to ten of them are taken together:
//!   the rows they combine are gathered side by side into a buffer of 2^14
//!   values, the kernels of size 2^14 are run on it, and the values are put
//!   back. So memory is read and written once for each pass, and not once
//!   for each layer.
//!
//! **The values are the SIMD backend's, bit for bit.** That backend holds
//! values in `[0, P]`, where P stands for zero, and its results hold P in
//! places its arithmetic decides. Every butterfly here is the same function
//! of the same values as that backend's, whatever the order they are done
//! in, so the same places hold P. It also keeps the coefficients of a
//! polynomial of more than 2^16 terms in an order of its own, its vectors of
//! 16 transposed; coefficients are read and written in that order here, so
//! that a polynomial is the same bytes on both backends.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::{ArgumentJson, KernelJson, KernelPack, Shared, Wanted};

/// The smallest column the kernels are for: 2^5 values, which is the
/// smallest the proof library's SIMD backend uses its own FFT for.
pub const MIN_FFT_LOG_SIZE: u32 = 5;
/// The largest column a kernel is for, and the size of the pieces a larger
/// one is done in: 2^14 values, which with the buffer they are written to
/// is 128 kB, inside the cache each core has to itself on the machines this
/// was tried on.
pub const BLOCK_LOG_SIZE: u32 = 14;
const MAX_LOG_SIZE: u32 = 30;

/// The proof library's SIMD backend holds a column in vectors of 2^4.
const VECTOR_LOG: u32 = 4;
const VECTOR: usize = 1 << VECTOR_LOG;
/// Up to this size it holds a polynomial's coefficients in their natural
/// order, and above it with its vectors transposed.
const NATURAL_LOG_SIZE: u32 = 16;
/// The most layers a pass above the lowest takes. With ten, the rows it
/// gathers are runs of at least 16 values, a whole vector.
const MAX_UPPER_LAYERS: u32 = BLOCK_LOG_SIZE - VECTOR_LOG;
/// A column is handed to more than one thread only if each gets at least
/// this many values: starting a thread costs more than a small transform.
const THREAD_LOG_VALUES: u32 = 16;

/// Which way the FFT goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Direction {
    /// From coefficients to evaluations: the proof library's `evaluate`.
    Evaluate,
    /// From evaluations to coefficients: its `interpolate`.
    Interpolate,
}

impl Direction {
    const fn name(self) -> &'static str {
        match self {
            Self::Evaluate => "evaluate",
            Self::Interpolate => "interpolate",
        }
    }
}

/// A layer's kernel, and `scale`'s: the values out, the values in, and the
/// layer's twiddles or the one factor.
pub(super) type Layer = unsafe extern "C" fn(*mut u32, *const u32, *const u32);

/// What a layer's manifest entry is, if it is one this prover can launch.
pub(super) fn layer_of(
    kernel: &KernelJson,
    direction: Direction,
) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let Some(layer) = kernel.layer else {
        return Err(format!("{name}: a layer of the FFT, of no layer"));
    };
    let log_size = kernel.log_size;
    if !(MIN_FFT_LOG_SIZE..=BLOCK_LOG_SIZE).contains(&log_size) || layer >= log_size {
        return Err(format!("{name}: no layer {layer} of size 2^{log_size}"));
    }
    let n = 1usize << log_size;
    let takes = [
        ArgumentJson::uint32("output", n),
        ArgumentJson::uint32("values", n),
        // Layer 0 is given layer 1's twiddles.
        ArgumentJson::uint32("twiddles", n >> (layer.max(1) + 1)),
    ];
    if kernel.arguments != takes {
        return Err(format!(
            "{name} does not take what layer {layer} of size 2^{log_size} takes"
        ));
    }
    Ok((
        Wanted::Layer(direction, log_size, layer),
        format!("layer {layer} of {} at size 2^{log_size}", direction.name()),
    ))
}

/// What a `scale`'s manifest entry is, if it is one this prover can launch.
pub(super) fn scale_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let log_size = kernel.log_size;
    if !(MIN_FFT_LOG_SIZE..=BLOCK_LOG_SIZE).contains(&log_size) || kernel.layer.is_some() {
        return Err(format!(
            "{name}: no scale of size 2^{log_size}; they are of 2^{MIN_FFT_LOG_SIZE} to \
             2^{BLOCK_LOG_SIZE}, and have no layer"
        ));
    }
    let n = 1usize << log_size;
    let takes = [
        ArgumentJson::uint32("output", n),
        ArgumentJson::uint32("values", n),
        ArgumentJson::uint32("factor", 1),
    ];
    if kernel.arguments != takes {
        return Err(format!(
            "{name} does not take what a scale of size 2^{log_size} takes"
        ));
    }
    Ok((
        Wanted::Scale(log_size),
        format!("the scale of size 2^{log_size}"),
    ))
}

// ---------------------------------------------------------------------------
// What is asked for
// ---------------------------------------------------------------------------

/// One column to interpolate: the proof library's `interpolate`.
pub struct Interpolation<'a> {
    /// The evaluations on the domain, in bit-reversed order, each in
    /// `[0, P]`: a power of two of them, 2^5 at least. **They are used as
    /// working space**, and hold nothing of use afterwards.
    pub values: &'a mut [u32],
    /// Where the coefficients are written, as many: each below P, in the
    /// order the proof library's SIMD backend keeps them in.
    pub coefficients: &'a mut [u32],
    /// The inverses of the domain's twiddles, a layer to a slice from
    /// layer 1 up, each doubled, as the proof library's
    /// `domain_line_twiddles_from_tree` gives them from its SIMD backend's
    /// tree.
    pub line: Vec<&'a [u32]>,
    /// The inverse of the number of values, as a field element below P.
    pub inverse_size: u32,
}

/// One polynomial to evaluate: the proof library's `evaluate_into`.
pub struct Evaluation<'a> {
    /// The coefficients, each in `[0, P]`, in the order the proof library's
    /// SIMD backend keeps them in: a power of two of them, 2^5 at least.
    pub coefficients: &'a [u32],
    /// Where the evaluations on the domain are written, in bit-reversed
    /// order: as many as the coefficients, or a power of two times as many.
    /// Each is in `[0, P]`, and is P exactly where the SIMD backend's is.
    pub evaluations: &'a mut [u32],
    /// The twiddles of the domain the evaluations are on, as for
    /// [`Interpolation::line`].
    pub line: Vec<&'a [u32]>,
}

/// The twiddles of a domain of `2^log_size` points are a slice for each
/// layer from 1 up, halving.
fn check_line(line: &[&[u32]], log_size: u32) -> Result<(), String> {
    let right = line.len() == log_size as usize - 1
        && line
            .iter()
            .enumerate()
            .all(|(index, layer)| layer.len() == 1 << (log_size as usize - 2 - index));
    if right {
        Ok(())
    } else {
        Err(format!(
            "the twiddles are not those of a domain of 2^{log_size} points"
        ))
    }
}

fn log_size_of(len: usize, what: &str) -> Result<u32, String> {
    let log_size = len.checked_ilog2().unwrap_or(0);
    if !len.is_power_of_two() || !(MIN_FFT_LOG_SIZE..=MAX_LOG_SIZE).contains(&log_size) {
        return Err(format!(
            "{len} {what}: the kernels are for a power of two of them, from \
             2^{MIN_FFT_LOG_SIZE} to 2^{MAX_LOG_SIZE}"
        ));
    }
    Ok(log_size)
}

// ---------------------------------------------------------------------------
// Passes
// ---------------------------------------------------------------------------

/// The layers `first..first + count` of a transform, done together.
#[derive(Clone, Copy, Debug)]
struct Pass {
    first: u32,
    count: u32,
}

/// The passes of a transform of `2^log_size` values, from the lowest
/// layers up.
fn passes(log_size: u32) -> Vec<Pass> {
    let mut passes = vec![Pass {
        first: 0,
        count: log_size.min(BLOCK_LOG_SIZE),
    }];
    let mut done = passes[0].count;
    while done < log_size {
        let count = (log_size - done).min(MAX_UPPER_LAYERS);
        passes.push(Pass { first: done, count });
        done += count;
    }
    passes
}

impl Pass {
    /// The size of the kernels the pass is done with, as a power of two.
    const fn kernel_log(self) -> u32 {
        if self.first == 0 {
            self.count
        } else {
            BLOCK_LOG_SIZE
        }
    }

    /// How many values of each row a piece of the pass takes, as a power of
    /// two: one for the lowest pass, whose pieces are blocks as they lie.
    const fn width_log(self) -> u32 {
        self.kernel_log() - self.count
    }
}

/// The order a buffer's vectors of 16 are in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Natural,
    /// As the proof library's `transpose_vecs` leaves them: with the high
    /// and the low half of each vector's index exchanged.
    Transposed,
}

/// Where vector `index` of `2^bits` is after the proof library's
/// `transpose_vecs`: the index's high half and its low half exchanged, and
/// the middle bit of an odd number of bits left where it is.
const fn transposed(index: usize, bits: u32) -> usize {
    let half = bits / 2;
    let low = index & ((1 << half) - 1);
    let high = index >> (bits - half);
    let middle = index & (((1 << (bits - half)) - 1) ^ ((1 << half) - 1));
    (low << (bits - half)) | middle | high
}

/// One kernel to launch on a piece.
#[derive(Clone, Copy)]
enum Step {
    /// A layer's kernel, of the pass's layer `first + offset`.
    Layer(Layer, u32),
    Scale(Layer),
}

/// One pass over one transform.
#[derive(Clone, Copy)]
struct Round<'a> {
    log_size: u32,
    pass: Pass,
    line: &'a [&'a [u32]],
    /// The kernels to launch on each piece, in turn.
    steps: &'a [Step],
    from: *const u32,
    from_order: Order,
    to: *mut u32,
    to_order: Order,
    /// What `scale` multiplies by.
    factor: *const u32,
}

/// A thread's working space: three buffers of a block each.
struct Scratch {
    gathered: Vec<u32>,
    turn: [Vec<u32>; 2],
}

impl Scratch {
    fn new() -> Self {
        let block = || vec![0u32; 1 << BLOCK_LOG_SIZE];
        Self {
            gathered: block(),
            turn: [block(), block()],
        }
    }
}

impl Round<'_> {
    const fn pieces(&self) -> usize {
        1 << (self.log_size - self.pass.count - self.pass.width_log())
    }

    /// The twiddles the layer `first + offset` has for block `block` of the
    /// pass, which are what the kernel for it takes.
    fn twiddles(&self, offset: u32, block: usize) -> *const u32 {
        let layer = self.pass.first + offset;
        // Layer 0's kernel takes layer 1's twiddles.
        let from = layer.max(1);
        let shift = self.pass.first + self.pass.count - from - 1;
        let slice = self.line[from as usize - 1];
        slice[block << shift..(block + 1) << shift].as_ptr()
    }

    /// The kernels of the pass in turn, from `input`: each reads what the
    /// one before wrote. The last writes `last` if it is given, and the
    /// result is returned where it is.
    ///
    /// # Safety
    ///
    /// `input` is a block of the pass's kernel size that is not the
    /// scratch's. `last` is one too, and is not `input` unless the pass has
    /// two steps or more.
    unsafe fn launch(
        &self,
        block: usize,
        input: *const u32,
        last: Option<*mut u32>,
        turn: &mut [Vec<u32>; 2],
    ) -> *const u32 {
        let mut from = input;
        for (index, step) in self.steps.iter().enumerate() {
            let to = match last {
                Some(last) if index + 1 == self.steps.len() => last,
                _ => turn[index % 2].as_mut_ptr(),
            };
            // A kernel is told that what it writes is none of what it
            // reads. A layer's happens to give the same values written over
            // its own input, so only this says when the promise is broken.
            assert!(!std::ptr::eq(from, to), "a kernel given one buffer twice");
            // SAFETY: `from` and `to` are blocks of the size the kernel was
            // written for, and are two buffers: the scratch's two are
            // written in turn, the input is neither, and the last is only
            // written when what is read is the scratch's. The twiddles are
            // as many as the kernel takes, which `twiddles` slices, and the
            // factor is one value.
            match *step {
                Step::Layer(function, offset) => function(to, from, self.twiddles(offset, block)),
                Step::Scale(function) => function(to, from, self.factor),
            }
            from = to;
        }
        from
    }

    /// Where row `row` of piece `piece` begins in a buffer in natural
    /// order: a run of the pass's width.
    const fn place(&self, piece: usize, row: usize) -> usize {
        let Pass { first, count } = self.pass;
        let chunks_log = first - self.pass.width_log();
        let (block, chunk) = (piece >> chunks_log, piece & ((1 << chunks_log) - 1));
        (block << (first + count)) | (row << first) | (chunk << self.pass.width_log())
    }

    /// One piece of the pass.
    ///
    /// # Safety
    ///
    /// `from` and `to` are buffers of `2^log_size` values, the same one or
    /// two that do not overlap, and no other thread is at this piece.
    unsafe fn piece(&self, piece: usize, scratch: &mut Scratch) {
        let kernel = 1usize << self.pass.kernel_log();
        if self.pass.first == 0 {
            // A block as it lies, and written back where it lies if the pass
            // is done in place: the lowest pass has five layers at least, so
            // the kernel that writes the block is never the one that read
            // it.
            let (input, output) = (self.from.add(piece * kernel), self.to.add(piece * kernel));
            self.launch(piece, input, Some(output), &mut scratch.turn);
            return;
        }
        let width = 1usize << self.pass.width_log();
        let rows = 1usize << self.pass.count;
        let vector_bits = self.log_size - VECTOR_LOG;
        let gathered = scratch.gathered.as_mut_ptr();
        for row in 0..rows {
            let natural = self.place(piece, row);
            match self.from_order {
                Order::Natural => {
                    std::ptr::copy_nonoverlapping(
                        self.from.add(natural),
                        gathered.add(row * width),
                        width,
                    );
                }
                Order::Transposed => {
                    for vector in 0..width / VECTOR {
                        let at = transposed((natural >> VECTOR_LOG) + vector, vector_bits);
                        std::ptr::copy_nonoverlapping(
                            self.from.add(at << VECTOR_LOG),
                            gathered.add(row * width + vector * VECTOR),
                            VECTOR,
                        );
                    }
                }
            }
        }
        let block = piece >> (self.pass.first - self.pass.width_log());
        let made = self.launch(block, gathered, None, &mut scratch.turn);
        for row in 0..rows {
            let natural = self.place(piece, row);
            match self.to_order {
                Order::Natural => {
                    std::ptr::copy_nonoverlapping(
                        made.add(row * width),
                        self.to.add(natural),
                        width,
                    );
                }
                Order::Transposed => {
                    for vector in 0..width / VECTOR {
                        let at = transposed((natural >> VECTOR_LOG) + vector, vector_bits);
                        std::ptr::copy_nonoverlapping(
                            made.add(row * width + vector * VECTOR),
                            self.to.add(at << VECTOR_LOG),
                            VECTOR,
                        );
                    }
                }
            }
        }
    }

    /// Every piece of the pass, on up to `threads` threads.
    ///
    /// # Safety
    ///
    /// As for [`Round::piece`], for every piece: `from` and `to` are
    /// buffers of `2^log_size` values that nothing else reads or writes
    /// until this returns.
    unsafe fn run(&self, threads: usize, scratch: &mut Scratch) {
        let pieces = self.pieces();
        let workers = threads
            .min(pieces)
            .min((1usize << self.log_size) >> THREAD_LOG_VALUES);
        if workers <= 1 {
            for piece in 0..pieces {
                self.piece(piece, scratch);
            }
            return;
        }
        // The pieces of a pass read and write places that are each one
        // piece's, in both orders. Each thread takes a run of pieces that
        // lie next to one another: neighbouring pieces write neighbouring
        // places, and threads that each took one would all be writing the
        // same pages of memory at once.
        let round = Shared(*self);
        std::thread::scope(|scope| {
            for worker in 0..workers {
                scope.spawn(move || {
                    let round = round.get();
                    let mut scratch = Scratch::new();
                    for piece in worker * pieces / workers..(worker + 1) * pieces / workers {
                        round.piece(piece, &mut scratch);
                    }
                });
            }
        });
    }
}

// ---------------------------------------------------------------------------
// The two transforms
// ---------------------------------------------------------------------------

impl KernelPack {
    /// Whether the pack has every layer of both directions, and `scale`, at
    /// every size a column may need.
    pub fn has_fft(&self) -> bool {
        (MIN_FFT_LOG_SIZE..=BLOCK_LOG_SIZE).all(|log_size| {
            self.scales.contains_key(&log_size)
                && [Direction::Evaluate, Direction::Interpolate]
                    .into_iter()
                    .all(|direction| {
                        (0..log_size)
                            .all(|layer| self.layers.contains_key(&(direction, log_size, layer)))
                    })
        })
    }

    /// How many values this pack's kernels have taken through a whole
    /// `evaluate`, and how many through a whole `interpolate`.
    pub fn transformed(&self) -> (u64, u64) {
        (
            self.transformed[0].load(Ordering::Relaxed),
            self.transformed[1].load(Ordering::Relaxed),
        )
    }

    /// The kernels of a pass in the order they are launched in.
    fn steps(&self, direction: Direction, pass: Pass, scaled: bool) -> Result<Vec<Step>, String> {
        let kernel_log = pass.kernel_log();
        let layer = |offset: u32| -> Result<Step, String> {
            // The pass's lowest layer is the kernels' layer of its width.
            let layer = pass.width_log() + offset;
            self.layers
                .get(&(direction, kernel_log, layer))
                .map(|&function| Step::Layer(function, offset))
                .ok_or_else(|| {
                    format!(
                        "the kernel pack has no layer {layer} of {} at size 2^{kernel_log}: \
                         write the kernels again",
                        direction.name()
                    )
                })
        };
        let mut steps: Vec<Step> = match direction {
            Direction::Evaluate => (0..pass.count).rev().map(layer).collect::<Result<_, _>>()?,
            Direction::Interpolate => (0..pass.count).map(layer).collect::<Result<_, _>>()?,
        };
        if scaled {
            let function = self.scales.get(&kernel_log).ok_or_else(|| {
                format!(
                    "the kernel pack has no scale of size 2^{kernel_log}: write the kernels again"
                )
            })?;
            steps.push(Step::Scale(*function));
        }
        Ok(steps)
    }

    fn interpolate_one(
        &self,
        column: &mut Interpolation<'_>,
        threads: usize,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let log_size = log_size_of(column.values.len(), "values to interpolate")?;
        if column.coefficients.len() != column.values.len() {
            return Err(format!(
                "{} places for the coefficients of {} values",
                column.coefficients.len(),
                column.values.len()
            ));
        }
        check_line(&column.line, log_size)?;
        let passes = passes(log_size);
        let last = passes.len() - 1;
        let steps: Vec<Vec<Step>> = passes
            .iter()
            .enumerate()
            .map(|(index, &pass)| self.steps(Direction::Interpolate, pass, index == last))
            .collect::<Result<_, _>>()?;
        let values = column.values.as_mut_ptr();
        let coefficients = column.coefficients.as_mut_ptr();
        // From the lowest layers up. Every pass but the last is done where
        // the values are; the last writes the coefficients, in the order
        // they are kept in.
        for (index, &pass) in passes.iter().enumerate() {
            let ends = index == last;
            let round = Round {
                log_size,
                pass,
                line: &column.line,
                steps: &steps[index],
                from: values,
                from_order: Order::Natural,
                to: if ends { coefficients } else { values },
                to_order: if ends && log_size > NATURAL_LOG_SIZE {
                    Order::Transposed
                } else {
                    Order::Natural
                },
                factor: &column.inverse_size,
            };
            // SAFETY: the two buffers are of `2^log_size` values, borrowed
            // uniquely for the whole of this call, and do not overlap.
            unsafe { round.run(threads, scratch) };
        }
        self.transformed[1].fetch_add(1 << log_size, Ordering::Relaxed);
        Ok(())
    }

    fn evaluate_one(
        &self,
        column: &mut Evaluation<'_>,
        threads: usize,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let log_size = log_size_of(column.coefficients.len(), "coefficients to evaluate")?;
        let domain_log_size = log_size_of(column.evaluations.len(), "evaluations")?;
        if domain_log_size < log_size {
            return Err(format!(
                "2^{log_size} coefficients for a domain of 2^{domain_log_size} points"
            ));
        }
        check_line(&column.line, domain_log_size)?;
        let passes = passes(log_size);
        let last = passes.len() - 1;
        let steps: Vec<Vec<Step>> = passes
            .iter()
            .map(|&pass| self.steps(Direction::Evaluate, pass, false))
            .collect::<Result<_, _>>()?;
        let coefficients = column.coefficients.as_ptr();
        // As the proof library does it: the domain is this many smaller
        // ones, one after another, and the polynomial is evaluated on each
        // with that one's share of each layer's twiddles.
        for subdomain in 0..1usize << (domain_log_size - log_size) {
            let line: Vec<&[u32]> = (0..log_size as usize - 1)
                .map(|index| {
                    let share = 1usize << (log_size as usize - 2 - index);
                    &column.line[index][subdomain * share..(subdomain + 1) * share]
                })
                .collect();
            let evaluations =
                column.evaluations[subdomain << log_size..][..1 << log_size].as_mut_ptr();
            // From the highest layers down. The first pass reads the
            // coefficients, in the order they are kept in, and writes the
            // evaluations' place; the others are done there.
            for (index, &pass) in passes.iter().enumerate().rev() {
                let begins = index == last;
                let round = Round {
                    log_size,
                    pass,
                    line: &line,
                    steps: &steps[index],
                    from: if begins {
                        coefficients
                    } else {
                        evaluations.cast_const()
                    },
                    from_order: if begins && log_size > NATURAL_LOG_SIZE {
                        Order::Transposed
                    } else {
                        Order::Natural
                    },
                    to: evaluations,
                    to_order: Order::Natural,
                    factor: std::ptr::null(),
                };
                // SAFETY: the coefficients and this subdomain's place are
                // each `2^log_size` values and do not overlap: one is
                // borrowed shared and the other uniquely, for the whole of
                // this call.
                unsafe { round.run(threads, scratch) };
            }
        }
        self.transformed[0].fetch_add(1 << domain_log_size, Ordering::Relaxed);
        Ok(())
    }

    /// Each column through `one`, as many at once as there are threads. With
    /// fewer columns than threads, each column's passes are shared between
    /// the threads that are left over.
    fn each<Column: Send>(
        &self,
        columns: &mut [Column],
        values: impl Fn(&Column) -> usize,
        threads: usize,
        one: impl Fn(&mut Column, usize, &mut Scratch) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let total: usize = columns.iter().map(&values).sum();
        let threads = threads.clamp(1, (total >> THREAD_LOG_VALUES).max(1));
        let at_once = threads.min(columns.len());
        if at_once <= 1 {
            let mut scratch = Scratch::new();
            return columns
                .iter_mut()
                .try_for_each(|column| one(column, threads, &mut scratch));
        }
        let within = threads / at_once;
        // The largest first, so that the threads end near one another.
        let mut order: Vec<usize> = (0..columns.len()).collect();
        order.sort_by_key(|&index| std::cmp::Reverse(values(&columns[index])));
        let next = AtomicUsize::new(0);
        let shared = Shared(columns.as_mut_ptr());
        let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..at_once)
                .map(|_| {
                    let (next, order, one) = (&next, &order, &one);
                    scope.spawn(move || {
                        let columns = shared.get();
                        let mut scratch = Scratch::new();
                        loop {
                            let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed))
                            else {
                                return Ok(());
                            };
                            // SAFETY: `index` is below the number of
                            // columns, and each is handed out once: no two
                            // threads hold the same column.
                            let column = unsafe { &mut *columns.add(index) };
                            one(column, within, &mut scratch)?;
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a kernel's thread panicked"))
                .collect()
        });
        results.into_iter().collect()
    }

    /// The proof library's `interpolate` for each of `columns`, on up to
    /// `threads` threads.
    pub fn interpolate_columns(
        &self,
        columns: &mut [Interpolation<'_>],
        threads: usize,
    ) -> Result<(), String> {
        self.each(
            columns,
            |column| column.values.len(),
            threads,
            |column, threads, scratch| self.interpolate_one(column, threads, scratch),
        )
    }

    /// The proof library's `evaluate_into` for each of `columns`, on up to
    /// `threads` threads.
    pub fn evaluate_columns(
        &self,
        columns: &mut [Evaluation<'_>],
        threads: usize,
    ) -> Result<(), String> {
        self.each(
            columns,
            |column| column.evaluations.len(),
            threads,
            |column, threads, scratch| self.evaluate_one(column, threads, scratch),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_passes_of_a_transform_are_its_layers_once() {
        for log_size in MIN_FFT_LOG_SIZE..=MAX_LOG_SIZE {
            let passes = passes(log_size);
            let mut next = 0;
            for (index, pass) in passes.iter().enumerate() {
                assert_eq!(pass.first, next);
                assert!(pass.count >= 1);
                if index == 0 {
                    assert_eq!(pass.width_log(), 0);
                } else {
                    assert!(pass.width_log() >= VECTOR_LOG);
                    assert!(pass.first >= pass.width_log());
                }
                next += pass.count;
            }
            assert_eq!(next, log_size);
        }
    }

    #[test]
    fn transposing_twice_is_nothing_and_is_the_proof_librarys() {
        for bits in 1..=12u32 {
            let half = bits / 2;
            for index in 0..1usize << bits {
                let there = transposed(index, bits);
                assert_eq!(transposed(there, bits), index);
                // As `transpose_vecs` writes it: a, b and c from the top,
                // with a and c of `half` bits.
                let a = index >> (bits - half);
                let b = (index >> half) & ((1 << (bits & 1)) - 1);
                let c = index & ((1 << half) - 1);
                assert_eq!(there, (c << (bits - half)) | (b << half) | a);
            }
        }
    }
}
