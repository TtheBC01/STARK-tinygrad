//! Merkle hashing on the pack's BLAKE2s kernels.
//!
//! The pack has one operation for it: BLAKE2s's compression function on a
//! block of rows, a hash's state to a row, written by tinygrad
//! (`blake2s_compress_rows` in `python/tinystark/kernels.py`). Everything a
//! Merkle tree of the proof library needs is that function and the moving of
//! values to where it reads them, which is what is here:
//!
//! - [`KernelPack::blake2s_leaves`]: the proof library's lifted leaves. A
//!   leaf is the hash of its row of every column, each value as four bytes,
//!   the columns in order of size. A column smaller than the tree gives each
//!   of its values to a run of leaves.
//! - [`KernelPack::blake2s_next_layer`]: each pair of hashes of one layer,
//!   hashed into one of the next.
//!
//! What the kernels compute is held to the proof library's own hashes by
//! `tests/kernels.rs`, and to its proofs by the prover's tests.

use std::sync::atomic::Ordering;

use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::prover::backend::simd::blake2s::IV;

use super::{ArgumentJson, KernelJson, KernelPack, Shared};

// A hash is kept as its 32 bytes, and the kernels work on words: the two are
// the same memory only where a word's low byte comes first.
#[cfg(not(target_endian = "little"))]
compile_error!("the tinygrad backend's hashing is written for little-endian machines");

/// The most rows a compression kernel may do in a call, as a power of two:
/// the prover keeps buffers of a block's size for each of its threads.
pub const MAX_LOG_ROWS: u32 = 12;

/// The fewest rows a thread is started for, as a power of two: a quarter of
/// a millisecond of hashing, against the tens of microseconds a thread costs
/// to start.
const THREAD_LOG_ROWS: u32 = 13;

/// The bytes in a block of BLAKE2s.
const BLOCK_BYTES: usize = 64;
/// The words of a block, and the most columns hashed in one compression.
const BLOCK_WORDS: usize = 16;
/// The words of a state, and of a hash.
const STATE_WORDS: usize = 8;

/// What every hash starts from: BLAKE2s with no key and 32 bytes out.
const INITIAL_STATE: [u32; STATE_WORDS] = [
    IV[0] ^ 0x0101_0020,
    IV[1],
    IV[2],
    IV[3],
    IV[4],
    IV[5],
    IV[6],
    IV[7],
];

/// The compression as tinygrad wrote it: the states out, then eighteen
/// buffers in, in the order the manifest gives.
pub(super) type Function = unsafe extern "C" fn(
    *mut u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
);

/// The buffers the compression reads: the states, the sixteen columns of
/// message words, and the two parameters.
const INPUTS: usize = 1 + BLOCK_WORDS + 1;
const STATE: usize = 0;
const PARAMETERS: usize = 1 + BLOCK_WORDS;

#[derive(Clone, Copy)]
pub(super) struct Compress {
    pub function: Function,
    /// Which input each of the function's eighteen is, in its own order:
    /// [`STATE`], `1 + j` for word `j` of the message, or [`PARAMETERS`].
    pub order: [u8; INPUTS],
}

/// The order a compression kernel takes its inputs in, if its manifest
/// entry is of a compression this prover can launch.
pub(super) fn order_of(kernel: &KernelJson) -> Result<[u8; INPUTS], String> {
    let name = &kernel.function;
    let log_rows = kernel.log_size;
    if log_rows > MAX_LOG_ROWS || kernel.layer.is_some() {
        return Err(format!(
            "{name}: no compression of 2^{log_rows} rows; the most is 2^{MAX_LOG_ROWS}, and it \
             has no layer"
        ));
    }
    if kernel.launches != 1 || kernel.takes_part {
        return Err(format!("{name}: a compression is launched once, whole"));
    }
    let rows = 1usize << log_rows;
    let mut takes = vec![ArgumentJson::uint32("state", STATE_WORDS * rows)];
    takes.extend((0..BLOCK_WORDS).map(|j| ArgumentJson::uint32(&format!("message_{j}"), rows)));
    takes.push(ArgumentJson::uint32("parameters", 2));
    let refused = || format!("{name} does not take what a compression of 2^{log_rows} rows takes");
    let Some((output, inputs)) = kernel.arguments.split_first() else {
        return Err(refused());
    };
    if *output != ArgumentJson::uint32("output", STATE_WORDS * rows) || inputs.len() != INPUTS {
        return Err(refused());
    }
    // Every input once, in any order.
    let mut order = [0u8; INPUTS];
    let mut seen = [false; INPUTS];
    for (place, argument) in inputs.iter().enumerate() {
        let which = takes
            .iter()
            .position(|known| known == argument)
            .ok_or_else(refused)?;
        if std::mem::replace(&mut seen[which], true) {
            return Err(refused());
        }
        order[place] = which as u8;
    }
    Ok(order)
}

/// Where row `index` of a column `2^log_ratio` times larger is in the
/// column itself: the proof library's lifting. The values are in
/// bit-reversed order, where the smaller domain's points are the larger's
/// taken in runs, a pair to a run.
fn lifted(index: usize, log_ratio: u32) -> usize {
    ((index >> (log_ratio + 1)) << 1) | (index & 1)
}

/// The sixteen words a compression reads for each row.
enum Message<'a> {
    /// A column to a word. Each is `(values, log_ratio)`: the row's value is
    /// the column's at the row lifted by `2^log_ratio`. Words past the last
    /// column are zero.
    Columns(Vec<(&'a [u32], u32)>),
    /// The words of two hashes, a row after another: sixteen words a row.
    Pairs(&'a [u32]),
}

/// One compression of every row.
struct Step<'a> {
    message: Message<'a>,
    /// The bytes hashed so far, this block's included.
    counter: u32,
    /// Whether this is the hash's last block.
    last: bool,
}

/// The state every row starts from.
enum Start<'a> {
    /// A new hash.
    Initial,
    /// `(states, log_ratio)`: the row's state is the one at the row lifted
    /// by `2^log_ratio`, eight words a state.
    States(&'a [u32], u32),
}

impl KernelPack {
    /// How many rows the pack's compression kernels do in a call, as powers
    /// of two.
    pub fn blake2s_log_rows(&self) -> Vec<u32> {
        self.compress.keys().copied().collect()
    }

    /// Whether the pack can hash: it has the compression for a single row,
    /// with which any number of rows can be done.
    pub fn has_blake2s(&self) -> bool {
        self.compress.contains_key(&0)
    }

    /// How many compressions the pack's kernels have done since it was
    /// opened, in hashing leaves and in hashing layers: a row through one
    /// block of its hash is one. They say that hashes came from the
    /// kernels, which the hashes themselves cannot.
    pub fn blake2s_compressions(&self) -> (u64, u64) {
        let [leaves, layers] = &self.compressions;
        (
            leaves.load(Ordering::Relaxed),
            layers.load(Ordering::Relaxed),
        )
    }

    fn needs_blake2s(&self) -> Result<(), String> {
        if self.has_blake2s() {
            return Ok(());
        }
        Err(
            "the kernel pack has no BLAKE2s compression of a single row: write the kernels again"
                .into(),
        )
    }

    /// Takes every row from its starting state through `steps`, a block of
    /// rows at a time, and writes the eight words of each row's last state
    /// at `out`.
    ///
    /// A block goes through every step before the next block is begun, so
    /// that its states stay in the cache of the core that has them.
    ///
    /// # Safety
    ///
    /// `out` must be good for writing `8 * rows` words, which nothing else
    /// reads or writes during the call. They need not be initialized, and
    /// all of them are written.
    unsafe fn hash_rows(
        &self,
        rows: usize,
        start: &Start,
        steps: &[Step],
        out: *mut u32,
        threads: usize,
    ) {
        assert!(!steps.is_empty() && self.has_blake2s());
        match start {
            Start::Initial => {}
            Start::States(states, log_ratio) => {
                assert!(lifted(rows - 1, *log_ratio) < states.len() / STATE_WORDS);
            }
        }
        for step in steps {
            match &step.message {
                Message::Columns(columns) => {
                    assert!(columns.len() <= BLOCK_WORDS);
                    for (column, log_ratio) in columns {
                        assert!(lifted(rows - 1, *log_ratio) < column.len());
                    }
                }
                Message::Pairs(words) => assert_eq!(words.len(), BLOCK_WORDS * rows),
            }
        }
        for step in steps {
            let of_pairs = matches!(step.message, Message::Pairs(_));
            self.compressions[usize::from(of_pairs)].fetch_add(rows as u64, Ordering::Relaxed);
        }
        let largest = *self.compress.keys().next_back().expect("checked above");
        let cap = 1usize << largest;
        let out = Shared(out);
        // The rows `from..to`, on the calling thread.
        let work = |from: usize, to: usize| {
            let out = out.get();
            let mut words = vec![0u32; BLOCK_WORDS * cap];
            let mut words: Vec<&mut [u32]> = words.chunks_exact_mut(cap).collect();
            let zeros = vec![0u32; cap];
            let initial = match start {
                Start::Initial => INITIAL_STATE.repeat(cap),
                Start::States(..) => Vec::new(),
            };
            // Two blocks of states, written in turn between the steps.
            let mut spare = [vec![0u32; STATE_WORDS * cap], vec![0u32; STATE_WORDS * cap]];
            let mut at = from;
            while at < to {
                let log_rows = *self
                    .compress
                    .range(..=(to - at).ilog2())
                    .next_back()
                    .expect("there is a kernel for one row")
                    .0;
                let block = 1usize << log_rows;
                let kernel = self.compress[&log_rows];
                let mut held = None;
                let mut state: *const u32 = match start {
                    Start::Initial => initial.as_ptr(),
                    Start::States(states, log_ratio) => {
                        for (row, into) in spare[0]
                            .chunks_exact_mut(STATE_WORDS)
                            .enumerate()
                            .take(block)
                        {
                            let source = STATE_WORDS * lifted(at + row, *log_ratio);
                            into.copy_from_slice(&states[source..source + STATE_WORDS]);
                        }
                        held = Some(0);
                        spare[0].as_ptr()
                    }
                };
                for (index, step) in steps.iter().enumerate() {
                    let mut inputs = [zeros.as_ptr(); INPUTS];
                    inputs[STATE] = state;
                    match &step.message {
                        Message::Columns(columns) => {
                            for (word, (column, log_ratio)) in columns.iter().enumerate() {
                                inputs[1 + word] = if *log_ratio == 0 {
                                    column[at..at + block].as_ptr()
                                } else {
                                    let into = &mut words[word][..block];
                                    for (row, value) in into.iter_mut().enumerate() {
                                        *value = column[lifted(at + row, *log_ratio)];
                                    }
                                    into.as_ptr()
                                };
                            }
                        }
                        Message::Pairs(pairs) => {
                            // A word of every pair at a time: sixteen
                            // passes over a block that is in the cache.
                            let pairs = &pairs[BLOCK_WORDS * at..BLOCK_WORDS * (at + block)];
                            let (pairs, _) = pairs.as_chunks::<BLOCK_WORDS>();
                            for (word, column) in words.iter_mut().enumerate() {
                                for (value, pair) in column[..block].iter_mut().zip(pairs) {
                                    *value = pair[word];
                                }
                                inputs[1 + word] = column.as_ptr();
                            }
                        }
                    }
                    let parameters = [step.counter, if step.last { u32::MAX } else { 0 }];
                    inputs[PARAMETERS] = parameters.as_ptr();
                    let target: *mut u32 = if index + 1 == steps.len() {
                        // SAFETY: inside the `8 * rows` words the caller gave.
                        unsafe { out.add(STATE_WORDS * at) }
                    } else {
                        let other = held.map_or(0, |held: usize| 1 - held);
                        held = Some(other);
                        spare[other].as_mut_ptr()
                    };
                    // The kernel is promised that what it writes is none of
                    // what it reads. A block written over itself would give
                    // the same hashes today, and break that promise.
                    assert!(!std::ptr::eq(target, state));
                    let a = kernel.order.map(|which| inputs[which as usize]);
                    // SAFETY: the function is the pack's compression of
                    // `block` rows, taking its inputs in `order`. Each input
                    // is good for what the manifest says the kernel reads:
                    // `8 * block` words of states, `block` words of each
                    // message word, two parameters; the bounds are those of
                    // the slices they were taken from, or of this thread's
                    // buffers of `cap >= block` rows. The target is good for
                    // `8 * block` words, is not one of the inputs, and no
                    // other thread has these rows.
                    unsafe {
                        (kernel.function)(
                            target, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                            a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        );
                    }
                    state = target;
                }
                at += block;
            }
        };
        // A thread is worth its starting only for a few thousand rows.
        let workers = threads.min(rows >> THREAD_LOG_ROWS).max(1);
        if workers == 1 {
            work(0, rows);
            return;
        }
        let each = rows.div_ceil(workers).next_multiple_of(cap);
        std::thread::scope(|scope| {
            for from in (0..rows).step_by(each) {
                let work = &work;
                scope.spawn(move || work(from, (from + each).min(rows)));
            }
        });
    }

    /// [`KernelPack::hash_rows`] into a new vector of hashes.
    fn hashes(
        &self,
        rows: usize,
        start: &Start,
        steps: &[Step],
        threads: usize,
    ) -> Vec<Blake2sHash> {
        const {
            assert!(std::mem::size_of::<Blake2sHash>() == STATE_WORDS * 4);
            assert!(std::mem::align_of::<Blake2sHash>() >= std::mem::align_of::<u32>());
        }
        let mut hashes: Vec<Blake2sHash> = Vec::with_capacity(rows);
        // SAFETY: the vector has room for `rows` hashes, which are `8 * rows`
        // words with no padding, aligned for a word. `hash_rows` writes all
        // of them before the length says they are there, and any bytes are
        // a hash.
        unsafe {
            self.hash_rows(
                rows,
                start,
                steps,
                hashes.as_mut_ptr().cast::<u32>(),
                threads,
            );
            hashes.set_len(rows);
        }
        hashes
    }

    /// The proof library's lifted leaves: for each of the
    /// `2^lifting_log_size` leaves, the BLAKE2s hash of its row of every
    /// column, each value as its four bytes, low byte first.
    ///
    /// `columns` are in order of size, smallest first, each a power of two
    /// of at least 2 values and at most the leaves. A leaf's row of a
    /// smaller column is the column's value at the leaf's place lifted, as
    /// [`lifted`] has it. With no columns there is one hash, of nothing.
    ///
    /// A value is hashed as it is held: the proof library's SIMD backend
    /// may hold zero as P, and hashes what it holds.
    ///
    /// Columns are hashed sixteen to a compression, at the size of the
    /// largest of the sixteen, and the states are lifted where the size
    /// grows: a small column is hashed once for each of its values, and not
    /// once for each leaf.
    pub fn blake2s_leaves(
        &self,
        columns: &[&[u32]],
        lifting_log_size: u32,
        threads: usize,
    ) -> Result<Vec<Blake2sHash>, String> {
        self.needs_blake2s()?;
        let finish = |counter: usize| {
            u32::try_from(counter).map_err(|_| format!("{} columns are too many", columns.len()))
        };
        if columns.is_empty() {
            let step = Step {
                message: Message::Columns(Vec::new()),
                counter: 0,
                last: true,
            };
            return Ok(self.hashes(1, &Start::Initial, &[step], 1));
        }
        if lifting_log_size >= usize::BITS - 4 {
            return Err(format!("2^{lifting_log_size} leaves are too many"));
        }
        let leaves = 1usize << lifting_log_size;
        let mut smallest = 2;
        for column in columns {
            let size = column.len();
            if !size.is_power_of_two() || size < smallest || size > leaves {
                return Err(format!(
                    "a column of {size} values, after one of {smallest}, for {leaves} leaves: \
                     columns are powers of two of at least 2 values, in order of size"
                ));
            }
            smallest = size;
        }
        let total = finish(4 * columns.len())?;

        // Sixteen columns to a compression, done at the size of the last of
        // them. Compressions of one size after another are a run: its rows
        // go through all of them a block at a time.
        let chunks: Vec<&[&[u32]]> = columns.chunks(BLOCK_WORDS).collect();
        let log_of = |chunk: &[&[u32]]| chunk[chunk.len() - 1].len().ilog2();
        let step_of = |index: usize| {
            let log_rows = log_of(chunks[index]);
            let last = index + 1 == chunks.len();
            Step {
                message: Message::Columns(
                    chunks[index]
                        .iter()
                        .map(|column| (*column, log_rows - column.len().ilog2()))
                        .collect(),
                ),
                counter: if last {
                    total
                } else {
                    (BLOCK_BYTES * (index + 1)) as u32
                },
                last,
            }
        };
        let mut states: Vec<u32> = Vec::new();
        let mut states_log = 0;
        let mut first = 0;
        while first < chunks.len() {
            let log_rows = log_of(chunks[first]);
            let run = chunks[first..]
                .iter()
                .take_while(|chunk| log_of(chunk) == log_rows)
                .count();
            let steps: Vec<Step> = (first..first + run).map(step_of).collect();
            let start = if first == 0 {
                Start::Initial
            } else {
                Start::States(&states, log_rows - states_log)
            };
            let rows = 1usize << log_rows;
            if first + run == chunks.len() && log_rows == lifting_log_size {
                return Ok(self.hashes(rows, &start, &steps, threads));
            }
            let mut next: Vec<u32> = Vec::with_capacity(STATE_WORDS * rows);
            // SAFETY: room for `8 * rows` words, all written before the
            // length says so.
            unsafe {
                self.hash_rows(rows, &start, &steps, next.as_mut_ptr(), threads);
                next.set_len(STATE_WORDS * rows);
            }
            states = next;
            states_log = log_rows;
            first += run;
        }

        // The largest column is smaller than the tree: each of the hashes
        // is the hash of a run of leaves.
        let log_ratio = lifting_log_size - states_log;
        let mut hashes = vec![Blake2sHash::default(); leaves];
        let copy = |from: usize, into: &mut [Blake2sHash]| {
            for (offset, hash) in into.iter_mut().enumerate() {
                let source = STATE_WORDS * lifted(from + offset, log_ratio);
                for (bytes, word) in hash.0.chunks_exact_mut(4).zip(&states[source..]) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
            }
        };
        let each = leaves.div_ceil(threads.clamp(1, (leaves >> 14).max(1)));
        if each == leaves {
            copy(0, &mut hashes);
        } else {
            std::thread::scope(|scope| {
                for (group, into) in hashes.chunks_mut(each).enumerate() {
                    let copy = &copy;
                    scope.spawn(move || copy(group * each, into));
                }
            });
        }
        Ok(hashes)
    }

    /// The next layer of a Merkle tree: hash `i` is the BLAKE2s hash of
    /// hashes `2i` and `2i + 1` of `layer`, 64 bytes.
    pub fn blake2s_next_layer(
        &self,
        layer: &[Blake2sHash],
        threads: usize,
    ) -> Result<Vec<Blake2sHash>, String> {
        self.needs_blake2s()?;
        if layer.len() < 2 || !layer.len().is_power_of_two() {
            return Err(format!(
                "a layer of {} hashes has no next layer",
                layer.len()
            ));
        }
        // SAFETY: a hash is 32 bytes with no padding, aligned for a word:
        // the layer is `8` words a hash, for as long as it is borrowed.
        let words = unsafe {
            std::slice::from_raw_parts(layer.as_ptr().cast::<u32>(), STATE_WORDS * layer.len())
        };
        let step = Step {
            message: Message::Pairs(words),
            counter: BLOCK_BYTES as u32,
            last: true,
        };
        Ok(self.hashes(layer.len() / 2, &Start::Initial, &[step], threads))
    }
}
