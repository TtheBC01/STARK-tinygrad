//! The tinygrad backend's kernels: a pack read, compiled, loaded and launched.
//!
//! A **kernel pack** is written by tinygrad, in Python, by
//! `python -m tinystark kernels` (`python/tinystark/kernels.py`). It holds
//! each kernel as a C function, as tinygrad rendered it for the CPU, and a
//! manifest that says what each computes and what it takes. This module is
//! everything the prover needs to run one, and it needs no Python:
//!
//! 1. read the manifest and hold the source to the hash in it;
//! 2. compile the source into a shared library with the system's C compiler,
//!    once, and keep the library;
//! 3. open the library and find each kernel's function;
//! 4. launch: hand a function its buffers.
//!
//! **A pack is code.** Opening one compiles and runs what is in it, with the
//! prover's own rights. A pack and its build directory belong where the
//! prover's binary does, writable by no one who may not replace the prover.
//! The hash in the manifest is against two kernels passing for one, and
//! against a file cut short. It is no defence against whoever wrote the pack.
//!
//! The operations so far:
//!
//! - BLAKE2s's compression function on many rows at once, and on it the
//!   hashing of a Merkle tree's leaves and layers, in `kernels/blake2s.rs`.
//!   This is what the tinygrad backend hashes with.
//! - The layers of the proof library's `evaluate`, the circle FFT from
//!   coefficients to evaluations. No proof uses it yet.

mod blake2s;

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde::Deserialize;
use stwo::core::fields::m31::{BaseField, P};
use stwo::core::poly::circle::CircleDomain;
use stwo::core::poly::utils::domain_line_twiddles_from_tree;
use stwo::core::vcs::blake2_hash::Blake2sHasher;

/// The pack format this prover reads.
pub const FORMAT: &str = "tinystark-kernels/2";
const MANIFEST_FILE: &str = "kernels.json";
const EVALUATE_LAYER: &str = "evaluate_layer";
const BLAKE2S_COMPRESS: &str = "blake2s_compress";

/// The smallest size with layers of the general shape. The proof library
/// does the two smaller ones by hand, and they are left to it.
pub const MIN_LOG_SIZE: u32 = 3;
const MAX_LOG_SIZE: u32 = 30;

/// The largest block the low layers of a column are done in: 2^14 values,
/// which with the buffer they are written to is 128 kB, inside the cache
/// each core has to itself on the machines this was tried on.
pub const BLOCK_LOG_SIZE: u32 = 14;

/// The environment variable that names the C compiler. Unset, it is `cc`.
pub const COMPILER_VARIABLE: &str = "CC";
/// What the compiler is asked for, beyond a shared library. `-march=native`
/// makes the library this machine's: a build directory is not to be moved
/// to another.
const COMPILER_FLAGS: [&str; 3] = ["-O2", "-march=native", "-fPIC"];

// ---------------------------------------------------------------------------
// The manifest
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestJson {
    format: String,
    device: String,
    language: String,
    tinygrad: String,
    source: SourceJson,
    kernels: Vec<KernelJson>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceJson {
    file: String,
    blake2s: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KernelJson {
    operation: String,
    log_size: u32,
    /// Absent for an operation that has no layers.
    #[serde(default)]
    layer: Option<u32>,
    function: String,
    launches: usize,
    takes_part: bool,
    arguments: Vec<ArgumentJson>,
}

#[derive(Deserialize, PartialEq, Eq, Debug)]
#[serde(deny_unknown_fields)]
struct ArgumentJson {
    role: String,
    dtype: String,
    size: usize,
}

impl ArgumentJson {
    fn int32(role: &str, size: usize) -> Self {
        Self {
            role: role.into(),
            dtype: "int32".into(),
            size,
        }
    }

    fn uint32(role: &str, size: usize) -> Self {
        Self {
            role: role.into(),
            dtype: "uint32".into(),
            size,
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

// ---------------------------------------------------------------------------
// The system's loader
// ---------------------------------------------------------------------------
//
// Four functions of the C library, declared by hand: a crate for them would
// be a new dependency for four lines.

#[cfg(unix)]
mod loader {
    use super::*;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    /// Resolve every symbol now, and keep them out of the way of other
    /// libraries' names.
    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0;

    /// An open shared library. Its functions are good until it is dropped.
    pub struct Library(*mut c_void);

    // SAFETY: the handle is only read after the library is open: `dlsym` may
    // be called from any thread, and the kernels keep no state.
    unsafe impl Send for Library {}
    unsafe impl Sync for Library {}

    fn last_error() -> String {
        // SAFETY: `dlerror` returns null or a C string that is good until the
        // next call into the loader on this thread; it is copied at once.
        unsafe {
            let message = dlerror();
            if message.is_null() {
                "the loader gave no reason".into()
            } else {
                CStr::from_ptr(message).to_string_lossy().into_owned()
            }
        }
    }

    impl Library {
        /// Opens the library at `path`, which must be absolute: a bare name
        /// would be searched for in the system's library directories.
        pub fn open(path: &Path) -> Result<Self, String> {
            if !path.is_absolute() {
                return Err(format!("{} is not an absolute path", path.display()));
            }
            let name = CString::new(path.as_os_str().as_encoded_bytes())
                .map_err(|_| format!("{} has a zero byte in its name", path.display()))?;
            // SAFETY: `name` is a C string that outlives the call. Opening a
            // library runs its initializers: see the module's note on what a
            // pack is.
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                return Err(format!("opening {}: {}", path.display(), last_error()));
            }
            Ok(Self(handle))
        }

        /// The address of the function `name`, which the library must have.
        pub fn function(&self, name: &str) -> Result<*mut c_void, String> {
            let symbol =
                CString::new(name).map_err(|_| format!("{name:?} has a zero byte in it"))?;
            // SAFETY: the handle is an open library's, and `symbol` is a C
            // string that outlives the call.
            let address = unsafe { dlsym(self.0, symbol.as_ptr()) };
            if address.is_null() {
                return Err(format!(
                    "the library has no function {name}: {}",
                    last_error()
                ));
            }
            Ok(address)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: the handle was opened once and is closed once. Nothing
            // holds a function of the library past the pack that owns it.
            unsafe {
                dlclose(self.0);
            }
        }
    }
}

#[cfg(not(unix))]
mod loader {
    use super::*;

    pub struct Library;

    impl Library {
        pub fn open(_path: &Path) -> Result<Self, String> {
            Err("kernels are loaded on Linux and macOS only".into())
        }

        pub fn function(&self, _name: &str) -> Result<*mut c_void, String> {
            Err("kernels are loaded on Linux and macOS only".into())
        }
    }
}

use loader::Library;

// ---------------------------------------------------------------------------
// Compiling a pack's source
// ---------------------------------------------------------------------------

/// The C compiler: what [`COMPILER_VARIABLE`] names, or `cc`.
fn compiler() -> String {
    match std::env::var(COMPILER_VARIABLE) {
        Ok(name) if !name.trim().is_empty() => name,
        _ => "cc".into(),
    }
}

static TEMPORARY: AtomicUsize = AtomicUsize::new(0);

/// The shared library of a pack's source in `build_dir`, compiled now if it
/// is not there. Its name is a hash of the source's hash, the compiler's
/// name and the flags, so another source, compiler or set of flags is
/// another library.
fn library_of(
    source: &Path,
    source_hash: &str,
    build_dir: &Path,
    compiler: &str,
) -> Result<PathBuf, String> {
    let key = format!("{source_hash}\n{compiler}\n{}", COMPILER_FLAGS.join(" "));
    let name = hex(&Blake2sHasher::hash(key.as_bytes()).0[..16]);
    std::fs::create_dir_all(build_dir)
        .map_err(|why| format!("creating {}: {why}", build_dir.display()))?;
    let build_dir = build_dir
        .canonicalize()
        .map_err(|why| format!("{}: {why}", build_dir.display()))?;
    let library = build_dir.join(format!("kernels-{name}.so"));
    if library.is_file() {
        return Ok(library);
    }
    // Compiled under another name and then renamed, so that a library is
    // either whole or absent whoever else is compiling the same one.
    let unfinished = build_dir.join(format!(
        "kernels-{name}.{}.{}.tmp",
        std::process::id(),
        TEMPORARY.fetch_add(1, Ordering::Relaxed)
    ));
    let output = Command::new(compiler)
        .args(COMPILER_FLAGS)
        .arg("-shared")
        .arg("-o")
        .arg(&unfinished)
        .arg(source)
        .output()
        .map_err(|why| {
            format!(
                "running the C compiler {compiler:?}: {why}. The tinygrad backend's kernels \
                 for the CPU are C, and need one; {COMPILER_VARIABLE} names it"
            )
        })?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&unfinished);
        let said = String::from_utf8_lossy(&output.stderr);
        let said: String = said.chars().take(2000).collect();
        return Err(format!(
            "{compiler} did not compile {}: {said}",
            source.display()
        ));
    }
    std::fs::rename(&unfinished, &library)
        .map_err(|why| format!("keeping {}: {why}", library.display()))?;
    Ok(library)
}

// ---------------------------------------------------------------------------
// A pack
// ---------------------------------------------------------------------------

/// A layer's function as tinygrad wrote it whole: the output, the values
/// going in, and the layer's twiddles.
type Whole = unsafe extern "C" fn(*mut i32, *const i32, *const i32);
/// The same cut into parts for threads: the last argument is the part.
type Part = unsafe extern "C" fn(*mut i32, *const i32, *const i32, c_int);

#[derive(Clone, Copy)]
enum LayerFunction {
    Whole(Whole),
    Parts(Part, usize),
}

/// A raw pointer that may cross to another thread: the parts of a kernel
/// write to places of the output that no other part touches.
#[derive(Clone, Copy)]
struct Shared<T>(T);
// SAFETY: see the type's note; the pointers are used only inside a scope
// that outlives the threads and holds the borrows they came from.
unsafe impl<T> Send for Shared<T> {}
// SAFETY: the same: threads that hold one by reference write through it to
// places that are each one thread's.
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// Taken by a method, so that a closure holds the whole of it and not
    /// the pointers inside.
    fn get(self) -> T {
        self.0
    }
}

/// How a kernel that tinygrad cut into parts is run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    /// Each part on a thread of its own, as tinygrad meant.
    Threads,
    /// One part after another on the calling thread: for a caller that is
    /// already one of many threads.
    Inline,
}

/// An open kernel pack.
pub struct KernelPack {
    /// `evaluate`'s layers by size and layer.
    evaluate_layers: BTreeMap<(u32, u32), LayerFunction>,
    /// BLAKE2s's compression by how many rows a call does, as a power of
    /// two.
    compress: BTreeMap<u32, blake2s::Compress>,
    /// How many rows this pack's compression kernels have compressed: of
    /// columns, for leaves, and of pairs of hashes, for layers.
    compressions: [AtomicU64; 2],
    tinygrad: String,
    source_hash: String,
    // Dropped last: the functions above are the library's.
    _library: Library,
}

impl KernelPack {
    /// Opens the pack in `pack_dir`, compiling its source into `build_dir`
    /// if that was not done before.
    ///
    /// Refused: a pack of another format, device or language; a source that
    /// is not the one the manifest hashed; a kernel this prover does not
    /// know, or one whose arguments are not what its operation takes; a
    /// function the library lacks.
    pub fn open(pack_dir: &Path, build_dir: &Path) -> Result<Self, String> {
        Self::open_with_compiler(pack_dir, build_dir, &compiler())
    }

    /// [`KernelPack::open`] with the C compiler named, in place of the one
    /// the environment names.
    pub fn open_with_compiler(
        pack_dir: &Path,
        build_dir: &Path,
        compiler: &str,
    ) -> Result<Self, String> {
        let manifest_path = pack_dir.join(MANIFEST_FILE);
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|why| format!("reading {}: {why}", manifest_path.display()))?;
        let manifest: ManifestJson = serde_json::from_str(&text)
            .map_err(|why| format!("{}: {why}", manifest_path.display()))?;
        if manifest.format != FORMAT {
            return Err(format!(
                "{} is of format {:?}; this prover reads {FORMAT:?}. Write the kernels again",
                manifest_path.display(),
                manifest.format
            ));
        }
        if manifest.device != "CPU" || manifest.language != "C" {
            return Err(format!(
                "the kernels in {} are {} for the device {}; this prover runs C for the CPU",
                pack_dir.display(),
                manifest.language,
                manifest.device
            ));
        }
        // The source is a file of the pack's own directory, by a plain name.
        let file = &manifest.source.file;
        if file.is_empty() || file.contains(['/', '\\']) || file.starts_with('.') {
            return Err(format!("{file:?} is not the name of a file in the pack"));
        }
        let source_path = pack_dir.join(file);
        let source = std::fs::read(&source_path)
            .map_err(|why| format!("reading {}: {why}", source_path.display()))?;
        let hash = hex(&Blake2sHasher::hash(&source).0);
        if hash != manifest.source.blake2s {
            return Err(format!(
                "{} is not the source its manifest was written for: write the kernels again",
                source_path.display()
            ));
        }

        let mut wanted = BTreeMap::new();
        let mut wanted_compress = BTreeMap::new();
        for kernel in &manifest.kernels {
            let name = &kernel.function;
            let plain = name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
            if name.is_empty() || !plain {
                return Err(format!("{name:?} is not a function's name"));
            }
            if kernel.operation == BLAKE2S_COMPRESS {
                let order = blake2s::order_of(kernel)?;
                if wanted_compress
                    .insert(kernel.log_size, (kernel, order))
                    .is_some()
                {
                    return Err(format!(
                        "two kernels for the compression of 2^{} rows",
                        kernel.log_size
                    ));
                }
                continue;
            }
            if kernel.operation != EVALUATE_LAYER {
                return Err(format!(
                    "this prover has no operation {:?}, which {name} is for",
                    kernel.operation
                ));
            }
            let Some(layer) = kernel.layer else {
                return Err(format!("{name}: a layer of evaluate, of no layer"));
            };
            let log_size = kernel.log_size;
            if !(MIN_LOG_SIZE..=MAX_LOG_SIZE).contains(&log_size) || layer >= log_size {
                return Err(format!("{name}: no layer {layer} of size 2^{log_size}"));
            }
            let n = 1usize << log_size;
            let takes = [
                ArgumentJson::int32("output", n),
                ArgumentJson::int32("values", n),
                ArgumentJson::int32("twiddles", n >> (layer + 1)),
            ];
            if kernel.arguments != takes {
                return Err(format!(
                    "{name} does not take what layer {layer} of size 2^{log_size} takes"
                ));
            }
            if kernel.launches == 0 || (kernel.launches > 1) != kernel.takes_part {
                return Err(format!("{name}: {} launches", kernel.launches));
            }
            if wanted.insert((log_size, layer), kernel).is_some() {
                return Err(format!(
                    "two kernels for layer {layer} of size 2^{log_size}"
                ));
            }
        }

        let library_path = library_of(&source_path, &hash, build_dir, compiler)?;
        let library = Library::open(&library_path)?;
        let mut evaluate_layers = BTreeMap::new();
        for (key, kernel) in wanted {
            let address = library.function(&kernel.function)?;
            // SAFETY: the address is a function's, of the library held by
            // the pack that will hold this. That it has this signature is
            // what the manifest says of it, and what tinygrad wrote: buffers
            // in the manifest's order, and the part where it takes one.
            let function = unsafe {
                if kernel.takes_part {
                    let part = std::mem::transmute::<*mut c_void, Part>(address);
                    LayerFunction::Parts(part, kernel.launches)
                } else {
                    LayerFunction::Whole(std::mem::transmute::<*mut c_void, Whole>(address))
                }
            };
            evaluate_layers.insert(key, function);
        }
        let mut compress = BTreeMap::new();
        for (log_rows, (kernel, order)) in wanted_compress {
            let address = library.function(&kernel.function)?;
            // SAFETY: as for a layer: the address is a function's, of the
            // library this pack holds, and the manifest says it takes the
            // states out and then the eighteen buffers `order` names.
            let function =
                unsafe { std::mem::transmute::<*mut c_void, blake2s::Function>(address) };
            compress.insert(log_rows, blake2s::Compress { function, order });
        }
        Ok(Self {
            evaluate_layers,
            compress,
            compressions: [AtomicU64::new(0), AtomicU64::new(0)],
            tinygrad: manifest.tinygrad,
            source_hash: hash,
            _library: library,
        })
    }

    /// The tinygrad version that wrote the pack, as its manifest says.
    pub fn tinygrad(&self) -> &str {
        &self.tinygrad
    }

    /// The hash of the pack's source, in hexadecimal.
    pub fn source_hash(&self) -> &str {
        &self.source_hash
    }

    /// The sizes the pack has every layer of `evaluate` for.
    pub fn evaluate_log_sizes(&self) -> Vec<u32> {
        (MIN_LOG_SIZE..=MAX_LOG_SIZE)
            .filter(|&log_size| self.has_evaluate(log_size))
            .collect()
    }

    fn has_evaluate(&self, log_size: u32) -> bool {
        log_size >= MIN_LOG_SIZE
            && (0..log_size).all(|layer| self.evaluate_layers.contains_key(&(log_size, layer)))
    }

    /// One layer: `output` from `values` and the layer's `twiddles`.
    fn evaluate_layer(
        &self,
        log_size: u32,
        layer: u32,
        output: &mut [u32],
        values: &[u32],
        twiddles: &[u32],
        launch: Launch,
    ) {
        let n = 1usize << log_size;
        // What the kernel reads and writes, as its manifest said and `open`
        // checked. The kernel is trusted to stay inside them.
        assert_eq!(output.len(), n);
        assert_eq!(values.len(), n);
        assert_eq!(twiddles.len(), n >> (layer + 1));
        let (out, values, twiddles) = (
            output.as_mut_ptr().cast::<i32>(),
            values.as_ptr().cast::<i32>(),
            twiddles.as_ptr().cast::<i32>(),
        );
        // SAFETY: the three buffers are of the sizes the kernel was written
        // for and do not overlap: `output` is borrowed uniquely, for the
        // whole of every call. `u32` and `i32` are the same four bytes. The
        // parts of a kernel write to different places of the output.
        match self.evaluate_layers[&(log_size, layer)] {
            LayerFunction::Whole(function) => unsafe { function(out, values, twiddles) },
            LayerFunction::Parts(function, parts) if launch == Launch::Inline => {
                for part in 0..parts {
                    unsafe { function(out, values, twiddles, part as c_int) }
                }
            }
            LayerFunction::Parts(function, parts) => {
                let shared = Shared((out, values, twiddles));
                std::thread::scope(|scope| {
                    for part in 0..parts {
                        scope.spawn(move || {
                            let (out, values, twiddles) = shared.get();
                            unsafe { function(out, values, twiddles, part as c_int) }
                        });
                    }
                });
            }
        }
    }

    /// The proof library's `evaluate`: the values of the polynomial with
    /// these `coefficients` on `domain`, in bit-reversed order.
    ///
    /// `twiddle_tree` is the twiddles of a tree the domain's half coset is a
    /// doubling of, as the proof library's CPU backend holds them: plain
    /// values below P. `coefficients` may be fewer than the domain's points,
    /// a power of two of them; the rest are zero. Every value must be below
    /// P, and so is every value returned.
    ///
    /// Each layer is one kernel, reading one buffer and writing another. The
    /// low layers of a large column are done a block at a time, as
    /// [`KernelPack::evaluate_in_blocks`] says, where the pack has a size
    /// for it.
    pub fn evaluate(
        &self,
        coefficients: &[u32],
        domain: CircleDomain,
        twiddle_tree: &[u32],
        launch: Launch,
    ) -> Result<Vec<u32>, String> {
        // A column that is itself no larger than a block is done whole.
        let block = (MIN_LOG_SIZE..=BLOCK_LOG_SIZE)
            .rev()
            .filter(|_| domain.log_size() > BLOCK_LOG_SIZE)
            .find(|&log_size| self.has_evaluate(log_size));
        self.evaluate_in_blocks(coefficients, domain, twiddle_tree, launch, block)
    }

    /// [`KernelPack::evaluate`] with the block chosen by the caller.
    ///
    /// Layer `i` combines values `2^i` apart, inside blocks of `2^(i + 1)`:
    /// below layer `b`, a column is `2^(log_size - b)` blocks of `2^b`
    /// values that have nothing to do with one another, and the layers left
    /// are those of an `evaluate` of size `2^b` on each, with its share of
    /// each layer's twiddles. With `block_log_size` of `Some(b)`, the layers
    /// from the top down to `b` are each one kernel over the whole column,
    /// and then each block is taken through the rest by the kernels of size
    /// `2^b`. The values are the same; a block that fits the processor's
    /// cache is read from memory once and not once a layer. With `None`,
    /// every layer is one kernel over the whole column.
    pub fn evaluate_in_blocks(
        &self,
        coefficients: &[u32],
        domain: CircleDomain,
        twiddle_tree: &[u32],
        launch: Launch,
        block_log_size: Option<u32>,
    ) -> Result<Vec<u32>, String> {
        let log_size = domain.log_size();
        if let Some(block) = block_log_size {
            if block >= log_size || !self.has_evaluate(block) {
                return Err(format!(
                    "no blocks of 2^{block} for columns of 2^{log_size}: the block is smaller                      than the column and of a size the kernel pack has"
                ));
            }
        }
        if !self.has_evaluate(log_size) {
            return Err(format!(
                "the kernel pack has no evaluate for columns of 2^{log_size}: write the kernels \
                 again with that size"
            ));
        }
        let n = 1usize << log_size;
        if coefficients.len() > n || !coefficients.len().is_power_of_two() {
            return Err(format!(
                "{} coefficients for a domain of {n} points",
                coefficients.len()
            ));
        }
        // The proof library's own slices of the tree: `line[j]` is layer
        // `j + 1`'s twiddles. Layer 0's are made from layer 1's: each pair
        // `(x, y)` there gives `y, -y, -x, x`.
        let line = domain_line_twiddles_from_tree(domain, twiddle_tree);
        let negative = |value: u32| (-BaseField::from_u32_unchecked(value)).0;
        let circle: Vec<u32> = line[0]
            .chunks_exact(2)
            .flat_map(|pair| [pair[1], negative(pair[1]), negative(pair[0]), pair[0]])
            .collect();
        debug_assert!(twiddle_tree.iter().all(|&twiddle| twiddle < P));

        // Two buffers, written in turn, so that the last layer writes the
        // one that is returned.
        let mut ours = vec![0u32; n];
        let mut other = vec![0u32; n];
        let layers = log_size as usize;
        // Whether the first layer writes `ours`.
        let mut into_ours = layers % 2 == 1;
        let padded = coefficients.len() < n;
        if padded {
            let first = if into_ours { &mut other } else { &mut ours };
            first[..coefficients.len()].copy_from_slice(coefficients);
        }
        let layer_twiddles = |layer: u32| -> &[u32] {
            if layer == 0 {
                &circle[..]
            } else {
                line[layer as usize - 1]
            }
        };
        let whole_down_to = block_log_size.unwrap_or(0);
        for (step, layer) in (whole_down_to..log_size).rev().enumerate() {
            let twiddles = layer_twiddles(layer);
            let (output, values) = if into_ours {
                (&mut ours, &other)
            } else {
                (&mut other, &ours)
            };
            let values = if step == 0 && !padded {
                coefficients
            } else {
                &values[..]
            };
            self.evaluate_layer(log_size, layer, output, values, twiddles, launch);
            into_ours = !into_ours;
        }

        if let Some(block_log) = block_log_size {
            // At least one layer ran over the whole column, so the values
            // are in one of the two buffers. Each block of the two is a pair
            // that is written in turn, as the whole buffers were.
            let block = 1usize << block_log;
            let (output, values) = if into_ours {
                (&mut ours, &mut other)
            } else {
                (&mut other, &mut ours)
            };
            let mut pairs: Vec<(&mut [u32], &mut [u32])> = output
                .chunks_mut(block)
                .zip(values.chunks_mut(block))
                .collect();
            let through = |index: usize, pair: &mut (&mut [u32], &mut [u32])| {
                let (mut output, mut values) = (&mut *pair.0, &mut *pair.1);
                for layer in (0..block_log).rev() {
                    // The block's share of the layer's twiddles.
                    let width = block >> (layer + 1);
                    let twiddles = &layer_twiddles(layer)[index * width..][..width];
                    self.evaluate_layer(block_log, layer, output, values, twiddles, Launch::Inline);
                    std::mem::swap(&mut output, &mut values);
                }
            };
            let threads = match launch {
                Launch::Inline => 1,
                Launch::Threads => std::thread::available_parallelism().map_or(1, |n| n.get()),
            };
            let each = pairs.len().div_ceil(threads).max(1);
            if threads == 1 || pairs.len() == 1 {
                for (index, pair) in pairs.iter_mut().enumerate() {
                    through(index, pair);
                }
            } else {
                std::thread::scope(|scope| {
                    for (group, mine) in pairs.chunks_mut(each).enumerate() {
                        let through = &through;
                        scope.spawn(move || {
                            for (offset, pair) in mine.iter_mut().enumerate() {
                                through(group * each + offset, pair);
                            }
                        });
                    }
                });
            }
        }
        Ok(ours)
    }

    /// [`KernelPack::evaluate`] for many polynomials on one domain, a
    /// polynomial to a thread at a time.
    pub fn evaluate_columns(
        &self,
        columns: &[&[u32]],
        domain: CircleDomain,
        twiddle_tree: &[u32],
        threads: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let next = AtomicUsize::new(0);
        let workers = threads.clamp(1, columns.len().max(1));
        let mut done: Vec<(usize, Result<Vec<u32>, String>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(column) = columns.get(index) else {
                                return mine;
                            };
                            let made = self.evaluate(column, domain, twiddle_tree, Launch::Inline);
                            mine.push((index, made));
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("a kernel's thread panicked"))
                .collect()
        });
        done.sort_by_key(|(index, _)| *index);
        done.into_iter().map(|(_, made)| made).collect()
    }
}
