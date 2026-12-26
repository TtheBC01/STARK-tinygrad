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
//! The operations, each a driver over a few kernels. A driver moves values
//! to where a kernel reads them and hands pieces of the work to threads. It
//! does no arithmetic: every sum, product and hash is a kernel's.
//!
//! - `kernels/blake2s.rs`: BLAKE2s's compression function on many rows at
//!   once, and on it the hashing of a Merkle tree's leaves and layers.
//! - `kernels/fft.rs`: the layers of the circle FFT in both directions, and
//!   on them the proof library's `interpolate` and `evaluate` for columns
//!   of any size.
//! - `kernels/sum.rs`: the inner product of a column with weights in the
//!   extension field, which is the proof library's evaluation of a column
//!   at a point outside its domain.
//! - `kernels/secure.rs`: FRI's quotients and folds, on columns of the
//!   extension field: the numerators of a sample point, the quotient at
//!   every row, and the fold of a line and of a circle.
//! - `kernels/lookup.rs`: the lookup argument's columns: the fractions of a
//!   table's entries, their sum over the rows, and the last column's
//!   running sum.
//! - `kernels/constraints.rs`: a table's constraints, each by the kernel of
//!   its structure. These are a model's own: a pack has them for the model
//!   it was written for.

mod blake2s;
mod constraints;
mod fft;
mod lookup;
mod secure;
mod sum;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde::Deserialize;
use stwo::core::vcs::blake2_hash::Blake2sHasher;

pub use constraints::{Constraint, ConstraintValue, CONSTRAINT_LOG_ROWS};
pub use fft::{Direction, Evaluation, Interpolation, BLOCK_LOG_SIZE, MIN_FFT_LOG_SIZE};
pub use lookup::{LookupEntry, LookupValue, Multiplicity, LOOKUP_ELEMENTS, LOOKUP_TUPLE};
pub use secure::{Fold, QuotientTerm, MIN_SECURE_LOG_ROWS, QUOTIENT_CONSTANTS};
pub use sum::{MAX_INNER_PRODUCT_LOG_ROWS, MIN_INNER_PRODUCT_LOG_ROWS};

/// The pack format this prover reads.
pub const FORMAT: &str = "tinystark-kernels/4";
const MANIFEST_FILE: &str = "kernels.json";
const EVALUATE_LAYER: &str = "evaluate_layer";
const INTERPOLATE_LAYER: &str = "interpolate_layer";
const SCALE: &str = "scale";
const INNER_PRODUCT: &str = "inner_product";
const ACCUMULATE_NUMERATORS: &str = "accumulate_numerators";
const COMBINE_QUOTIENTS: &str = "combine_quotients";
const FOLD_LINE: &str = "fold_line";
const FOLD_CIRCLE_INTO_LINE: &str = "fold_circle_into_line";
const CONSTRAINT: &str = "constraint";
const LOOKUP_FRACTIONS: &str = "lookup_fractions";
const SUM_ROWS: &str = "sum_rows";
const PREFIX_SUM: &str = "prefix_sum";
const BLAKE2S_COMPRESS: &str = "blake2s_compress";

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
    /// For a constraint's kernel, the name of the structure it is of.
    #[serde(default)]
    structure: Option<String>,
    function: String,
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

/// A raw pointer that may cross to another thread: the threads of a driver
/// write to places that no other thread touches.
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

/// What a kernel of a manifest is, once its record has been checked.
enum Wanted {
    Compress(u32, [u8; blake2s::INPUTS]),
    Layer(Direction, u32, u32),
    Scale(u32),
    InnerProduct(u32),
    Fold(Fold, u32, Vec<u8>),
    Numerators(u32, usize, Vec<u8>),
    Quotient(u32, Vec<u8>),
    Fractions(u32, usize, Vec<u8>),
    SumRows(u32, Vec<u8>),
    PrefixSum(u32, Vec<u8>),
    Constraint {
        structure: String,
        values: usize,
        base: usize,
        secure: usize,
        order: Vec<u8>,
    },
}

/// An open kernel pack.
pub struct KernelPack {
    /// BLAKE2s's compression by how many rows a call does, as a power of
    /// two.
    compress: BTreeMap<u32, blake2s::Compress>,
    /// How many rows this pack's compression kernels have compressed: of
    /// columns, for leaves, and of pairs of hashes, for layers.
    compressions: [AtomicU64; 2],
    /// The FFT's layers by direction, size and layer.
    layers: BTreeMap<(Direction, u32, u32), fft::Layer>,
    /// `scale` by size.
    scales: BTreeMap<u32, fft::Layer>,
    /// How many values this pack's kernels have taken through a whole
    /// `evaluate` and through a whole `interpolate`.
    transformed: [AtomicU64; 2],
    /// The inner product by how many rows a call sums, as a power of two.
    inner_products: BTreeMap<u32, sum::InnerProduct>,
    /// How many rows this pack's inner products have summed.
    summed: AtomicU64,
    /// FRI's folds by which and by the rows a call writes, as a power of
    /// two.
    folds: BTreeMap<(Fold, u32), secure::Ordered>,
    /// The sums of numerators by a call's rows, as a power of two, and
    /// columns.
    numerators: BTreeMap<(u32, usize), secure::Ordered>,
    /// The quotient by a call's rows, as a power of two.
    quotients: BTreeMap<u32, secure::Ordered>,
    /// How much these have done: see [`KernelPack::secure_rows`].
    secure_rows: [AtomicU64; 3],
    /// The lookup argument's fractions by a call's rows, as a power of
    /// two, and entries.
    fractions: BTreeMap<(u32, usize), secure::Ordered>,
    /// The sum over rows by a call's rows, as a power of two.
    sums_of_rows: BTreeMap<u32, secure::Ordered>,
    /// The running sum by a call's rows, as a power of two.
    prefix_sums: BTreeMap<u32, secure::Ordered>,
    /// How much these have done: see [`KernelPack::lookup_rows`].
    lookup_rows: [AtomicU64; 3],
    /// The constraints' kernels, by their structures' names.
    constraints: BTreeMap<String, constraints::ConstraintKernel>,
    /// How many rows of constraints these have evaluated.
    constraint_rows: AtomicU64,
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

        let mut wanted = Vec::new();
        let mut seen = BTreeSet::new();
        for kernel in &manifest.kernels {
            let name = &kernel.function;
            let plain = name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
            if name.is_empty() || !plain {
                return Err(format!("{name:?} is not a function's name"));
            }
            let (what, described) = match kernel.operation.as_str() {
                BLAKE2S_COMPRESS => (
                    Wanted::Compress(kernel.log_size, blake2s::order_of(kernel)?),
                    format!("the compression of 2^{} rows", kernel.log_size),
                ),
                EVALUATE_LAYER => fft::layer_of(kernel, Direction::Evaluate)?,
                INTERPOLATE_LAYER => fft::layer_of(kernel, Direction::Interpolate)?,
                SCALE => fft::scale_of(kernel)?,
                INNER_PRODUCT => sum::inner_product_of(kernel)?,
                ACCUMULATE_NUMERATORS => secure::numerators_of(kernel)?,
                COMBINE_QUOTIENTS => secure::quotient_of(kernel)?,
                FOLD_LINE => secure::fold_of(kernel, Fold::Line)?,
                FOLD_CIRCLE_INTO_LINE => secure::fold_of(kernel, Fold::CircleIntoLine)?,
                CONSTRAINT => constraints::constraint_of(kernel)?,
                LOOKUP_FRACTIONS => lookup::fractions_of(kernel)?,
                SUM_ROWS => lookup::sum_of(kernel)?,
                PREFIX_SUM => lookup::prefix_of(kernel)?,
                other => {
                    return Err(format!(
                        "this prover has no operation {other:?}, which {name} is for"
                    ))
                }
            };
            if !seen.insert(described.clone()) {
                return Err(format!("two kernels for {described}"));
            }
            wanted.push((what, name));
        }

        let library_path = library_of(&source_path, &hash, build_dir, compiler)?;
        let library = Library::open(&library_path)?;
        let mut pack = Self {
            compress: BTreeMap::new(),
            compressions: [AtomicU64::new(0), AtomicU64::new(0)],
            layers: BTreeMap::new(),
            scales: BTreeMap::new(),
            transformed: [AtomicU64::new(0), AtomicU64::new(0)],
            inner_products: BTreeMap::new(),
            summed: AtomicU64::new(0),
            folds: BTreeMap::new(),
            numerators: BTreeMap::new(),
            quotients: BTreeMap::new(),
            secure_rows: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            fractions: BTreeMap::new(),
            sums_of_rows: BTreeMap::new(),
            prefix_sums: BTreeMap::new(),
            lookup_rows: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            constraints: BTreeMap::new(),
            constraint_rows: AtomicU64::new(0),
            tinygrad: manifest.tinygrad,
            source_hash: hash,
            _library: library,
        };
        for (what, name) in wanted {
            let address = pack._library.function(name)?;
            // SAFETY, for each: the address is a function's, of the library
            // this pack holds for as long as it holds the function. That it
            // has the signature is what the manifest says of it, which was
            // checked above against what the operation takes, and what
            // tinygrad wrote: the output and then the buffers in the
            // manifest's order.
            match what {
                Wanted::Compress(log_rows, order) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, blake2s::Function>(address) };
                    pack.compress
                        .insert(log_rows, blake2s::Compress { function, order });
                }
                Wanted::Layer(direction, log_size, layer) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, fft::Layer>(address) };
                    pack.layers.insert((direction, log_size, layer), function);
                }
                Wanted::Scale(log_size) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, fft::Layer>(address) };
                    pack.scales.insert(log_size, function);
                }
                Wanted::InnerProduct(log_rows) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, sum::InnerProduct>(address) };
                    pack.inner_products.insert(log_rows, function);
                }
                // These three keep the address, and choose the function's
                // type by how many buffers the manifest said it reads.
                Wanted::Fold(kind, log_rows, order) => {
                    pack.folds
                        .insert((kind, log_rows), secure::Ordered::new(address, order));
                }
                Wanted::Numerators(log_rows, columns, order) => {
                    pack.numerators
                        .insert((log_rows, columns), secure::Ordered::new(address, order));
                }
                Wanted::Quotient(log_rows, order) => {
                    pack.quotients
                        .insert(log_rows, secure::Ordered::new(address, order));
                }
                Wanted::Fractions(log_rows, entries, order) => {
                    pack.fractions
                        .insert((log_rows, entries), secure::Ordered::new(address, order));
                }
                Wanted::SumRows(log_rows, order) => {
                    pack.sums_of_rows
                        .insert(log_rows, secure::Ordered::new(address, order));
                }
                Wanted::PrefixSum(log_rows, order) => {
                    pack.prefix_sums
                        .insert(log_rows, secure::Ordered::new(address, order));
                }
                Wanted::Constraint {
                    structure,
                    values,
                    base,
                    secure,
                    order,
                } => {
                    let kernel =
                        constraints::ConstraintKernel::new(address, values, base, secure, order);
                    pack.constraints.insert(structure, kernel);
                }
            }
        }
        Ok(pack)
    }

    /// The tinygrad version that wrote the pack, as its manifest says.
    pub fn tinygrad(&self) -> &str {
        &self.tinygrad
    }

    /// The hash of the pack's source, in hexadecimal.
    pub fn source_hash(&self) -> &str {
        &self.source_hash
    }
}
