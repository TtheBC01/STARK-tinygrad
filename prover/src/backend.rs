//! Which of the proof library's backends a proof is made on.
//!
//! Stwo does its heavy arithmetic through a backend: a type that says how
//! columns are held and how each operation on them is done. This prover used
//! its SIMD backend alone. [`ProverBackend`] is what the prover asks of a
//! backend, so that it can be handed another.
//!
//! [`TinygradBackend`], behind the `tinygrad-backend` feature, is the other:
//! the backend of `docs/TINYGRAD_BACKEND.md`, whose operations are to be
//! kernels that tinygrad writes. It holds its columns as the SIMD backend
//! does, and began as a **pass-through** that hands every operation to the
//! SIMD backend. Operations are replaced one at a time, by the kernels of a
//! kernel pack ([`crate::kernels`]). So far: the hashing of Merkle trees,
//! the FFT in both directions, the evaluation of a column at a point
//! outside its domain, FRI's quotients and folds, the lookup argument's
//! columns, and the constraints of a table whose pack has their kernels. A
//! proof made on it is byte for byte the SIMD backend's, which a test holds
//! it to.

use stwo::core::air::accumulation::PointEvaluationAccumulator;
use stwo::core::air::Component;
use stwo::core::circle::CirclePoint;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::TreeVec;
use stwo::core::vcs_lifted::blake2_merkle::Blake2sMerkleChannel;
use stwo::core::ColumnVec;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{BackendForChannel, ColumnOps};
use stwo::prover::poly::circle::PolyOps;
use stwo::prover::{ComponentProver, DomainEvaluationAccumulator, Trace};
use stwo_constraint_framework::{FrameworkComponent, FrameworkEval};

use crate::air::Bus;
use crate::prove::{logup_in_pairs, Entry};
use crate::util::trace::Evaluation;

/// A backend this prover can make a proof on.
///
/// Its base-field columns are the SIMD backend's, in host memory, and so are
/// its twiddles: the prover builds its columns once, as it always has, and
/// hands them to whichever backend is asked for.
pub trait ProverBackend:
    BackendForChannel<Blake2sMerkleChannel>
    + ColumnOps<BaseField, Column = BaseColumn>
    + PolyOps<Twiddles = Vec<u32>>
{
    /// The name the backend is chosen by.
    const NAME: &'static str;

    /// A table's component, with the table's claimed sum, as something this
    /// backend can evaluate the constraints of.
    fn component_prover<'a, E: FrameworkEval + Sync>(
        table: Table<'a, E>,
    ) -> Box<dyn ComponentProver<Self> + 'a>;

    /// The lookup argument's columns for a table of `2^log_size` rows, and
    /// the table's claimed sum: the entries batched two to a column in the
    /// order given, as the constraints' `finalize_logup_in_pairs` has them.
    /// `threads` is how many the backend may use for this table.
    ///
    /// The columns are made as the SIMD backend holds them, whatever the
    /// backend: the prover hands a backend its columns that way.
    fn lookup_columns(
        log_size: u32,
        entries: &[Entry],
        relation: &Bus,
        threads: usize,
    ) -> (ColumnVec<Evaluation>, SecureField) {
        let _ = threads;
        logup_in_pairs(log_size, entries, relation)
    }
}

impl ProverBackend for SimdBackend {
    const NAME: &'static str = "simd";

    fn component_prover<'a, E: FrameworkEval + Sync>(
        table: Table<'a, E>,
    ) -> Box<dyn ComponentProver<Self> + 'a> {
        Box::new(table)
    }
}

/// A table's component with the table's claimed sum beside it.
///
/// The constraint framework keeps a component's claimed sum to itself, and
/// a backend that evaluates the constraints by its own means has to be told
/// it. As a component this is the one it holds, in everything.
pub struct Table<'a, E: FrameworkEval> {
    pub component: &'a FrameworkComponent<E>,
    pub claimed_sum: SecureField,
}

impl<E: FrameworkEval> Component for Table<'_, E> {
    fn n_constraints(&self) -> usize {
        self.component.n_constraints()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        Component::max_constraint_log_degree_bound(self.component)
    }

    fn trace_log_degree_bounds(&self) -> TreeVec<ColumnVec<u32>> {
        self.component.trace_log_degree_bounds()
    }

    fn mask_points(
        &self,
        point: CirclePoint<SecureField>,
        max_log_degree_bound: u32,
    ) -> TreeVec<ColumnVec<Vec<CirclePoint<SecureField>>>> {
        self.component.mask_points(point, max_log_degree_bound)
    }

    fn preprocessed_column_indices(&self) -> ColumnVec<usize> {
        Component::preprocessed_column_indices(self.component)
    }

    fn evaluate_constraint_quotients_at_point(
        &self,
        point: CirclePoint<SecureField>,
        mask: &TreeVec<ColumnVec<Vec<SecureField>>>,
        evaluation_accumulator: &mut PointEvaluationAccumulator,
        max_log_degree_bound: u32,
    ) {
        self.component.evaluate_constraint_quotients_at_point(
            point,
            mask,
            evaluation_accumulator,
            max_log_degree_bound,
        );
    }
}

impl<E: FrameworkEval + Sync> ComponentProver<SimdBackend> for Table<'_, E> {
    fn evaluate_constraint_quotients_on_domain(
        &self,
        trace: &Trace<'_, SimdBackend>,
        evaluation_accumulator: &mut DomainEvaluationAccumulator<SimdBackend>,
    ) {
        self.component
            .evaluate_constraint_quotients_on_domain(trace, evaluation_accumulator);
    }
}

/// Which backend a model is prepared and proved on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    /// The proof library's SIMD backend: what this prover has always used.
    Simd,
    /// The tinygrad backend. See [`TinygradBackend`].
    #[cfg(feature = "tinygrad-backend")]
    Tinygrad,
}

/// The environment variable that chooses the backend: `simd`, which is what
/// it is when unset, or `tinygrad`.
pub const BACKEND_VARIABLE: &str = "TINYSTARK_BACKEND";

impl BackendChoice {
    /// The backend named, if this prover was built with it.
    pub fn named(name: &str) -> Result<Self, String> {
        match name {
            "simd" => Ok(Self::Simd),
            #[cfg(feature = "tinygrad-backend")]
            "tinygrad" => Ok(Self::Tinygrad),
            #[cfg(not(feature = "tinygrad-backend"))]
            "tinygrad" => Err(
                "this prover was built without the tinygrad backend (the Cargo feature \
                 `tinygrad-backend`)"
                    .into(),
            ),
            other => Err(format!(
                "unknown backend {other:?}: the backends are \"simd\" and \"tinygrad\""
            )),
        }
    }

    /// The backend the environment asks for: [`BACKEND_VARIABLE`], or the
    /// SIMD backend where it is not set.
    pub fn from_environment() -> Result<Self, String> {
        match std::env::var(BACKEND_VARIABLE) {
            Ok(name) => Self::named(&name).map_err(|why| format!("{BACKEND_VARIABLE}: {why}")),
            Err(std::env::VarError::NotPresent) => Ok(Self::Simd),
            Err(std::env::VarError::NotUnicode(_)) => {
                Err(format!("{BACKEND_VARIABLE} is not a backend's name"))
            }
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Simd => <SimdBackend as ProverBackend>::NAME,
            #[cfg(feature = "tinygrad-backend")]
            Self::Tinygrad => <TinygradBackend as ProverBackend>::NAME,
        }
    }
}

#[cfg(feature = "tinygrad-backend")]
pub use tinygrad::{calls, TinygradBackend, KERNEL_PACK_VARIABLE};

#[cfg(feature = "tinygrad-backend")]
mod tinygrad {
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, RwLock};

    use serde::{Deserialize, Serialize};
    use stwo::core::air::Component;
    use stwo::core::channel::Blake2sChannel;
    use stwo::core::circle::{CirclePoint, Coset};
    use stwo::core::constraints::coset_vanishing;
    use stwo::core::fields::m31::BaseField;
    use stwo::core::fields::qm31::{SecureField, SECURE_EXTENSION_DEGREE};
    use stwo::core::pcs::quotients::{quotient_constants, ColumnSampleBatch};
    use stwo::core::pcs::TreeVec;
    use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
    use stwo::core::poly::line::LineDomain;
    use stwo::core::poly::utils::domain_line_twiddles_from_tree;
    use stwo::core::proof_of_work::GrindOps;
    use stwo::core::utils::bit_reverse;
    use stwo::core::vcs::blake2_hash::Blake2sHash;
    use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
    use stwo::core::vcs_lifted::verifier::PACKED_LEAF_SIZE;
    use stwo::core::ColumnVec;
    use stwo::prover::backend::simd::column::{BaseColumn, SecureColumn};
    use stwo::prover::backend::simd::domain::CircleDomainBitRevIterator;
    use stwo::prover::backend::simd::qm31::PackedSecureField;
    use stwo::prover::backend::simd::SimdBackend;
    use stwo::prover::backend::{Backend, BackendForChannel, Col, Column, ColumnOps};
    use stwo::prover::fri::FriOps;
    use stwo::prover::line::LineEvaluation;
    use stwo::prover::lookups::gkr_prover::{GkrMultivariatePolyOracle, GkrOps, Layer};
    use stwo::prover::lookups::mle::{Mle, MleOps};
    use stwo::prover::lookups::utils::UnivariatePoly;
    use stwo::prover::mempool::BaseColumnPool;
    use stwo::prover::pcs::quotient_ops::AccumulatedNumerators;
    use stwo::prover::poly::circle::{
        CircleCoefficients, CircleEvaluation, PolyOps, SecureEvaluation,
    };
    use stwo::prover::poly::twiddles::{TwiddleBuffer, TwiddleTree};
    use stwo::prover::poly::BitReversedOrder;
    use stwo::prover::secure_column::SecureColumnByCoords;
    use stwo::prover::vcs_lifted::ops::{MerkleOpsLifted, PackLeavesOps};
    use stwo::prover::EvaluationMode;
    use stwo::prover::{
        AccumulationOps, ComponentProver, DomainEvaluationAccumulator, Poly, QuotientOps, Trace,
    };
    use stwo_constraint_framework::{FrameworkComponent, FrameworkEval, PREPROCESSED_TRACE_IDX};

    use super::Evaluation as SimdEvaluation;
    use super::{logup_in_pairs, Bus, Entry, ProverBackend, Table};
    use crate::kernels::{Constraint, ConstraintValue, CONSTRAINT_LOG_ROWS};
    use crate::kernels::{Evaluation as KernelEvaluation, Interpolation, KernelPack};
    use crate::kernels::{Fold, QuotientTerm, MIN_SECURE_LOG_ROWS};
    use crate::kernels::{LookupEntry, LookupValue, Multiplicity, LOOKUP_ELEMENTS};
    use crate::kernels::{MIN_FFT_LOG_SIZE, MIN_INNER_PRODUCT_LOG_ROWS};
    use crate::prove::{Num, Val};
    use crate::symbols::Mask;
    use crate::util::threads::worker_threads;

    /// The tinygrad backend. By the kernels it was given: its Merkle trees
    /// are hashed, its columns are interpolated and evaluated, a column is
    /// evaluated at a point outside its domain, FRI's quotients are made
    /// and its layers folded, a table's lookup columns are made, and its
    /// constraints are evaluated where the pack has their kernels. Every
    /// other operation is still the SIMD backend's.
    #[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
    pub struct TinygradBackend;

    // -----------------------------------------------------------------------
    // The kernels the backend computes with
    // -----------------------------------------------------------------------

    /// The environment variable that names a kernel pack's directory, for a
    /// process that was not given its kernels another way. The pack's
    /// library is built into `build` inside it.
    pub const KERNEL_PACK_VARIABLE: &str = "TINYSTARK_KERNEL_PACK";

    // The proof library asks a backend for an operation by its type alone,
    // with nothing of the caller's to carry a pack in: the kernels are the
    // process's.
    static KERNELS: RwLock<Option<Arc<KernelPack>>> = RwLock::new(None);

    impl TinygradBackend {
        /// Gives the backend the kernels it computes with from here on, in
        /// place of any it had. Refuses a pack that lacks an operation the
        /// backend does with kernels.
        pub fn use_kernels(pack: KernelPack) -> Result<(), String> {
            Self::fit(&pack)?;
            *KERNELS.write().unwrap_or_else(|held| held.into_inner()) = Some(Arc::new(pack));
            Ok(())
        }

        /// Gives the backend `pack` unless it has kernels already. Of two
        /// threads that both opened a pack, the first's is the backend's
        /// from then on, for both: one's kernels never take the place of
        /// the other's in the middle of its work.
        fn use_kernels_if_none(pack: KernelPack) -> Result<(), String> {
            Self::fit(&pack)?;
            KERNELS
                .write()
                .unwrap_or_else(|held| held.into_inner())
                .get_or_insert_with(|| Arc::new(pack));
            Ok(())
        }

        /// Whether a pack has every operation the backend does with
        /// kernels.
        fn fit(pack: &KernelPack) -> Result<(), String> {
            let lacks = if !pack.has_blake2s() {
                "no BLAKE2s compression of a single row, which the tinygrad backend hashes with"
            } else if !pack.has_fft() {
                "not every layer of the FFT, which the tinygrad backend interpolates and \
                 evaluates with"
            } else if !pack.has_inner_product() {
                "not every inner product, which the tinygrad backend evaluates a column at a \
                 point with"
            } else if !pack.has_secure() {
                "not every kernel of FRI's quotients and folds, which the tinygrad backend \
                 makes them with"
            } else if !pack.has_lookup() {
                "not every kernel of the lookup argument's columns, which the tinygrad \
                 backend makes them with"
            } else {
                ""
            };
            if !lacks.is_empty() {
                return Err(format!(
                    "the kernel pack has {lacks}: write the kernels again"
                ));
            }
            Ok(())
        }

        /// The kernels the backend has, if it was given any.
        pub fn kernels() -> Option<Arc<KernelPack>> {
            KERNELS
                .read()
                .unwrap_or_else(|held| held.into_inner())
                .clone()
        }

        /// Sees that the backend has its kernels before a proof needs them:
        /// those it was given, or else the pack that
        /// [`KERNEL_PACK_VARIABLE`] names, opened now. With neither it says
        /// so. It does not go on with the SIMD backend's code in their
        /// place.
        pub fn ready() -> Result<(), String> {
            if Self::kernels().is_some() {
                return Ok(());
            }
            let named = match std::env::var(KERNEL_PACK_VARIABLE) {
                Ok(dir) if !dir.trim().is_empty() => dir,
                _ => {
                    return Err(format!(
                        "the tinygrad backend has no kernels. {KERNEL_PACK_VARIABLE} names the \
                         directory of a kernel pack: `python -m tinystark kernels <directory>` \
                         writes one, and so does setting a model up with backend=\"tinygrad\""
                    ))
                }
            };
            let dir = Path::new(&named);
            let pack = KernelPack::open(dir, &dir.join("build"))
                .map_err(|why| format!("{KERNEL_PACK_VARIABLE}: {why}"))?;
            // Two threads may both have opened it: the first's is kept.
            Self::use_kernels_if_none(pack).map_err(|why| format!("{KERNEL_PACK_VARIABLE}: {why}"))
        }

        /// For this crate's own tests: the pack kept in the repository,
        /// unless the backend has kernels already.
        #[cfg(test)]
        pub(crate) fn use_test_kernels() {
            if Self::kernels().is_some() {
                return;
            }
            let here = Path::new(env!("CARGO_MANIFEST_DIR"));
            let pack = KernelPack::open(
                &here.join("tests/data/kernels"),
                &here.join("target/tmp/kernels-build"),
            )
            .unwrap();
            Self::use_kernels_if_none(pack).unwrap();
        }

        /// The kernels, for an operation that is done with them.
        fn kernels_for(operation: &str) -> Arc<KernelPack> {
            Self::kernels().unwrap_or_else(|| {
                panic!(
                    "{operation} on the tinygrad backend, which has no kernels: \
                     TinygradBackend::ready gives them before a proof is begun"
                )
            })
        }
    }

    /// A column's values as the words the SIMD backend holds them in, with
    /// nothing reduced: what the SIMD backend hashes.
    fn words(column: &BaseColumn) -> &[u32] {
        let values: &[BaseField] = column.as_slice();
        const {
            assert!(std::mem::size_of::<BaseField>() == std::mem::size_of::<u32>());
            assert!(std::mem::align_of::<BaseField>() == std::mem::align_of::<u32>());
        }
        // SAFETY: a field element is one `u32` and nothing else
        // (`repr(transparent)`), so the same memory is as many words, for
        // the same borrow.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) }
    }

    /// The same for a column that is written.
    fn words_mut(column: &mut BaseColumn) -> &mut [u32] {
        let values: &mut [BaseField] = column.as_mut_slice();
        // SAFETY: as in `words`, for a unique borrow. Every `u32` is a
        // value the column's type can hold: the SIMD backend's own
        // arithmetic leaves any value up to P in one, and the kernels write
        // none above P.
        unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u32>(), values.len()) }
    }

    /// A column of the extension field as the words the SIMD backend holds
    /// it in: for each 16 rows, their first coordinates, then their second,
    /// their third and their fourth.
    fn secure_words(column: &SecureColumn) -> &[u32] {
        const WORDS: usize = SECURE_EXTENSION_DEGREE << MIN_INNER_PRODUCT_LOG_ROWS;
        const {
            assert!(std::mem::size_of::<PackedSecureField>() == WORDS * std::mem::size_of::<u32>());
            assert!(std::mem::align_of::<PackedSecureField>() >= std::mem::align_of::<u32>());
        }
        // SAFETY: a packed value of the extension field is four vectors of
        // 16 `u32`, one for each coordinate, and nothing else: the size is
        // checked above, and a test of the kernels holds the order of the
        // coordinates to the SIMD backend's own sum.
        unsafe {
            std::slice::from_raw_parts(
                column.data.as_ptr().cast::<u32>(),
                column.data.len() * WORDS,
            )
        }
    }

    /// A new column of `len` values for the kernels to fill, as the SIMD
    /// backend makes one for its own FFT to fill: not written to here, so
    /// that the threads that fill it are the first to touch its memory.
    ///
    /// # Safety
    ///
    /// Every value must be written before any is read. The FFT's driver
    /// writes every place of what it is given, which its tests hold it to
    /// with buffers that are full of other values beforehand.
    unsafe fn unwritten(len: usize) -> BaseColumn {
        <BaseColumn as Column<BaseField>>::uninitialized(len)
    }

    /// The four coordinates of a column of the extension field, each as
    /// the words the SIMD backend holds it in.
    fn four(column: &SecureColumnByCoords<TinygradBackend>) -> [&[u32]; SECURE_EXTENSION_DEGREE] {
        column.columns.each_ref().map(words)
    }

    /// The same for a column that is written.
    fn four_mut(
        column: &mut SecureColumnByCoords<TinygradBackend>,
    ) -> [&mut [u32]; SECURE_EXTENSION_DEGREE] {
        column.columns.each_mut().map(words_mut)
    }

    /// A new column of the extension field for the kernels to fill.
    ///
    /// # Safety
    ///
    /// As [`unwritten`]: every value must be written before any is read.
    /// The drivers of FRI's kernels write every row of what they are given,
    /// which their tests hold them to with columns that are full of other
    /// values beforehand.
    unsafe fn unwritten_secure(len: usize) -> SecureColumnByCoords<TinygradBackend> {
        SecureColumnByCoords {
            // SAFETY: the caller's.
            columns: std::array::from_fn(|_| unsafe { unwritten(len) }),
        }
    }

    /// A value of the extension field as its four coordinates, each below
    /// P.
    fn coordinates(value: SecureField) -> [u32; SECURE_EXTENSION_DEGREE] {
        value.to_m31_array().map(|coordinate| coordinate.0)
    }

    type Simd = SimdBackend;
    type Evaluation<B> = CircleEvaluation<B, BaseField, BitReversedOrder>;

    // -----------------------------------------------------------------------
    // How often each operation is asked of the backend
    // -----------------------------------------------------------------------

    /// How often each operation has been asked of the tinygrad backend in
    /// this process. A test that two backends give the same proof says
    /// nothing if the second was never reached: these say that it was.
    pub mod calls {
        use super::{AtomicU64, Ordering};

        macro_rules! counters {
            ($($name:ident),* $(,)?) => {
                $(pub(in super::super) static $name: AtomicU64 = AtomicU64::new(0);)*

                /// Every operation by name, with how often it was called.
                pub fn snapshot() -> Vec<(&'static str, u64)> {
                    vec![$((stringify!($name), $name.load(Ordering::Relaxed))),*]
                }
            };
        }

        counters!(
            INTERPOLATE,
            INTERPOLATE_COLUMNS,
            EVAL_AT_POINT,
            BARYCENTRIC_WEIGHTS,
            BARYCENTRIC_EVAL_AT_POINT,
            EVAL_AT_POINT_BY_FOLDING,
            EXTEND,
            EVALUATE,
            EVALUATE_INTO,
            EVALUATE_POLYNOMIALS,
            PRECOMPUTE_TWIDDLES,
            SPLIT_AT_MID,
            ACCUMULATE_NUMERATORS,
            COMPUTE_QUOTIENTS_AND_COMBINE,
            FOLD_LINE,
            FOLD_CIRCLE_INTO_LINE,
            DECOMPOSE,
            ACCUMULATE,
            GENERATE_SECURE_POWERS,
            LIFT_AND_ACCUMULATE,
            BUILD_LEAVES,
            BUILD_NEXT_LAYER,
            PACK_LEAVES_INPUT,
            GRIND,
            BIT_REVERSE,
            CONSTRAINTS,
            // Not an operation: how many of the tables above had their
            // constraints left to the SIMD backend.
            CONSTRAINTS_BY_SIMD,
        );

        /// How often the operation of this name was called.
        pub fn of(name: &str) -> u64 {
            snapshot()
                .into_iter()
                .find(|(known, _)| *known == name)
                .map_or_else(|| panic!("no operation {name:?}"), |(_, count)| count)
        }
    }

    fn count(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    thread_local! {
        /// How many tables had their constraints evaluated on this thread
        /// by the kernels, and how many were left to the SIMD backend. The
        /// proof library asks for a proof's tables one after another on the
        /// thread that makes the proof, so a test reads its own proof's.
        static CONSTRAINT_TABLES: std::cell::Cell<(u64, u64)> =
            const { std::cell::Cell::new((0, 0)) };
    }

    impl TinygradBackend {
        /// How many tables' constraints this thread has had evaluated by
        /// the kernels, and how many it has left to the SIMD backend.
        pub fn constraint_tables() -> (u64, u64) {
            CONSTRAINT_TABLES.get()
        }
    }

    // -----------------------------------------------------------------------
    // The same data under the other backend's name
    // -----------------------------------------------------------------------

    /// A type that is `Other` in all but name: every field has the same type
    /// in both.
    ///
    /// Stwo's types carry the backend as a parameter, and use it only to
    /// name the types of their columns and twiddles. This backend's are the
    /// SIMD backend's own: `BaseColumn`, `SecureColumn`, `Vec<Blake2sHash>`
    /// and `Vec<u32>`. So a `CircleEvaluation<TinygradBackend, ..>` and a
    /// `CircleEvaluation<SimdBackend, ..>` are the same fields in the same
    /// struct, and one can be read as the other.
    ///
    /// # Safety
    ///
    /// Implement it only for a pair of instantiations of one generic type
    /// whose fields have identical types in both. Rust does not promise that
    /// two such instantiations are laid out alike. The compiler lays a struct
    /// out from its fields' types alone; [`as_simd`] refuses at compile time
    /// a pair whose sizes or alignments differ, and `same_place!` below a
    /// pair with a nameable field at another offset. The proofs this backend
    /// makes are held byte for byte to the SIMD backend's, which reads every
    /// one of these types through such a view.
    ///
    /// A view is needed only where an operation is handed on to the SIMD
    /// backend. One that this backend does itself reads the fields, and
    /// needs none.
    unsafe trait SameAs<Other> {}

    // SAFETY, for each: one generic type, instantiated for the two backends,
    // whose column and twiddle types are the same types.
    unsafe impl SameAs<TwiddleTree<Simd>> for TwiddleTree<TinygradBackend> {}
    unsafe impl SameAs<CircleCoefficients<Simd>> for CircleCoefficients<TinygradBackend> {}
    unsafe impl SameAs<Evaluation<Simd>> for Evaluation<TinygradBackend> {}
    unsafe impl SameAs<LineEvaluation<Simd>> for LineEvaluation<TinygradBackend> {}
    unsafe impl SameAs<SecureEvaluation<Simd, BitReversedOrder>>
        for SecureEvaluation<TinygradBackend, BitReversedOrder>
    {
    }
    unsafe impl SameAs<SecureColumnByCoords<Simd>> for SecureColumnByCoords<TinygradBackend> {}
    unsafe impl SameAs<BaseColumnPool<Simd>> for BaseColumnPool<TinygradBackend> {}
    unsafe impl SameAs<DomainEvaluationAccumulator<Simd>>
        for DomainEvaluationAccumulator<TinygradBackend>
    {
    }
    unsafe impl<'a> SameAs<Trace<'a, Simd>> for Trace<'a, TinygradBackend> {}
    // A reference to one is a reference to the other.
    unsafe impl<'a> SameAs<&'a Evaluation<Simd>> for &'a Evaluation<TinygradBackend> {}

    const fn same_layout<Ours, Theirs>() {
        assert!(std::mem::size_of::<Ours>() == std::mem::size_of::<Theirs>());
        assert!(std::mem::align_of::<Ours>() == std::mem::align_of::<Theirs>());
    }

    // Where a field can be named from here, it is at the same place in both.
    // With the sizes, that fixes every field of all of these types but the
    // constraint accumulator, whose fields are private to the library.
    macro_rules! same_place {
        ($($ours:ty, $theirs:ty: $($field:ident),+;)*) => {
            const _: () = {
                $($(assert!(
                    std::mem::offset_of!($ours, $field) == std::mem::offset_of!($theirs, $field)
                );)+)*
            };
        };
    }

    same_place! {
        TwiddleTree<TinygradBackend>, TwiddleTree<Simd>: root_coset, twiddles, itwiddles;
        CircleCoefficients<TinygradBackend>, CircleCoefficients<Simd>: coeffs;
        Evaluation<TinygradBackend>, Evaluation<Simd>: domain, values;
        LineEvaluation<TinygradBackend>, LineEvaluation<Simd>: values;
        SecureEvaluation<TinygradBackend, BitReversedOrder>,
            SecureEvaluation<Simd, BitReversedOrder>: domain, values;
        SecureColumnByCoords<TinygradBackend>, SecureColumnByCoords<Simd>: columns;
        Trace<'static, TinygradBackend>, Trace<'static, Simd>: polys;
    }

    /// `value` as the SIMD backend's type of the same fields.
    fn as_simd<Ours: SameAs<Theirs>, Theirs>(value: &Ours) -> &Theirs {
        const { same_layout::<Ours, Theirs>() };
        // SAFETY: `SameAs` says the two are one generic type with fields of
        // identical types, and the line above that they agree in size and
        // alignment. The borrow is the same borrow.
        unsafe { &*std::ptr::from_ref(value).cast::<Theirs>() }
    }

    fn as_simd_mut<Ours: SameAs<Theirs>, Theirs>(value: &mut Ours) -> &mut Theirs {
        const { same_layout::<Ours, Theirs>() };
        // SAFETY: as in `as_simd`, for a unique borrow.
        unsafe { &mut *std::ptr::from_mut(value).cast::<Theirs>() }
    }

    fn slice_as_simd<Ours: SameAs<Theirs>, Theirs>(values: &[Ours]) -> &[Theirs] {
        const { same_layout::<Ours, Theirs>() };
        // SAFETY: as in `as_simd`, for each element; the length is the
        // slice's own.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<Theirs>(), values.len()) }
    }

    // Owned values are taken apart and put together again: no view is needed.

    fn evaluation_to_simd(eval: Evaluation<TinygradBackend>) -> Evaluation<Simd> {
        CircleEvaluation::new(eval.domain, eval.values)
    }

    fn evaluation_from_simd(eval: Evaluation<Simd>) -> Evaluation<TinygradBackend> {
        CircleEvaluation::new(eval.domain, eval.values)
    }

    fn coefficients_to_simd(poly: CircleCoefficients<TinygradBackend>) -> CircleCoefficients<Simd> {
        CircleCoefficients::new(poly.coeffs)
    }

    fn coefficients_from_simd(
        poly: CircleCoefficients<Simd>,
    ) -> CircleCoefficients<TinygradBackend> {
        CircleCoefficients::new(poly.coeffs)
    }

    fn secure_to_simd(column: SecureColumnByCoords<TinygradBackend>) -> SecureColumnByCoords<Simd> {
        SecureColumnByCoords {
            columns: column.columns,
        }
    }

    fn secure_from_simd(
        column: SecureColumnByCoords<Simd>,
    ) -> SecureColumnByCoords<TinygradBackend> {
        SecureColumnByCoords {
            columns: column.columns,
        }
    }

    fn secure_evaluation_from_simd(
        eval: SecureEvaluation<Simd, BitReversedOrder>,
    ) -> SecureEvaluation<TinygradBackend, BitReversedOrder> {
        SecureEvaluation::new(eval.domain, secure_from_simd(eval.values))
    }

    fn line_from_simd(eval: LineEvaluation<Simd>) -> LineEvaluation<TinygradBackend> {
        LineEvaluation::new(eval.domain(), secure_from_simd(eval.values))
    }

    // -----------------------------------------------------------------------
    // Columns
    // -----------------------------------------------------------------------

    impl ColumnOps<BaseField> for TinygradBackend {
        type Column = BaseColumn;

        fn bit_reverse_column(column: &mut Self::Column) {
            count(&calls::BIT_REVERSE);
            <Simd as ColumnOps<BaseField>>::bit_reverse_column(column);
        }
    }

    impl ColumnOps<SecureField> for TinygradBackend {
        type Column = SecureColumn;

        fn bit_reverse_column(column: &mut Self::Column) {
            count(&calls::BIT_REVERSE);
            <Simd as ColumnOps<SecureField>>::bit_reverse_column(column);
        }
    }

    impl ColumnOps<Blake2sHash> for TinygradBackend {
        type Column = Vec<Blake2sHash>;

        fn bit_reverse_column(column: &mut Self::Column) {
            count(&calls::BIT_REVERSE);
            <Simd as ColumnOps<Blake2sHash>>::bit_reverse_column(column);
        }
    }

    // -----------------------------------------------------------------------
    // Polynomials
    // -----------------------------------------------------------------------

    /// The FFT in both directions and the evaluation at a point from a
    /// column's values are by the pack's kernels: see [`crate::kernels`].
    /// A column of fewer than 2^5 values the SIMD backend does a value at a
    /// time, with no FFT of its own, and those are left to it.
    impl PolyOps for TinygradBackend {
        type Twiddles = Vec<u32>;

        fn interpolate(
            eval: Evaluation<Self>,
            itwiddles: &TwiddleTree<Self>,
        ) -> CircleCoefficients<Self> {
            count(&calls::INTERPOLATE);
            interpolate_with_kernels(vec![eval], itwiddles)
                .pop()
                .expect("one column in, one out")
        }

        fn interpolate_columns(
            columns: Vec<Evaluation<Self>>,
            twiddles: &TwiddleTree<Self>,
        ) -> Vec<CircleCoefficients<Self>> {
            count(&calls::INTERPOLATE_COLUMNS);
            interpolate_with_kernels(columns, twiddles)
        }

        fn eval_at_point(
            poly: &CircleCoefficients<Self>,
            point: CirclePoint<SecureField>,
        ) -> SecureField {
            count(&calls::EVAL_AT_POINT);
            Simd::eval_at_point(as_simd(poly), point)
        }

        fn barycentric_weights(
            coset: CanonicCoset,
            p: CirclePoint<SecureField>,
        ) -> Col<Self, SecureField> {
            count(&calls::BARYCENTRIC_WEIGHTS);
            Simd::barycentric_weights(coset, p)
        }

        /// The sum of the column's values times the weights, as the SIMD
        /// backend has it: over whole vectors of 16, a column of fewer
        /// values with what its vector is filled out with.
        fn barycentric_eval_at_point(
            evals: &Evaluation<Self>,
            weights: &Col<Self, SecureField>,
        ) -> SecureField {
            count(&calls::BARYCENTRIC_EVAL_AT_POINT);
            let vectors = evals
                .domain
                .size()
                .div_ceil(1 << MIN_INNER_PRODUCT_LOG_ROWS);
            assert!(
                vectors <= evals.values.data.len() && vectors <= weights.data.len(),
                "evaluating at a point: fewer values or weights than the domain has points"
            );
            let values: &[u32] = {
                let held = &evals.values.data[..vectors];
                const {
                    assert!(
                        std::mem::size_of::<stwo::prover::backend::simd::m31::PackedBaseField>()
                            == std::mem::size_of::<u32>() << MIN_INNER_PRODUCT_LOG_ROWS
                    );
                }
                // SAFETY: a packed value is one vector of 16 `u32` and
                // nothing else, so as many of them are 16 times as many
                // words, for the same borrow.
                unsafe {
                    std::slice::from_raw_parts(
                        held.as_ptr().cast::<u32>(),
                        vectors << MIN_INNER_PRODUCT_LOG_ROWS,
                    )
                }
            };
            let weights = &secure_words(weights)[..values.len() * SECURE_EXTENSION_DEGREE];
            let sum = Self::kernels_for("evaluating at a point")
                .inner_product(values, weights)
                .unwrap_or_else(|why| panic!("evaluating at a point: {why}"));
            // The kernel's four values are below P: a field element each.
            SecureField::from_m31_array(sum.map(BaseField::from_u32_unchecked))
        }

        fn eval_at_point_by_folding(
            evals: &Evaluation<Self>,
            point: CirclePoint<SecureField>,
            twiddles: &TwiddleTree<Self>,
        ) -> SecureField {
            count(&calls::EVAL_AT_POINT_BY_FOLDING);
            Simd::eval_at_point_by_folding(as_simd(evals), point, as_simd(twiddles))
        }

        fn extend(poly: &CircleCoefficients<Self>, log_size: u32) -> CircleCoefficients<Self> {
            count(&calls::EXTEND);
            coefficients_from_simd(Simd::extend(as_simd(poly), log_size))
        }

        fn evaluate(
            poly: &CircleCoefficients<Self>,
            domain: CircleDomain,
            twiddles: &TwiddleTree<Self>,
        ) -> Evaluation<Self> {
            count(&calls::EVALUATE);
            // SAFETY: the kernels write all of the buffer, and so does the
            // SIMD backend for a polynomial it is left.
            let buffer = unsafe { unwritten(domain.size()) };
            evaluate_with_kernels(vec![(poly, domain, buffer)], twiddles)
                .pop()
                .expect("one polynomial in, one evaluation out")
        }

        fn evaluate_into(
            poly: &CircleCoefficients<Self>,
            domain: CircleDomain,
            twiddles: &TwiddleTree<Self>,
            buffer: Col<Self, BaseField>,
        ) -> Evaluation<Self> {
            count(&calls::EVALUATE_INTO);
            evaluate_with_kernels(vec![(poly, domain, buffer)], twiddles)
                .pop()
                .expect("one polynomial in, one evaluation out")
        }

        /// Every polynomial on its domain, `2^log_blowup_factor` times its
        /// size, as one batch for the kernels. The buffers are taken from
        /// the pool, as the proof library's own version takes them.
        fn evaluate_polynomials(
            polynomials: ColumnVec<CircleCoefficients<Self>>,
            log_blowup_factor: u32,
            twiddles: &TwiddleTree<Self>,
            store_polynomials_coefficients: bool,
            pool: &BaseColumnPool<Self>,
        ) -> Vec<Poly<Self>>
        where
            Self: Backend,
        {
            count(&calls::EVALUATE_POLYNOMIALS);
            let asked = polynomials
                .iter()
                .map(|poly| {
                    let log_size = poly.log_size() + log_blowup_factor;
                    let domain = CanonicCoset::new(log_size).circle_domain();
                    (poly, domain, pool.take_or_alloc(log_size))
                })
                .collect();
            let evaluations = evaluate_with_kernels(asked, twiddles);
            polynomials
                .into_iter()
                .zip(evaluations)
                .map(|(poly, evals)| {
                    Poly::new(store_polynomials_coefficients.then_some(poly), evals)
                })
                .collect()
        }

        fn precompute_twiddles(coset: Coset) -> TwiddleTree<Self> {
            count(&calls::PRECOMPUTE_TWIDDLES);
            let simd = Simd::precompute_twiddles(coset);
            TwiddleTree {
                root_coset: simd.root_coset,
                twiddles: simd.twiddles,
                itwiddles: simd.itwiddles,
            }
        }

        fn split_at_mid(
            poly: CircleCoefficients<Self>,
        ) -> (CircleCoefficients<Self>, CircleCoefficients<Self>) {
            count(&calls::SPLIT_AT_MID);
            let (left, right) = Simd::split_at_mid(coefficients_to_simd(poly));
            (coefficients_from_simd(left), coefficients_from_simd(right))
        }
    }

    /// Each column interpolated: the proof library's `interpolate`, for many
    /// at once. One of fewer than 2^5 values is the SIMD backend's to do.
    fn interpolate_with_kernels(
        columns: Vec<Evaluation<TinygradBackend>>,
        twiddles: &TwiddleTree<TinygradBackend>,
    ) -> Vec<CircleCoefficients<TinygradBackend>> {
        // Each column with where its coefficients go: the SIMD
        // backend's result at once for a small one, and a new column
        // for the kernels to fill for the others.
        let mut columns: Vec<(Evaluation<TinygradBackend>, Option<BaseColumn>)> = columns
            .into_iter()
            .map(|eval| {
                // SAFETY: the kernels write all of it below, or stop the
                // process with what went wrong.
                let made = (eval.domain.log_size() >= MIN_FFT_LOG_SIZE)
                    .then(|| unsafe { unwritten(eval.values.len()) });
                (eval, made)
            })
            .collect();
        let mut asked: Vec<Interpolation<'_>> = Vec::new();
        for (eval, made) in &mut columns {
            let Some(made) = made else {
                continue;
            };
            let domain = eval.domain;
            asked.push(Interpolation {
                values: words_mut(&mut eval.values),
                coefficients: words_mut(made),
                line: domain_line_twiddles_from_tree(domain, &twiddles.itwiddles),
                inverse_size: BaseField::from(domain.size()).inverse().0,
            });
        }
        TinygradBackend::kernels_for("interpolating")
            .interpolate_columns(&mut asked, worker_threads())
            .unwrap_or_else(|why| panic!("interpolating: {why}"));
        drop(asked);
        columns
            .into_iter()
            .map(|(eval, made)| match made {
                Some(made) => CircleCoefficients::new(made),
                None => coefficients_from_simd(Simd::interpolate(
                    evaluation_to_simd(eval),
                    as_simd(twiddles),
                )),
            })
            .collect()
    }

    /// Each polynomial evaluated on its domain into its buffer: the proof
    /// library's `evaluate_into`, for many at once. One of fewer than 2^5
    /// coefficients is the SIMD backend's to do.
    fn evaluate_with_kernels(
        mut asked: Vec<(
            &CircleCoefficients<TinygradBackend>,
            CircleDomain,
            BaseColumn,
        )>,
        twiddles: &TwiddleTree<TinygradBackend>,
    ) -> Vec<Evaluation<TinygradBackend>> {
        let mut columns: Vec<KernelEvaluation<'_>> = Vec::new();
        for (poly, domain, buffer) in &mut asked {
            // What the SIMD backend asks of them.
            assert!(
                domain.log_size() >= poly.log_size(),
                "Can only evaluate on larger domains"
            );
            assert_eq!(buffer.len(), domain.size());
            if poly.log_size() >= MIN_FFT_LOG_SIZE {
                columns.push(KernelEvaluation {
                    coefficients: words(&poly.coeffs),
                    evaluations: words_mut(buffer),
                    line: domain_line_twiddles_from_tree(*domain, &twiddles.twiddles),
                });
            }
        }
        TinygradBackend::kernels_for("evaluating")
            .evaluate_columns(&mut columns, worker_threads())
            .unwrap_or_else(|why| panic!("evaluating: {why}"));
        drop(columns);
        asked
            .into_iter()
            .map(|(poly, domain, buffer)| {
                if poly.log_size() >= MIN_FFT_LOG_SIZE {
                    CircleEvaluation::new(domain, buffer)
                } else {
                    evaluation_from_simd(Simd::evaluate_into(
                        as_simd(poly),
                        domain,
                        as_simd(twiddles),
                        buffer,
                    ))
                }
            })
            .collect()
    }

    // -----------------------------------------------------------------------
    // Quotients, FRI and accumulation
    // -----------------------------------------------------------------------

    impl QuotientOps for TinygradBackend {
        /// For each sample point, its columns each times a value of the
        /// extension field, summed by the kernels over the rows of the
        /// columns' first coset: `sum of (c value - b)`, as the proof
        /// library makes it. The line's coefficients are the proof
        /// library's own. A domain of fewer than 2^4 rows is the SIMD
        /// backend's to do, which hands it on in turn.
        fn accumulate_numerators(
            columns: &[&Evaluation<Self>],
            sample_batches: &[ColumnSampleBatch],
            accumulated_numerators_vec: &mut Vec<AccumulatedNumerators<Self>>,
            log_blowup_factor: u32,
        ) {
            count(&calls::ACCUMULATE_NUMERATORS);
            let (subdomain, _) = columns[0].domain.split(log_blowup_factor);
            if subdomain.log_size() < MIN_SECURE_LOG_ROWS {
                // The SIMD backend adds to the end of the list it is given
                // and reads none of it: it is given an empty one, whose
                // entries are then moved over.
                let mut made = Vec::new();
                Simd::accumulate_numerators(
                    slice_as_simd(columns),
                    sample_batches,
                    &mut made,
                    log_blowup_factor,
                );
                accumulated_numerators_vec.extend(made.into_iter().map(|acc| {
                    AccumulatedNumerators {
                        sample_point: acc.sample_point,
                        partial_numerators_acc: secure_from_simd(acc.partial_numerators_acc),
                        first_linear_term_acc: acc.first_linear_term_acc,
                    }
                }));
                return;
            }
            let kernels = TinygradBackend::kernels_for("accumulating numerators");
            let constants = quotient_constants(sample_batches);
            for (batch, lines) in sample_batches.iter().zip(constants.line_coeffs) {
                assert_eq!(batch.cols_vals_randpows.len(), lines.len());
                let taken: Vec<&[u32]> = batch
                    .cols_vals_randpows
                    .iter()
                    .map(|sample| words(&columns[sample.column_index].values))
                    .collect();
                let by: Vec<_> = lines.iter().map(|(_, _, c)| coordinates(*c)).collect();
                // Every column's `- b` at once: what the sum starts from.
                let start = coordinates(-lines.iter().map(|(_, b, _)| b).sum::<SecureField>());
                // SAFETY: the kernels write every row of it, or stop the
                // process with what went wrong.
                let mut sums = unsafe { unwritten_secure(subdomain.size()) };
                kernels
                    .accumulate_numerators(
                        &taken,
                        &by,
                        start,
                        four_mut(&mut sums),
                        worker_threads(),
                    )
                    .unwrap_or_else(|why| panic!("accumulating numerators: {why}"));
                accumulated_numerators_vec.push(AccumulatedNumerators {
                    sample_point: batch.point,
                    partial_numerators_acc: sums,
                    first_linear_term_acc: lines.iter().map(|(a, ..)| a).sum(),
                });
            }
        }

        /// FRI's quotient on the lifting domain: on its first coset, each
        /// sample point's numerators over its denominator, summed by the
        /// kernels; then each coordinate interpolated there and evaluated
        /// on the whole domain, by the FFT's kernels. The first coset's
        /// points are the SIMD backend's own. A first coset of fewer than
        /// 2^5 rows is that backend's to do.
        fn compute_quotients_and_combine(
            accs: Vec<AccumulatedNumerators<Self>>,
            lifting_log_size: u32,
            log_blowup_factor: u32,
            twiddles: &TwiddleTree<Self>,
        ) -> SecureEvaluation<Self, BitReversedOrder> {
            count(&calls::COMPUTE_QUOTIENTS_AND_COMBINE);
            let domain = CanonicCoset::new(lifting_log_size).circle_domain();
            let (subdomain, _) = domain.split(log_blowup_factor);
            if subdomain.log_size() < MIN_FFT_LOG_SIZE.max(MIN_SECURE_LOG_ROWS) {
                let accs = accs
                    .into_iter()
                    .map(|acc| AccumulatedNumerators {
                        sample_point: acc.sample_point,
                        partial_numerators_acc: secure_to_simd(acc.partial_numerators_acc),
                        first_linear_term_acc: acc.first_linear_term_acc,
                    })
                    .collect();
                return secure_evaluation_from_simd(Simd::compute_quotients_and_combine(
                    accs,
                    lifting_log_size,
                    log_blowup_factor,
                    as_simd(twiddles),
                ));
            }
            let kernels = TinygradBackend::kernels_for("computing quotients");
            let rows = subdomain.size();
            let (mut x, mut y) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
            for point in CircleDomainBitRevIterator::new(subdomain) {
                x.extend(point.x.to_array().map(|value| value.0));
                y.extend(point.y.to_array().map(|value| value.0));
            }
            let terms: Vec<QuotientTerm<'_>> = accs
                .iter()
                .map(|acc| {
                    // The point is `(px, py)`, each `real + imaginary u`.
                    let (px, py) = (acc.sample_point.x, acc.sample_point.y);
                    let rest = px.0 * py.1 - py.0 * px.1;
                    let first = coordinates(acc.first_linear_term_acc);
                    QuotientTerm {
                        numerators: four(&acc.partial_numerators_acc),
                        constants: [
                            first[0], first[1], first[2], first[3], px.1 .0 .0, px.1 .1 .0,
                            py.1 .0 .0, py.1 .1 .0, rest.0 .0, rest.1 .0,
                        ],
                    }
                })
                .collect();
            // SAFETY: the kernels write every row of it, or stop the
            // process with what went wrong.
            let mut quotients = unsafe { unwritten_secure(rows) };
            kernels
                .combine_quotients(&terms, &x, &y, four_mut(&mut quotients), worker_threads())
                .unwrap_or_else(|why| panic!("computing quotients: {why}"));
            drop(terms);

            // In bit-reversed order the first coset is the domain's first
            // rows, and its twiddles the first of each layer's.
            let subdomain_twiddles = TwiddleTree::<Self> {
                root_coset: subdomain.half_coset,
                twiddles: TwiddleBuffer::empty(),
                itwiddles: twiddles
                    .itwiddles
                    .extract_subdomain_twiddles(domain.log_size(), subdomain.log_size()),
            };
            let on_subdomain = quotients
                .columns
                .into_iter()
                .map(|values| CircleEvaluation::new(subdomain, values))
                .collect();
            let polys = interpolate_with_kernels(on_subdomain, &subdomain_twiddles);
            let asked = polys
                .iter()
                // SAFETY: the kernels write all of the buffer.
                .map(|poly| (poly, domain, unsafe { unwritten(domain.size()) }))
                .collect();
            let mut columns = evaluate_with_kernels(asked, twiddles)
                .into_iter()
                .map(|evaluation| evaluation.values);
            let columns = std::array::from_fn(|_| columns.next().expect("four coordinates"));
            SecureEvaluation::new(domain, SecureColumnByCoords { columns })
        }
    }

    impl FriOps for TinygradBackend {
        /// A line of FRI folded `fold_step` times by the kernels, each time
        /// with the square of the challenge before. A line too short for
        /// the SIMD backend's own vectors is that backend's to do.
        fn fold_line(
            eval: &LineEvaluation<Self>,
            alpha: SecureField,
            twiddles: &TwiddleTree<Self>,
            fold_step: u32,
        ) -> LineEvaluation<Self> {
            count(&calls::FOLD_LINE);
            assert!(fold_step >= 1, "fold_step must be positive.");
            let log_size = eval.len().ilog2();
            if log_size < MIN_SECURE_LOG_ROWS + fold_step {
                return line_from_simd(Simd::fold_line(
                    as_simd(eval),
                    alpha,
                    as_simd(twiddles),
                    fold_step,
                ));
            }
            let kernels = TinygradBackend::kernels_for("folding a line");
            let domain = eval.domain();
            let line = domain_line_twiddles_from_tree(domain, &twiddles.itwiddles);
            let mut challenge = alpha;
            let mut folded: Option<SecureColumnByCoords<Self>> = None;
            for layer in line.iter().take(fold_step as usize) {
                let from = folded.as_ref().unwrap_or(&eval.values);
                // SAFETY: the kernels write every row of it, or stop the
                // process with what went wrong.
                let mut into = unsafe { unwritten_secure(from.len() / 2) };
                kernels
                    .fold(
                        Fold::Line,
                        four(from),
                        layer,
                        coordinates(challenge),
                        four_mut(&mut into),
                        worker_threads(),
                    )
                    .unwrap_or_else(|why| panic!("folding a line: {why}"));
                folded = Some(into);
                challenge = challenge * challenge;
            }
            let folded = folded.expect("a fold of one step at least");
            LineEvaluation::new(domain.repeated_double(fold_step), folded)
        }

        /// A circle domain's evaluations folded into FRI's first line by
        /// the kernels. One too short for the SIMD backend's own vectors is
        /// that backend's to do.
        fn fold_circle_into_line(
            src: &SecureEvaluation<Self, BitReversedOrder>,
            alpha: SecureField,
            twiddles: &TwiddleTree<Self>,
        ) -> LineEvaluation<Self> {
            count(&calls::FOLD_CIRCLE_INTO_LINE);
            let log_size = src.len().ilog2();
            if log_size <= MIN_SECURE_LOG_ROWS {
                return line_from_simd(Simd::fold_circle_into_line(
                    as_simd(src),
                    alpha,
                    as_simd(twiddles),
                ));
            }
            let kernels = TinygradBackend::kernels_for("folding a circle into a line");
            let line_log_size = src.domain.log_size() - 1;
            let line = domain_line_twiddles_from_tree(src.domain, &twiddles.itwiddles);
            // SAFETY: the kernels write every row of it, or stop the
            // process with what went wrong.
            let mut into = unsafe { unwritten_secure(1 << line_log_size) };
            kernels
                .fold(
                    Fold::CircleIntoLine,
                    four(&src.values),
                    line[0],
                    coordinates(alpha),
                    four_mut(&mut into),
                    worker_threads(),
                )
                .unwrap_or_else(|why| panic!("folding a circle into a line: {why}"));
            LineEvaluation::new(LineDomain::new(Coset::half_odds(line_log_size)), into)
        }

        fn decompose(
            eval: &SecureEvaluation<Self, BitReversedOrder>,
        ) -> (SecureEvaluation<Self, BitReversedOrder>, SecureField) {
            count(&calls::DECOMPOSE);
            let (eval, lambda) = Simd::decompose(as_simd(eval));
            (secure_evaluation_from_simd(eval), lambda)
        }
    }

    impl AccumulationOps for TinygradBackend {
        fn accumulate(column: &mut SecureColumnByCoords<Self>, other: &SecureColumnByCoords<Self>) {
            count(&calls::ACCUMULATE);
            Simd::accumulate(as_simd_mut(column), as_simd(other));
        }

        fn generate_secure_powers(felt: SecureField, n_powers: usize) -> Vec<SecureField> {
            count(&calls::GENERATE_SECURE_POWERS);
            Simd::generate_secure_powers(felt, n_powers)
        }

        fn lift_and_accumulate(
            cols: Vec<SecureColumnByCoords<Self>>,
        ) -> Option<SecureColumnByCoords<Self>> {
            count(&calls::LIFT_AND_ACCUMULATE);
            Simd::lift_and_accumulate(cols.into_iter().map(secure_to_simd).collect())
                .map(secure_from_simd)
        }
    }

    // -----------------------------------------------------------------------
    // Merkle trees and the proof of work
    // -----------------------------------------------------------------------

    /// By the pack's BLAKE2s kernels, and not by the SIMD backend: see
    /// [`crate::kernels`]. The hashes are the SIMD backend's, which the
    /// tests of the kernels and of whole proofs hold them to.
    impl MerkleOpsLifted<Blake2sMerkleHasher> for TinygradBackend {
        fn build_leaves(
            columns: &[&Col<Self, BaseField>],
            lifting_log_size: u32,
        ) -> Col<Self, Blake2sHash> {
            count(&calls::BUILD_LEAVES);
            let columns: Vec<&[u32]> = columns.iter().map(|column| words(column)).collect();
            Self::kernels_for("hashing leaves")
                .blake2s_leaves(&columns, lifting_log_size, worker_threads())
                .unwrap_or_else(|why| panic!("hashing leaves: {why}"))
        }

        fn build_next_layer(prev_layer: &Col<Self, Blake2sHash>) -> Col<Self, Blake2sHash> {
            count(&calls::BUILD_NEXT_LAYER);
            Self::kernels_for("hashing a layer")
                .blake2s_next_layer(prev_layer, worker_threads())
                .unwrap_or_else(|why| panic!("hashing a layer: {why}"))
        }
    }

    impl PackLeavesOps for TinygradBackend {
        fn pack_leaves_input(
            values: &[&Col<Self, BaseField>; SECURE_EXTENSION_DEGREE],
        ) -> [Col<Self, BaseField>; SECURE_EXTENSION_DEGREE * PACKED_LEAF_SIZE] {
            count(&calls::PACK_LEAVES_INPUT);
            <Simd as PackLeavesOps>::pack_leaves_input(values)
        }
    }

    impl GrindOps<Blake2sChannel> for TinygradBackend {
        /// The SIMD backend's own search, and so its nonce: another order of
        /// search can find another nonce, and the proof would differ by it.
        fn grind(channel: &Blake2sChannel, pow_bits: u32) -> u64 {
            count(&calls::GRIND);
            <Simd as GrindOps<Blake2sChannel>>::grind(channel, pow_bits)
        }
    }

    // -----------------------------------------------------------------------
    // The other lookup argument, which no proof of ours uses
    // -----------------------------------------------------------------------

    const NO_GKR: &str = "this prover's lookup argument is LogUp over one bus; nothing in a proof \
                          of ours reaches the GKR operations";

    impl MleOps<BaseField> for TinygradBackend {
        fn fix_first_variable(
            _mle: Mle<Self, BaseField>,
            _assignment: SecureField,
        ) -> Mle<Self, SecureField>
        where
            Self: MleOps<SecureField>,
        {
            unimplemented!("{NO_GKR}")
        }
    }

    impl MleOps<SecureField> for TinygradBackend {
        fn fix_first_variable(
            _mle: Mle<Self, SecureField>,
            _assignment: SecureField,
        ) -> Mle<Self, SecureField>
        where
            Self: MleOps<SecureField>,
        {
            unimplemented!("{NO_GKR}")
        }
    }

    impl GkrOps for TinygradBackend {
        fn gen_eq_evals(_y: &[SecureField], _v: SecureField) -> Mle<Self, SecureField> {
            unimplemented!("{NO_GKR}")
        }

        fn next_layer(_layer: &Layer<Self>) -> Layer<Self> {
            unimplemented!("{NO_GKR}")
        }

        fn sum_as_poly_in_first_variable(
            _h: &GkrMultivariatePolyOracle<'_, Self>,
            _claim: SecureField,
        ) -> UnivariatePoly<SecureField> {
            unimplemented!("{NO_GKR}")
        }
    }

    // -----------------------------------------------------------------------
    // The backend, and the constraints
    // -----------------------------------------------------------------------

    impl Backend for TinygradBackend {}
    impl BackendForChannel<Blake2sMerkleChannel> for TinygradBackend {}

    impl<E: FrameworkEval + Sync> ComponentProver<TinygradBackend> for Table<'_, E> {
        /// The table's constraints at every row of its evaluation domain,
        /// each times its power of the random coefficient, over the
        /// table's vanishing polynomial, added to the accumulator: by the
        /// kernels of the constraints' structures, where the pack has one
        /// for each of them.
        ///
        /// Around the kernels this is the constraint framework's own code
        /// for its SIMD backend, which is private there: which columns the
        /// table reads and on which domain, the inverses of the vanishing
        /// polynomial, and the accumulator's column and powers. A table of
        /// fewer than 2^5 rows, or one whose constraints the pack has no
        /// kernels for, is the SIMD backend's to do.
        fn evaluate_constraint_quotients_on_domain(
            &self,
            trace: &Trace<'_, TinygradBackend>,
            evaluation_accumulator: &mut DomainEvaluationAccumulator<TinygradBackend>,
        ) {
            count(&calls::CONSTRAINTS);
            let component = self.component;
            if component.n_constraints() == 0 {
                return;
            }
            if component.is_disabled() {
                evaluation_accumulator.skip_coeffs(component.n_constraints());
                return;
            }
            // The domain the constraints are evaluated on: the first coset
            // of the domain the table's columns are committed on, where
            // their evaluations are read as they are; or the domain of the
            // constraints' degree, onto which the columns are evaluated.
            let table_log_size = component.log_size();
            let bound = Component::max_constraint_log_degree_bound(component);
            let mode = evaluation_accumulator.evaluation_mode();
            let domain = match mode {
                EvaluationMode::SubDomain { log_expansion } => {
                    let committed = CanonicCoset::new(bound + log_expansion).circle_domain();
                    committed.split(log_expansion).0
                }
                EvaluationMode::ExtendToEvalDomain => CanonicCoset::new(bound).circle_domain(),
            };
            let kernels = TinygradBackend::kernels_for("evaluating constraints");
            // A kernel does 32 rows, and one that reads a neighbouring row
            // finds it on a domain larger than the table's own.
            let recorded = if domain.log_size() >= CONSTRAINT_LOG_ROWS.max(table_log_size + 1) {
                crate::symbols::record(&**component, self.claimed_sum)
            } else {
                Vec::new()
            };
            let by_kernels = recorded.len() == component.n_constraints()
                && recorded.iter().all(|one| {
                    kernels.has_constraint(
                        &one.hash,
                        one.values.len(),
                        one.base.len(),
                        one.secure.len(),
                    )
                });
            let (by, left) = CONSTRAINT_TABLES.get();
            CONSTRAINT_TABLES.set((by + u64::from(by_kernels), left + u64::from(!by_kernels)));
            if !by_kernels {
                count(&calls::CONSTRAINTS_BY_SIMD);
                return <FrameworkComponent<E> as ComponentProver<Simd>>::
                    evaluate_constraint_quotients_on_domain(
                        component,
                        as_simd(trace),
                        as_simd_mut(evaluation_accumulator),
                    );
            }

            // The table's columns of each tree.
            let table_domain = CanonicCoset::new(table_log_size);
            let mut polys = trace.polys.sub_tree(component.trace_locations());
            polys[PREPROCESSED_TRACE_IDX] = component
                .preprocessed_column_indices()
                .iter()
                .map(|index| &trace.polys[PREPROCESSED_TRACE_IDX][*index])
                .collect();
            let extended: TreeVec<Vec<Evaluation<TinygradBackend>>> = match mode {
                EvaluationMode::SubDomain { .. } => TreeVec(Vec::new()),
                EvaluationMode::ExtendToEvalDomain => {
                    let twiddles = TinygradBackend::precompute_twiddles(domain.half_coset);
                    polys
                        .as_cols_ref()
                        .map_cols(|poly| poly.get_evaluation_on_domain(domain, &twiddles))
                }
            };
            let column = |mask: &Mask| -> &[u32] {
                match mode {
                    EvaluationMode::SubDomain { .. } => {
                        words(&polys[mask.interaction][mask.column].evals.values)
                    }
                    EvaluationMode::ExtendToEvalDomain => {
                        words(&extended[mask.interaction][mask.column].values)
                    }
                }
            };

            // The inverse of the table's vanishing polynomial is one value
            // on each coset of the table's domain.
            let log_expand = domain.log_size() - table_log_size;
            let mut inverses: Vec<BaseField> = (0..1 << log_expand)
                .map(|coset| coset_vanishing(table_domain.coset(), domain.at(coset)).inverse())
                .collect();
            bit_reverse(&mut inverses);

            let [mut accumulated] =
                evaluation_accumulator.columns([(domain.log_size(), component.n_constraints())]);
            accumulated.random_coeff_powers.reverse();

            let constraints: Vec<Constraint<'_>> = recorded
                .iter()
                .zip(&accumulated.random_coeff_powers)
                .map(|(one, &power)| Constraint {
                    structure: &one.hash,
                    values: one
                        .values
                        .iter()
                        .map(|mask| ConstraintValue {
                            column: column(mask),
                            offset: mask.offset,
                        })
                        .collect(),
                    base: &one.base,
                    secure: one.secure.as_flattened(),
                    coefficients: inverses
                        .iter()
                        .map(|&inverse| coordinates(power * inverse))
                        .collect(),
                })
                .collect();
            kernels
                .accumulate_constraints(
                    &constraints,
                    table_log_size,
                    four_mut(accumulated.col),
                    worker_threads(),
                )
                .unwrap_or_else(|why| panic!("evaluating constraints: {why}"));
        }
    }

    impl ProverBackend for TinygradBackend {
        const NAME: &'static str = "tinygrad";

        fn component_prover<'a, E: FrameworkEval + Sync>(
            table: Table<'a, E>,
        ) -> Box<dyn ComponentProver<Self> + 'a> {
            Box::new(table)
        }

        /// The lookup argument's columns, by the kernels: each column the
        /// fractions of two entries, or of one, added to the column before;
        /// and the last column summed over its rows, which is the table's
        /// claimed sum, and then made its own running sum down the rows,
        /// each row less the claimed sum over the number of rows. A table
        /// of fewer than 2^4 rows is the SIMD backend's to do.
        fn lookup_columns(
            log_size: u32,
            entries: &[Entry],
            relation: &Bus,
            threads: usize,
        ) -> (ColumnVec<SimdEvaluation>, SecureField) {
            if log_size < MIN_SECURE_LOG_ROWS || entries.is_empty() {
                return logup_in_pairs(log_size, entries, relation);
            }
            let kernels = TinygradBackend::kernels_for("making the lookup columns");
            let (powers, z) = relation.elements();
            let mut elements = [0u32; LOOKUP_ELEMENTS];
            let of_elements = powers.into_iter().chain([z]).flat_map(coordinates);
            for (into, word) in elements.iter_mut().zip(of_elements) {
                *into = word;
            }
            fn given(entry: &Entry) -> LookupEntry<'_> {
                LookupEntry {
                    multiplicity: match &entry.num {
                        Num::One => Multiplicity::One,
                        Num::Col(of) => Multiplicity::Column(words(of)),
                        Num::NegCol(of) => Multiplicity::Negated(words(of)),
                    },
                    values: entry
                        .values
                        .iter()
                        .map(|value| match value {
                            Val::Const(value) => LookupValue::Constant(value.0),
                            Val::Col(of) => LookupValue::Column(words(of)),
                        })
                        .collect(),
                }
            }
            let mut columns: Vec<SecureColumnByCoords<Self>> = Vec::new();
            for pair in entries.chunks(2) {
                let pair: Vec<LookupEntry<'_>> = pair.iter().map(given).collect();
                // SAFETY: the kernels write every row of it, or stop the
                // process with what went wrong.
                let mut column = unsafe { unwritten_secure(1 << log_size) };
                kernels
                    .lookup_fractions(
                        &pair,
                        &elements,
                        columns.last().map(four),
                        four_mut(&mut column),
                        threads,
                    )
                    .unwrap_or_else(|why| panic!("making the lookup columns: {why}"));
                columns.push(column);
            }
            let last = columns.last_mut().expect("a column for the entries");
            let sums = kernels
                .sum_rows(four(last))
                .unwrap_or_else(|why| panic!("summing a lookup column: {why}"));
            let claimed_sum = SecureField::from_m31_array(sums.map(BaseField::from_u32_unchecked));
            let shift = claimed_sum / BaseField::from_u32_unchecked(1 << log_size);
            kernels
                .prefix_sum(four_mut(last), coordinates(shift), threads)
                .unwrap_or_else(|why| panic!("summing a lookup column down its rows: {why}"));
            let domain = CanonicCoset::new(log_size).circle_domain();
            let trace = columns
                .into_iter()
                .flat_map(|column| column.columns)
                .map(|coordinate| CircleEvaluation::new(domain, coordinate))
                .collect();
            (trace, claimed_sum)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A table's constraints accumulated on the backend `B`, from
        /// columns that are random polynomials: the composition polynomial's
        /// coefficients, as words.
        fn accumulated<B: ProverBackend>(
            component: &FrameworkComponent<crate::symbols::tests::EveryOperation>,
            claimed_sum: SecureField,
            mode: EvaluationMode,
            seed: u32,
        ) -> [Vec<u32>; SECURE_EXTENSION_DEGREE]
        where
            for<'a> Table<'a, crate::symbols::tests::EveryOperation>: ComponentProver<B>,
        {
            use stwo::core::channel::Channel;

            let table_log_size = component.log_size();
            let bound = Component::max_constraint_log_degree_bound(component);
            // The domain the columns are committed on: the constraints'
            // own, or one a few times larger that it is the first coset of.
            let committed = match mode {
                EvaluationMode::SubDomain { log_expansion } => bound + log_expansion,
                EvaluationMode::ExtendToEvalDomain => bound,
            };
            let twiddles = B::precompute_twiddles(CanonicCoset::new(committed).half_coset());
            let channel = &mut Blake2sChannel::default();
            channel.mix_u32s(&[seed]);
            let mut column = || {
                let coefficients: Vec<BaseField> = (0..1 << table_log_size)
                    .map(|_| channel.draw_secure_felt().to_m31_array()[0])
                    .collect();
                let coefficients =
                    CircleCoefficients::<B>::new(BaseColumn::from_cpu(&coefficients));
                let domain = CanonicCoset::new(committed).circle_domain();
                let evaluations = B::evaluate(&coefficients, domain, &twiddles);
                Poly::new(Some(coefficients), evaluations)
            };
            let polys: Vec<Vec<Poly<B>>> = component
                .trace_log_degree_bounds()
                .iter()
                .map(|tree| tree.iter().map(|_| column()).collect())
                .collect();
            let trace = Trace {
                polys: TreeVec(polys.iter().map(|tree| tree.iter().collect()).collect()),
            };
            let coefficient = channel.draw_secure_felt();
            let mut accumulator = DomainEvaluationAccumulator::<B>::new(
                coefficient,
                bound,
                component.n_constraints(),
                mode,
            );
            Table {
                component,
                claimed_sum,
            }
            .evaluate_constraint_quotients_on_domain(&trace, &mut accumulator);
            let composition = accumulator.finalize(&twiddles);
            composition.0.map(|coordinate| {
                coordinate
                    .coeffs
                    .as_slice()
                    .iter()
                    .map(|value| value.0)
                    .collect()
            })
        }

        #[test]
        fn a_tables_constraints_are_the_simd_backends_on_every_domain() {
            // The models' tables are all evaluated one way: on the first
            // coset of the domain they are committed on, which is two
            // cosets of their own. A table of 2^6 rows whose constraints
            // are of four times its degree is evaluated on four, and here
            // also on the first coset of a domain twice and four times as
            // large, and on a domain its columns are first evaluated on. It
            // uses every operation, reads a neighbouring row and a
            // preprocessed column, and ends its lookup argument each way.
            use stwo::core::channel::Channel;
            use stwo_constraint_framework::TraceLocationAllocator;

            use crate::symbols::tests::EveryOperation;

            TinygradBackend::use_test_kernels();
            let channel = &mut Blake2sChannel::default();
            let modes = [
                EvaluationMode::SubDomain { log_expansion: 0 },
                EvaluationMode::SubDomain { log_expansion: 1 },
                EvaluationMode::SubDomain { log_expansion: 2 },
                EvaluationMode::ExtendToEvalDomain,
            ];
            for (seed, mode) in modes.into_iter().enumerate() {
                let table = EveryOperation {
                    relation: crate::air::Bus::draw(channel),
                    ending: seed as u8 % 3,
                };
                let claimed_sum = channel.draw_secure_felt();
                let component = FrameworkComponent::new(
                    &mut TraceLocationAllocator::default(),
                    table,
                    claimed_sum,
                );
                let want = accumulated::<Simd>(&component, claimed_sum, mode, seed as u32);
                let before = TinygradBackend::constraint_tables();
                let made =
                    accumulated::<TinygradBackend>(&component, claimed_sum, mode, seed as u32);
                let after = TinygradBackend::constraint_tables();
                assert_eq!((after.0 - before.0, after.1 - before.1), (1, 0), "{mode:?}");
                assert!(made == want, "{mode:?}");
                assert!(made.iter().flatten().any(|&word| word != 0));
            }
        }

        #[test]
        fn kernels_given_if_none_never_take_the_place_of_those_held() {
            // Two threads that each find the backend without kernels each
            // open a pack. The second to give its pack must leave the
            // first's where it is: the first may be in the middle of a
            // proof, counting what its kernels do.
            TinygradBackend::use_test_kernels();
            let held = TinygradBackend::kernels().unwrap();
            let here = Path::new(env!("CARGO_MANIFEST_DIR"));
            let again = KernelPack::open(
                &here.join("tests/data/kernels"),
                &here.join("target/tmp/kernels-build"),
            )
            .unwrap();
            TinygradBackend::use_kernels_if_none(again).unwrap();
            assert!(Arc::ptr_eq(&held, &TinygradBackend::kernels().unwrap()));
            TinygradBackend::use_test_kernels();
            assert!(Arc::ptr_eq(&held, &TinygradBackend::kernels().unwrap()));
        }
    }
}
