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
//! the FFT in both directions, and the evaluation of a column at a point
//! outside its domain. A proof made on it is byte for byte the SIMD
//! backend's, which a test holds it to.

use stwo::core::fields::m31::BaseField;
use stwo::core::vcs_lifted::blake2_merkle::Blake2sMerkleChannel;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{BackendForChannel, ColumnOps};
use stwo::prover::poly::circle::PolyOps;
use stwo::prover::ComponentProver;
use stwo_constraint_framework::{FrameworkComponent, FrameworkEval};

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

    /// A table's component as something this backend can evaluate the
    /// constraints of.
    fn component_prover<E: FrameworkEval + Sync>(
        component: &FrameworkComponent<E>,
    ) -> &dyn ComponentProver<Self>;
}

impl ProverBackend for SimdBackend {
    const NAME: &'static str = "simd";

    fn component_prover<E: FrameworkEval + Sync>(
        component: &FrameworkComponent<E>,
    ) -> &dyn ComponentProver<Self> {
        component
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
    use stwo::core::channel::Blake2sChannel;
    use stwo::core::circle::{CirclePoint, Coset};
    use stwo::core::fields::m31::BaseField;
    use stwo::core::fields::qm31::{SecureField, SECURE_EXTENSION_DEGREE};
    use stwo::core::pcs::quotients::ColumnSampleBatch;
    use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
    use stwo::core::poly::utils::domain_line_twiddles_from_tree;
    use stwo::core::proof_of_work::GrindOps;
    use stwo::core::vcs::blake2_hash::Blake2sHash;
    use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
    use stwo::core::vcs_lifted::verifier::PACKED_LEAF_SIZE;
    use stwo::core::ColumnVec;
    use stwo::prover::backend::simd::column::{BaseColumn, SecureColumn};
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
    use stwo::prover::poly::twiddles::TwiddleTree;
    use stwo::prover::poly::BitReversedOrder;
    use stwo::prover::secure_column::SecureColumnByCoords;
    use stwo::prover::vcs_lifted::ops::{MerkleOpsLifted, PackLeavesOps};
    use stwo::prover::{
        AccumulationOps, ComponentProver, DomainEvaluationAccumulator, Poly, QuotientOps, Trace,
    };
    use stwo_constraint_framework::{FrameworkComponent, FrameworkEval};

    use super::ProverBackend;
    use crate::kernels::{Evaluation as KernelEvaluation, Interpolation, KernelPack};
    use crate::kernels::{MIN_FFT_LOG_SIZE, MIN_INNER_PRODUCT_LOG_ROWS};
    use crate::util::threads::worker_threads;

    /// The tinygrad backend. By the kernels it was given: its Merkle trees
    /// are hashed, its columns are interpolated and evaluated, and a column
    /// is evaluated at a point outside its domain. Every other operation is
    /// still the SIMD backend's.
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
        fn accumulate_numerators(
            columns: &[&Evaluation<Self>],
            sample_batches: &[ColumnSampleBatch],
            accumulated_numerators_vec: &mut Vec<AccumulatedNumerators<Self>>,
            log_blowup_factor: u32,
        ) {
            count(&calls::ACCUMULATE_NUMERATORS);
            // The SIMD backend adds to the end of the list it is given and
            // reads none of it: it is given an empty one, whose entries are
            // then moved over.
            let mut made = Vec::new();
            Simd::accumulate_numerators(
                slice_as_simd(columns),
                sample_batches,
                &mut made,
                log_blowup_factor,
            );
            accumulated_numerators_vec.extend(made.into_iter().map(|acc| AccumulatedNumerators {
                sample_point: acc.sample_point,
                partial_numerators_acc: secure_from_simd(acc.partial_numerators_acc),
                first_linear_term_acc: acc.first_linear_term_acc,
            }));
        }

        fn compute_quotients_and_combine(
            accs: Vec<AccumulatedNumerators<Self>>,
            lifting_log_size: u32,
            log_blowup_factor: u32,
            twiddles: &TwiddleTree<Self>,
        ) -> SecureEvaluation<Self, BitReversedOrder> {
            count(&calls::COMPUTE_QUOTIENTS_AND_COMBINE);
            let accs = accs
                .into_iter()
                .map(|acc| AccumulatedNumerators {
                    sample_point: acc.sample_point,
                    partial_numerators_acc: secure_to_simd(acc.partial_numerators_acc),
                    first_linear_term_acc: acc.first_linear_term_acc,
                })
                .collect();
            secure_evaluation_from_simd(Simd::compute_quotients_and_combine(
                accs,
                lifting_log_size,
                log_blowup_factor,
                as_simd(twiddles),
            ))
        }
    }

    impl FriOps for TinygradBackend {
        fn fold_line(
            eval: &LineEvaluation<Self>,
            alpha: SecureField,
            twiddles: &TwiddleTree<Self>,
            fold_step: u32,
        ) -> LineEvaluation<Self> {
            count(&calls::FOLD_LINE);
            line_from_simd(Simd::fold_line(
                as_simd(eval),
                alpha,
                as_simd(twiddles),
                fold_step,
            ))
        }

        fn fold_circle_into_line(
            src: &SecureEvaluation<Self, BitReversedOrder>,
            alpha: SecureField,
            twiddles: &TwiddleTree<Self>,
        ) -> LineEvaluation<Self> {
            count(&calls::FOLD_CIRCLE_INTO_LINE);
            line_from_simd(Simd::fold_circle_into_line(
                as_simd(src),
                alpha,
                as_simd(twiddles),
            ))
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

    impl<E: FrameworkEval + Sync> ComponentProver<TinygradBackend> for FrameworkComponent<E> {
        fn evaluate_constraint_quotients_on_domain(
            &self,
            trace: &Trace<'_, TinygradBackend>,
            evaluation_accumulator: &mut DomainEvaluationAccumulator<TinygradBackend>,
        ) {
            count(&calls::CONSTRAINTS);
            <Self as ComponentProver<Simd>>::evaluate_constraint_quotients_on_domain(
                self,
                as_simd(trace),
                as_simd_mut(evaluation_accumulator),
            );
        }
    }

    impl ProverBackend for TinygradBackend {
        const NAME: &'static str = "tinygrad";

        fn component_prover<E: FrameworkEval + Sync>(
            component: &FrameworkComponent<E>,
        ) -> &dyn ComponentProver<Self> {
            component
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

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
