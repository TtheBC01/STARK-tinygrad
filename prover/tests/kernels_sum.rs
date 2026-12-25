//! The tinygrad backend's inner product kernels, held to the proof
//! library's SIMD backend: its evaluation of a column at a point outside
//! the column's domain, which is the sum of the column's values each times
//! a weight in the extension field.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{build_dir, changed_pack, pack, same, Lcg};

use stwo::core::circle::SECURE_FIELD_CIRCLE_GEN;
use stwo::core::fields::m31::{BaseField, P};
use stwo::core::fields::qm31::SecureField;
use stwo::core::poly::circle::CanonicCoset;
use stwo::prover::backend::simd::column::{BaseColumn, SecureColumn};
use stwo::prover::backend::simd::m31::N_LANES;
use stwo::prover::backend::simd::qm31::PackedSecureField;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::poly::circle::{CircleEvaluation, PolyOps};
use stwo::prover::poly::BitReversedOrder;
use tinystark_prover::kernels::KernelPack;

fn element(word: u32) -> BaseField {
    BaseField::from_u32_unchecked(word)
}

/// A column of the SIMD backend that holds exactly these words.
fn held(words: &[u32]) -> BaseColumn {
    BaseColumn::from_cpu(&words.iter().map(|&word| element(word)).collect::<Vec<_>>())
}

/// Weights, a row to four words, as a column of the SIMD backend that holds
/// exactly them; and as the words the kernel is given: for each 16 rows,
/// their first coordinates, then their second, third and fourth.
fn weights_held(rows: &[[u32; 4]]) -> (SecureColumn, Vec<u32>) {
    assert_eq!(rows.len() % N_LANES, 0);
    let data = rows
        .chunks_exact(N_LANES)
        .map(|vector| {
            PackedSecureField::from_array(std::array::from_fn(|lane| {
                SecureField::from_m31_array(vector[lane].map(element))
            }))
        })
        .collect();
    let words = rows
        .chunks_exact(N_LANES)
        .flat_map(|vector| {
            (0..4).flat_map(move |coordinate| vector.iter().map(move |row| row[coordinate]))
        })
        .collect();
    let column = SecureColumn {
        data,
        length: rows.len(),
    };
    (column, words)
}

/// The proof library's own sum, on its SIMD backend, as four words.
fn stwo_sum(values: &[u32], weights: &SecureColumn) -> [u32; 4] {
    let domain = CanonicCoset::new(values.len().ilog2()).circle_domain();
    let evaluation =
        CircleEvaluation::<SimdBackend, BaseField, BitReversedOrder>::new(domain, held(values));
    SimdBackend::barycentric_eval_at_point(&evaluation, weights)
        .to_m31_array()
        .map(|coordinate| coordinate.0)
}

/// A case's name, its values, and a weight for each: four coordinates.
type Case = (&'static str, Vec<u32>, Vec<[u32; 4]>);

/// Values and weights that between them reach the arithmetic's edges.
fn cases(len: usize, seed: u64) -> Vec<Case> {
    let mut rng = Lcg(seed);
    let row = |rng: &mut Lcg| -> [u32; 4] { std::array::from_fn(|_| rng.element()) };
    let random: Vec<[u32; 4]> = (0..len).map(|_| row(&mut rng)).collect();
    vec![
        // Every product and the whole sum as large as they get.
        (
            "the largest element",
            vec![P - 1; len],
            vec![[P - 1; 4]; len],
        ),
        ("zero held as P", vec![P; len], vec![[P; 4]; len]),
        ("P times the largest", vec![P; len], vec![[P - 1; 4]; len]),
        ("zero", vec![0; len], random.clone()),
        ("zero weights", rng.column(len), vec![[0; 4]; len]),
        // Each coordinate its own: a kernel that mixed them would show.
        (
            "one coordinate at a time",
            rng.column(len),
            (0..len)
                .map(|i| {
                    std::array::from_fn(|coordinate| {
                        ((i % 4 == coordinate) as u32) * (i as u32 + 1)
                    })
                })
                .collect(),
        ),
        ("random", rng.column(len), random),
        (
            "random with P",
            rng.column(len)
                .into_iter()
                .enumerate()
                .map(|(i, value)| if i % 7 == 0 { P } else { value })
                .collect(),
            (0..len)
                .map(|i| {
                    let mut weight = row(&mut rng);
                    weight[i % 4] = if i % 3 == 0 { P } else { weight[i % 4] };
                    weight
                })
                .collect(),
        ),
    ]
}

#[test]
fn a_sum_is_the_proof_librarys_at_every_size() {
    let pack = pack();
    // One vector of 16 to 2^16 rows: a kernel for each size to 2^12, and
    // above it a block of 2^12 after another, each sum carried into the
    // next.
    for log_rows in 4..=16 {
        for (name, values, weights) in cases(1 << log_rows, log_rows as u64) {
            let (column, words) = weights_held(&weights);
            let want = stwo_sum(&values, &column);
            let got = pack.inner_product(&values, &words).unwrap();
            assert_eq!(got, want, "2^{log_rows} rows, {name}");
            assert!(got.iter().all(|&coordinate| coordinate < P));
        }
    }
}

#[test]
fn a_column_is_evaluated_at_a_point_as_the_proof_library_does() {
    // With the proof library's own weights for a point, which is what a
    // proof sums with.
    let pack = pack();
    let point = SECURE_FIELD_CIRCLE_GEN.mul(1234567);
    for log_size in [4, 5, 9, 13, 14] {
        let coset = CanonicCoset::new(log_size);
        let weights = SimdBackend::barycentric_weights(coset, point);
        let words: Vec<u32> = weights
            .data
            .iter()
            .flat_map(|packed| packed.to_array())
            .collect::<Vec<SecureField>>()
            .chunks_exact(N_LANES)
            .flat_map(|vector| {
                let vector = vector.to_vec();
                (0..4).flat_map(move |coordinate| {
                    vector
                        .clone()
                        .into_iter()
                        .map(move |weight| weight.to_m31_array()[coordinate].0)
                })
            })
            .collect();
        let values = Lcg(log_size as u64).column(1 << log_size);
        let want = stwo_sum(&values, &weights);
        assert_eq!(pack.inner_product(&values, &words).unwrap(), want);
        // And it is the polynomial's value there: the proof library's
        // other way to it, from the coefficients.
        let evaluation = CircleEvaluation::<SimdBackend, BaseField, BitReversedOrder>::new(
            coset.circle_domain(),
            held(&values),
        );
        let value = evaluation.interpolate().eval_at_point(point);
        assert_eq!(value.to_m31_array().map(|coordinate| coordinate.0), want);
    }
}

#[test]
fn a_pack_counts_the_rows_it_sums_and_says_what_it_is_not_for() {
    let dir = changed_pack("counted-sum", same, same, false);
    let pack = KernelPack::open(&dir, &build_dir()).unwrap();
    assert_eq!(pack.inner_product_rows(), 0);
    pack.inner_product(&[1; 64], &[1; 256]).unwrap();
    pack.inner_product(&[1; 1 << 13], &[1; 1 << 15]).unwrap();
    assert_eq!(pack.inner_product_rows(), 64 + (1 << 13));

    for (values, weights, says) in [
        (8, 32, "16 at least"),
        (48, 192, "a power of two"),
        (64, 128, "weights for 64 rows"),
    ] {
        let refused = pack
            .inner_product(&vec![1; values], &vec![1; weights])
            .unwrap_err();
        assert!(refused.contains(says), "{refused}");
    }

    // Without the kernel of one size, that size is said and the others are
    // summed.
    let dir = changed_pack(
        "sum-sizeless",
        |text| {
            let kept: Vec<&str> = text
                .lines()
                .filter(|line| !line.contains("\"tinystark_inner_product_7\""))
                .collect();
            assert_eq!(kept.len() + 1, text.lines().count());
            kept.join("\n")
        },
        same,
        false,
    );
    let pack = KernelPack::open(&dir, &build_dir()).unwrap();
    let refused = pack.inner_product(&[1; 128], &[1; 512]).unwrap_err();
    assert!(
        refused.contains("no inner product of 2^7 rows"),
        "{refused}"
    );
    pack.inner_product(&[1; 256], &[1; 1024]).unwrap();
}

#[test]
fn an_altered_kernel_gives_another_sum() {
    let pack = pack();
    let mut rng = Lcg(77);
    let values = rng.column(1 << 14);
    let weights: Vec<[u32; 4]> = (0..1 << 14)
        .map(|_| std::array::from_fn(|_| rng.element()))
        .collect();
    let (column, words) = weights_held(&weights);
    let want = stwo_sum(&values, &column);
    assert_eq!(pack.inner_product(&values, &words).unwrap(), want);
    let (block, block_words) = (&values[..1 << 12], &words[..1 << 14]);
    let block_column = SecureColumn {
        data: column.data[..1 << 8].to_vec(),
        length: 1 << 12,
    };
    let want_block = stwo_sum(block, &block_column);

    // The first coordinate of what was summed before left out of every
    // sum: a block's sum is right, and a column of more than one is not.
    let dir = changed_pack(
        "altered-sum-carry",
        same,
        |text| {
            assert!(text.contains("(*(data3_4+0))"));
            text.replace("(*(data3_4+0))", "0u")
        },
        true,
    );
    let altered = KernelPack::open(&dir, &build_dir()).unwrap();
    assert_eq!(
        altered.inner_product(block, block_words).unwrap(),
        want_block
    );
    let wrong = altered.inner_product(&values, &words).unwrap();
    assert_ne!(wrong[0], want[0]);
    assert_eq!(wrong[1..], want[1..]);

    // The high part of every product taken one bit too low.
    let dir = changed_pack(
        "altered-sum-product",
        same,
        |text| {
            assert!(text.contains(">>31ul)"));
            text.replace(">>31ul)", ">>30ul)")
        },
        true,
    );
    let altered = KernelPack::open(&dir, &build_dir()).unwrap();
    assert_ne!(altered.inner_product(&values, &words).unwrap(), want);
    assert_ne!(
        altered.inner_product(block, block_words).unwrap(),
        want_block
    );
}

/// Times the kernels against the proof library's SIMD backend: many
/// columns of one size, each summed with the same weights, the columns
/// shared out between threads as a proof shares them.
#[test]
#[ignore = "a timing: cargo test --release --features tinygrad-backend --test kernels_sum -- --ignored --nocapture"]
fn the_sum_is_timed_against_the_proof_librarys() {
    use std::time::Instant;

    let pack = pack();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let point = SECURE_FIELD_CIRCLE_GEN.mul(1234567);
    for (log_size, count) in [(12u32, 256usize), (16, 256), (20, 64), (22, 32)] {
        let coset = CanonicCoset::new(log_size);
        let started = Instant::now();
        let weights = SimdBackend::barycentric_weights(coset, point);
        let weights_ms = started.elapsed().as_secs_f64() * 1e3;
        let words: Vec<u32> = weights
            .data
            .iter()
            .flat_map(|packed| {
                let rows = packed.to_array();
                (0..4)
                    .flat_map(move |coordinate| rows.map(|row| row.to_m31_array()[coordinate].0))
                    .collect::<Vec<u32>>()
            })
            .collect();
        let mut rng = Lcg(log_size as u64);
        let columns: Vec<Vec<u32>> = (0..count).map(|_| rng.column(1 << log_size)).collect();
        let simd: Vec<_> = columns
            .iter()
            .map(|values| {
                CircleEvaluation::<SimdBackend, BaseField, BitReversedOrder>::new(
                    coset.circle_domain(),
                    held(values),
                )
            })
            .collect();
        // Each thread takes every `threads`-th column.
        let shared = |sum: &(dyn Fn(usize) -> [u32; 4] + Sync)| -> (f64, Vec<[u32; 4]>) {
            let mut best = f64::MAX;
            let mut sums = Vec::new();
            for _ in 0..3 {
                let started = Instant::now();
                let mut made: Vec<(usize, [u32; 4])> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..threads)
                        .map(|thread| {
                            scope.spawn(move || {
                                (thread..count)
                                    .step_by(threads)
                                    .map(|index| (index, sum(index)))
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|handle| handle.join().unwrap())
                        .collect()
                });
                best = best.min(started.elapsed().as_secs_f64() * 1e3);
                made.sort_by_key(|(index, _)| *index);
                sums = made.into_iter().map(|(_, sum)| sum).collect();
            }
            (best, sums)
        };
        let (simd_ms, want) = shared(&|index| {
            SimdBackend::barycentric_eval_at_point(&simd[index], &weights)
                .to_m31_array()
                .map(|coordinate| coordinate.0)
        });
        let (kernels_ms, got) =
            shared(&|index| pack.inner_product(&columns[index], &words).unwrap());
        let identical = got == want;
        println!(
            "{{\"operation\": \"inner_product\", \"log_size\": {log_size}, \"columns\": {count}, \
             \"threads\": {threads}, \"identical\": {identical}, \"kernels_ms\": {kernels_ms:.3}, \
             \"simd_ms\": {simd_ms:.3}, \"weights_simd_ms\": {weights_ms:.3}}}"
        );
        assert!(identical);
    }
}
