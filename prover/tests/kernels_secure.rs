//! The drivers of FRI's kernels: what they write, with any number of
//! threads, and what they refuse.
//!
//! That the kernels compute what the proof library computes is held in
//! `backend_fri.rs`, through the backend, against the SIMD backend's own
//! operations. This is of the drivers alone: every row of what they are
//! given is written, the same with one thread as with many, and lengths
//! that do not fit are refused before any kernel runs.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{pack, Lcg};

use stwo::core::fields::m31::P;
use tinystark_prover::kernels::{Fold, QuotientTerm, QUOTIENT_CONSTANTS};

/// A value no kernel writes: every result is below P.
const UNWRITTEN: u32 = 0xDEAD_BEEF;

type Four = [Vec<u32>; 4];

fn four(rng: &mut Lcg, len: usize) -> Four {
    std::array::from_fn(|_| rng.column(len))
}

fn unwritten(len: usize) -> Four {
    std::array::from_fn(|_| vec![UNWRITTEN; len])
}

fn refs(columns: &Four) -> [&[u32]; 4] {
    columns.each_ref().map(Vec::as_slice)
}

fn muts(columns: &mut Four) -> [&mut [u32]; 4] {
    columns.each_mut().map(Vec::as_mut_slice)
}

fn written(columns: &Four) -> bool {
    columns.iter().flatten().all(|&value| value < P)
}

#[test]
fn a_fold_writes_every_row_the_same_with_any_threads() {
    let pack = pack();
    let mut rng = Lcg(31);
    for kind in [Fold::Line, Fold::CircleIntoLine] {
        // Rows of one block of each size, of several, and of enough for
        // every thread to have a run of them.
        for log_rows in [4u32, 5, 8, 11, 12, 13, 15, 17] {
            let rows = 1usize << log_rows;
            let values = four(&mut rng, 2 * rows);
            let per = if kind == Fold::Line { rows } else { rows / 2 };
            let twiddles: Vec<u32> = rng.column(per).iter().map(|t| 2 * t).collect();
            let alpha: [u32; 4] = std::array::from_fn(|_| rng.element());
            let mut results = Vec::new();
            for threads in [1usize, 3, 16] {
                let mut folded = unwritten(rows);
                pack.fold(
                    kind,
                    refs(&values),
                    &twiddles,
                    alpha,
                    muts(&mut folded),
                    threads,
                )
                .unwrap();
                assert!(
                    written(&folded),
                    "{kind:?}, 2^{log_rows}, {threads} threads"
                );
                results.push(folded);
            }
            assert!(results[0] == results[1] && results[0] == results[2]);
            // Each block is its own rows' and no other's: the second half
            // of the values folds to the second half of the rows.
            let half = rows / 2;
            if half >= 16 {
                let upper: Four = std::array::from_fn(|c| values[c][rows..].to_vec());
                let mut folded = unwritten(half);
                pack.fold(
                    kind,
                    refs(&upper),
                    &twiddles[per / 2..],
                    alpha,
                    muts(&mut folded),
                    1,
                )
                .unwrap();
                for c in 0..4 {
                    assert!(folded[c] == results[0][c][half..], "{kind:?}, 2^{log_rows}");
                }
            }
        }
    }
    let (folded, numerators, quotients) = pack.secure_rows();
    assert!(folded > 0 && numerators == 0 && quotients == 0);
}

#[test]
fn numerators_are_summed_the_same_with_any_threads_and_any_grouping() {
    let pack = pack();
    let mut rng = Lcg(32);
    for (log_rows, count) in [
        (4u32, 0usize),
        (4, 1),
        (6, 5),
        (8, 16),
        (9, 21),
        (12, 37),
        (16, 7),
    ] {
        let rows = 1usize << log_rows;
        // Longer than the sum: a column's first rows are read.
        let columns: Vec<Vec<u32>> = (0..count).map(|_| rng.column(2 * rows)).collect();
        let taken: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
        let coefficients: Vec<[u32; 4]> = (0..count)
            .map(|_| std::array::from_fn(|_| rng.element()))
            .collect();
        let start: [u32; 4] = std::array::from_fn(|_| rng.element());
        let mut results = Vec::new();
        for threads in [1usize, 16] {
            let mut sums = unwritten(rows);
            pack.accumulate_numerators(&taken, &coefficients, start, muts(&mut sums), threads)
                .unwrap();
            assert!(written(&sums), "{count} columns of 2^{log_rows}");
            results.push(sums);
        }
        assert!(results[0] == results[1]);
        if count == 0 {
            // With no column, the sum is what it starts from.
            for c in 0..4 {
                assert!(results[0][c].iter().all(|&value| value == start[c]));
            }
            continue;
        }
        // The sum of all is the sum of the last from the sum of the others:
        // the groups a kernel takes are not seen in the result. A sum starts
        // from one value at every row, so the first part is over one column
        // and the rest is added to it a row's worth at a time by hand.
        let mut one = unwritten(rows);
        pack.accumulate_numerators(&taken[..1], &coefficients[..1], start, muts(&mut one), 1)
            .unwrap();
        let mut rest = unwritten(rows);
        pack.accumulate_numerators(&taken[1..], &coefficients[1..], [0; 4], muts(&mut rest), 1)
            .unwrap();
        for c in 0..4 {
            for row in 0..rows {
                let sum = (u64::from(one[c][row]) + u64::from(rest[c][row])) % u64::from(P);
                assert_eq!(u64::from(results[0][c][row]), sum);
            }
        }
    }
}

#[test]
fn quotients_are_combined_the_same_with_any_threads() {
    let pack = pack();
    let mut rng = Lcg(33);
    for log_rows in [4u32, 7, 8, 12, 13, 16] {
        let rows = 1usize << log_rows;
        let (x, y) = (rng.column(rows), rng.column(rows));
        // Numerators as long as the quotient, and shorter, down to two.
        let held: Vec<Four> = [log_rows, log_rows - 1, log_rows / 2, 1]
            .into_iter()
            .map(|log| four(&mut rng, 1 << log))
            .collect();
        let terms: Vec<QuotientTerm<'_>> = held
            .iter()
            .map(|numerators| QuotientTerm {
                numerators: refs(numerators),
                constants: std::array::from_fn::<u32, QUOTIENT_CONSTANTS, _>(|_| rng.element()),
            })
            .collect();
        let mut results = Vec::new();
        for threads in [1usize, 16] {
            let mut quotients = unwritten(rows);
            pack.combine_quotients(&terms, &x, &y, muts(&mut quotients), threads)
                .unwrap();
            assert!(written(&quotients), "2^{log_rows}");
            results.push(quotients);
        }
        assert!(results[0] == results[1]);
        // The terms are summed: all of them are the first and then the
        // others, added.
        let mut first = unwritten(rows);
        pack.combine_quotients(&terms[..1], &x, &y, muts(&mut first), 1)
            .unwrap();
        let mut others = unwritten(rows);
        pack.combine_quotients(&terms[1..], &x, &y, muts(&mut others), 1)
            .unwrap();
        for c in 0..4 {
            for row in 0..rows {
                let sum = (u64::from(first[c][row]) + u64::from(others[c][row])) % u64::from(P);
                assert_eq!(u64::from(results[0][c][row]), sum);
            }
        }
    }
}

#[test]
fn what_does_not_fit_is_refused_and_nothing_is_written() {
    let pack = pack();
    let mut rng = Lcg(34);
    let values = four(&mut rng, 64);
    let twiddles = rng.column(32);
    let alpha = [1u32; 4];
    let refused = |result: Result<(), String>, says: &str, wrote: &Four| {
        let why = result.unwrap_err();
        assert!(why.contains(says), "{why}");
        assert!(wrote.iter().flatten().all(|&value| value == UNWRITTEN));
    };

    // Folds: rows that are not a power of two, or too few; values that are
    // not twice the rows; twiddles of the other fold.
    let mut out = unwritten(24);
    let result = pack.fold(
        Fold::Line,
        refs(&values),
        &twiddles,
        alpha,
        muts(&mut out),
        1,
    );
    refused(result, "a power of two", &out);
    let mut out = unwritten(8);
    let short: Four = std::array::from_fn(|c| values[c][..16].to_vec());
    let result = pack.fold(
        Fold::Line,
        refs(&short),
        &twiddles[..8],
        alpha,
        muts(&mut out),
        1,
    );
    refused(result, "16 at least", &out);
    let mut out = unwritten(16);
    let result = pack.fold(
        Fold::Line,
        refs(&values),
        &twiddles[..16],
        alpha,
        muts(&mut out),
        1,
    );
    refused(result, "reads 32 of each coordinate", &out);
    let mut out = unwritten(32);
    let result = pack.fold(
        Fold::CircleIntoLine,
        refs(&values),
        &twiddles,
        alpha,
        muts(&mut out),
        1,
    );
    refused(
        result,
        "32 twiddles for a fold into 32 rows, which takes 16",
        &out,
    );
    let result = pack.fold(
        Fold::Line,
        refs(&values),
        &twiddles[..16],
        alpha,
        muts(&mut out),
        1,
    );
    refused(
        result,
        "16 twiddles for a fold into 32 rows, which takes 32",
        &out,
    );
    let mut uneven = unwritten(32);
    uneven[2].truncate(16);
    let result = pack.fold(
        Fold::Line,
        refs(&values),
        &twiddles,
        alpha,
        muts(&mut uneven),
        1,
    );
    assert!(result.unwrap_err().contains("reads 64 of each coordinate"));

    // Numerators: a column shorter than the sum; coefficients for another
    // number of columns.
    let columns = [rng.column(32), rng.column(16)];
    let taken: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
    let mut out = unwritten(32);
    let result = pack.accumulate_numerators(&taken, &[[1; 4]; 2], [0; 4], muts(&mut out), 1);
    refused(result, "a column of 16 values in a sum over 32 rows", &out);
    let result = pack.accumulate_numerators(&taken[..1], &[[1; 4]; 2], [0; 4], muts(&mut out), 1);
    refused(result, "1 columns and 2 coefficients", &out);
    let mut out = unwritten(8);
    let result = pack.accumulate_numerators(&taken, &[[1; 4]; 2], [0; 4], muts(&mut out), 1);
    refused(result, "16 at least", &out);

    // Quotients: a domain of another length; numerators longer than the
    // quotient, of one row, or not a power of two.
    let (x, y) = (rng.column(32), rng.column(32));
    fn term(numerators: &Four) -> QuotientTerm<'_> {
        QuotientTerm {
            numerators: std::array::from_fn(|c| numerators[c].as_slice()),
            constants: [1; QUOTIENT_CONSTANTS],
        }
    }
    let fits = four(&mut rng, 32);
    let mut out = unwritten(32);
    let result = pack.combine_quotients(&[term(&fits)], &x[..16], &y, muts(&mut out), 1);
    refused(result, "that many of each coordinate", &out);
    for len in [64usize, 1, 24] {
        let numerators = four(&mut rng, len);
        let result =
            pack.combine_quotients(&[term(&fits), term(&numerators)], &x, &y, muts(&mut out), 1);
        refused(
            result,
            &format!("numerators of {len} rows for a quotient of 32"),
            &out,
        );
    }
    assert_eq!(pack.secure_rows(), (0, 0, 0));
}
