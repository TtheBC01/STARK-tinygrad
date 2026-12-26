//! The drivers of the lookup argument's kernels: what they write, with any
//! number of threads, and what they refuse.
//!
//! That the kernels compute what the proof library computes is held in
//! `backend_lookup.rs`, through the backend, against the SIMD backend's
//! columns. This is of the drivers alone.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{pack, Lcg};

use stwo::core::fields::m31::P;
use tinystark_prover::kernels::{
    LookupEntry, LookupValue, Multiplicity, LOOKUP_ELEMENTS, LOOKUP_TUPLE,
};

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

fn elements(rng: &mut Lcg) -> [u32; LOOKUP_ELEMENTS] {
    std::array::from_fn(|_| rng.element())
}

#[test]
fn fractions_are_written_at_every_row_the_same_with_any_threads() {
    let pack = pack();
    let mut rng = Lcg(81);
    let elements = elements(&mut rng);
    for log_rows in [4u32, 5, 8, 11, 12, 13, 15] {
        let rows = 1usize << log_rows;
        let columns: Vec<Vec<u32>> = (0..8).map(|_| rng.column(rows)).collect();
        let first = LookupEntry {
            multiplicity: Multiplicity::Negated(&columns[0]),
            values: vec![
                LookupValue::Constant(7),
                LookupValue::Column(&columns[1]),
                LookupValue::Column(&columns[2]),
            ],
        };
        let second = LookupEntry {
            multiplicity: Multiplicity::One,
            values: (3..3 + LOOKUP_TUPLE)
                .map(|index| LookupValue::Column(&columns[index % 8]))
                .collect(),
        };
        let before = four(&mut rng, rows);
        for (entries, previous) in [
            (&[first, second][..], Some(refs(&before))),
            (
                &[LookupEntry {
                    multiplicity: Multiplicity::Column(&columns[5]),
                    values: vec![],
                }][..],
                None,
            ),
        ] {
            let mut results = Vec::new();
            for threads in [1usize, 3, 16] {
                let mut column = unwritten(rows);
                pack.lookup_fractions(entries, &elements, previous, muts(&mut column), threads)
                    .unwrap();
                assert!(column.iter().flatten().all(|&word| word < P));
                results.push(column);
            }
            assert!(results[0] == results[1] && results[0] == results[2]);
        }
    }
}

#[test]
fn a_running_sum_ends_on_the_sum_of_the_rows() {
    let pack = pack();
    let mut rng = Lcg(82);
    for log_rows in [4u32, 5, 6, 9, 13, 14, 17] {
        let rows = 1usize << log_rows;
        let column = four(&mut rng, rows);
        let sums = pack.sum_rows(refs(&column)).unwrap();
        for (c, &sum) in sums.iter().enumerate() {
            let want = column[c].iter().map(|&word| u64::from(word)).sum::<u64>();
            assert_eq!(u64::from(sum), want % u64::from(P));
        }
        // With nothing taken from each row, the last row of the table's
        // own order holds the sum of them all, and the first its own value.
        let mut running = column.clone();
        pack.prefix_sum(muts(&mut running), [0; 4], 1).unwrap();
        let place = |row: usize| {
            use stwo::core::utils::{bit_reverse_index, coset_index_to_circle_domain_index};
            bit_reverse_index(coset_index_to_circle_domain_index(row, log_rows), log_rows)
        };
        for c in 0..4 {
            assert_eq!(running[c][place(rows - 1)], sums[c]);
            assert_eq!(running[c][place(0)], column[c][place(0)] % P);
            // Each row is the row before plus its own value.
            for row in 1..rows {
                let step = (u64::from(running[c][place(row - 1)])
                    + u64::from(column[c][place(row)]))
                    % u64::from(P);
                assert_eq!(u64::from(running[c][place(row)]), step);
            }
        }
        // Taking a value from each row takes it once more at each row.
        let shift = [5, P - 1, 0, 123_456];
        let mut shifted = column.clone();
        pack.prefix_sum(muts(&mut shifted), shift, 1).unwrap();
        // Cut into stretches for threads, the sums are the same: two
        // stretches, eight, and as many as there may be.
        for threads in [2usize, 3, 8, 16, 64] {
            let mut again = column.clone();
            pack.prefix_sum(muts(&mut again), shift, threads).unwrap();
            assert!(again == shifted, "2^{log_rows} rows, {threads} threads");
        }
        for c in 0..4 {
            for row in [0, 1, rows / 2, rows - 1] {
                let taken = u64::from(shift[c]) * (row as u64 + 1) % u64::from(P);
                let want =
                    (u64::from(running[c][place(row)]) + u64::from(P) - taken) % u64::from(P);
                assert_eq!(u64::from(shifted[c][place(row)]), want);
            }
        }
    }
}

#[test]
fn what_does_not_fit_is_refused_and_nothing_is_written() {
    let pack = pack();
    let mut rng = Lcg(83);
    let elements = elements(&mut rng);
    let columns: Vec<Vec<u32>> = (0..7).map(|_| rng.column(32)).collect();
    let entry = |values: usize, multiplicity| LookupEntry {
        multiplicity,
        values: (0..values)
            .map(|i| LookupValue::Column(&columns[i]))
            .collect(),
    };
    let refused = |entries: &[LookupEntry<'_>], previous, rows: usize, says: &str| {
        let mut out = unwritten(rows);
        let why = pack
            .lookup_fractions(entries, &elements, previous, muts(&mut out), 1)
            .unwrap_err();
        assert!(why.contains(says), "{why}");
        assert!(out.iter().flatten().all(|&word| word == UNWRITTEN));
    };
    // No entry, or three; an entry of seven values.
    refused(&[], None, 32, "it is of one or of two");
    let three = [
        entry(1, Multiplicity::One),
        entry(1, Multiplicity::One),
        entry(1, Multiplicity::One),
    ];
    refused(&three, None, 32, "it is of one or of two");
    refused(
        &[entry(7, Multiplicity::One)],
        None,
        32,
        "combines 6 at most",
    );
    // Rows that are not a power of two, or too few; a column, a
    // multiplicity or a column before of another length.
    refused(&[entry(2, Multiplicity::One)], None, 24, "a power of two");
    refused(&[entry(2, Multiplicity::One)], None, 8, "16 at least");
    refused(
        &[entry(2, Multiplicity::One)],
        None,
        64,
        "an entry's column is not of the 64 rows",
    );
    let short = &columns[0][..16];
    refused(
        &[entry(2, Multiplicity::Negated(short))],
        None,
        32,
        "an entry's column is not of the 32 rows",
    );
    let before = four(&mut rng, 16);
    refused(
        &[entry(2, Multiplicity::One)],
        Some(refs(&before)),
        32,
        "the column before is not of the 32 rows",
    );
    // A sum and a running sum of rows that are not a power of two.
    let odd = four(&mut rng, 24);
    assert!(pack
        .sum_rows(refs(&odd))
        .unwrap_err()
        .contains("a power of two"));
    let mut odd = odd;
    assert!(pack
        .prefix_sum(muts(&mut odd), [0; 4], 1)
        .unwrap_err()
        .contains("a power of two"));
    assert_eq!(pack.lookup_rows(), (0, 0, 0));
}
