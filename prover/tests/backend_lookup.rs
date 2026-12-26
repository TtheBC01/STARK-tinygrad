//! The tinygrad backend's lookup columns against the SIMD backend's, which
//! are the constraint framework's own generator's: the same entries in, the
//! same words out, and the same claimed sum.
//!
//! This holds the three kernels of the lookup argument to the proof
//! library, and with them what the backend does around them: the pairing of
//! entries, a table with an odd number of them, values that are constants,
//! the three kinds of multiplicity, and tables of every size.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{pack, Lcg};

use stwo::core::channel::Blake2sChannel;
use stwo::core::fields::m31::{BaseField, P};
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use tinystark_prover::air::Bus;
use tinystark_prover::backend::{ProverBackend, TinygradBackend};
use tinystark_prover::prove::{Entry, Num, Val};

fn held(words: &[u32]) -> BaseColumn {
    let values: Vec<BaseField> = words
        .iter()
        .map(|&word| BaseField::from_u32_unchecked(word))
        .collect();
    BaseColumn::from_cpu(&values)
}

fn words(column: &BaseColumn) -> Vec<u32> {
    column.as_slice().iter().map(|value| value.0).collect()
}

/// Values below P, some of them zero and some zeros held as P.
fn column(rng: &mut Lcg, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| match (rng.element(), i % 9) {
            (_, 2) => P,
            (_, 6) => 0,
            (value, _) => value,
        })
        .collect()
}

/// An entry of `values` values, the `kind`-th way: its multiplicity one, a
/// column or a column's negative, and some of its values constants.
fn entry(rng: &mut Lcg, rows: usize, values: usize, kind: usize) -> Entry {
    let num = match kind % 3 {
        0 => Num::One,
        1 => Num::Col(held(&column(rng, rows))),
        _ => Num::NegCol(held(&column(rng, rows))),
    };
    let values = (0..values)
        .map(|slot| {
            if (slot + kind).is_multiple_of(4) {
                Val::Const(BaseField::from_u32_unchecked(rng.element()))
            } else {
                Val::Col(held(&column(rng, rows)))
            }
        })
        .collect();
    Entry { num, values }
}

#[test]
fn the_lookup_columns_are_the_simd_backends() {
    TinygradBackend::use_kernels(pack()).unwrap();
    let kernels = TinygradBackend::kernels().unwrap();
    let relation = Bus::draw(&mut Blake2sChannel::default());
    let mut rng = Lcg(71);
    // Tables of every size from 2^4, the smallest the proof library's own
    // generator makes, to 2^15, and one of 2^17. With one entry, two, and
    // more, an odd number of them among them.
    for log_size in (4..=15u32).chain([17]) {
        for count in [1usize, 2, 3, 4, 7] {
            let rows = 1usize << log_size;
            let entries: Vec<Entry> = (0..count)
                .map(|k| {
                    entry(
                        &mut rng,
                        rows,
                        1 + (k + count + log_size as usize) % 6,
                        k + count,
                    )
                })
                .collect();
            let (want, want_sum) = SimdBackend::lookup_columns(log_size, &entries, &relation, 1);
            let counted = kernels.lookup_rows();
            let (made, made_sum) =
                TinygradBackend::lookup_columns(log_size, &entries, &relation, 3);
            let what = format!("{count} entries of a table of 2^{log_size} rows");
            assert_eq!(made_sum, want_sum, "{what}");
            assert_eq!(made.len(), want.len(), "{what}");
            assert_eq!(made.len(), 4 * count.div_ceil(2), "{what}");
            for (index, (made, want)) in made.iter().zip(&want).enumerate() {
                assert_eq!(made.domain, want.domain, "{what}");
                assert!(
                    words(&made.values) == words(&want.values),
                    "{what}, column {index}"
                );
            }
            let now = kernels.lookup_rows();
            let rows = rows as u64;
            assert_eq!(
                (now.0 - counted.0, now.1 - counted.1, now.2 - counted.2),
                (rows * count as u64, rows, rows),
                "{what}"
            );
        }
    }
}
