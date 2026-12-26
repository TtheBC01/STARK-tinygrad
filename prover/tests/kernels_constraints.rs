//! The constraints' kernels of the repository's pack, each against the
//! proof library's own field arithmetic, and their driver.
//!
//! A kernel is written from a constraint's structure: a list of operations
//! (`src/symbols.rs`). Here the same list is worked through with the proof
//! library's field types, a row at a time, and the kernel is held to it
//! word for word: on tables of several sizes, on one coset and on several,
//! with values read from neighbouring rows, with zeros held as P, and with
//! any number of threads. That the structures are the tables' constraints
//! is held by the prover's own tests, which hold whole proofs to the SIMD
//! backend's.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{pack, repository_pack, Lcg};

use stwo::core::fields::m31::{BaseField, P};
use stwo::core::fields::qm31::SecureField;
use stwo::core::utils::offset_bit_reversed_circle_domain_index;
use tinystark_prover::kernels::{Constraint, ConstraintValue};

/// A value no kernel writes: every result is below P.
const UNWRITTEN: u32 = 0xDEAD_BEEF;

/// A structure of the repository's file, with its name.
struct Structure {
    name: String,
    values: usize,
    base: usize,
    secure: usize,
    constraint: usize,
    nodes: Vec<(String, Vec<usize>)>,
}

fn structures() -> Vec<Structure> {
    let text = std::fs::read_to_string(repository_pack().join("constraints.json")).unwrap();
    let file: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(file["format"], "tinystark-constraints/1");
    file["structures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|text| {
            let text = text.as_str().unwrap();
            let name = stwo::core::vcs::blake2_hash::Blake2sHasher::hash(text.as_bytes())
                .0
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            let structure: serde_json::Value = serde_json::from_str(text).unwrap();
            let count = |key: &str| structure[key].as_u64().unwrap() as usize;
            Structure {
                name,
                values: count("values"),
                base: count("base"),
                secure: count("secure"),
                constraint: count("constraint"),
                nodes: structure["nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|node| {
                        let node = node.as_array().unwrap();
                        let of = node[1..].iter().map(|n| n.as_u64().unwrap() as usize);
                        (node[0].as_str().unwrap().to_string(), of.collect())
                    })
                    .collect(),
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Value {
    Base(BaseField),
    Secure(SecureField),
}

impl Value {
    fn base(self) -> BaseField {
        match self {
            Self::Base(value) => value,
            Self::Secure(_) => panic!("a value of the extension field where the base's is read"),
        }
    }
    fn secure(self) -> SecureField {
        match self {
            Self::Secure(value) => value,
            Self::Base(_) => panic!("a value of the base field where the extension's is read"),
        }
    }
}

/// The constraint at one row, by the proof library's field arithmetic.
fn at_a_row(
    structure: &Structure,
    values: &[BaseField],
    base: &[BaseField],
    secure: &[SecureField],
) -> SecureField {
    let mut made: Vec<Value> = Vec::with_capacity(structure.nodes.len());
    for (operation, of) in &structure.nodes {
        let b = |index: usize| made[of[index]].base();
        let e = |index: usize| made[of[index]].secure();
        let node = match operation.as_str() {
            "zero" => Value::Base(BaseField::from(0)),
            "one" => Value::Base(BaseField::from(1)),
            "value" => Value::Base(values[of[0]]),
            "base" => Value::Base(base[of[0]]),
            "add" => Value::Base(b(0) + b(1)),
            "sub" => Value::Base(b(0) - b(1)),
            "mul" => Value::Base(b(0) * b(1)),
            "neg" => Value::Base(-b(0)),
            "secure_zero" => Value::Secure(SecureField::from(BaseField::from(0))),
            "secure_one" => Value::Secure(SecureField::from(BaseField::from(1))),
            "secure" => Value::Secure(secure[of[0]]),
            "lifted" => Value::Secure(SecureField::from(b(0))),
            "combined" => Value::Secure(SecureField::from_m31_array([b(0), b(1), b(2), b(3)])),
            "secure_add" => Value::Secure(e(0) + e(1)),
            "secure_sub" => Value::Secure(e(0) - e(1)),
            "secure_mul" => Value::Secure(e(0) * e(1)),
            "scaled" => Value::Secure(e(0) * b(1)),
            "secure_neg" => Value::Secure(-e(0)),
            other => panic!("a structure with the operation {other:?}"),
        };
        made.push(node);
    }
    made[structure.constraint].secure()
}

fn field(word: u32) -> BaseField {
    BaseField::from_u32_unchecked(word % P)
}

fn secure(rng: &mut Lcg) -> SecureField {
    SecureField::from_u32_unchecked(rng.element(), rng.element(), rng.element(), rng.element())
}

fn words(value: SecureField) -> [u32; 4] {
    value.to_m31_array().map(|coordinate| coordinate.0)
}

/// Values below P, some of them zero and some zeros held as P.
fn column(rng: &mut Lcg, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| match (rng.element(), i % 11) {
            (_, 3) => P,
            (_, 7) => 0,
            (value, _) => value,
        })
        .collect()
}

/// One table's worth of what a structure's kernel is given, made at
/// random, with the accumulator the proof library's arithmetic gives.
struct Case {
    columns: Vec<Vec<u32>>,
    offsets: Vec<isize>,
    base: Vec<u32>,
    secure: Vec<SecureField>,
    coefficients: Vec<SecureField>,
    before: [Vec<u32>; 4],
    want: [Vec<u32>; 4],
}

fn case(structure: &Structure, table_log_size: u32, log_rows: u32, rng: &mut Lcg) -> Case {
    let rows = 1usize << log_rows;
    let cosets = rows >> table_log_size;
    // Longer than the rows: a column's first are read.
    let columns: Vec<Vec<u32>> = (0..structure.values)
        .map(|_| column(rng, 2 * rows))
        .collect();
    // A neighbouring row is found only where there are two cosets or more.
    let offsets: Vec<isize> = (0..structure.values)
        .map(|slot| {
            if cosets > 1 {
                [0, 0, -1, 0, 1, 3][slot % 6]
            } else {
                0
            }
        })
        .collect();
    let base = rng.column(structure.base);
    let constants: Vec<SecureField> = (0..structure.secure).map(|_| secure(rng)).collect();
    let coefficients: Vec<SecureField> = (0..cosets).map(|_| secure(rng)).collect();
    let before: [Vec<u32>; 4] = std::array::from_fn(|_| column(rng, rows));
    let mut want: [Vec<u32>; 4] = std::array::from_fn(|_| vec![0; rows]);
    let base_fields: Vec<BaseField> = base.iter().map(|&word| field(word)).collect();
    for row in 0..rows {
        let values: Vec<BaseField> = columns
            .iter()
            .zip(&offsets)
            .map(|(column, &offset)| {
                let at = if offset == 0 {
                    row
                } else {
                    offset_bit_reversed_circle_domain_index(row, table_log_size, log_rows, offset)
                };
                field(column[at])
            })
            .collect();
        let held = SecureField::from_m31_array(std::array::from_fn(|c| field(before[c][row])));
        let constraint = at_a_row(structure, &values, &base_fields, &constants);
        let sum = held + coefficients[row >> table_log_size] * constraint;
        for (c, word) in words(sum).into_iter().enumerate() {
            want[c][row] = word;
        }
    }
    Case {
        columns,
        offsets,
        base,
        secure: constants,
        coefficients,
        before,
        want,
    }
}

impl Case {
    fn secure_words(&self) -> Vec<u32> {
        self.secure.iter().flat_map(|&value| words(value)).collect()
    }

    fn constraint<'a>(&'a self, structure: &'a Structure, secure: &'a [u32]) -> Constraint<'a> {
        Constraint {
            structure: &structure.name,
            values: self
                .columns
                .iter()
                .zip(&self.offsets)
                .map(|(column, &offset)| ConstraintValue { column, offset })
                .collect(),
            base: &self.base,
            secure,
            coefficients: self.coefficients.iter().map(|&c| words(c)).collect(),
        }
    }
}

fn muts(columns: &mut [Vec<u32>; 4]) -> [&mut [u32]; 4] {
    columns.each_mut().map(Vec::as_mut_slice)
}

#[test]
fn every_constraint_kernel_is_the_proof_librarys_arithmetic() {
    let pack = pack();
    let all = structures();
    assert_eq!(pack.constraint_kernels(), all.len());
    assert!(all.len() >= 60, "{} structures", all.len());
    let mut rng = Lcg(61);
    let mut rows_done = 0u64;
    for structure in &all {
        assert!(
            pack.has_constraint(
                &structure.name,
                structure.values,
                structure.base,
                structure.secure
            ),
            "{}",
            structure.name
        );
        // A table of 16 rows on four cosets and on two; one of 32 on two;
        // one of 64 on its own domain; and one of 128 on eight cosets.
        for (table_log_size, log_rows) in [(4u32, 6u32), (4, 5), (5, 6), (6, 6), (7, 10)] {
            let case = case(structure, table_log_size, log_rows, &mut rng);
            let secure = case.secure_words();
            let mut made = case.before.clone();
            pack.accumulate_constraints(
                &[case.constraint(structure, &secure)],
                table_log_size,
                muts(&mut made),
                1,
            )
            .unwrap();
            assert!(
                made == case.want,
                "{}: a table of 2^{table_log_size} on 2^{log_rows} rows",
                structure.name
            );
            rows_done += 1 << log_rows;
        }
    }
    assert_eq!(pack.constraint_rows(), rows_done);
}

#[test]
fn a_tables_constraints_are_added_in_turn_with_any_threads() {
    let pack = pack();
    let all = structures();
    let mut rng = Lcg(62);
    // Several constraints of one table: each adds to what the one before
    // left. The same with one thread as with many, on enough rows for each
    // thread to have a run of them.
    let (table_log_size, log_rows) = (10u32, 13u32);
    let chosen: Vec<&Structure> = all.iter().step_by(9).collect();
    assert!(chosen.len() >= 5);
    let mut cases = Vec::new();
    let mut held: Option<[Vec<u32>; 4]> = None;
    for structure in &chosen {
        let mut one = case(structure, table_log_size, log_rows, &mut rng);
        if let Some(held) = held {
            // What this one adds to is what the one before gave: its sum is
            // worked out again from there.
            let shift: Vec<[u32; 4]> = (0..1usize << log_rows)
                .map(|row| {
                    let was = SecureField::from_m31_array(std::array::from_fn(|c| {
                        field(one.before[c][row])
                    }));
                    let now =
                        SecureField::from_m31_array(std::array::from_fn(|c| field(held[c][row])));
                    let want = SecureField::from_m31_array(std::array::from_fn(|c| {
                        field(one.want[c][row])
                    }));
                    words(want - was + now)
                })
                .collect();
            for (row, sum) in shift.into_iter().enumerate() {
                for (c, word) in sum.into_iter().enumerate() {
                    one.want[c][row] = word;
                }
            }
        }
        held = Some(one.want.clone());
        cases.push(one);
    }
    let secures: Vec<Vec<u32>> = cases.iter().map(Case::secure_words).collect();
    let constraints: Vec<Constraint<'_>> = cases
        .iter()
        .zip(&chosen)
        .zip(&secures)
        .map(|((case, structure), secure)| case.constraint(structure, secure))
        .collect();
    for threads in [1usize, 3, 16] {
        let mut made = cases[0].before.clone();
        pack.accumulate_constraints(&constraints, table_log_size, muts(&mut made), threads)
            .unwrap();
        assert!(made == cases.last().unwrap().want, "{threads} threads");
    }
}

#[test]
fn what_does_not_fit_is_refused_and_nothing_is_written() {
    let pack = pack();
    let all = structures();
    let structure = all.iter().find(|s| s.base > 0 && s.secure > 0).unwrap();
    let mut rng = Lcg(63);
    let good = case(structure, 5, 6, &mut rng);
    let secure = good.secure_words();
    let refused = |constraint: Constraint<'_>, table_log_size: u32, rows: usize, says: &str| {
        let mut out: [Vec<u32>; 4] = std::array::from_fn(|_| vec![UNWRITTEN; rows]);
        let why = pack
            .accumulate_constraints(&[constraint], table_log_size, muts(&mut out), 1)
            .unwrap_err();
        assert!(why.contains(says), "{why}");
        assert!(out.iter().flatten().all(|&word| word == UNWRITTEN));
    };
    // Rows that are not a power of two, or too few; a table larger than
    // the rows.
    refused(good.constraint(structure, &secure), 5, 48, "a power of two");
    refused(good.constraint(structure, &secure), 4, 16, "32 at least");
    refused(
        good.constraint(structure, &secure),
        7,
        64,
        "no more rows than",
    );
    // A structure the pack has no kernel for.
    let unknown = "0".repeat(64);
    let mut constraint = good.constraint(structure, &secure);
    constraint.structure = &unknown;
    refused(constraint, 5, 64, "has no kernel for the constraint");
    // Another number of values, of constants or of cosets than the kernel
    // reads.
    let mut constraint = good.constraint(structure, &secure);
    constraint.values.pop();
    refused(constraint, 5, 64, "is not given what its kernel reads");
    let mut constraint = good.constraint(structure, &secure);
    constraint.base = &good.base[1..];
    refused(constraint, 5, 64, "is not given what its kernel reads");
    refused(
        good.constraint(structure, &secure[4..]),
        5,
        64,
        "is not given what its kernel reads",
    );
    let mut constraint = good.constraint(structure, &secure);
    constraint.coefficients.pop();
    refused(constraint, 5, 64, "is not given what its kernel reads");
    // A column shorter than the rows.
    let mut constraint = good.constraint(structure, &secure);
    constraint.values[0].column = &good.columns[0][..32];
    refused(constraint, 5, 64, "is shorter than the 64 rows");
    // A neighbouring row, on the table's own domain.
    let alone = case(structure, 6, 6, &mut rng);
    let mut constraint = alone.constraint(structure, &secure);
    constraint.values[0].offset = -1;
    refused(constraint, 6, 64, "on a single coset");
    assert_eq!(pack.constraint_rows(), 0);
}
