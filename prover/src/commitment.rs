//! The model commitment: everything a verifier holds about a model.

use serde::{Deserialize, Serialize};
use stwo::core::pcs::PcsConfig;
use stwo::core::vcs::blake2_hash::Blake2sHash;

use crate::air::TableSpec;
use crate::model::{
    Matmul, ARITHMETIZER, FIELD, MAX_LOG_TABLE_SIZE, MAX_OPS, MAX_RESCALE_BITS, QUANTIZATION,
    SCHEMA_VERSION,
};
use crate::util::insecure_test_pcs_config;

pub const HASH: &str = "blake2s";

/// What an accepted proof states: the committed model, on the public input,
/// produces the public output.
pub const STATEMENT: &str = "inference";

/// The only proof parameters that exist so far. INSECURE: for tests.
pub const PARAMETERS_INSECURE_TEST: &str = "insecure-test";

/// Proof parameters are chosen by name, never supplied as numbers, so a
/// commitment cannot carry parameters nobody reviewed.
pub fn named_parameters(name: &str) -> Option<PcsConfig> {
    match name {
        PARAMETERS_INSECURE_TEST => Some(insecure_test_pcs_config()),
        _ => None,
    }
}

/// A public tensor: its key in `io.npz` and its length.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicTensor {
    pub name: String,
    pub len: usize,
}

/// Facts about an operation, for people reading the file. Verification does
/// not use them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpInfo {
    pub name: String,
    pub n_in: usize,
    pub n_out: usize,
    pub shift: u32,
    pub q_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Commitment {
    pub schema_version: u32,
    pub arithmetizer: String,
    pub field: String,
    pub hash: String,
    pub quantization: String,
    pub statement: String,
    pub parameters: String,
    pub config: PcsConfig,
    #[serde(with = "hex_root")]
    pub preprocessed_root: Blake2sHash,
    pub public_input: PublicTensor,
    pub public_output: PublicTensor,
    pub tables: Vec<TableSpec>,
    pub info: Vec<OpInfo>,
}

impl Commitment {
    /// Checks that this verifier can interpret the commitment at all.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "schema_version is {}, this verifier reads {SCHEMA_VERSION}",
                self.schema_version
            ));
        }
        for (what, got, want) in [
            ("arithmetizer", &self.arithmetizer, ARITHMETIZER),
            ("field", &self.field, FIELD),
            ("hash", &self.hash, HASH),
            ("quantization", &self.quantization, QUANTIZATION),
            ("statement", &self.statement, STATEMENT),
        ] {
            if got != want {
                return Err(format!("{what} is {got:?}, this verifier needs {want:?}"));
            }
        }
        match named_parameters(&self.parameters) {
            None => return Err(format!("unknown proof parameters {:?}", self.parameters)),
            Some(config) if config != self.config => {
                return Err(format!(
                    "config does not match the parameter set {:?}",
                    self.parameters
                ))
            }
            Some(_) => {}
        }
        for tensor in [&self.public_input, &self.public_output] {
            if tensor.len == 0 || tensor.len > 1 << MAX_LOG_TABLE_SIZE {
                return Err(format!("public tensor {:?} has a bad length", tensor.name));
            }
        }
        if self.public_input.name == self.public_output.name {
            return Err("the public input and output must have different names".into());
        }
        validate_tables(&self.tables)
    }
}

/// Smallest table the SIMD backend can hold.
pub const MIN_LOG_TABLE_SIZE: u32 = 4;

/// How many operations a table list describes, if it is well formed: the
/// Input table, then a multiply-accumulate, a rescale and an activation table
/// for each operation in order, then the Range table.
pub fn n_ops(tables: &[TableSpec]) -> Result<usize, String> {
    let malformed = || {
        "tables must be: input; then mac or matmul_check, rescale and activation for each \
         operation in order, the rescale naming the same way of proving the products; then range"
            .to_string()
    };
    let [TableSpec::Input { .. }, middle @ .., TableSpec::Range {}] = tables else {
        return Err(malformed());
    };
    if middle.is_empty() || middle.len() % 3 != 0 || middle.len() / 3 > MAX_OPS {
        return Err(malformed());
    }
    for (k, chunk) in middle.chunks_exact(3).enumerate() {
        let k = k as u32;
        // The rescale table must take its accumulators from the table that
        // is actually there. A list pairing a multiply table with a rescale
        // that waits for a claim, or the reverse, links nothing.
        let ok = match *chunk {
            [TableSpec::Mac { op: a, .. }, TableSpec::Rescale {
                op: b,
                matmul: Matmul::Rows,
                ..
            }, TableSpec::Activation { op: c }] => a == k && b == k && c == k,
            [TableSpec::MatmulCheck { op: a, n_out, .. }, TableSpec::Rescale {
                op: b,
                log_size,
                matmul: Matmul::Check,
                ..
            }, TableSpec::Activation { op: c }] => {
                // One weight column per output, and the outputs are the
                // rescale table's real rows.
                a == k
                    && b == k
                    && c == k
                    && n_out >= 1
                    && log_size <= MAX_LOG_TABLE_SIZE
                    && n_out as u64 <= 1u64 << log_size
            }
            _ => false,
        };
        if !ok {
            return Err(malformed());
        }
    }
    Ok(middle.len() / 3)
}

/// How each operation's products are proved, read back from a table list.
pub fn matmul_choices(tables: &[TableSpec]) -> Result<Vec<Matmul>, String> {
    n_ops(tables)?;
    Ok(tables
        .iter()
        .filter_map(|table| match *table {
            TableSpec::Rescale { matmul, .. } => Some(matmul),
            _ => None,
        })
        .collect())
}

/// Checks the shape of the table list and the parameters of every table.
pub fn validate_tables(tables: &[TableSpec]) -> Result<(), String> {
    n_ops(tables)?;
    for table in tables {
        if !(MIN_LOG_TABLE_SIZE..=MAX_LOG_TABLE_SIZE).contains(&table.log_size()) {
            return Err(format!(
                "table log_size {} is out of range",
                table.log_size()
            ));
        }
        // The limb layout of a rescale table comes from these two numbers, and
        // the proof's meaning depends on their sum staying within the field.
        if let TableSpec::Rescale { shift, q_bits, .. } = *table {
            if shift < 1 || q_bits < 1 || q_bits + shift > MAX_RESCALE_BITS {
                return Err(format!(
                    "rescale shift {shift} and quotient width {q_bits} are outside the spec"
                ));
            }
        }
    }
    Ok(())
}

/// A Merkle root as lowercase hex.
mod hex_root {
    use serde::de::Error;
    use serde::{Deserialize, Deserializer, Serializer};
    use stwo::core::vcs::blake2_hash::Blake2sHash;

    pub fn serialize<S: Serializer>(root: &Blake2sHash, s: S) -> Result<S::Ok, S::Error> {
        let text: String = root.0.iter().map(|b| format!("{b:02x}")).collect();
        s.serialize_str(&text)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Blake2sHash, D::Error> {
        let text = String::deserialize(d)?;
        let bytes = text.as_bytes();
        if bytes.len() != 64 {
            return Err(D::Error::custom("a root is 64 hex characters"));
        }
        let mut out = [0u8; 32];
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            let digit = |c: u8| match c {
                b'0'..=b'9' => Ok(c - b'0'),
                b'a'..=b'f' => Ok(c - b'a' + 10),
                _ => Err(D::Error::custom("a root is lowercase hex")),
            };
            out[i] = digit(pair[0])? * 16 + digit(pair[1])?;
        }
        Ok(Blake2sHash(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Commitment {
        Commitment {
            schema_version: SCHEMA_VERSION,
            arithmetizer: ARITHMETIZER.into(),
            field: FIELD.into(),
            hash: HASH.into(),
            quantization: QUANTIZATION.into(),
            statement: STATEMENT.into(),
            parameters: PARAMETERS_INSECURE_TEST.into(),
            config: insecure_test_pcs_config(),
            preprocessed_root: Blake2sHash(std::array::from_fn(|i| (i * 7 + 1) as u8)),
            public_input: PublicTensor {
                name: "x".into(),
                len: 8,
            },
            public_output: PublicTensor {
                name: "y".into(),
                len: 8,
            },
            tables: vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::Mac { op: 0, log_size: 6 },
                TableSpec::Rescale {
                    op: 0,
                    log_size: 4,
                    shift: 3,
                    q_bits: 12,
                    matmul: Matmul::Rows,
                },
                TableSpec::Activation { op: 0 },
                TableSpec::Range {},
            ],
            info: vec![OpInfo {
                name: "fc".into(),
                n_in: 8,
                n_out: 8,
                shift: 3,
                q_bits: 12,
            }],
        }
    }

    #[test]
    fn round_trips_through_json_with_a_hex_root() {
        let c = sample();
        let json = serde_json::to_string_pretty(&c).unwrap();
        assert!(json.contains("\"preprocessed_root\": \"01080f16"), "{json}");
        assert_eq!(serde_json::from_str::<Commitment>(&json).unwrap(), c);
        c.validate().unwrap();
    }

    #[test]
    fn malformed_roots_are_refused() {
        let json = serde_json::to_string(&sample()).unwrap();
        let root = "01080f16";
        assert!(serde_json::from_str::<Commitment>(&json.replace(root, "01080F16")).is_err());
        assert!(serde_json::from_str::<Commitment>(&json.replace(root, "zz080f16")).is_err());
        assert!(serde_json::from_str::<Commitment>(&json.replace(root, "080f16")).is_err());
    }

    #[test]
    fn unknown_fields_are_refused() {
        let json = serde_json::to_string(&sample()).unwrap();
        let extra = json.replacen('{', "{\"extra\": 1, ", 1);
        assert!(serde_json::from_str::<Commitment>(&extra).is_err());
    }

    fn set_rescale(c: &mut Commitment, shift: u32, q_bits: u32) {
        c.tables[2] = TableSpec::Rescale {
            op: 0,
            log_size: 4,
            shift,
            q_bits,
            matmul: Matmul::Rows,
        };
    }

    #[test]
    fn validate_refuses_what_this_verifier_cannot_interpret() {
        type Edit = Box<dyn Fn(&mut Commitment)>;
        let edits: Vec<Edit> = vec![
            Box::new(|c| c.schema_version += 1),
            Box::new(|c| c.arithmetizer = "other".into()),
            Box::new(|c| c.field = "goldilocks".into()),
            Box::new(|c| c.hash = "poseidon".into()),
            Box::new(|c| c.quantization = "other".into()),
            Box::new(|c| c.statement = "partial-m2".into()),
            Box::new(|c| c.parameters = "production".into()),
            Box::new(|c| c.config.pow_bits = 0),
            Box::new(|c| c.config.fri_config.n_queries = 1),
            Box::new(|c| c.public_input.len = 0),
            Box::new(|c| c.public_output.name = "x".into()),
            Box::new(|c| c.tables.swap(0, 1)),
            Box::new(|c| c.tables[1] = TableSpec::Mac { op: 1, log_size: 6 }),
            Box::new(|c| c.tables[0] = TableSpec::Input { log_size: 3 }),
            Box::new(|c| {
                c.tables[1] = TableSpec::Mac {
                    op: 0,
                    log_size: MAX_LOG_TABLE_SIZE + 1,
                }
            }),
            Box::new(|c| {
                c.tables.pop();
            }),
            Box::new(|c| c.tables.push(TableSpec::Range {})),
            // The rescale parameters must stay within the spec.
            Box::new(|c| set_rescale(c, 0, 12)),
            Box::new(|c| set_rescale(c, 3, 0)),
            Box::new(|c| set_rescale(c, 3, 28)),
            Box::new(|c| set_rescale(c, 29, 2)),
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut c = sample();
            edit(&mut c);
            assert!(c.validate().is_err(), "edit {i} was accepted");
        }
        // The limit itself is fine.
        let mut c = sample();
        set_rescale(&mut c, 3, 27);
        c.validate().unwrap();
    }

    #[test]
    fn table_lists_for_several_operations() {
        let op = |k: u32| {
            [
                TableSpec::Mac { op: k, log_size: 6 },
                TableSpec::Rescale {
                    op: k,
                    log_size: 4,
                    shift: 3,
                    q_bits: 12,
                    matmul: Matmul::Rows,
                },
                TableSpec::Activation { op: k },
            ]
        };
        let list = |ops: &[u32]| -> Vec<TableSpec> {
            let mut tables = vec![TableSpec::Input { log_size: 4 }];
            tables.extend(ops.iter().flat_map(|&k| op(k)));
            tables.push(TableSpec::Range {});
            tables
        };
        assert_eq!(n_ops(&list(&[0])), Ok(1));
        assert_eq!(n_ops(&list(&[0, 1, 2])), Ok(3));
        validate_tables(&list(&[0, 1, 2])).unwrap();
        // Operations out of order, repeated, skipped, or absent.
        for bad in [&[1u32, 0][..], &[0, 0], &[0, 2], &[1], &[]] {
            assert!(n_ops(&list(bad)).is_err(), "{bad:?}");
        }
        let too_many: Vec<u32> = (0..=MAX_OPS as u32).collect();
        assert!(n_ops(&list(&too_many)).is_err());
        // A stray table in the middle, or a bad parameter in a later operation.
        let mut stray = list(&[0, 1]);
        stray.insert(4, TableSpec::Range {});
        assert!(n_ops(&stray).is_err());
        let mut bad_shift = list(&[0, 1]);
        bad_shift[5] = TableSpec::Rescale {
            op: 1,
            log_size: 4,
            shift: 20,
            q_bits: 12,
            matmul: Matmul::Rows,
        };
        assert!(validate_tables(&bad_shift).is_err());
    }
    /// A checked layer's two tables must both say so. Either half alone
    /// would leave the accumulators linked to nothing.
    #[test]
    fn a_layers_tables_must_agree_on_how_its_products_are_proved() {
        let check = TableSpec::MatmulCheck {
            op: 0,
            log_size: 4,
            n_out: 8,
        };
        let rescale = |matmul| TableSpec::Rescale {
            op: 0,
            log_size: 4,
            shift: 3,
            q_bits: 12,
            matmul,
        };
        let with = |first: TableSpec, second: TableSpec| {
            let mut c = sample();
            c.tables[1] = first;
            c.tables[2] = second;
            c
        };
        let mac = sample().tables[1];
        assert!(matches!(mac, TableSpec::Mac { .. }));

        with(mac, rescale(Matmul::Rows)).validate().unwrap();
        with(check, rescale(Matmul::Check)).validate().unwrap();
        assert!(with(mac, rescale(Matmul::Check)).validate().is_err());
        assert!(with(check, rescale(Matmul::Rows)).validate().is_err());

        assert_eq!(
            matmul_choices(&with(check, rescale(Matmul::Check)).tables),
            Ok(vec![Matmul::Check])
        );
        assert_eq!(matmul_choices(&sample().tables), Ok(vec![Matmul::Rows]));

        // One weight column per output, and no more outputs than the
        // rescale table has rows.
        for (n_out, ok) in [(0, false), (1, true), (16, true), (17, false)] {
            let check = TableSpec::MatmulCheck {
                op: 0,
                log_size: 4,
                n_out,
            };
            assert_eq!(
                with(check, rescale(Matmul::Check)).validate().is_ok(),
                ok,
                "n_out = {n_out}"
            );
        }
        // The check table belongs to the operation in its position.
        let other_op = TableSpec::MatmulCheck {
            op: 1,
            log_size: 4,
            n_out: 8,
        };
        assert!(with(other_op, rescale(Matmul::Check)).validate().is_err());
    }
}
