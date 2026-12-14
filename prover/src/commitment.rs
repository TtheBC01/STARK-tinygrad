//! The model commitment: everything a verifier holds about a model.

use serde::{Deserialize, Serialize};
use stwo::core::pcs::PcsConfig;
use stwo::core::vcs::blake2_hash::Blake2sHash;

use crate::air::{TableKind, TableSpec};
use crate::model::{ARITHMETIZER, FIELD, MAX_LOG_TABLE_SIZE, QUANTIZATION, SCHEMA_VERSION};
use crate::util::insecure_test_pcs_config;

pub const HASH: &str = "blake2s";

/// What a milestone 2 proof states. It is deliberately not "the model's
/// output on this input": see [`UNBOUND_AT_M2`].
pub const STATEMENT_M2: &str = "partial-m2";

/// What a milestone 2 proof does **not** establish. Each of these is closed
/// at milestone 3. Until then a proof is a test of the arithmetic, not a
/// statement about an inference.
pub const UNBOUND_AT_M2: [&str; 5] = [
    "the input values read by the multiply rows are not tied to any public input",
    "two rows that read the same input element are not forced to read the same value",
    "the input values are not range-checked to int8",
    "the quotient q and remainder r are not range-checked, so r need not be below 2^s",
    "no public output exists yet: q is not saturated and not exposed",
];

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
            ("statement", &self.statement, STATEMENT_M2),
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
        validate_tables(&self.tables)
    }
}

/// Smallest table the SIMD backend can hold.
pub const MIN_LOG_TABLE_SIZE: u32 = 4;

/// Milestone 2 has one linear layer: a multiply-accumulate table and a
/// rescale table for operation 0.
pub fn validate_tables(tables: &[TableSpec]) -> Result<(), String> {
    let kinds: Vec<(u32, TableKind)> = tables.iter().map(|t| (t.op, t.kind)).collect();
    if kinds != [(0, TableKind::Mac), (0, TableKind::Rescale)] {
        return Err("tables must be one mac table and one rescale table for operation 0".into());
    }
    for table in tables {
        if !(MIN_LOG_TABLE_SIZE..=MAX_LOG_TABLE_SIZE).contains(&table.log_size) {
            return Err(format!("table log_size {} is out of range", table.log_size));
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
            statement: STATEMENT_M2.into(),
            parameters: PARAMETERS_INSECURE_TEST.into(),
            config: insecure_test_pcs_config(),
            preprocessed_root: Blake2sHash(std::array::from_fn(|i| (i * 7 + 1) as u8)),
            tables: vec![
                TableSpec {
                    op: 0,
                    kind: TableKind::Mac,
                    log_size: 6,
                },
                TableSpec {
                    op: 0,
                    kind: TableKind::Rescale,
                    log_size: 4,
                },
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

    #[test]
    fn validate_refuses_what_this_verifier_cannot_interpret() {
        type Edit = Box<dyn Fn(&mut Commitment)>;
        let edits: Vec<Edit> = vec![
            Box::new(|c| c.schema_version += 1),
            Box::new(|c| c.arithmetizer = "other".into()),
            Box::new(|c| c.field = "goldilocks".into()),
            Box::new(|c| c.hash = "poseidon".into()),
            Box::new(|c| c.quantization = "other".into()),
            Box::new(|c| c.statement = "full".into()),
            Box::new(|c| c.parameters = "production".into()),
            Box::new(|c| c.config.pow_bits = 0),
            Box::new(|c| c.config.fri_config.n_queries = 1),
            Box::new(|c| c.tables.swap(0, 1)),
            Box::new(|c| c.tables[0].op = 1),
            Box::new(|c| c.tables[1].log_size = 3),
            Box::new(|c| c.tables[0].log_size = MAX_LOG_TABLE_SIZE + 1),
            Box::new(|c| {
                c.tables.pop();
            }),
            Box::new(|c| c.tables.push(c.tables[0])),
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut c = sample();
            edit(&mut c);
            assert!(c.validate().is_err(), "edit {i} was accepted");
        }
    }
}
