//! The tables and their constraints.
//!
//! Milestone 2 has two tables for one linear layer.
//!
//! **Multiply-accumulate**, one row per scalar multiply:
//!
//! | column | kind | meaning |
//! | --- | --- | --- |
//! | `w` | preprocessed | the weight this row multiplies by |
//! | `init` | preprocessed | the bias on the first row of an output element, else 0 |
//! | `keep` | preprocessed | 0 on the first row of an output element and on padding, else 1 |
//! | `is_last` | preprocessed | 1 on the last row of an output element |
//! | `out_idx` | preprocessed | which output element the row belongs to |
//! | `x` | witness | the input value this row reads |
//! | `acc` | witness | the running accumulator |
//!
//! Constraint: `acc = keep * acc_prev + init + w * x`. The last row of each
//! output element puts `(op, out_idx, acc)` into the accumulator relation.
//!
//! **Rescale**, one row per output element:
//!
//! | column | kind | meaning |
//! | --- | --- | --- |
//! | `out_idx` | preprocessed | the output element |
//! | `is_real` | preprocessed | 1 on real rows, 0 on padding |
//! | `pow2s` | preprocessed | `2^s` |
//! | `half` | preprocessed | `2^(s-1)` |
//! | `acc`, `q`, `r` | witness | the accumulator and the prover's quotient and remainder |
//!
//! Constraint: `acc + half = q * pow2s + r`. Each real row takes
//! `(op, out_idx, acc)` out of the accumulator relation.
//!
//! Everything about the layer, the shift included, is in preprocessed
//! columns. The verifier needs only the table heights, which come from the
//! commitment.
//!
//! Padding rows have every preprocessed column zero. Their witness cells are
//! then unconstrained and take part in no relation, so they cannot affect the
//! statement.

use num_traits::Zero;
use serde::{Deserialize, Serialize};
use stwo::core::air::Component;
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::TreeVec;
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
use stwo_constraint_framework::{
    relation, EvalAtRow, FrameworkComponent, FrameworkEval, RelationEntry, TraceLocationAllocator,
    ORIGINAL_TRACE_IDX,
};

use crate::util::{m31, pp_id};

relation!(AccumulatorRelation, 3);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableKind {
    Mac,
    Rescale,
}

/// One table of the proof: which operation it belongs to, its kind and its
/// height. The list of these is part of the model commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableSpec {
    pub op: u32,
    pub kind: TableKind,
    pub log_size: u32,
}

pub const MAC_PREPROCESSED: [&str; 5] = ["w", "init", "keep", "is_last", "out_idx"];
pub const RESCALE_PREPROCESSED: [&str; 4] = ["out_idx", "is_real", "pow2s", "half"];

impl TableSpec {
    fn preprocessed_names(&self) -> &'static [&'static str] {
        match self.kind {
            TableKind::Mac => &MAC_PREPROCESSED,
            TableKind::Rescale => &RESCALE_PREPROCESSED,
        }
    }

    fn kind_name(&self) -> &'static str {
        match self.kind {
            TableKind::Mac => "mac",
            TableKind::Rescale => "rescale",
        }
    }

    pub fn column_id(&self, name: &str) -> PreProcessedColumnId {
        pp_id(&format!("op{}/{}/{name}", self.op, self.kind_name()))
    }

    /// This table's preprocessed columns, in the order they are committed.
    pub fn preprocessed_ids(&self) -> Vec<PreProcessedColumnId> {
        self.preprocessed_names()
            .iter()
            .map(|name| self.column_id(name))
            .collect()
    }
}

/// Every preprocessed column of the proof, in tree order: table by table.
pub fn preprocessed_ids(tables: &[TableSpec]) -> Vec<PreProcessedColumnId> {
    tables
        .iter()
        .flat_map(TableSpec::preprocessed_ids)
        .collect()
}

pub fn preprocessed_log_sizes(tables: &[TableSpec]) -> Vec<u32> {
    tables
        .iter()
        .flat_map(|t| std::iter::repeat_n(t.log_size, t.preprocessed_names().len()))
        .collect()
}

#[derive(Clone)]
pub struct MacEval {
    pub spec: TableSpec,
    pub relation: AccumulatorRelation,
}

impl FrameworkEval for MacEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let w = pre(&mut eval, "w");
        let init = pre(&mut eval, "init");
        let keep = pre(&mut eval, "keep");
        let is_last = pre(&mut eval, "is_last");
        let out_idx = pre(&mut eval, "out_idx");

        let x = eval.next_trace_mask();
        let [acc_prev, acc] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);

        // On the first row of an output element keep = 0 and init is the
        // bias, so the accumulator restarts. Row 0 is always such a row, which
        // cuts the wrap-around from the table's last row.
        eval.add_constraint(acc.clone() - keep * acc_prev - init - w * x);

        eval.add_to_relation(RelationEntry::new(
            &self.relation,
            -E::EF::from(is_last),
            &[E::F::from(m31(self.spec.op)), out_idx, acc],
        ));
        eval.finalize_logup();
        eval
    }
}

#[derive(Clone)]
pub struct RescaleEval {
    pub spec: TableSpec,
    pub relation: AccumulatorRelation,
}

impl FrameworkEval for RescaleEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let out_idx = pre(&mut eval, "out_idx");
        let is_real = pre(&mut eval, "is_real");
        let pow2s = pre(&mut eval, "pow2s");
        let half = pre(&mut eval, "half");

        let acc = eval.next_trace_mask();
        let q = eval.next_trace_mask();
        let r = eval.next_trace_mask();

        eval.add_constraint(acc.clone() + half - q * pow2s - r);

        eval.add_to_relation(RelationEntry::new(
            &self.relation,
            E::EF::from(is_real),
            &[E::F::from(m31(self.spec.op)), out_idx, acc],
        ));
        eval.finalize_logup();
        eval
    }
}

pub enum TableComponent {
    Mac(FrameworkComponent<MacEval>),
    Rescale(FrameworkComponent<RescaleEval>),
}

impl TableComponent {
    pub fn as_component(&self) -> &dyn Component {
        match self {
            TableComponent::Mac(c) => c,
            TableComponent::Rescale(c) => c,
        }
    }

    #[cfg(feature = "prover")]
    pub fn as_prover(
        &self,
    ) -> &dyn stwo::prover::ComponentProver<stwo::prover::backend::simd::SimdBackend> {
        match self {
            TableComponent::Mac(c) => c,
            TableComponent::Rescale(c) => c,
        }
    }
}

/// Builds one component per table. The order of `tables` fixes the order of
/// columns inside the main and interaction trees.
pub fn components(
    tables: &[TableSpec],
    relation: &AccumulatorRelation,
    claimed_sums: &[SecureField],
) -> Vec<TableComponent> {
    assert_eq!(tables.len(), claimed_sums.len());
    let mut allocator =
        TraceLocationAllocator::new_with_preprocessed_columns(&preprocessed_ids(tables));
    tables
        .iter()
        .zip(claimed_sums)
        .map(|(&spec, &claimed_sum)| match spec.kind {
            TableKind::Mac => TableComponent::Mac(FrameworkComponent::new(
                &mut allocator,
                MacEval {
                    spec,
                    relation: relation.clone(),
                },
                claimed_sum,
            )),
            TableKind::Rescale => TableComponent::Rescale(FrameworkComponent::new(
                &mut allocator,
                RescaleEval {
                    spec,
                    relation: relation.clone(),
                },
                claimed_sum,
            )),
        })
        .collect()
}

/// Log sizes of every column in the preprocessed, main and interaction trees,
/// from the table list alone.
pub fn column_log_sizes(tables: &[TableSpec]) -> TreeVec<Vec<u32>> {
    let zeros = vec![SecureField::zero(); tables.len()];
    let built = components(tables, &AccumulatorRelation::dummy(), &zeros);
    let mut sizes = TreeVec::concat_cols(
        built
            .iter()
            .map(|c| c.as_component().trace_log_degree_bounds()),
    );
    sizes[0] = preprocessed_log_sizes(tables);
    sizes
}
