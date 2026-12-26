//! A table's constraints as symbols: what the tinygrad backend's constraint
//! kernels are written from.
//!
//! The constraint framework evaluates a table's constraints by running the
//! table's own code, [`FrameworkEval::evaluate`], on a type that stands for a
//! row: packed field elements on the SIMD backend, a point's values for the
//! verifier. Here the same code is run on a type that remembers what was
//! done to it. What comes out is the constraints as a list of operations on
//! three kinds of leaf:
//!
//! - a **value**: a column of the table at this row, or at a row a few
//!   before or after it;
//! - a **constant** of the base field or of the extension field: whatever
//!   the table's code put in as a number. The lookup challenges, the matmul
//!   challenge and a table's claimed sum are among them, and so are a
//!   model's own shifts and scales;
//! - a literal zero or one, which the code's own `zero()` and `one()` are.
//!
//! The list with the constants' values left out is the constraints'
//! **structure**. It does not depend on a proof's challenges, so a kernel
//! written from it at setup serves every proof, and tables of one kind with
//! different constants share a kernel. A structure is named by a hash of its
//! text. The constants' values, in the order the structure numbers them, are
//! a kernel's parameters, and are read off again when a proof is made.
//!
//! Nothing here computes a constraint's value: the kernel does. The lookup
//! argument's own constraints are made as the framework makes them for its
//! SIMD backend, in code that is private there and is written again here.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub};
use std::rc::Rc;

use num_traits::{One, Zero};
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::{SecureField, SECURE_EXTENSION_DEGREE};
use stwo::core::fields::FieldExpOps;
use stwo::core::vcs::blake2_hash::Blake2sHasher;
use stwo::core::Fraction;
use stwo_constraint_framework::{
    EvalAtRow, FrameworkEval, INTERACTION_TRACE_IDX, MAX_N_INTERACTIONS,
};

/// A value of the base field, as what was done to make it.
#[derive(Clone, Debug)]
pub struct Base(Rc<BaseNode>);

#[derive(Debug)]
enum BaseNode {
    Zero,
    One,
    /// A column at a row: the tree it is in, its place among the table's
    /// columns of that tree, and how many rows from this one.
    Value(Mask),
    Constant(BaseField),
    Add(Base, Base),
    Sub(Base, Base),
    Mul(Base, Base),
    Neg(Base),
}

/// A value of the extension field, as what was done to make it.
#[derive(Clone, Debug)]
pub struct Ext(Rc<ExtNode>);

#[derive(Debug)]
enum ExtNode {
    Zero,
    One,
    Constant(SecureField),
    /// A value of the base field, as one of the extension.
    Lifted(Base),
    /// Four values of the base field as the four coordinates of one.
    Combined([Base; SECURE_EXTENSION_DEGREE]),
    Add(Ext, Ext),
    Sub(Ext, Ext),
    Mul(Ext, Ext),
    /// A value of the extension field times one of the base field.
    Scaled(Ext, Base),
    Neg(Ext),
}

/// Which column a value is read from, and at which row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mask {
    /// The tree: preprocessed, main or interaction.
    pub interaction: usize,
    /// The column's place among the table's columns of that tree.
    pub column: usize,
    /// How many rows after this one, in the table's own order.
    pub offset: isize,
}

impl Base {
    fn new(node: BaseNode) -> Self {
        Self(Rc::new(node))
    }
    fn is_literal_zero(&self) -> bool {
        matches!(*self.0, BaseNode::Zero)
    }
    fn is_literal_one(&self) -> bool {
        matches!(*self.0, BaseNode::One)
    }
}

impl Ext {
    fn new(node: ExtNode) -> Self {
        Self(Rc::new(node))
    }
    fn is_literal_zero(&self) -> bool {
        matches!(*self.0, ExtNode::Zero)
    }
    fn is_literal_one(&self) -> bool {
        matches!(*self.0, ExtNode::One)
    }
    /// The value of the base field this is, if it is one lifted.
    fn lifted(&self) -> Option<&Base> {
        match &*self.0 {
            ExtNode::Lifted(base) => Some(base),
            _ => None,
        }
    }
}

// What is left out below is exact: adding a literal zero, multiplying by a
// literal one or zero. A constant is never looked at, whatever its value: a
// structure must be the same for every value its constants take.

impl Zero for Base {
    fn zero() -> Self {
        Self::new(BaseNode::Zero)
    }
    fn is_zero(&self) -> bool {
        self.is_literal_zero()
    }
}

impl One for Base {
    fn one() -> Self {
        Self::new(BaseNode::One)
    }
}

impl From<BaseField> for Base {
    fn from(value: BaseField) -> Self {
        Self::new(BaseNode::Constant(value))
    }
}

impl Add for Base {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.is_literal_zero() {
            rhs
        } else if rhs.is_literal_zero() {
            self
        } else {
            Self::new(BaseNode::Add(self, rhs))
        }
    }
}

impl Sub for Base {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        if rhs.is_literal_zero() {
            self
        } else {
            Self::new(BaseNode::Sub(self, rhs))
        }
    }
}

impl Mul for Base {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if self.is_literal_zero() || rhs.is_literal_one() {
            self
        } else if rhs.is_literal_zero() || self.is_literal_one() {
            rhs
        } else {
            Self::new(BaseNode::Mul(self, rhs))
        }
    }
}

impl Neg for Base {
    type Output = Self;
    fn neg(self) -> Self {
        if self.is_literal_zero() {
            self
        } else {
            Self::new(BaseNode::Neg(self))
        }
    }
}

impl AddAssign for Base {
    fn add_assign(&mut self, rhs: Self) {
        *self = self.clone() + rhs;
    }
}

impl AddAssign<BaseField> for Base {
    fn add_assign(&mut self, rhs: BaseField) {
        *self = self.clone() + Self::from(rhs);
    }
}

impl MulAssign for Base {
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.clone() * rhs;
    }
}

impl Mul<BaseField> for Base {
    type Output = Self;
    fn mul(self, rhs: BaseField) -> Self {
        self * Self::from(rhs)
    }
}

impl Add<SecureField> for Base {
    type Output = Ext;
    fn add(self, rhs: SecureField) -> Ext {
        Ext::from(self) + Ext::from(rhs)
    }
}

impl Mul<SecureField> for Base {
    type Output = Ext;
    fn mul(self, rhs: SecureField) -> Ext {
        Ext::from(rhs) * self
    }
}

impl FieldExpOps for Base {
    fn inverse(&self) -> Self {
        // No table of this prover divides by a column. One that did would
        // need the kernels to invert, which they are not written to do.
        panic!("a constraint that inverts a value has no kernel")
    }
}

impl Zero for Ext {
    fn zero() -> Self {
        Self::new(ExtNode::Zero)
    }
    fn is_zero(&self) -> bool {
        self.is_literal_zero()
    }
}

impl One for Ext {
    fn one() -> Self {
        Self::new(ExtNode::One)
    }
}

impl From<SecureField> for Ext {
    fn from(value: SecureField) -> Self {
        Self::new(ExtNode::Constant(value))
    }
}

impl From<Base> for Ext {
    fn from(value: Base) -> Self {
        if value.is_literal_zero() {
            Self::zero()
        } else if value.is_literal_one() {
            Self::one()
        } else {
            Self::new(ExtNode::Lifted(value))
        }
    }
}

impl Add for Ext {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.is_literal_zero() {
            rhs
        } else if rhs.is_literal_zero() {
            self
        } else {
            Self::new(ExtNode::Add(self, rhs))
        }
    }
}

impl Sub for Ext {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        if rhs.is_literal_zero() {
            self
        } else {
            Self::new(ExtNode::Sub(self, rhs))
        }
    }
}

impl Mul for Ext {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if self.is_literal_zero() || rhs.is_literal_one() {
            return self;
        }
        if rhs.is_literal_zero() || self.is_literal_one() {
            return rhs;
        }
        // A product with a value of the base field is four products, where
        // one of two values of the extension field is sixteen.
        if let Some(base) = rhs.lifted() {
            return Self::new(ExtNode::Scaled(self, base.clone()));
        }
        if let Some(base) = self.lifted() {
            return Self::new(ExtNode::Scaled(rhs, base.clone()));
        }
        Self::new(ExtNode::Mul(self, rhs))
    }
}

impl Neg for Ext {
    type Output = Self;
    fn neg(self) -> Self {
        if self.is_literal_zero() {
            self
        } else {
            Self::new(ExtNode::Neg(self))
        }
    }
}

impl AddAssign for Ext {
    fn add_assign(&mut self, rhs: Self) {
        *self = self.clone() + rhs;
    }
}

impl Add<BaseField> for Ext {
    type Output = Self;
    fn add(self, rhs: BaseField) -> Self {
        self + Self::from(Base::from(rhs))
    }
}

impl Mul<BaseField> for Ext {
    type Output = Self;
    fn mul(self, rhs: BaseField) -> Self {
        self * Self::from(Base::from(rhs))
    }
}

impl Add<SecureField> for Ext {
    type Output = Self;
    fn add(self, rhs: SecureField) -> Self {
        self + Self::from(rhs)
    }
}

impl Sub<SecureField> for Ext {
    type Output = Self;
    fn sub(self, rhs: SecureField) -> Self {
        self - Self::from(rhs)
    }
}

impl Mul<SecureField> for Ext {
    type Output = Self;
    fn mul(self, rhs: SecureField) -> Self {
        self * Self::from(rhs)
    }
}

impl Add<Base> for Ext {
    type Output = Self;
    fn add(self, rhs: Base) -> Self {
        self + Self::from(rhs)
    }
}

impl Mul<Base> for Ext {
    type Output = Self;
    fn mul(self, rhs: Base) -> Self {
        self * Self::from(rhs)
    }
}

/// The row a table's code is run on, to have its constraints as symbols.
struct Recorder {
    /// How many columns of each tree have been read.
    columns: [usize; MAX_N_INTERACTIONS],
    constraints: Vec<Ext>,
    // The lookup argument, as the framework's `LogupAtRow` keeps it.
    fractions: Vec<Fraction<Ext, Ext>>,
    finalized: bool,
    /// The claimed sum over the number of rows: what each row's step of the
    /// running sum is shifted by.
    cumsum_shift: SecureField,
}

impl EvalAtRow for Recorder {
    type F = Base;
    type EF = Ext;

    fn next_interaction_mask<const N: usize>(
        &mut self,
        interaction: usize,
        offsets: [isize; N],
    ) -> [Base; N] {
        let column = self.columns[interaction];
        self.columns[interaction] += 1;
        offsets.map(|offset| {
            Base::new(BaseNode::Value(Mask {
                interaction,
                column,
                offset,
            }))
        })
    }

    fn add_constraint<G>(&mut self, constraint: G)
    where
        Ext: Mul<G, Output = Ext> + From<G>,
    {
        self.constraints.push(Ext::from(constraint));
    }

    fn combine_ef(values: [Base; SECURE_EXTENSION_DEGREE]) -> Ext {
        Ext::new(ExtNode::Combined(values))
    }

    fn write_logup_frac(&mut self, fraction: Fraction<Ext, Ext>) {
        if self.fractions.is_empty() {
            self.finalized = false;
        }
        self.fractions.push(fraction);
    }

    // As the framework's `logup_proxy!`, which its own evaluators use and
    // which is private to it: the same constraints, in the same order.
    #[allow(clippy::ptr_arg)]
    fn finalize_logup_batched(&mut self, batching: &Vec<usize>) {
        assert!(!self.finalized, "LogupAtRow was already finalized");
        assert_eq!(
            batching.len(),
            self.fractions.len(),
            "Batching must be of the same length as the number of entries"
        );
        let last_batch = *batching.iter().max().unwrap();
        let mut by_batch: Vec<Vec<Fraction<Ext, Ext>>> = vec![Vec::new(); last_batch + 1];
        for (&batch, fraction) in batching.iter().zip(&self.fractions) {
            by_batch[batch].push(fraction.clone());
        }
        assert!(
            by_batch.iter().all(|batch| !batch.is_empty()),
            "Batching must contain all consecutive batches"
        );

        let mut prev_col_cumsum = Ext::zero();
        for batch in &by_batch[..last_batch] {
            let cur_frac: Fraction<Ext, Ext> = batch.iter().cloned().sum();
            let [cur_cumsum] = self.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [0]);
            let diff = cur_cumsum.clone() - prev_col_cumsum.clone();
            prev_col_cumsum = cur_cumsum;
            self.add_constraint(diff * cur_frac.denominator - cur_frac.numerator);
        }

        let frac: Fraction<Ext, Ext> = by_batch[last_batch].iter().cloned().sum();
        let [prev_row_cumsum, cur_cumsum] =
            self.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
        let diff = cur_cumsum - prev_row_cumsum - prev_col_cumsum;
        let shifted_diff = diff + self.cumsum_shift;
        self.add_constraint(shifted_diff * frac.denominator - frac.numerator);
        self.finalized = true;
    }

    fn finalize_logup(&mut self) {
        let batches = (0..self.fractions.len()).collect();
        self.finalize_logup_batched(&batches)
    }

    fn finalize_logup_in_pairs(&mut self) {
        let batches = (0..self.fractions.len()).map(|n| n / 2).collect();
        self.finalize_logup_batched(&batches)
    }
}

/// One constraint of a table, recorded.
#[derive(Clone, Debug)]
pub struct Recorded {
    /// The structure's text: every operation, with a constant as the number
    /// of its place among the parameters and no value. JSON.
    pub structure: String,
    /// The structure's name: the BLAKE2s hash of its text, in hexadecimal.
    pub hash: String,
    /// The columns the constraint reads, in the order the structure numbers
    /// them.
    pub values: Vec<Mask>,
    /// The constants of the base field, in the structure's order.
    pub base: Vec<u32>,
    /// The constants of the extension field, in the structure's order.
    pub secure: Vec<[u32; SECURE_EXTENSION_DEGREE]>,
}

/// The constraints of `eval`, a table whose claimed sum is `claimed_sum`,
/// each on its own and in the table's order.
///
/// A structure is the same whatever the claimed sum and the challenges
/// inside `eval` are, as long as the table's code does not choose what to do
/// by a constant's value. A kernel is taken for a constraint only where the
/// structure recorded for the proof is the one the kernel was written from.
pub fn record<E: FrameworkEval>(eval: &E, claimed_sum: SecureField) -> Vec<Recorded> {
    let recorder = Recorder {
        columns: [0; MAX_N_INTERACTIONS],
        constraints: Vec::new(),
        fractions: Vec::new(),
        finalized: true,
        cumsum_shift: claimed_sum / BaseField::from_u32_unchecked(1 << eval.log_size()),
    };
    let recorder = eval.evaluate(recorder);
    assert!(recorder.finalized, "LogupAtRow was not finalized");
    // Each constraint is written from nothing: its values and its constants
    // are numbered as it meets them, so two constraints of one shape, in
    // one table or in two, have one structure and share a kernel.
    recorder
        .constraints
        .iter()
        .map(|constraint| Writer::default().write(constraint))
        .collect()
}

/// One step of writing a structure out: a node to visit, or one whose
/// operands have been written and whose own line is next.
enum Step<'a> {
    Base(&'a Base),
    Ext(&'a Ext),
    BaseDone(&'a Base),
    ExtDone(&'a Ext),
}

/// Writes the operations a constraint is made of, each once, in an order in
/// which an operation's operands come before it.
#[derive(Default)]
struct Writer {
    /// The line each node was written as, by where the node is in memory: a
    /// node that is used twice is one node, and is written once.
    base_lines: HashMap<*const BaseNode, usize>,
    ext_lines: HashMap<*const ExtNode, usize>,
    lines: Vec<String>,
    slots: HashMap<Mask, usize>,
    values: Vec<Mask>,
    base: Vec<u32>,
    secure: Vec<[u32; SECURE_EXTENSION_DEGREE]>,
}

impl Writer {
    fn write(mut self, constraint: &Ext) -> Recorded {
        // Without recursion: a sum of a table's every column is a chain as
        // deep as the table is wide.
        let mut stack: Vec<Step<'_>> = Vec::new();
        {
            stack.push(Step::Ext(constraint));
            while let Some(step) = stack.pop() {
                match step {
                    Step::Base(node) => {
                        if !self.base_lines.contains_key(&Rc::as_ptr(&node.0)) {
                            stack.push(Step::BaseDone(node));
                            match &*node.0 {
                                BaseNode::Add(a, b) | BaseNode::Sub(a, b) | BaseNode::Mul(a, b) => {
                                    stack.push(Step::Base(b));
                                    stack.push(Step::Base(a));
                                }
                                BaseNode::Neg(a) => stack.push(Step::Base(a)),
                                _ => {}
                            }
                        }
                    }
                    Step::Ext(node) => {
                        if !self.ext_lines.contains_key(&Rc::as_ptr(&node.0)) {
                            stack.push(Step::ExtDone(node));
                            match &*node.0 {
                                ExtNode::Add(a, b) | ExtNode::Sub(a, b) | ExtNode::Mul(a, b) => {
                                    stack.push(Step::Ext(b));
                                    stack.push(Step::Ext(a));
                                }
                                ExtNode::Scaled(a, b) => {
                                    stack.push(Step::Base(b));
                                    stack.push(Step::Ext(a));
                                }
                                ExtNode::Neg(a) => stack.push(Step::Ext(a)),
                                ExtNode::Lifted(a) => stack.push(Step::Base(a)),
                                ExtNode::Combined(parts) => {
                                    stack.extend(parts.iter().rev().map(Step::Base));
                                }
                                _ => {}
                            }
                        }
                    }
                    Step::BaseDone(node) => self.base_done(node),
                    Step::ExtDone(node) => self.ext_done(node),
                }
            }
        }
        let end = self.ext_lines[&Rc::as_ptr(&constraint.0)];

        let mut structure = String::new();
        write!(
            structure,
            "{{\"values\": {}, \"base\": {}, \"secure\": {}, \"constraint\": {end}, \"nodes\": [",
            self.values.len(),
            self.base.len(),
            self.secure.len(),
        )
        .unwrap();
        structure.push_str(&self.lines.join(", "));
        structure.push_str("]}");
        let hash = Blake2sHasher::hash(structure.as_bytes()).0.iter().fold(
            String::new(),
            |mut text, byte| {
                write!(text, "{byte:02x}").unwrap();
                text
            },
        );
        Recorded {
            structure,
            hash,
            values: self.values,
            base: self.base,
            secure: self.secure,
        }
    }

    fn base_line(&self, node: &Base) -> usize {
        self.base_lines[&Rc::as_ptr(&node.0)]
    }

    fn ext_line(&self, node: &Ext) -> usize {
        self.ext_lines[&Rc::as_ptr(&node.0)]
    }

    fn base_done(&mut self, node: &Base) {
        let key = Rc::as_ptr(&node.0);
        if self.base_lines.contains_key(&key) {
            return;
        }
        let line = match &*node.0 {
            BaseNode::Zero => "[\"zero\"]".to_string(),
            BaseNode::One => "[\"one\"]".to_string(),
            BaseNode::Value(mask) => {
                let next = self.values.len();
                let slot = *self.slots.entry(*mask).or_insert(next);
                if slot == next {
                    self.values.push(*mask);
                }
                format!("[\"value\", {slot}]")
            }
            BaseNode::Constant(value) => {
                self.base.push(value.0);
                format!("[\"base\", {}]", self.base.len() - 1)
            }
            BaseNode::Add(a, b) => {
                format!("[\"add\", {}, {}]", self.base_line(a), self.base_line(b))
            }
            BaseNode::Sub(a, b) => {
                format!("[\"sub\", {}, {}]", self.base_line(a), self.base_line(b))
            }
            BaseNode::Mul(a, b) => {
                format!("[\"mul\", {}, {}]", self.base_line(a), self.base_line(b))
            }
            BaseNode::Neg(a) => format!("[\"neg\", {}]", self.base_line(a)),
        };
        self.base_lines.insert(key, self.lines.len());
        self.lines.push(line);
    }

    fn ext_done(&mut self, node: &Ext) {
        let key = Rc::as_ptr(&node.0);
        if self.ext_lines.contains_key(&key) {
            return;
        }
        let line = match &*node.0 {
            ExtNode::Zero => "[\"secure_zero\"]".to_string(),
            ExtNode::One => "[\"secure_one\"]".to_string(),
            ExtNode::Constant(value) => {
                self.secure
                    .push(value.to_m31_array().map(|coordinate| coordinate.0));
                format!("[\"secure\", {}]", self.secure.len() - 1)
            }
            ExtNode::Lifted(a) => format!("[\"lifted\", {}]", self.base_line(a)),
            ExtNode::Combined(parts) => format!(
                "[\"combined\", {}, {}, {}, {}]",
                self.base_line(&parts[0]),
                self.base_line(&parts[1]),
                self.base_line(&parts[2]),
                self.base_line(&parts[3])
            ),
            ExtNode::Add(a, b) => {
                format!(
                    "[\"secure_add\", {}, {}]",
                    self.ext_line(a),
                    self.ext_line(b)
                )
            }
            ExtNode::Sub(a, b) => {
                format!(
                    "[\"secure_sub\", {}, {}]",
                    self.ext_line(a),
                    self.ext_line(b)
                )
            }
            ExtNode::Mul(a, b) => {
                format!(
                    "[\"secure_mul\", {}, {}]",
                    self.ext_line(a),
                    self.ext_line(b)
                )
            }
            ExtNode::Scaled(a, b) => {
                format!("[\"scaled\", {}, {}]", self.ext_line(a), self.base_line(b))
            }
            ExtNode::Neg(a) => format!("[\"secure_neg\", {}]", self.ext_line(a)),
        };
        self.ext_lines.insert(key, self.lines.len());
        self.lines.push(line);
    }
}

/// The format of a file of structures.
pub const STRUCTURES_FORMAT: &str = "tinystark-constraints/1";

/// The file a pack's constraint kernels are written from: each structure
/// among `recorded` once, as its text, in the order of their names. JSON.
pub fn structures_file(recorded: &[Recorded]) -> String {
    let mut by_name: Vec<(&str, &str)> = recorded
        .iter()
        .map(|one| (one.hash.as_str(), one.structure.as_str()))
        .collect();
    by_name.sort();
    by_name.dedup();
    let texts: Vec<String> = by_name
        .into_iter()
        .map(|(_, structure)| serde_json::to_string(structure).expect("a string"))
        .collect();
    format!(
        "{{\n \"format\": \"{STRUCTURES_FORMAT}\",\n \"structures\": [\n  {}\n ]\n}}\n",
        texts.join(",\n  ")
    )
}

#[cfg(test)]
pub(crate) mod tests {
    //! What is recorded, held to the constraint framework's own evaluation
    //! of the same table at a point: a structure worked through with the
    //! proof library's field types, on the values the framework's point
    //! evaluator is given.

    use stwo::core::air::accumulation::PointEvaluationAccumulator;
    use stwo::core::channel::{Blake2sChannel, Channel};
    use stwo::core::pcs::TreeVec;
    use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
    use stwo_constraint_framework::{
        InfoEvaluator, PointEvaluator, RelationEntry, ORIGINAL_TRACE_IDX, PREPROCESSED_TRACE_IDX,
    };

    use super::*;
    use crate::air::Bus;

    /// A recorded constraint at a row whose values are `values`, by the
    /// proof library's field arithmetic. Every value is of the extension
    /// field here, as at a point outside the domain.
    fn at(recorded: &Recorded, values: &[SecureField]) -> SecureField {
        let structure: serde_json::Value = serde_json::from_str(&recorded.structure).unwrap();
        let secure = |index: usize| {
            SecureField::from_m31_array(recorded.secure[index].map(BaseField::from_u32_unchecked))
        };
        let mut made: Vec<SecureField> = Vec::new();
        for node in structure["nodes"].as_array().unwrap() {
            let node = node.as_array().unwrap();
            let of: Vec<usize> = node[1..]
                .iter()
                .map(|index| index.as_u64().unwrap() as usize)
                .collect();
            let m = |index: usize| made[of[index]];
            // The coordinates of a value of the extension field, as values
            // of that field: `1`, `i`, `u` and `i u`.
            let unit = |c: usize| {
                let mut coordinates = [BaseField::from(0); SECURE_EXTENSION_DEGREE];
                coordinates[c] = BaseField::from(1);
                SecureField::from_m31_array(coordinates)
            };
            let value = match node[0].as_str().unwrap() {
                "zero" | "secure_zero" => SecureField::zero(),
                "one" | "secure_one" => SecureField::one(),
                "value" => values[of[0]],
                "base" => SecureField::from(BaseField::from_u32_unchecked(recorded.base[of[0]])),
                "secure" => secure(of[0]),
                "add" | "secure_add" => m(0) + m(1),
                "sub" | "secure_sub" => m(0) - m(1),
                "mul" | "secure_mul" | "scaled" => m(0) * m(1),
                "neg" | "secure_neg" => -m(0),
                "lifted" => m(0),
                "combined" => (0..SECURE_EXTENSION_DEGREE)
                    .map(|c| m(c) * unit(c))
                    .fold(SecureField::zero(), |sum, part| sum + part),
                other => panic!("a structure with the operation {other:?}"),
            };
            made.push(value);
        }
        made[structure["constraint"].as_u64().unwrap() as usize]
    }

    /// Holds what [`record`] gives for a table to the framework's own
    /// evaluation of the table at a point, with values drawn from `seed`.
    /// Returns how many constraints the table has.
    pub(crate) fn held_to_the_framework<E: FrameworkEval>(
        eval: &E,
        claimed_sum: SecureField,
        seed: u32,
    ) -> usize {
        let channel = &mut Blake2sChannel::default();
        channel.mix_u32s(&[seed]);
        // The values the table reads: one for each preprocessed column, and
        // one for each row of each other column.
        let info = eval.evaluate(InfoEvaluator::new(eval.log_size(), vec![], claimed_sum));
        let offsets = &info.mask_offsets;
        assert!(offsets.first().is_none_or(Vec::is_empty));
        let mut mask: Vec<Vec<Vec<SecureField>>> = offsets
            .iter()
            .map(|tree| {
                tree.iter()
                    .map(|column| channel.draw_secure_felts(column.len()))
                    .collect()
            })
            .collect();
        if mask.is_empty() {
            mask.push(Vec::new());
        }
        mask[PREPROCESSED_TRACE_IDX] = info
            .preprocessed_columns
            .iter()
            .map(|_| channel.draw_secure_felts(1))
            .collect();
        let coefficient = channel.draw_secure_felt();
        let inverse = channel.draw_secure_felt();

        let mut accumulator = PointEvaluationAccumulator::new(coefficient);
        let given = TreeVec(mask.iter().map(|tree| tree.iter().collect()).collect());
        eval.evaluate(PointEvaluator::new(
            given,
            &mut accumulator,
            inverse,
            eval.log_size(),
            claimed_sum,
        ));
        let want = accumulator.finalize();

        let recorded = record(eval, claimed_sum);
        assert_eq!(recorded.len(), info.n_constraints);
        let mut sum = SecureField::zero();
        for one in &recorded {
            let values: Vec<SecureField> = one
                .values
                .iter()
                .map(|read| {
                    let column = &mask[read.interaction][read.column];
                    if read.interaction == PREPROCESSED_TRACE_IDX {
                        assert_eq!(read.offset, 0);
                        return column[0];
                    }
                    let place = offsets[read.interaction][read.column]
                        .iter()
                        .position(|&offset| offset == read.offset)
                        .expect("a row the table reads");
                    column[place]
                })
                .collect();
            sum = sum * coefficient + at(one, &values) * inverse;
        }
        assert!(
            sum == want,
            "a table's recorded constraints are not the framework's"
        );
        recorded.len()
    }

    /// A table that uses every operation the row type has, on both fields,
    /// and each way of ending the lookup argument.
    pub(crate) struct EveryOperation {
        pub(crate) relation: Bus,
        /// How the lookup argument is ended: one entry to a batch, two, or
        /// batches of its own choosing.
        pub(crate) ending: u8,
    }

    impl FrameworkEval for EveryOperation {
        fn log_size(&self) -> u32 {
            6
        }

        fn max_constraint_log_degree_bound(&self) -> u32 {
            8
        }

        fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
            let two = BaseField::from(2);
            let k = SecureField::from_u32_unchecked(3, 5, 7, 11);
            let p = eval.get_preprocessed_column(PreProcessedColumnId { id: "p".into() });
            let a = eval.next_trace_mask();
            let [b, b_next] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [0, 1]);
            let c = eval.next_trace_mask();

            // The base field: every operator, and the literals.
            let mut x = a.clone() + b.clone();
            x += c.clone();
            x += two;
            let mut y = (x.clone() - b_next.clone()) * p.clone();
            y *= -a.clone();
            let y = eval.add_intermediate(y * two + E::F::zero() - E::F::one() * c.clone());
            eval.add_constraint(y.clone() * E::F::from(two) - x.clone());
            eval.add_constraint((E::F::one() + a.clone()) * (E::F::zero() - b.clone()));
            eval.add_constraint(-(E::F::zero()) + x.square() - y.clone());
            // A literal taken from a value, in each field.
            eval.add_constraint((a.clone() - E::F::one()) * b.clone());
            eval.add_constraint((E::EF::from(c.clone()) - E::EF::one()) * k);
            // Two negatives met, in a sum and in a product.
            eval.add_constraint((-a.clone() + (-b.clone())) * (-c.clone() * (-p.clone())));

            // The extension field, from the base field and on its own.
            let e = E::combine_ef([a.clone(), b.clone(), c.clone(), p.clone()]);
            let f = (a.clone() + k) * (b.clone() * k);
            let mut g = E::EF::from(c.clone()) + two;
            g += e.clone() * two + k;
            let h = (g.clone() - k) * k + x.clone();
            let h = eval.add_extension_intermediate(h * y.clone() - f.clone() * e.clone());
            eval.add_constraint(h.clone() - E::EF::one() * g.clone() + E::EF::zero());
            eval.add_constraint(
                -(h.clone() * E::EF::from(k)) + E::EF::one() - E::EF::from(x.clone()),
            );
            // The same in the extension field.
            eval.add_constraint((-e.clone() + (-f.clone())) * (-g.clone()) * (-e.clone()));
            eval.add_constraint(E::EF::from(E::F::one()) * e - E::EF::from(E::F::zero()) * f + -g);

            // The lookup argument: entries with a column, a constant and a
            // one for their multiplicities.
            let entries = [
                (E::EF::from(a.clone()), [b.clone(), c.clone()]),
                (-E::EF::one(), [x.clone(), y.clone()]),
                (E::EF::from(p.clone()) * k, [c.clone(), a.clone()]),
                (E::EF::one(), [b.clone(), x.clone()]),
                (h, [y, c]),
            ];
            for (multiplicity, values) in &entries {
                eval.add_to_relation(RelationEntry::new(
                    &self.relation,
                    multiplicity.clone(),
                    values,
                ));
            }
            match self.ending {
                0 => eval.finalize_logup(),
                1 => eval.finalize_logup_in_pairs(),
                _ => eval.finalize_logup_batched(&vec![0, 1, 1, 0, 2]),
            }
            eval
        }
    }

    /// The constraints of the table of every operation, with each way of
    /// ending the lookup argument: structures that between them have every
    /// operation a structure can, for the tests of the kernels.
    pub(crate) fn every_operation() -> Vec<Recorded> {
        (0..3)
            .flat_map(|ending| {
                let table = EveryOperation {
                    relation: Bus::dummy(),
                    ending,
                };
                record(&table, SecureField::zero())
            })
            .collect()
    }

    #[test]
    fn every_operation_is_recorded_as_the_framework_evaluates_it() {
        let channel = &mut Blake2sChannel::default();
        channel.mix_u32s(&[9]);
        for ending in 0..3 {
            let table = EveryOperation {
                relation: Bus::draw(channel),
                ending,
            };
            let sum = channel.draw_secure_felt();
            let constraints = held_to_the_framework(&table, sum, u32::from(ending));
            // Ten of its own, and one for each batch of the lookup's.
            assert_eq!(constraints, 10 + [5, 3, 3][usize::from(ending)]);
            // Its structures are the same with other challenges and another
            // sum, and its constants are not.
            let other = EveryOperation {
                relation: Bus::draw(channel),
                ending,
            };
            let (was, now) = (record(&table, sum), record(&other, SecureField::zero()));
            assert!(was.iter().zip(&now).all(|(was, now)| was.hash == now.hash));
            assert!(was
                .iter()
                .zip(&now)
                .any(|(was, now)| was.secure != now.secure));
        }
    }

    #[test]
    fn a_value_read_twice_is_one_value_and_a_constant_is_never_looked_at() {
        struct Twice(BaseField);
        impl FrameworkEval for Twice {
            fn log_size(&self) -> u32 {
                5
            }
            fn max_constraint_log_degree_bound(&self) -> u32 {
                6
            }
            fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
                let a = eval.next_trace_mask();
                // The same column twice, times a constant that is zero or
                // one in some tables.
                eval.add_constraint(a.clone() * a.clone() * self.0 + E::F::from(self.0));
                eval
            }
        }
        let recorded: Vec<Recorded> = [0, 1, 5]
            .into_iter()
            .map(|constant| {
                let table = Twice(BaseField::from(constant));
                held_to_the_framework(&table, SecureField::zero(), constant);
                record(&table, SecureField::zero()).pop().unwrap()
            })
            .collect();
        for one in &recorded {
            assert_eq!(one.values.len(), 1);
            assert_eq!(one.base.len(), 2);
            assert_eq!(one.hash, recorded[0].hash);
        }
        assert_eq!(recorded[2].base, [5, 5]);
    }
}
