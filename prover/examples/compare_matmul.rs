//! Proves the same layers both ways and prints what each costs.
//!
//! ```text
//! cargo run --release --example compare_matmul
//! ```
//!
//! "rows" is one table row per scalar multiply. "check" is the randomized
//! matmul check: one row per input element, with the weights in one
//! preprocessed column per output.
//!
//! The proof parameters are the insecure test set, so the proof sizes say
//! how the two compare and nothing about a real deployment. The times are
//! the best of a few runs on whatever machine this is.

use std::time::{Duration, Instant};

use stark_tinygrad_prover::air::size;
use stark_tinygrad_prover::commitment::PARAMETERS_INSECURE_TEST;
use stark_tinygrad_prover::model::{relu_table, LinearOp, MacWiring, Matmul, Model, ModelWitness};
use stark_tinygrad_prover::prove::{build_traces, prove, setup};
use stark_tinygrad_prover::verify::verify;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn int8(&mut self) -> i8 {
        (self.next() % 256) as u8 as i8
    }
}

/// A chain of dense layers with random weights and ReLU.
fn model(widths: &[usize], shifts: &[u32], rng: &mut Lcg) -> Model {
    let ops = widths
        .windows(2)
        .zip(shifts)
        .enumerate()
        .map(|(k, (pair, &shift))| {
            let (n_in, n_out) = (pair[0], pair[1]);
            LinearOp::new(
                &format!("op{k}"),
                &format!("t{k}"),
                &format!("t{}", k + 1),
                n_in,
                n_out,
                shift,
                (0..n_in * n_out).map(|_| rng.int8()).collect(),
                (0..n_out)
                    .map(|_| (rng.next() % 8193) as i32 - 4096)
                    .collect(),
                MacWiring::dense(n_in, n_out),
                relu_table(),
            )
            .expect("a layer within the accumulator bound")
        })
        .collect();
    Model::new(ops).expect("a chain")
}

fn best_of<T>(runs: usize, mut f: impl FnMut() -> T) -> (T, Duration) {
    let mut best: Option<(T, Duration)> = None;
    for _ in 0..runs {
        let start = Instant::now();
        let value = f();
        let elapsed = start.elapsed();
        if best.as_ref().is_none_or(|(_, b)| elapsed < *b) {
            best = Some((value, elapsed));
        }
    }
    best.expect("at least one run")
}

fn measure(name: &str, widths: &[usize], shifts: &[u32], runs: usize) {
    let mut rng = Lcg(widths.iter().sum::<usize>() as u64);
    let base = model(widths, shifts, &mut rng);
    let x: Vec<i8> = (0..widths[0]).map(|_| rng.int8()).collect();
    let multiplies: usize = widths.windows(2).map(|p| p[0] * p[1]).sum();
    println!(
        "\n{name}: {}, {multiplies} multiplies",
        widths
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" -> ")
    );
    println!(
        "  {:<6} {:>12} {:>10} {:>12} {:>9} {:>9} {:>9} {:>9} {:>10}",
        "", "preprocessed", "main", "interaction", "columns", "setup", "prove", "verify", "proof"
    );
    let mut outputs = Vec::new();
    for matmul in Matmul::ALL {
        let model = base.clone().with_matmul(matmul);
        let (commitment, setup_time) = best_of(runs, || {
            setup(&model, PARAMETERS_INSECURE_TEST).expect("setup")
        });
        let witness = ModelWitness::honest(&model, &x);
        let io = witness.public_io();
        let (proof, prove_time) = best_of(runs, || {
            let traces = build_traces(&model, &witness).expect("a witness of the right shape");
            prove(&model, commitment.config, &io, &traces).expect("an honest witness")
        });
        let bytes = proof.to_bytes().len();
        let (verdict, verify_time) =
            best_of(runs, || verify(&commitment, &io, proof.clone()).is_ok());
        assert!(verdict, "{name}, {matmul:?}: the proof was not accepted");
        let size = size(&commitment.tables);
        println!(
            "  {:<6} {:>12} {:>10} {:>12} {:>9} {:>7.1}ms {:>7.1}ms {:>7.2}ms {:>9}B",
            matmul.name(),
            size.cells[0],
            size.cells[1],
            size.cells[2],
            size.columns.iter().sum::<usize>(),
            setup_time.as_secs_f64() * 1e3,
            prove_time.as_secs_f64() * 1e3,
            verify_time.as_secs_f64() * 1e3,
            bytes,
        );
        outputs.push(io.output);
    }
    assert_eq!(outputs[0], outputs[1], "both ways prove the same statement");
}

fn main() {
    println!("cells are committed cells per tree; times are the best of a few runs");
    println!("proof parameters: {PARAMETERS_INSECURE_TEST} (not secure)");
    measure("one dense layer", &[784, 128], &[11], 5);
    measure("one square layer", &[1024, 1024], &[12], 3);
    measure("one wide layer", &[4096, 256], &[13], 3);
    measure("MNIST-scale MLP", &[784, 128, 64, 10], &[11, 10, 9], 5);
}
