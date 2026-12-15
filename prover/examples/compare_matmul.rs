//! Proves the same layers both ways and prints what each costs.
//!
//! ```text
//! cargo run --release --example compare_matmul
//! ```
//!
//! "rows" is one table row per scalar multiply. "check" is the randomized
//! matmul check: the weights in preprocessed columns, and a group of rows
//! for each column of the weight matrix.
//!
//! A convolution has no table with a row per multiply, so a network with
//! convolutions is measured with the check only, beside what the same
//! multiplies would cost by rows.
//!
//! The proof parameters are the insecure test set, so the proof sizes say
//! how the two compare and nothing about a real deployment. The times are
//! the best of a few runs on whatever machine this is.

use std::time::{Duration, Instant};

use stark_tinygrad_prover::air::size;
use stark_tinygrad_prover::commitment::PARAMETERS_INSECURE_TEST;
use stark_tinygrad_prover::model::{
    identity_table, relu_table, AddOp, ConvShape, LinearOp, MacWiring, Matmul, Model, ModelWitness,
    Op,
};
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

#[allow(clippy::too_many_arguments)]
fn random_conv(
    rng: &mut Lcg,
    name: &str,
    tensors: (&str, &str),
    channels: (usize, usize),
    hw: usize,
    stride: usize,
    shift: u32,
    table: Vec<i8>,
) -> LinearOp {
    let shape = ConvShape {
        c_in: channels.0,
        h: hw,
        w: hw,
        c_out: channels.1,
        kernel: [3, 3],
        stride: [stride, stride],
        padding: [1, 1],
    };
    LinearOp::conv(
        name,
        tensors.0,
        tensors.1,
        shape,
        shift,
        (0..shape.c_out * shape.groups())
            .map(|_| rng.int8())
            .collect(),
        (0..shape.c_out)
            .map(|_| (rng.next() % 4097) as i32 - 2048)
            .collect(),
        table,
    )
    .expect("a convolution within the accumulator bound")
}

/// A network of the shape of `examples/residual_cnn.py`, on a `size` by
/// `size` image with `width` channels: a convolution, a residual block, a
/// strided convolution and a dense layer.
fn measure_cnn(size: usize, width: usize, runs: usize) {
    let mut rng = Lcg((size * 1000 + width) as u64);
    let half = size / 2;
    let flat = 2 * width * half * half;
    let mut fc = LinearOp::new(
        "op4",
        "t4",
        "t5",
        flat,
        10,
        12,
        (0..flat * 10).map(|_| rng.int8()).collect(),
        (0..10).map(|_| (rng.next() % 4097) as i32 - 2048).collect(),
        MacWiring::dense(flat, 10),
        identity_table(),
    )
    .expect("a dense layer within the accumulator bound");
    fc.matmul = Matmul::Check;
    let stem = random_conv(
        &mut rng,
        "op0",
        ("t0", "t1"),
        (1, width),
        size,
        1,
        8,
        relu_table(),
    );
    let block = random_conv(
        &mut rng,
        "op1",
        ("t1", "t2"),
        (width, width),
        size,
        1,
        11,
        identity_table(),
    );
    let add =
        AddOp::new("op2", "t2", "t1", "t3", width * size * size, relu_table()).expect("an add");
    let down = random_conv(
        &mut rng,
        "op3",
        ("t3", "t4"),
        (width, 2 * width),
        size,
        2,
        11,
        relu_table(),
    );
    let multiplies: usize = [&stem, &block, &down, &fc]
        .iter()
        .map(|op| op.c_out * op.window() * op.positions)
        .sum();
    let ops: Vec<Op> = vec![
        stem.into(),
        block.into(),
        add.into(),
        down.into(),
        fc.into(),
    ];
    let model = Model::new(ops).expect("a model");
    let x: Vec<i8> = (0..size * size).map(|_| rng.int8()).collect();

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
    let (verdict, verify_time) = best_of(runs, || verify(&commitment, &io, proof.clone()).is_ok());
    assert!(verdict, "the proof was not accepted");
    let size_of = stark_tinygrad_prover::air::size(&commitment.tables);
    println!("\nresidual CNN: 1x{size}x{size} image, {width} channels, {multiplies} multiplies");
    println!(
        "  {:<6} {:>12} {:>10} {:>12} {:>9} {:>9} {:>9} {:>9} {:>10}",
        "", "preprocessed", "main", "interaction", "columns", "setup", "prove", "verify", "proof"
    );
    println!(
        "  {:<6} {:>12} {:>10} {:>12} {:>9} {:>7.1}ms {:>7.1}ms {:>7.2}ms {:>9}B",
        "check",
        size_of.cells[0],
        size_of.cells[1],
        size_of.cells[2],
        size_of.columns.iter().sum::<usize>(),
        setup_time.as_secs_f64() * 1e3,
        prove_time.as_secs_f64() * 1e3,
        verify_time.as_secs_f64() * 1e3,
        bytes,
    );
    // A row per multiply is 7 preprocessed, 2 main and 4 interaction cells.
    println!(
        "  {:<6} {:>12} {:>10} {:>12}   (the multiply tables alone, if they existed)",
        "rows",
        7 * multiplies.next_power_of_two(),
        2 * multiplies.next_power_of_two(),
        4 * multiplies.next_power_of_two(),
    );
}

fn main() {
    println!("cells are committed cells per tree; times are the best of a few runs");
    println!("proof parameters: {PARAMETERS_INSECURE_TEST} (not secure)");
    measure("one dense layer", &[784, 128], &[11], 5);
    measure("one square layer", &[1024, 1024], &[12], 3);
    measure("one wide layer", &[4096, 256], &[13], 3);
    measure("MNIST-scale MLP", &[784, 128, 64, 10], &[11, 10, 9], 5);
    measure_cnn(16, 8, 5);
    measure_cnn(32, 16, 3);
}
