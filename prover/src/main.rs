//! Command-line prover. The three entry points are the whole interface
//! between the Python package and the proof system:
//!
//! ```text
//! stark-tinygrad-prover setup   <model dir> --params <name> [--matmul rows|check]
//!     writes <model dir>/commitment.json
//! stark-tinygrad-prover prove   <model dir> <run dir> [--allow-commitment-mismatch]
//!     reads <run dir>/witness.npz and <run dir>/io.npz, writes <run dir>/proof.bin
//! stark-tinygrad-prover verify  <commitment.json> <io.npz> <proof.bin>
//!     exit status 0: accepted.  1: not accepted.  2: usage error.
//! ```
//!
//! A model too large for one proof is a chain of segments (see
//! `docs/SEGMENTED_PROVING.md`). `verify` tells a chain by its commitment's
//! `schema_version`, 2, and then reads a chain proof.
//!
//! `verify` reads only the commitment, the public input and output, and the
//! proof. It never sees the weights or the witness.
//!
//! `verify` exits 1 for everything it does not accept, including a file it
//! cannot parse and a proof that makes the proof library panic. Status 2 is
//! only for a command line it does not understand, so that a caller can never
//! mistake a usage error for a verdict.

use std::path::Path;
use std::process::ExitCode;

use stark_tinygrad_prover::chain::{
    verify_chain, ChainCommitment, ChainProof, CHAIN_SCHEMA_VERSION, MAX_CHAIN_PROOF_BYTES,
};
use stark_tinygrad_prover::commitment::{Commitment, PublicTensor, PARAMETERS_INSECURE_TEST};
use stark_tinygrad_prover::model::PublicIo;
use stark_tinygrad_prover::verify::{verify, Proof, MAX_PROOF_BYTES};

const EXIT_OK: u8 = 0;
const EXIT_FAILED: u8 = 1;
const EXIT_USAGE: u8 = 2;

const USAGE: &str = "\
usage:
  stark-tinygrad-prover setup   <model dir> --params <name> [--matmul rows|check]
  stark-tinygrad-prover prove   <model dir> <run dir>... [--allow-commitment-mismatch]
  stark-tinygrad-prover verify  <commitment.json> <io.npz> <proof.bin>

proof parameters:
  insecure-test        for tests only; provides no meaningful security
  unreviewed-draft-1   a first draft of real parameters; not reviewed, and
                       no security level is claimed for it

prove writes proof.bin into each run directory, in the order given, and
stops at the first run it cannot prove. The model is prepared once for all.

how a dense layer's products are proved (default: check):
  check           the randomized matmul check
  rows            one row per scalar multiply
a convolution is always proved with the matmul check";

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(EXIT_USAGE)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("stark-tinygrad-prover: {message}");
    ExitCode::from(EXIT_FAILED)
}

/// Splits arguments into positionals and `--flags`. `--params` and
/// `--matmul` take a value.
struct Args {
    positional: Vec<String>,
    flags: Vec<String>,
    params: Option<String>,
    matmul: Option<String>,
}

fn parse_args(args: &[String]) -> Option<Args> {
    let mut parsed = Args {
        positional: vec![],
        flags: vec![],
        params: None,
        matmul: None,
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--params" {
            parsed.params = Some(iter.next()?.clone());
        } else if arg == "--matmul" {
            parsed.matmul = Some(iter.next()?.clone());
        } else if arg.starts_with("--") {
            parsed.flags.push(arg.clone());
        } else {
            parsed.positional.push(arg.clone());
        }
    }
    Some(parsed)
}

fn read_commitment(path: &Path) -> Result<Commitment, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// A commitment of either schema: a model's, or a chain's.
enum AnyCommitment {
    Model(Commitment),
    Chain(ChainCommitment),
}

impl AnyCommitment {
    fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let schema = value
            .get("schema_version")
            .and_then(serde_json::Value::as_u64);
        let read = |e: serde_json::Error| format!("{}: {e}", path.display());
        if schema == Some(CHAIN_SCHEMA_VERSION as u64) {
            serde_json::from_value(value).map(Self::Chain).map_err(read)
        } else {
            serde_json::from_value(value).map(Self::Model).map_err(read)
        }
    }

    fn validate(&self) -> Result<(), String> {
        match self {
            Self::Model(c) => c.validate(),
            Self::Chain(c) => c.validate(),
        }
    }

    fn ends(&self) -> (&PublicTensor, &PublicTensor) {
        match self {
            Self::Model(c) => (&c.public_input, &c.public_output),
            Self::Chain(c) => (c.public_input(), c.public_output()),
        }
    }

    fn parameters(&self) -> &str {
        match self {
            Self::Model(c) => &c.parameters,
            Self::Chain(c) => &c.parameters,
        }
    }
}

fn read_io(
    path: &Path,
    (input, output): (&PublicTensor, &PublicTensor),
) -> Result<PublicIo, String> {
    PublicIo::load(path, (&input.name, input.len), (&output.name, output.len))
        .map_err(|e| e.to_string())
}

/// A file's bytes, if it is no larger than `limit`. Its size is looked at
/// before it is read.
fn read_at_most(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > limit as u64 {
        return Err(format!(
            "{} is {size} bytes, more than {limit}",
            path.display()
        ));
    }
    std::fs::read(path).map_err(|e| e.to_string())
}

#[cfg(feature = "prover")]
fn cmd_setup(args: &Args) -> ExitCode {
    use stark_tinygrad_prover::model::{Matmul, Model};
    use stark_tinygrad_prover::prove::setup;

    let ([model_dir], Some(params), true) = (
        args.positional.as_slice(),
        &args.params,
        args.flags.is_empty(),
    ) else {
        return usage();
    };
    let matmul = match args.matmul.as_deref().map(Matmul::from_name) {
        None => Matmul::DEFAULT,
        Some(Some(matmul)) => matmul,
        Some(None) => return usage(),
    };
    let model_dir = Path::new(model_dir);
    let model = match Model::load(model_dir) {
        Ok(model) => model.with_matmul(matmul),
        Err(e) => return fail(e),
    };
    let commitment = match setup(&model, params) {
        Ok(commitment) => commitment,
        Err(e) => return fail(e),
    };
    let path = model_dir.join("commitment.json");
    let json = serde_json::to_string_pretty(&commitment).expect("a commitment serializes");
    if let Err(e) = std::fs::write(&path, json + "\n") {
        return fail(format!("{}: {e}", path.display()));
    }
    ExitCode::from(EXIT_OK)
}

#[cfg(feature = "prover")]
fn cmd_prove(args: &Args) -> ExitCode {
    use stark_tinygrad_prover::commitment::matmul_choices;
    use stark_tinygrad_prover::model::{Matmul, Model, ModelWitness};
    use stark_tinygrad_prover::prove::{build_traces, ModelProver};

    const MISMATCH_FLAG: &str = "--allow-commitment-mismatch";
    let allow_mismatch = match args.flags.as_slice() {
        [] => false,
        [flag] if flag == MISMATCH_FLAG => true,
        _ => return usage(),
    };
    let ([model_dir, run_dirs @ ..], None, None) =
        (args.positional.as_slice(), &args.params, &args.matmul)
    else {
        return usage();
    };
    if run_dirs.is_empty() {
        return usage();
    }
    let model_dir = Path::new(model_dir);

    let mut model = match Model::load(model_dir) {
        Ok(model) => model,
        Err(e) => return fail(e),
    };
    let commitment = match read_commitment(&model_dir.join("commitment.json")) {
        Ok(commitment) => commitment,
        Err(e) => return fail(format!("{e} (run setup first)")),
    };
    if let Err(e) = commitment.validate() {
        return fail(format!("commitment.json: {e}"));
    }
    // How each layer's products are proved was chosen at setup and is read
    // back from the commitment's table list.
    match matmul_choices(&commitment.tables) {
        Ok(choices) if choices.len() == model.ops.len() => {
            for (op, matmul) in model.ops.iter_mut().zip(choices) {
                match (op.as_linear_mut(), matmul) {
                    (Some(op), Some(matmul)) if op.conv.is_none() || matmul == Matmul::Check => {
                        op.matmul = matmul
                    }
                    (None, None) => {}
                    _ => return fail("commitment.json is for a model with other operations"),
                }
            }
        }
        Ok(_) => return fail("commitment.json is for a model with another number of layers"),
        Err(e) => return fail(format!("commitment.json: {e}")),
    }
    // The preprocessed columns are built and committed once, for the check
    // below and for every run.
    let prepared = match ModelProver::new(&model, commitment.config) {
        Ok(prepared) => prepared,
        Err(e) => return fail(e),
    };
    // An honest prover wants to know when its model files no longer match
    // the commitment. The flag exists so tests can produce exactly the proof
    // a dishonest prover would.
    if !allow_mismatch {
        match prepared.commitment(&commitment.parameters) {
            Ok(fresh) if fresh == commitment => {}
            Ok(_) => {
                return fail(
                    "the model files do not match commitment.json; run setup again \
                     (or pass --allow-commitment-mismatch to prove anyway)",
                )
            }
            Err(e) => return fail(e),
        }
    }
    for run_dir in run_dirs {
        let run_dir = Path::new(run_dir);
        // With several runs, a failure says which.
        let fail = |message: String| match run_dirs.len() {
            1 => fail(message),
            _ => fail(format!("{}: {message}", run_dir.display())),
        };
        let witness = match ModelWitness::load(run_dir, &model) {
            Ok(witness) => witness,
            Err(e) => return fail(e.to_string()),
        };
        // The statement is read from io.npz, separately from the witness. If
        // the two disagree the prover still runs; the proof will not verify.
        let io = match PublicIo::load(
            &run_dir.join("io.npz"),
            (model.input_name(), model.n_in()),
            (model.output_name(), model.n_out()),
        ) {
            Ok(io) => io,
            Err(e) => return fail(e.to_string()),
        };
        let traces = match build_traces(&model, &witness) {
            Ok(traces) => traces,
            Err(e) => return fail(e.to_string()),
        };
        let proof = match prepared.prove(&io, &traces) {
            Ok(proof) => proof,
            Err(e) => return fail(format!("the witness does not satisfy the constraints: {e}")),
        };
        let path = run_dir.join("proof.bin");
        if let Err(e) = std::fs::write(&path, proof.to_bytes()) {
            return fail(format!("{}: {e}", path.display()));
        }
    }
    ExitCode::from(EXIT_OK)
}

#[cfg(not(feature = "prover"))]
fn cmd_setup(_: &Args) -> ExitCode {
    fail("this binary was built without the prover")
}

#[cfg(not(feature = "prover"))]
fn cmd_prove(_: &Args) -> ExitCode {
    fail("this binary was built without the prover")
}

fn cmd_verify(args: &Args) -> ExitCode {
    let ([commitment_path, io_path, proof_path], None, None, true) = (
        args.positional.as_slice(),
        &args.params,
        &args.matmul,
        args.flags.is_empty(),
    ) else {
        return usage();
    };

    // From here on every failure is a verdict: not accepted.
    let reject = |why: String| {
        println!("REJECTED: {why}");
        ExitCode::from(EXIT_FAILED)
    };
    let commitment = match AnyCommitment::read(Path::new(commitment_path)) {
        Ok(commitment) => commitment,
        Err(e) => return reject(format!("unreadable commitment: {e}")),
    };
    // The public tensors' names and lengths come from the commitment, so it
    // has to be usable before io.npz can be read.
    if let Err(e) = commitment.validate() {
        return reject(format!("unusable commitment: {e}"));
    }
    let (input, output) = commitment.ends();
    let io = match read_io(Path::new(io_path), (input, output)) {
        Ok(io) => io,
        Err(e) => return reject(format!("unreadable public values: {e}")),
    };
    let proof_path = Path::new(proof_path);
    let verdict = match &commitment {
        AnyCommitment::Model(commitment) => {
            match read_at_most(proof_path, MAX_PROOF_BYTES)
                .and_then(|bytes| Proof::from_bytes(&bytes).map_err(|e| e.to_string()))
            {
                Ok(proof) => verify(commitment, &io, proof).map_err(|e| e.to_string()),
                Err(e) => return reject(format!("unreadable proof: {e}")),
            }
        }
        AnyCommitment::Chain(commitment) => {
            match read_at_most(proof_path, MAX_CHAIN_PROOF_BYTES)
                .and_then(|bytes| ChainProof::from_bytes(&bytes).map_err(|e| e.to_string()))
            {
                Ok(proof) => verify_chain(commitment, &io, &proof).map_err(|e| e.to_string()),
                Err(e) => return reject(format!("unreadable proof: {e}")),
            }
        }
    };
    match verdict {
        Ok(()) => {
            println!("ACCEPTED (parameters: {})", commitment.parameters());
            match &commitment {
                AnyCommitment::Model(_) => println!(
                    "The committed model, on the given {}, produces the given {}.",
                    input.name, output.name
                ),
                AnyCommitment::Chain(chain) => println!(
                    "The committed chain of {} segments, on the given {}, produces the given {}.",
                    chain.segments.len(),
                    input.name,
                    output.name
                ),
            }
            if commitment.parameters() == PARAMETERS_INSECURE_TEST {
                println!(
                    "WARNING: these parameters are for tests. Anyone can forge a proof that is \
                     accepted under them, so this one shows nothing."
                );
            }
            ExitCode::from(EXIT_OK)
        }
        Err(e) => reject(e),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((subcommand, rest)) = args.split_first() else {
        return usage();
    };
    let Some(parsed) = parse_args(rest) else {
        return usage();
    };
    match subcommand.as_str() {
        "setup" => cmd_setup(&parsed),
        "prove" => cmd_prove(&parsed),
        "verify" => cmd_verify(&parsed),
        _ => usage(),
    }
}
