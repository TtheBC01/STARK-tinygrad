//! Command-line prover. The three entry points are the whole interface
//! between the Python package and the proof system:
//!
//! ```text
//! stark-tinygrad-prover setup   <model dir> --params <name>
//!     writes <model dir>/commitment.json
//! stark-tinygrad-prover prove   <model dir> <run dir> [--allow-commitment-mismatch]
//!     writes <run dir>/proof.json
//! stark-tinygrad-prover verify  <commitment.json> <proof.json> --unsound-partial-statement
//!     exit status 0: accepted.  1: not accepted.  2: usage error.
//! ```
//!
//! `verify` exits 1 for every proof it does not accept, including one it
//! cannot parse and one that makes the proof library panic. Status 2 is only
//! for a command line it does not understand, so that a caller can never
//! mistake a usage error for a verdict.
//!
//! At milestone 2 a proof does not yet say anything about a public input and
//! output, so `verify` refuses to run unless the caller passes
//! `--unsound-partial-statement`. The flag goes away when milestone 3 binds
//! the public values.

use std::path::Path;
use std::process::ExitCode;

use stark_tinygrad_prover::commitment::{Commitment, UNBOUND_AT_M2};
use stark_tinygrad_prover::verify::{verify, Proof};

const EXIT_OK: u8 = 0;
const EXIT_FAILED: u8 = 1;
const EXIT_USAGE: u8 = 2;

const PARTIAL_FLAG: &str = "--unsound-partial-statement";
const MISMATCH_FLAG: &str = "--allow-commitment-mismatch";

const USAGE: &str = "\
usage:
  stark-tinygrad-prover setup   <model dir> --params <name>
  stark-tinygrad-prover prove   <model dir> <run dir> [--allow-commitment-mismatch]
  stark-tinygrad-prover verify  <commitment.json> <proof.json> --unsound-partial-statement

proof parameters:
  insecure-test   for tests only; provides no meaningful security";

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(EXIT_USAGE)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("stark-tinygrad-prover: {message}");
    ExitCode::from(EXIT_FAILED)
}

/// Splits arguments into positionals and `--flags`. `--params` takes a value.
struct Args {
    positional: Vec<String>,
    flags: Vec<String>,
    params: Option<String>,
}

fn parse_args(args: &[String]) -> Option<Args> {
    let mut parsed = Args {
        positional: vec![],
        flags: vec![],
        params: None,
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--params" {
            parsed.params = Some(iter.next()?.clone());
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

#[cfg(feature = "prover")]
fn cmd_setup(args: &Args) -> ExitCode {
    use stark_tinygrad_prover::model::Model;
    use stark_tinygrad_prover::prove::setup;

    let ([model_dir], Some(params), true) = (
        args.positional.as_slice(),
        &args.params,
        args.flags.is_empty(),
    ) else {
        return usage();
    };
    let model_dir = Path::new(model_dir);
    let model = match Model::load(model_dir) {
        Ok(model) => model,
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
    use stark_tinygrad_prover::model::{LinearWitness, Model};
    use stark_tinygrad_prover::prove::{build_traces, prove, setup};

    let allow_mismatch = match args.flags.as_slice() {
        [] => false,
        [flag] if flag == MISMATCH_FLAG => true,
        _ => return usage(),
    };
    let ([model_dir, run_dir], None) = (args.positional.as_slice(), &args.params) else {
        return usage();
    };
    let (model_dir, run_dir) = (Path::new(model_dir), Path::new(run_dir));

    let model = match Model::load(model_dir) {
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
    // An honest prover wants to know when its model files no longer match
    // the commitment. The flag exists so tests can produce exactly the proof
    // a dishonest prover would.
    if !allow_mismatch {
        match setup(&model, &commitment.parameters) {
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
    let witness = match LinearWitness::load(run_dir, &model.op) {
        Ok(witness) => witness,
        Err(e) => return fail(e),
    };
    let traces = match build_traces(&model.op, &witness) {
        Ok(traces) => traces,
        Err(e) => return fail(e),
    };
    let proof = match prove(&model, commitment.config, &traces) {
        Ok(proof) => proof,
        Err(e) => return fail(format!("the witness does not satisfy the constraints: {e}")),
    };
    let path = run_dir.join("proof.json");
    let json = serde_json::to_vec(&proof).expect("a proof serializes");
    if let Err(e) = std::fs::write(&path, json) {
        return fail(format!("{}: {e}", path.display()));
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
    let ([commitment_path, proof_path], None) = (args.positional.as_slice(), &args.params) else {
        return usage();
    };
    match args.flags.as_slice() {
        [flag] if flag == PARTIAL_FLAG => {}
        [] => {
            eprintln!(
                "stark-tinygrad-prover: verify needs {PARTIAL_FLAG}.\n\
                 A milestone 2 proof is not a statement about an inference. It does not establish:"
            );
            for gap in UNBOUND_AT_M2 {
                eprintln!("  - {gap}");
            }
            return ExitCode::from(EXIT_USAGE);
        }
        _ => return usage(),
    }

    // From here on every failure is a verdict: not accepted.
    let reject = |why: String| {
        println!("REJECTED: {why}");
        ExitCode::from(EXIT_FAILED)
    };
    let commitment = match read_commitment(Path::new(commitment_path)) {
        Ok(commitment) => commitment,
        Err(e) => return reject(format!("unreadable commitment: {e}")),
    };
    let proof: Proof = match std::fs::read(proof_path)
        .map_err(|e| e.to_string())
        .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|e| e.to_string()))
    {
        Ok(proof) => proof,
        Err(e) => return reject(format!("unreadable proof: {e}")),
    };
    match verify(&commitment, proof) {
        Ok(()) => {
            println!(
                "ACCEPTED (partial statement, milestone 2; parameters: {})",
                commitment.parameters
            );
            println!("The accumulate and rescale equations hold for the committed layer.");
            println!("This is not a statement about a public input or output.");
            ExitCode::from(EXIT_OK)
        }
        Err(e) => reject(e.to_string()),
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
