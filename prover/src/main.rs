//! Command-line prover. The three entry points are the whole interface
//! between the Python package and the proof system:
//!
//! ```text
//! tinystark-prover setup   <model dir> --params <name> [--matmul rows|check]
//!     writes <model dir>/commitment.json
//! tinystark-prover prove   <model dir> <run dir> [--allow-commitment-mismatch]
//!     reads <run dir>/witness.npz and <run dir>/io.npz, writes <run dir>/proof.bin
//! tinystark-prover verify  <commitment.json> <io.npz> <proof.bin>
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
#[cfg(feature = "prover")]
use std::path::PathBuf;
use std::process::ExitCode;

#[cfg(feature = "prover")]
use tinystark_prover::chain::Link;
use tinystark_prover::chain::{
    verify_chain, ChainCommitment, ChainProof, CHAIN_SCHEMA_VERSION, MAX_CHAIN_PROOF_BYTES,
};
use tinystark_prover::commitment::{Commitment, PublicTensor, PARAMETERS_INSECURE_TEST};
use tinystark_prover::model::PublicIo;
use tinystark_prover::verify::{verify, Proof, MAX_PROOF_BYTES};

const EXIT_OK: u8 = 0;
const EXIT_FAILED: u8 = 1;
const EXIT_USAGE: u8 = 2;

const USAGE: &str = "\
usage:
  tinystark-prover setup   <model dir> --params <name> [--matmul rows|check]
  tinystark-prover prove   <model dir> <run dir>... [--allow-commitment-mismatch]
  tinystark-prover verify  <commitment.json> <io.npz> <proof.bin>
  tinystark-prover symbols <model dir> [--matmul rows|check]

proof parameters:
  insecure-test        for tests only; provides no meaningful security
  unreviewed-draft-1   a first draft of real parameters; not reviewed, and
                       no security level is claimed for it

prove writes proof.bin into each run directory, in the order given, and
stops at the first run it cannot prove. The model is prepared once for all.

symbols prints the structures of the model's constraints, which the tinygrad
backend's constraint kernels are written from. It is there in a prover built
with that backend.

a model directory holding segments/000, segments/001, ... in place of a
model.json is a chain, each segment a model directory of its own. setup
writes each segment's commitment.json and then the chain's. prove takes
the segments in turn, proves each segment of every run in
<run dir>/segments/NNN, skipping one whose proof.bin is already accepted,
and then writes each run's chain proof. verify tells a chain by its
commitment.

how a dense layer's products are proved (default: check):
  check           the randomized matmul check
  rows            one row per scalar multiply
a convolution is always proved with the matmul check";

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(EXIT_USAGE)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("tinystark-prover: {message}");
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

/// A commitment of either schema: a model's, or a chain's.
enum AnyCommitment {
    Model(Box<Commitment>),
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
            serde_json::from_value(value)
                .map(|c| Self::Model(Box::new(c)))
                .map_err(read)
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
    // The output is ids where the commitment says the model ends in an
    // argmax.
    PublicIo::load_ids(
        path,
        (&input.name, input.len, input.vocab, input.bits),
        (&output.name, output.len, output.bits),
        input.tokens,
        output.vocab,
    )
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

/// The directory name of segment `index` of a chain.
#[cfg(feature = "prover")]
fn segment_name(index: usize) -> String {
    format!("{index:03}")
}

/// A chain's segment directories, in order, or `None` for a single model.
/// A chain's model directory holds `segments/000`, `segments/001` and so on,
/// one after another and nothing else, and no `model.json` of its own.
#[cfg(feature = "prover")]
fn segment_dirs(model_dir: &Path) -> Result<Option<Vec<PathBuf>>, String> {
    let root = model_dir.join("segments");
    if !root.is_dir() {
        return Ok(None);
    }
    if model_dir.join("model.json").exists() {
        return Err(format!(
            "{} holds both a model.json and segments",
            model_dir.display()
        ));
    }
    let mut dirs = Vec::new();
    while root.join(segment_name(dirs.len())).is_dir() {
        dirs.push(root.join(segment_name(dirs.len())));
    }
    let entries = std::fs::read_dir(&root)
        .map_err(|e| format!("{}: {e}", root.display()))?
        .count();
    if entries != dirs.len() {
        return Err(format!(
            "{} holds something other than segments numbered from 000, one after another",
            root.display()
        ));
    }
    if dirs.len() < 2 {
        return Err(format!("{} holds fewer than two segments", root.display()));
    }
    Ok(Some(dirs))
}

/// Sets up the model in `model_dir` and writes its `commitment.json`. A
/// whole model reads and writes int8, or reads token ids; a segment of a
/// chain may begin or end at a wide tensor.
#[cfg(feature = "prover")]
fn setup_model(
    model_dir: &Path,
    params: &str,
    matmul: tinystark_prover::model::Matmul,
    segment: bool,
) -> Result<Commitment, String> {
    use tinystark_prover::model::{Model, INT8_BITS};
    use tinystark_prover::prove::setup;

    let model = Model::load(model_dir)
        .map_err(|e| e.to_string())?
        .with_matmul(matmul);
    if !segment {
        for (what, name, bits) in [
            ("input", model.input_name(), model.input_bits()),
            ("output", model.output_name(), model.output_bits()),
        ] {
            if bits != INT8_BITS {
                return Err(format!(
                    "a model's {what} is int8, and {name:?} is {bits} bits wide; a segment of \
                     a chain may begin or end at a wide tensor"
                ));
            }
        }
    }
    let commitment = setup(&model, params)?;
    write_json(&model_dir.join("commitment.json"), &commitment)?;
    Ok(commitment)
}

#[cfg(feature = "prover")]
fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<(), String> {
    let json = serde_json::to_string_pretty(value).expect("a commitment serializes");
    std::fs::write(path, json + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(feature = "prover")]
fn cmd_setup(args: &Args) -> ExitCode {
    use tinystark_prover::air::size;
    use tinystark_prover::model::Matmul;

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
    let dirs = match segment_dirs(model_dir) {
        Ok(Some(dirs)) => dirs,
        Ok(None) => {
            return match setup_model(model_dir, params, matmul, false) {
                Ok(_) => ExitCode::from(EXIT_OK),
                Err(e) => fail(e),
            }
        }
        Err(e) => return fail(e),
    };
    // One segment at a time: each is set up, written and let go.
    let mut commitments = Vec::with_capacity(dirs.len());
    for (index, dir) in dirs.iter().enumerate() {
        match setup_model(dir, params, matmul, true) {
            Ok(commitment) => {
                let cells: u64 = size(&commitment.tables).cells.iter().sum();
                println!(
                    "segment {}: {} operations, {cells} committed cells",
                    segment_name(index),
                    commitment.info.len()
                );
                commitments.push(commitment);
            }
            Err(e) => return fail(format!("segment {}: {e}", segment_name(index))),
        }
    }
    let chain = match ChainCommitment::new(commitments) {
        Ok(chain) => chain,
        Err(e) => return fail(format!("the segments do not form a chain: {e}")),
    };
    match write_json(&model_dir.join("commitment.json"), &chain) {
        Ok(()) => ExitCode::from(EXIT_OK),
        Err(e) => fail(e),
    }
}

/// Proves the model in `model_dir` on each run directory, against its
/// commitment. With `resume`, a run whose `proof.bin` is already accepted
/// for its `io.npz` is not proved again.
#[cfg(feature = "prover")]
fn prove_model(
    model_dir: &Path,
    commitment: &Commitment,
    run_dirs: &[PathBuf],
    allow_mismatch: bool,
    resume: bool,
) -> Result<(), String> {
    use tinystark_prover::commitment::matmul_choices;
    use tinystark_prover::model::{Matmul, Model, ModelWitness};
    use tinystark_prover::prove::{build_traces, ModelProver};

    let mut model = Model::load(model_dir).map_err(|e| e.to_string())?;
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
                    _ => return Err("commitment.json is for a model with other operations".into()),
                }
            }
        }
        Ok(_) => return Err("commitment.json is for a model with another number of layers".into()),
        Err(e) => return Err(format!("commitment.json: {e}")),
    }
    // The preprocessed columns are built and committed once, for the check
    // below and for every run.
    let prepared = ModelProver::new(&model, commitment.config)?;
    // An honest prover wants to know when its model files no longer match
    // the commitment. The flag exists so tests can produce exactly the proof
    // a dishonest prover would.
    if !allow_mismatch && prepared.commitment(&commitment.parameters)? != *commitment {
        return Err(
            "the model files do not match commitment.json; run setup again \
                    (or pass --allow-commitment-mismatch to prove anyway)"
                .into(),
        );
    }
    for run_dir in run_dirs {
        // With several runs, a failure says which.
        let fail = |message: String| match run_dirs.len() {
            1 => message,
            _ => format!("{}: {message}", run_dir.display()),
        };
        // The statement is read from io.npz, separately from the witness. If
        // the two disagree the prover still runs; the proof will not verify.
        let io = PublicIo::load_as(
            &run_dir.join("io.npz"),
            (model.input_name(), model.n_in()),
            (model.output_name(), model.n_out()),
            model.widths(),
        )
        .map_err(|e| fail(e.to_string()))?;
        let path = run_dir.join("proof.bin");
        if resume {
            let done = std::fs::read(&path)
                .ok()
                .and_then(|bytes| Proof::from_bytes(&bytes).ok())
                .is_some_and(|proof| verify(commitment, &io, proof).is_ok());
            if done {
                continue;
            }
        }
        let mut witness = ModelWitness::load(run_dir, &model).map_err(|e| fail(e.to_string()))?;
        // A part of a padded model is given the text's length with its
        // statement.
        witness.length = io.length;
        let traces = build_traces(&model, &witness).map_err(|e| fail(e.to_string()))?;
        drop(witness);
        let proof = prepared
            .prove(&io, &traces)
            .map_err(|e| fail(format!("the witness does not satisfy the constraints: {e}")))?;
        std::fs::write(&path, proof.to_bytes())
            .map_err(|e| fail(format!("{}: {e}", path.display())))?;
    }
    Ok(())
}

/// A run's chain proof, from its segments' `io.npz` and `proof.bin`. Each
/// segment's input must be the previous one's output.
#[cfg(feature = "prover")]
fn chain_proof(chain: &ChainCommitment, run_dir: &Path) -> Result<ChainProof, String> {
    let n = chain.segments.len();
    let mut links = Vec::with_capacity(n - 1);
    let mut proofs = Vec::with_capacity(n);
    let mut previous: Option<Vec<i32>> = None;
    for (index, segment) in chain.segments.iter().enumerate() {
        let dir = run_dir.join("segments").join(segment_name(index));
        let (input, output) = (&segment.public_input, &segment.public_output);
        let io = PublicIo::load_as(
            &dir.join("io.npz"),
            (&input.name, input.len),
            (&output.name, output.len),
            segment.widths(),
        )
        .map_err(|e| e.to_string())?;
        if previous.is_some_and(|previous| previous != io.input) {
            return Err(format!(
                "segment {}'s input is not segment {}'s output",
                segment_name(index),
                segment_name(index - 1)
            ));
        }
        let path = dir.join("proof.bin");
        proofs.push(std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?);
        if index < n - 1 {
            // io.npz was read inside the boundary's width.
            links.push(Link::of(&io.output, output.bits).expect("read inside its width"));
        }
        previous = Some(io.output);
    }
    Ok(ChainProof { links, proofs })
}

#[cfg(feature = "prover")]
fn cmd_prove(args: &Args) -> ExitCode {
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
    let run_dirs: Vec<PathBuf> = run_dirs.iter().map(PathBuf::from).collect();

    let commitment = match AnyCommitment::read(&model_dir.join("commitment.json")) {
        Ok(commitment) => commitment,
        Err(e) => return fail(format!("{e} (run setup first)")),
    };
    if let Err(e) = commitment.validate() {
        return fail(format!("commitment.json: {e}"));
    }
    let dirs = segment_dirs(model_dir);
    let chain = match (commitment, dirs) {
        (_, Err(e)) => return fail(e),
        (AnyCommitment::Model(commitment), Ok(None)) => {
            return match prove_model(model_dir, &commitment, &run_dirs, allow_mismatch, false) {
                Ok(()) => ExitCode::from(EXIT_OK),
                Err(e) => fail(e),
            }
        }
        (AnyCommitment::Chain(chain), Ok(Some(dirs))) if dirs.len() == chain.segments.len() => {
            (chain, dirs)
        }
        (AnyCommitment::Chain(chain), Ok(Some(dirs))) => {
            return fail(format!(
                "commitment.json is a chain of {} segments, and the model directory holds {}",
                chain.segments.len(),
                dirs.len()
            ))
        }
        (AnyCommitment::Chain(_), Ok(None)) => {
            return fail("commitment.json is a chain's, and the model directory holds no segments")
        }
        (AnyCommitment::Model(_), Ok(Some(_))) => {
            return fail(
                "the model directory holds segments, and commitment.json is a single model's",
            )
        }
    };
    let (chain, dirs) = chain;
    // Segment by segment, each prepared once for every run and let go.
    let n = chain.segments.len();
    for (index, (dir, segment)) in dirs.iter().zip(&chain.segments).enumerate() {
        let runs: Vec<PathBuf> = run_dirs
            .iter()
            .map(|run| run.join("segments").join(segment_name(index)))
            .collect();
        if let Err(e) = prove_model(dir, segment, &runs, allow_mismatch, true) {
            return fail(format!("segment {}: {e}", segment_name(index)));
        }
        println!("segment {} of {n} proved", segment_name(index));
    }
    for run_dir in &run_dirs {
        let written = chain_proof(&chain, run_dir).and_then(|proof| {
            let path = run_dir.join("proof.bin");
            std::fs::write(&path, proof.to_bytes()).map_err(|e| format!("{}: {e}", path.display()))
        });
        if let Err(e) = written {
            return fail(format!("{}: {e}", run_dir.display()));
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

/// Prints the structures of the constraints of the model in a directory, or
/// of every segment of the chain in it: the file a kernel pack's constraint
/// kernels are written from. A model's tables, and so its constraints,
/// depend on how its layers' products are proved.
#[cfg(feature = "tinygrad-backend")]
fn cmd_symbols(args: &Args) -> ExitCode {
    use tinystark_prover::air::model_symbols;
    use tinystark_prover::model::{Matmul, Model};
    use tinystark_prover::prove::table_specs;
    use tinystark_prover::symbols::structures_file;

    let ([model_dir], None, true) = (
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
    let dirs = match segment_dirs(model_dir) {
        Ok(Some(dirs)) => dirs,
        Ok(None) => vec![model_dir.to_path_buf()],
        Err(e) => return fail(e),
    };
    let mut recorded = Vec::new();
    for dir in &dirs {
        let model = match Model::load(dir) {
            Ok(model) => model.with_matmul(matmul),
            Err(e) => return fail(format!("{}: {e}", dir.display())),
        };
        recorded.extend(model_symbols(&table_specs(&model)));
    }
    print!("{}", structures_file(&recorded));
    ExitCode::from(EXIT_OK)
}

#[cfg(not(feature = "tinygrad-backend"))]
fn cmd_symbols(_: &Args) -> ExitCode {
    fail(
        "this prover was built without the tinygrad backend (the Cargo feature \
         tinygrad-backend), whose constraint kernels the symbols are for",
    )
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
        "symbols" => cmd_symbols(&parsed),
        _ => usage(),
    }
}
