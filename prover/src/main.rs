//! Command-line prover. The three entry points are the whole interface
//! between the Python package and the proof system:
//!
//! ```text
//! stark-tinygrad-prover setup   <model dir>                         -> commitment.json
//! stark-tinygrad-prover prove   <model dir> <run dir>               -> proof.bin
//! stark-tinygrad-prover verify  <commitment.json> <io.npz> <proof.bin>  -> exit code 0 or 1
//! ```
//!
//! They are implemented from milestone 2. Until then every subcommand exits
//! with status 2, which is distinct from verify's "rejected" status 1 so that
//! nothing can mistake "not implemented" for a verdict.

use std::process::ExitCode;

const EXIT_USAGE: u8 = 2;

const USAGE: &str = "\
usage:
  stark-tinygrad-prover setup   <model dir>
  stark-tinygrad-prover prove   <model dir> <run dir>
  stark-tinygrad-prover verify  <commitment.json> <io.npz> <proof.bin>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("setup" | "prove" | "verify") => {
            eprintln!(
                "stark-tinygrad-prover: `{}` is not implemented until milestone 2",
                args[0]
            );
        }
        _ => eprintln!("{USAGE}"),
    }
    ExitCode::from(EXIT_USAGE)
}
