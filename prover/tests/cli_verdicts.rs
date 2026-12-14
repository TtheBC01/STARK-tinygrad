//! The `verify` subcommand's exit status on proofs that can only be built
//! through the library: well-formed bytes whose contents are wrong in a
//! chosen way.
//!
//! The case that matters most is a proof that makes Stwo's verifier panic.
//! The binary must report it as "not accepted" (status 1), not crash. That
//! depends on the build unwinding on panic, which is why this runs the real
//! binary and not only the library.

use std::path::{Path, PathBuf};
use std::process::Command;

use stark_tinygrad_prover::commitment::{Commitment, PARAMETERS_INSECURE_TEST};
use stark_tinygrad_prover::model::{relu_table, LinearOp, LinearWitness, Model, PublicIo};
use stark_tinygrad_prover::prove::{build_traces, prove, setup};
use stark_tinygrad_prover::verify::Proof;

const BINARY: &str = env!("CARGO_BIN_EXE_stark-tinygrad-prover");

struct Fixture {
    dir: PathBuf,
    commitment: Commitment,
    io: PublicIo,
    proof: Proof,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let weight: Vec<i8> = (0..35).map(|i| ((i * 37) % 251) as u8 as i8).collect();
        let bias = vec![100, -200, 300, -400, 500];
        let op = LinearOp::dense("fc", 7, 5, 4, weight, bias, relu_table()).unwrap();
        let model = Model { op };
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = LinearWitness::honest(&model.op, &[5, -6, 7, -128, 127, 0, 33]);
        let traces = build_traces(&model.op, &witness).unwrap();
        let io = witness.public_io();
        let proof = prove(&model, commitment.config, &io, &traces).unwrap();

        let dir =
            std::env::temp_dir().join(format!("stark-tinygrad-cli-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("commitment.json"),
            serde_json::to_string(&commitment).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("io.npz"), npz(&io)).unwrap();
        Self {
            dir,
            commitment,
            io,
            proof,
        }
    }

    /// Runs `verify` on a proof and returns (exit status, stdout).
    fn verify(&self, proof: &Proof) -> (Option<i32>, String) {
        let path = self.dir.join("proof.bin");
        std::fs::write(&path, proof.to_bytes()).unwrap();
        run_verify(
            &self.dir.join("commitment.json"),
            &self.dir.join("io.npz"),
            &path,
        )
    }
}

/// An uncompressed `.npz` holding the public input `x` and output `y`, as
/// `numpy.savez` would write it.
fn npz(io: &PublicIo) -> Vec<u8> {
    use std::io::Write;
    fn npy(values: &[i8]) -> Vec<u8> {
        let mut header = format!(
            "{{'descr': '|i1', 'fortran_order': False, 'shape': ({},), }}",
            values.len()
        );
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        out.extend(values.iter().map(|&v| v as u8));
        out
    }
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (key, values) in [("x", &io.input), ("y", &io.output)] {
        writer.start_file(format!("{key}.npy"), options).unwrap();
        writer.write_all(&npy(values)).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn run_verify(commitment: &Path, io: &Path, proof: &Path) -> (Option<i32>, String) {
    let output = Command::new(BINARY)
        .arg("verify")
        .arg(commitment)
        .arg(io)
        .arg(proof)
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
    )
}

#[test]
fn an_honest_proof_is_accepted() {
    let f = Fixture::new("honest");
    let (status, stdout) = f.verify(&f.proof);
    assert_eq!(status, Some(0), "{stdout}");
    assert!(stdout.starts_with("ACCEPTED"), "{stdout}");
    assert_eq!(f.commitment.tables.len(), 5);
    assert_eq!(f.io.output.len(), 5);
}

#[test]
fn a_proof_that_makes_the_library_panic_is_rejected_not_crashed_on() {
    let f = Fixture::new("panic");
    let mut proof = f.proof.clone();
    proof.stark_proof.0.decommitments.0.pop();
    let (status, stdout) = f.verify(&proof);
    // A crash would be status 101, or no status at all if the process aborted.
    assert_eq!(status, Some(1), "{stdout}");
    assert!(stdout.starts_with("REJECTED"), "{stdout}");
    assert!(stdout.contains("panicked"), "{stdout}");
}

#[test]
fn structurally_altered_proofs_are_rejected() {
    let f = Fixture::new("altered");
    type Edit = fn(&mut Proof);
    let edits: [(&str, Edit); 6] = [
        ("commitment removed", |p| {
            p.stark_proof.0.commitments.0.pop();
        }),
        ("claimed sum removed", |p| {
            p.claimed_sums.pop();
        }),
        ("claimed sums swapped", |p| p.claimed_sums.reverse()),
        ("weaker parameters", |p| p.stark_proof.0.config.pow_bits = 0),
        ("proof of work changed", |p| {
            p.stark_proof.0.proof_of_work += 1
        }),
        ("field element out of range", |p| {
            p.stark_proof.0.queried_values[1][0][0].0 += (1 << 31) - 1
        }),
    ];
    for (what, edit) in edits {
        let mut proof = f.proof.clone();
        edit(&mut proof);
        let (status, stdout) = f.verify(&proof);
        assert_eq!(status, Some(1), "{what}: {stdout}");
        assert!(stdout.starts_with("REJECTED"), "{what}: {stdout}");
    }
}
