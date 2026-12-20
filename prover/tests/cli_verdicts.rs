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

use stark_tinygrad_prover::chain::{ChainCommitment, ChainProof, Link};
use stark_tinygrad_prover::commitment::{Commitment, PARAMETERS_INSECURE_TEST};
use stark_tinygrad_prover::model::{
    identity_table, relu_table, LinearOp, MacWiring, Matmul, Model, ModelWitness, PublicIo,
};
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
    fn new(name: &str, matmul: Matmul) -> Self {
        let weight: Vec<i8> = (0..35).map(|i| ((i * 37) % 251) as u8 as i8).collect();
        let bias = vec![100, -200, 300, -400, 500];
        let op = LinearOp::dense("fc", 7, 5, 4, weight, bias, relu_table()).unwrap();
        let model = Model::single(op).with_matmul(matmul);
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = ModelWitness::honest(&model, &[5, -6, 7, -128, 127, 0, 33]);
        let traces = build_traces(&model, &witness).unwrap();
        let io = witness.public_io();
        let proof = prove(&model, commitment.config, &io, &traces).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "stark-tinygrad-cli-{}-{name}-{}",
            std::process::id(),
            matmul.name()
        ));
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
    let input: Vec<i8> = io.input.iter().map(|&v| v as i8).collect();
    let output: Vec<i8> = io.output.iter().map(|&v| v as i8).collect();
    npz_named(("x", &input), ("y", &output))
}

/// The same, with the arrays' names given.
fn npz_named(input: (&str, &[i8]), output: (&str, &[i8])) -> Vec<u8> {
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
    for (key, values) in [input, output] {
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
    for matmul in Matmul::ALL {
        let f = Fixture::new("honest", matmul);
        let (status, stdout) = f.verify(&f.proof);
        assert_eq!(status, Some(0), "{matmul:?}: {stdout}");
        assert!(stdout.starts_with("ACCEPTED"), "{matmul:?}: {stdout}");
        // The fixtures use the test parameters, and the verdict says what
        // such a proof is worth.
        assert!(stdout.contains("Anyone can forge"), "{matmul:?}: {stdout}");
        assert_eq!(f.commitment.tables.len(), 5);
        assert_eq!(f.io.output.len(), 5);
        // One claimed sum for each table, and nothing else beside the proof.
        assert_eq!(f.proof.claimed_sums.len(), 5);
    }
}

#[test]
fn a_proof_that_makes_the_library_panic_is_rejected_not_crashed_on() {
    for matmul in Matmul::ALL {
        let f = Fixture::new("panic", matmul);
        let mut proof = f.proof.clone();
        proof.stark_proof.0.decommitments.0.pop();
        let (status, stdout) = f.verify(&proof);
        // A crash would be status 101, or no status at all if the process aborted.
        assert_eq!(status, Some(1), "{matmul:?}: {stdout}");
        assert!(stdout.starts_with("REJECTED"), "{matmul:?}: {stdout}");
        assert!(stdout.contains("panicked"), "{matmul:?}: {stdout}");
    }
}

#[test]
fn structurally_altered_proofs_are_rejected() {
    type Edit = fn(&mut Proof);
    let edits: [(&str, Edit); 8] = [
        // The number of claimed sums is fixed by the commitment: one for
        // each table.
        ("claimed sum added", |p| {
            let extra = p.claimed_sums[0];
            p.claimed_sums.push(extra);
        }),
        ("claimed sums replaced by another list", |p| {
            p.claimed_sums = vec![p.claimed_sums[0]];
        }),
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
    for matmul in Matmul::ALL {
        let f = Fixture::new("altered", matmul);
        for (what, edit) in edits {
            let mut proof = f.proof.clone();
            edit(&mut proof);
            let (status, stdout) = f.verify(&proof);
            assert_eq!(status, Some(1), "{matmul:?}, {what}: {stdout}");
            assert!(
                stdout.starts_with("REJECTED"),
                "{matmul:?}, {what}: {stdout}"
            );
        }
    }
    // A checked layer's two tables are linked by their sums on the bus. One
    // of the two tables' claimed sums, altered: the bus no longer balances.
    let f = Fixture::new("sum", Matmul::Check);
    let mut proof = f.proof.clone();
    proof.claimed_sums[2] = proof.claimed_sums[1];
    let (status, stdout) = f.verify(&proof);
    assert_eq!(status, Some(1), "{stdout}");
    assert!(stdout.starts_with("REJECTED"), "{stdout}");
}

/// A model of two dense layers, `t0` to `t1` to `t2`, proved as a chain of
/// two segments of one layer each. Returns the directory holding the chain's
/// `commitment.json`, `io.npz` and `proof.bin`, and the first segment's own
/// `commitment.json`, `io.npz` and `proof.bin` beside them.
struct ChainFixture {
    dir: PathBuf,
    proof: ChainProof,
    first_proof: Proof,
}

impl ChainFixture {
    fn new(name: &str) -> Self {
        let layer = |k: usize, n_in: usize, n_out: usize, table: Vec<i8>| {
            let weight = (0..n_in * n_out)
                .map(|i| ((i * 37 + k * 11) % 251) as u8 as i8)
                .collect();
            let bias = (0..n_out).map(|i| 100 * i as i32 - 200).collect();
            let wiring = MacWiring::dense(n_in, n_out);
            LinearOp::new(
                &format!("op{k}"),
                &format!("t{k}"),
                &format!("t{}", k + 1),
                n_in,
                n_out,
                6,
                weight,
                bias,
                wiring,
                table,
            )
            .unwrap()
        };
        let mut input = vec![5, -6, 7, -128, 127, 0, 33, 9];
        let mut commitments = Vec::new();
        let mut links = Vec::new();
        let mut proofs = Vec::new();
        let mut first_proof = None;
        for (k, op) in [
            layer(0, 8, 6, relu_table()),
            layer(1, 6, 4, identity_table()),
        ]
        .into_iter()
        .enumerate()
        {
            let model = Model::single(op);
            let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
            let witness = ModelWitness::honest(&model, &input);
            let io = witness.public_io();
            let traces = build_traces(&model, &witness).unwrap();
            let proof = prove(&model, commitment.config, &io, &traces).unwrap();
            proofs.push(proof.to_bytes());
            if k == 0 {
                links.push(Link::of(&io.output, 8).unwrap());
                first_proof = Some(proof);
            }
            commitments.push(commitment);
            input = io.output.iter().map(|&v| v as i8).collect();
        }
        let dir = std::env::temp_dir().join(format!(
            "stark-tinygrad-cli-chain-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let x: Vec<i8> = vec![5, -6, 7, -128, 127, 0, 33, 9];
        let first = commitments[0].clone();
        let chain = ChainCommitment::new(commitments).unwrap();
        let proof = ChainProof { links, proofs };
        let write = |file: &str, bytes: &[u8]| std::fs::write(dir.join(file), bytes).unwrap();
        write(
            "commitment.json",
            serde_json::to_string(&chain).unwrap().as_bytes(),
        );
        write("io.npz", &npz_named(("t0", &x), ("t2", &input)));
        write(
            "first.json",
            serde_json::to_string(&first).unwrap().as_bytes(),
        );
        let Link::Public(boundary) = &proof.links[0] else {
            unreachable!("the boundary is int8")
        };
        write("first.npz", &npz_named(("t0", &x), ("t1", boundary)));
        let first_proof = first_proof.unwrap();
        Self {
            dir,
            proof,
            first_proof,
        }
    }

    fn verify(&self, commitment: &str, io: &str, proof: &[u8]) -> (Option<i32>, String) {
        let path = self.dir.join("proof.bin");
        std::fs::write(&path, proof).unwrap();
        run_verify(&self.dir.join(commitment), &self.dir.join(io), &path)
    }
}

impl Drop for ChainFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn a_chain_is_verified_by_the_same_command() {
    let f = ChainFixture::new("verify");
    let (status, stdout) = f.verify("commitment.json", "io.npz", &f.proof.to_bytes());
    assert_eq!(status, Some(0), "{stdout}");
    assert!(
        stdout
            .contains("The committed chain of 2 segments, on the given t0, produces the given t2."),
        "{stdout}"
    );
    assert!(stdout.contains("Anyone can forge"), "{stdout}");

    // A boundary changed: the segment that wrote it refuses it.
    let mut proof = f.proof.clone();
    let Link::Public(values) = &mut proof.links[0] else {
        unreachable!("the boundary is int8")
    };
    values[0] ^= 1;
    let (status, stdout) = f.verify("commitment.json", "io.npz", &proof.to_bytes());
    assert_eq!(status, Some(1), "{stdout}");
    assert!(stdout.starts_with("REJECTED: segment 0:"), "{stdout}");

    // A chain's commitment with a single model's proof, and the reverse.
    let (status, stdout) = f.verify("commitment.json", "io.npz", &f.first_proof.to_bytes());
    assert_eq!(status, Some(1), "{stdout}");
    assert!(stdout.starts_with("REJECTED: unreadable proof"), "{stdout}");
    let (status, stdout) = f.verify("first.json", "first.npz", &f.first_proof.to_bytes());
    assert_eq!(status, Some(0), "{stdout}");
    let (status, stdout) = f.verify("first.json", "first.npz", &f.proof.to_bytes());
    assert_eq!(status, Some(1), "{stdout}");
    assert!(stdout.starts_with("REJECTED: unreadable proof"), "{stdout}");

    // The public values are the chain's ends: the first segment's io.npz
    // names another output.
    let (status, stdout) = f.verify("commitment.json", "first.npz", &f.proof.to_bytes());
    assert_eq!(status, Some(1), "{stdout}");
    assert!(
        stdout.starts_with("REJECTED: unreadable public values"),
        "{stdout}"
    );
}

/// A proof file larger than the decoder looks at is refused before it is
/// read. The files are sparse, so they take no room.
#[test]
fn a_proof_file_too_large_is_refused_unread() {
    use stark_tinygrad_prover::chain::MAX_CHAIN_PROOF_BYTES;
    use stark_tinygrad_prover::verify::MAX_PROOF_BYTES;
    let f = ChainFixture::new("large");
    for (commitment, io, limit) in [
        ("commitment.json", "io.npz", MAX_CHAIN_PROOF_BYTES),
        ("first.json", "first.npz", MAX_PROOF_BYTES),
    ] {
        let path = f.dir.join("large.bin");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(limit as u64 + 1).unwrap();
        let (status, stdout) = run_verify(&f.dir.join(commitment), &f.dir.join(io), &path);
        assert_eq!(status, Some(1), "{stdout}");
        assert!(stdout.contains("more than"), "{stdout}");
        std::fs::remove_file(&path).unwrap();
    }
}
