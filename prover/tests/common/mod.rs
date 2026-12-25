//! What the tests of the tinygrad backend's kernels share: the pack kept in
//! the repository, and copies of it with something changed.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use stwo::core::fields::m31::P;
use stwo::core::vcs::blake2_hash::Blake2sHasher;
use tinystark_prover::kernels::KernelPack;

pub fn repository_pack() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/kernels")
}

/// Where libraries are built: cargo's own directory for tests' files, which
/// is this build's and is kept between runs.
pub fn build_dir() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("kernels-build")
}

pub fn pack() -> KernelPack {
    KernelPack::open(&repository_pack(), &build_dir()).unwrap()
}

pub struct Lcg(pub u64);

impl Lcg {
    pub fn element(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32) % P
    }

    pub fn column(&mut self, len: usize) -> Vec<u32> {
        (0..len).map(|_| self.element()).collect()
    }
}

/// A copy of the repository's pack with its manifest and source changed.
/// `rehash` says whether the manifest's hash is made the changed source's.
pub fn changed_pack(
    name: &str,
    manifest: impl FnOnce(String) -> String,
    source: impl FnOnce(String) -> String,
    rehash: bool,
) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kernels-changed")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let read = |file: &str| std::fs::read_to_string(repository_pack().join(file)).unwrap();
    let old_source = read("kernels.c");
    let new_source = source(old_source.clone());
    let hash = |text: &str| -> String {
        Blake2sHasher::hash(text.as_bytes())
            .0
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    let mut new_manifest = read("kernels.json");
    assert!(new_manifest.contains(&hash(&old_source)));
    if rehash {
        new_manifest = new_manifest.replace(&hash(&old_source), &hash(&new_source));
    }
    std::fs::write(dir.join("kernels.c"), new_source).unwrap();
    std::fs::write(dir.join("kernels.json"), manifest(new_manifest)).unwrap();
    dir
}

pub fn same(text: String) -> String {
    text
}

/// What opening the pack is refused with.
pub fn refusal(dir: &Path) -> String {
    match KernelPack::open(dir, &build_dir()) {
        Ok(_) => panic!("{} was opened", dir.display()),
        Err(why) => why,
    }
}

pub fn replaced(old: &'static str, new: &'static str) -> impl FnOnce(String) -> String {
    move |text| {
        assert!(text.contains(old), "{old:?} is not in the file");
        text.replacen(old, new, 1)
    }
}
