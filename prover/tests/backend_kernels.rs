//! How the tinygrad backend comes by its kernels.
//!
//! The kernels are the process's, so this is one test in a file of its own:
//! what it finds does not depend on what another test did first.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{build_dir, changed_pack, pack, repository_pack, same};
use tinystark_prover::backend::{TinygradBackend, KERNEL_PACK_VARIABLE};
use tinystark_prover::kernels::KernelPack;

#[test]
fn the_backend_has_the_kernels_it_is_given_or_the_environments_and_says_when_it_has_none() {
    // Nothing given and nothing named: it says so, and has none.
    std::env::remove_var(KERNEL_PACK_VARIABLE);
    assert!(TinygradBackend::kernels().is_none());
    let refused = TinygradBackend::ready().unwrap_err();
    assert!(refused.contains("has no kernels"), "{refused}");
    assert!(refused.contains(KERNEL_PACK_VARIABLE), "{refused}");
    assert!(refused.contains("python -m tinystark kernels"), "{refused}");
    std::env::set_var(KERNEL_PACK_VARIABLE, " ");
    assert!(TinygradBackend::ready().is_err());

    // A directory that is not a pack: the reason is the pack's own.
    let nowhere = build_dir().join("no-such-pack");
    std::env::set_var(KERNEL_PACK_VARIABLE, &nowhere);
    let refused = TinygradBackend::ready().unwrap_err();
    assert!(refused.starts_with(KERNEL_PACK_VARIABLE), "{refused}");
    assert!(refused.contains("kernels.json"), "{refused}");
    assert!(TinygradBackend::kernels().is_none());

    // A pack that cannot hash is not one the backend computes with, given
    // or named.
    let hashless = changed_pack(
        "backend-hashless",
        |text| {
            let kept: Vec<&str> = text
                .lines()
                .filter(|line| !line.contains("\"tinystark_blake2s_compress_0\""))
                .collect();
            assert_eq!(kept.len() + 1, text.lines().count());
            kept.join("\n")
        },
        same,
        false,
    );
    let opened = KernelPack::open(&hashless, &build_dir()).unwrap();
    let refused = TinygradBackend::use_kernels(opened).unwrap_err();
    assert!(refused.contains("single row"), "{refused}");
    std::env::set_var(KERNEL_PACK_VARIABLE, &hashless);
    let refused = TinygradBackend::ready().unwrap_err();
    assert!(refused.contains("single row"), "{refused}");
    assert!(TinygradBackend::kernels().is_none());

    // Nor is one that lacks a layer of the FFT, an inner product, or a kernel
    // of FRI's quotients and folds.
    for (name, function, says) in [
        (
            "backend-layerless",
            "\"tinystark_interpolate_layer_9_4\"",
            "not every layer of the FFT",
        ),
        (
            "backend-scaleless",
            "\"tinystark_scale_13\"",
            "not every layer of the FFT",
        ),
        (
            "backend-sumless",
            "\"tinystark_inner_product_4\"",
            "not every inner product",
        ),
        (
            "backend-numeratorless",
            "\"tinystark_accumulate_numerators_12_4\"",
            "not every kernel of FRI's quotients and folds",
        ),
        (
            "backend-quotientless",
            "\"tinystark_combine_quotients_8\"",
            "not every kernel of FRI's quotients and folds",
        ),
        (
            "backend-foldless",
            "\"tinystark_fold_line_4\"",
            "not every kernel of FRI's quotients and folds",
        ),
        (
            "backend-circleless",
            "\"tinystark_fold_circle_into_line_8\"",
            "not every kernel of FRI's quotients and folds",
        ),
        (
            "backend-fractionless",
            "\"tinystark_lookup_fractions_8_1\"",
            "not every kernel of the lookup argument's columns",
        ),
        (
            "backend-sumless-rows",
            "\"tinystark_sum_rows_12\"",
            "not every kernel of the lookup argument's columns",
        ),
        (
            "backend-runningless",
            "\"tinystark_prefix_sum_4\"",
            "not every kernel of the lookup argument's columns",
        ),
    ] {
        let lacking = changed_pack(
            name,
            |text| {
                let kept: Vec<&str> = text
                    .lines()
                    .filter(|line| !line.contains(function))
                    .collect();
                assert_eq!(kept.len() + 1, text.lines().count());
                kept.join("\n")
            },
            same,
            false,
        );
        let opened = KernelPack::open(&lacking, &build_dir()).unwrap();
        let refused = TinygradBackend::use_kernels(opened).unwrap_err();
        assert!(refused.contains(says), "{name}: {refused}");
        assert!(TinygradBackend::kernels().is_none());
    }

    // The pack the environment names is opened, its library built inside it.
    let copy = changed_pack("backend-named", same, same, false);
    std::env::set_var(KERNEL_PACK_VARIABLE, &copy);
    TinygradBackend::ready().unwrap();
    let named = TinygradBackend::kernels().unwrap();
    assert!(named.has_blake2s());
    assert_eq!(std::fs::read_dir(copy.join("build")).unwrap().count(), 1);

    // Once it has kernels the environment is not read again.
    std::env::set_var(KERNEL_PACK_VARIABLE, &nowhere);
    TinygradBackend::ready().unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &named,
        &TinygradBackend::kernels().unwrap()
    ));

    // Kernels given take the place of those it had.
    assert!(repository_pack().join("kernels.json").is_file());
    TinygradBackend::use_kernels(pack()).unwrap();
    assert!(!std::sync::Arc::ptr_eq(
        &named,
        &TinygradBackend::kernels().unwrap()
    ));
    std::env::remove_var(KERNEL_PACK_VARIABLE);
    TinygradBackend::ready().unwrap();
}
