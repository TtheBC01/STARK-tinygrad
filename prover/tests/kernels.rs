//! A kernel pack opened: what is read, and what is refused.
//!
//! `tests/data/kernels` is the kernel pack that tinygrad writes
//! (`python -m tinystark kernels prover/tests/data/kernels`); a Python test
//! holds it to what the exporter writes today. Nothing here needs Python:
//! the pack is compiled with the system's C compiler. What its kernels
//! compute is held to the proof library's own results in the tests beside
//! this one, an operation to a file.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{build_dir, changed_pack, pack, refusal, replaced, repository_pack, same};

use tinystark_prover::kernels::KernelPack;

#[test]
fn the_pack_in_the_repository_opens_and_has_every_operation() {
    let pack = pack();
    assert_eq!(pack.tinygrad(), "0.14.0");
    assert_eq!(pack.source_hash().len(), 64);
    assert!(pack.has_blake2s() && pack.has_fft() && pack.has_inner_product());
    assert!(pack.has_secure() && pack.has_lookup());
    // And a kernel for each constraint of the fixtures' tables.
    assert!(pack.constraint_kernels() >= 60);
    // Opened again, it is the library built the first time.
    let again = KernelPack::open(&repository_pack(), &build_dir()).unwrap();
    assert_eq!(again.source_hash(), pack.source_hash());
}

// ---- packs that are refused ------------------------------------------------

#[test]
fn a_manifest_that_is_not_this_provers_is_refused() {
    let first = "\"function\": \"tinystark_evaluate_layer_5_0\"";
    let cases: [(&str, &'static str, &'static str, &str); 28] = [
        (
            "format",
            "tinystark-kernels/4",
            "tinystark-kernels/3",
            "format",
        ),
        (
            "device",
            "\"device\": \"CPU\"",
            "\"device\": \"CUDA\"",
            "runs C for the CPU",
        ),
        (
            "language",
            "\"language\": \"C\"",
            "\"language\": \"PTX\"",
            "runs C for the CPU",
        ),
        (
            "operation",
            "\"operation\": \"evaluate_layer\"",
            "\"operation\": \"fold\"",
            "no operation",
        ),
        (
            "size",
            "layer_5_0\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 32}",
            "layer_5_0\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 64}",
            "does not take what layer 0 of size 2^5 takes",
        ),
        (
            "dtype",
            "layer_5_0\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"uint32\"",
            "layer_5_0\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"int32\"",
            "does not take what layer 0 of size 2^5 takes",
        ),
        (
            "role",
            "{\"role\": \"twiddles\"",
            "{\"role\": \"values\"",
            "does not take what layer 0 of size 2^5 takes",
        ),
        (
            // Layer 0 takes layer 1's twiddles, a quarter as many as there
            // are values, and not its own half.
            "first-layer",
            "{\"role\": \"twiddles\", \"dtype\": \"uint32\", \"size\": 8}",
            "{\"role\": \"twiddles\", \"dtype\": \"uint32\", \"size\": 16}",
            "does not take what layer 0 of size 2^5 takes",
        ),
        (
            "layer",
            "\"log_size\": 5, \"layer\": 0",
            "\"log_size\": 5, \"layer\": 5",
            "no layer 5 of size 2^5",
        ),
        (
            // A layer of the FFT that does not say which.
            "no-layer",
            "\"log_size\": 5, \"layer\": 0, \"function\": \"tinystark_evaluate_layer_5_0\"",
            "\"log_size\": 5, \"function\": \"tinystark_evaluate_layer_5_0\"",
            "of no layer",
        ),
        (
            "scale-layer",
            "\"log_size\": 5, \"function\": \"tinystark_scale_5\"",
            "\"log_size\": 5, \"layer\": 0, \"function\": \"tinystark_scale_5\"",
            "no scale of size 2^5",
        ),
        (
            "scale-factor",
            "{\"role\": \"factor\", \"dtype\": \"uint32\", \"size\": 1}",
            "{\"role\": \"factor\", \"dtype\": \"uint32\", \"size\": 2}",
            "does not take what a scale of size 2^5 takes",
        ),
        (
            "sum-rows",
            "\"operation\": \"inner_product\", \"log_size\": 4",
            "\"operation\": \"inner_product\", \"log_size\": 3",
            "no inner product of 2^3 rows",
        ),
        (
            "sum-carry",
            "{\"role\": \"carry\", \"dtype\": \"uint32\", \"size\": 4}",
            "{\"role\": \"carry\", \"dtype\": \"uint32\", \"size\": 8}",
            "does not take what an inner product of 2^4 rows takes",
        ),
        (
            "fold-rows",
            "\"operation\": \"fold_line\", \"log_size\": 4",
            "\"operation\": \"fold_line\", \"log_size\": 5",
            "no fold of 2^5 rows",
        ),
        (
            // The first fold of the pack is of a line into 16 rows.
            "fold-alpha",
            "{\"role\": \"alpha\", \"dtype\": \"uint32\", \"size\": 4}",
            "{\"role\": \"alpha\", \"dtype\": \"uint32\", \"size\": 5}",
            "does not take what a fold into 16 rows takes",
        ),
        (
            // A circle's fold takes half as many twiddles as a line's.
            "fold-kind",
            "\"operation\": \"fold_circle_into_line\", \"log_size\": 4",
            "\"operation\": \"fold_line\", \"log_size\": 4",
            "does not take what a fold into 16 rows takes",
        ),
        (
            // One column named twice, and one not at all.
            "numerators-column",
            "{\"role\": \"column_3\", \"dtype\": \"uint32\", \"size\": 16}",
            "{\"role\": \"column_2\", \"dtype\": \"uint32\", \"size\": 16}",
            "does not take what a sum of 16 columns' numerators takes",
        ),
        (
            "quotient-constants",
            "{\"role\": \"constants\", \"dtype\": \"uint32\", \"size\": 10}",
            "{\"role\": \"constants\", \"dtype\": \"uint32\", \"size\": 9}",
            "does not take what a quotient of 16 rows takes",
        ),
        (
            "quotient-output",
            "\"tinystark_combine_quotients_4\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 64}",
            "\"tinystark_combine_quotients_4\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 32}",
            "does not take what a quotient of 16 rows takes",
        ),
        (
            "quotient-layer",
            "\"log_size\": 4, \"function\": \"tinystark_combine_quotients_4\"",
            "\"log_size\": 4, \"layer\": 0, \"function\": \"tinystark_combine_quotients_4\"",
            "no quotient of 2^4 rows",
        ),
        (
            "fractions-rows",
            "\"operation\": \"lookup_fractions\", \"log_size\": 4",
            "\"operation\": \"lookup_fractions\", \"log_size\": 5",
            "no column of fractions of 2^5 rows",
        ),
        (
            // The first kernel of fractions is of two entries.
            "fractions-signs",
            "{\"role\": \"signs\", \"dtype\": \"uint32\", \"size\": 2}",
            "{\"role\": \"signs\", \"dtype\": \"uint32\", \"size\": 3}",
            "no column of 3 entries' fractions",
        ),
        (
            "sum-of-rows",
            "\"tinystark_sum_rows_4\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 4}",
            "\"tinystark_sum_rows_4\", \"arguments\": [{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 8}",
            "does not take what a sum of 16 rows takes",
        ),
        (
            "running-sum-rows",
            "\"operation\": \"prefix_sum\", \"log_size\": 5",
            "\"operation\": \"prefix_sum\", \"log_size\": 8",
            "no running sum of 2^8 rows",
        ),
        (
            "name",
            first,
            "\"function\": \"system(\\\"true\\\")\"",
            "not a function's name",
        ),
        (
            "field",
            "\"language\": \"C\",",
            "\"language\": \"C\", \"note\": 1,",
            "unknown field",
        ),
        (
            // A record of the format before this one.
            "launches",
            "\"function\": \"tinystark_scale_5\",",
            "\"function\": \"tinystark_scale_5\", \"launches\": 1,",
            "unknown field",
        ),
    ];
    for (name, old, new, says) in cases {
        let dir = changed_pack(name, replaced(old, new), same, false);
        let refused = refusal(&dir);
        assert!(refused.contains(says), "{name}: {refused}");
    }
    // Two kernels for one layer: the second layer's record made a second
    // record of the first's, with a name of its own.
    let dir = changed_pack(
        "twice",
        |text| {
            // Layers 0 and 1 take the same twiddles, so the record is one
            // of layer 0 in all but its function's name.
            let old =
                "\"log_size\": 5, \"layer\": 1, \"function\": \"tinystark_evaluate_layer_5_1\"";
            assert!(text.contains(old));
            text.replacen(old, &old.replacen("\"layer\": 1", "\"layer\": 0", 1), 1)
        },
        same,
        false,
    );
    assert!(refusal(&dir).contains("two kernels for layer 0 of evaluate at size 2^5"));
    // A sum of numerators for a number of columns the prover has no use
    // for: the kernel of one column given a second.
    let dir = changed_pack(
        "numerators-two",
        |text| {
            let old = "\"tinystark_accumulate_numerators_4_1\", \"arguments\": [";
            assert!(text.contains(old));
            let more = "{\"role\": \"column_1\", \"dtype\": \"uint32\", \"size\": 16}, ";
            text.replacen(old, &format!("{old}{more}"), 1)
        },
        same,
        false,
    );
    assert!(refusal(&dir).contains("no sum of 2 columns' numerators"));
    // A constraint's kernel, the first of the pack's, with its record
    // changed.
    fn first_constraint(change: impl Fn(&str) -> String) -> impl FnOnce(String) -> String {
        move |text| {
            let line = text
                .lines()
                .find(|line| line.contains("\"operation\": \"constraint\""))
                .expect("a constraint's kernel");
            let changed = change(line);
            assert_ne!(changed, line);
            text.replacen(line, &changed, 1)
        }
    }
    /// A record's value for a key that is a string or a number, as text.
    fn value_of<'a>(line: &'a str, key: &str) -> &'a str {
        let from = line.find(key).expect("the key") + key.len();
        let to = line[from..].find([',', '}', '"']).unwrap();
        &line[from..from + to]
    }
    let takes = "does not take what a constraint's kernel takes";
    type Change = Box<dyn Fn(&str) -> String>;
    let cases: [(&str, Change, &str); 6] = [
        (
            "constraint-nameless",
            Box::new(|line| {
                let name = value_of(line, "\"structure\": \"");
                line.replacen(&format!("\"structure\": \"{name}\", "), "", 1)
            }),
            "does not name the structure it is of",
        ),
        (
            "constraint-misnamed",
            Box::new(|line| {
                let name = value_of(line, "\"structure\": \"");
                line.replacen(name, &format!("{}g", &name[1..]), 1)
            }),
            "does not name the structure it is of",
        ),
        (
            "constraint-rows",
            Box::new(|line| line.replacen("\"log_size\": 5", "\"log_size\": 6", 1)),
            "a constraint's kernel is of 2^5 rows",
        ),
        (
            "constraint-carry",
            Box::new(|line| {
                let carry = "{\"role\": \"carry\", \"dtype\": \"uint32\", \"size\": 128}";
                line.replacen(carry, &carry.replace("128", "64"), 1)
            }),
            takes,
        ),
        (
            // Values that are not whole blocks of 32 rows.
            "constraint-values",
            Box::new(|line| {
                let key = "\"role\": \"values\", \"dtype\": \"uint32\", \"size\": ";
                let size = value_of(line, key);
                let more = size.parse::<usize>().unwrap() + 1;
                line.replacen(&format!("{key}{size}"), &format!("{key}{more}"), 1)
            }),
            takes,
        ),
        (
            // The carry named as the values are: two of one, none of the
            // other.
            "constraint-twice",
            Box::new(|line| line.replacen("\"role\": \"carry\"", "\"role\": \"values\"", 1)),
            takes,
        ),
    ];
    for (name, change, says) in cases {
        let dir = changed_pack(name, first_constraint(change), same, false);
        let refused = refusal(&dir);
        assert!(refused.contains(says), "{name}: {refused}");
    }
    // Two kernels for one structure: the second constraint's record given
    // the first's name.
    let dir = changed_pack(
        "constraint-two",
        |text| {
            let mut lines = text
                .lines()
                .filter(|line| line.contains("\"operation\": \"constraint\""));
            let (first, second) = (lines.next().unwrap(), lines.next().unwrap());
            let key = "\"structure\": \"";
            let renamed = second.replacen(value_of(second, key), value_of(first, key), 1);
            text.replacen(second, &renamed, 1)
        },
        same,
        false,
    );
    assert!(refusal(&dir).contains("two kernels for the constraint"));
    // A source outside the pack's directory, by any spelling.
    for (name, file) in [
        ("up", "../kernels.c"),
        ("path", "a/kernels.c"),
        ("hidden", ".kernels.c"),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                text.replacen(
                    "\"file\": \"kernels.c\"",
                    &format!("\"file\": \"{file}\""),
                    1,
                )
            },
            same,
            false,
        );
        assert!(refusal(&dir).contains("not the name of a file in the pack"));
    }
}

#[test]
fn a_source_that_is_not_the_manifests_is_refused() {
    // One character of a comment: nothing a compiler would notice.
    let dir = changed_pack(
        "comment",
        same,
        replaced("Not to be edited", "Not to be edited!"),
        false,
    );
    assert!(refusal(&dir).contains("not the source its manifest was written for"));
    // Cut short.
    let dir = changed_pack(
        "short",
        same,
        |text| text[..text.len() / 2].to_string(),
        false,
    );
    assert!(refusal(&dir).contains("not the source its manifest was written for"));
    // No source at all.
    let dir = changed_pack("gone", same, same, false);
    std::fs::remove_file(dir.join("kernels.c")).unwrap();
    assert!(refusal(&dir).contains("reading"));
    // No manifest.
    let dir = changed_pack("bare", same, same, false);
    std::fs::remove_file(dir.join("kernels.json")).unwrap();
    assert!(refusal(&dir).contains("kernels.json"));
}

#[test]
fn a_function_the_library_lacks_is_refused() {
    // The manifest names a function the source does not define.
    let dir = changed_pack(
        "missing",
        replaced(
            "tinystark_evaluate_layer_5_2\"",
            "tinystark_evaluate_layer_5_22\"",
        ),
        same,
        false,
    );
    assert!(refusal(&dir).contains("no function tinystark_evaluate_layer_5_22"));
}

#[test]
fn a_source_that_does_not_compile_and_a_missing_compiler_are_said() {
    let dir = changed_pack(
        "broken",
        same,
        replaced("void tinystark", "vide tinystark"),
        true,
    );
    let refused = refusal(&dir);
    assert!(refused.contains("did not compile"), "{refused}");
    // No library was kept for it.
    assert!(refusal(&dir).contains("did not compile"));

    // A pack not built yet, and a compiler that is not there.
    let dir = changed_pack(
        "unbuilt",
        same,
        replaced("Not to be edited", "Not built yet"),
        true,
    );
    let refused = match KernelPack::open_with_compiler(&dir, &build_dir(), "no-such-c-compiler") {
        Ok(_) => panic!("opened with no compiler"),
        Err(why) => why,
    };
    assert!(refused.contains("running the C compiler"), "{refused}");
    // Under another compiler's name the library built before is not found
    // either: the name is part of what a library is kept under. It is built
    // first, so that this says something whichever test ran before.
    pack();
    let refused = match KernelPack::open_with_compiler(
        &repository_pack(),
        &build_dir(),
        "no-such-c-compiler",
    ) {
        Ok(_) => panic!("opened with no compiler"),
        Err(why) => why,
    };
    assert!(refused.contains("running the C compiler"), "{refused}");
}

#[test]
fn a_pack_with_a_kernel_missing_opens_and_says_what_it_lacks() {
    for (name, function, fft, sums) in [
        ("layerless", "\"tinystark_evaluate_layer_5_2\"", false, true),
        (
            "inverseless",
            "\"tinystark_interpolate_layer_14_13\"",
            false,
            true,
        ),
        ("scaleless", "\"tinystark_scale_9\"", false, true),
        ("sumless", "\"tinystark_inner_product_12\"", true, false),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                let without: Vec<&str> = text
                    .lines()
                    .filter(|line| !line.contains(function))
                    .collect();
                assert_eq!(without.len() + 1, text.lines().count());
                without.join("\n")
            },
            same,
            false,
        );
        let pack = KernelPack::open(&dir, &build_dir()).unwrap();
        assert_eq!(pack.has_fft(), fft, "{name}");
        assert_eq!(pack.has_inner_product(), sums, "{name}");
        assert!(pack.has_blake2s());
    }
}
