# Milestone 7: measurements and decisions

Dec 14, 2026

This is the milestone 7 deliverable: prover time, peak memory and proof size against model size, and a written decision on four questions. The project owner confirmed the four decisions, and the restated security target under Decision 2, on Dec 14, 2026. The order of work proposed at the end is still a proposal.

**The times and memory figures here are milestone 7's.** Milestone 8 did the first item of the proposed work and made the prover 2.1 to 3.0 times faster, with proofs unchanged byte for byte. Milestone 9 did the second, sharing tables between layers, which cut the proofs of the deeper networks by 56 to 65% and changed the table list and the proof format. The newer numbers are in `docs/NOTES.md` under milestones 8 and 9, in [`DESIGN.md`](DESIGN.md#shared-tables), and in `docs/measurements/m8.jsonl` and `m9.jsonl`. The arithmetic under Decision 2 is as it was; the levels it gives the same models moved by under a bit.

## Summary

| Question | Decision | Main reason |
| --- | --- | --- |
| AIR or sum-check | Stay with the AIR | Cost is not the bottleneck for the models that can be built today: a network with the convolutions of ResNet-20 proves in 1.1 s. No open-source sum-check stack fits this field. |
| Production proof parameters | A draft set, `unreviewed-draft-1`, is in the prover. It is not a production set, and the design's target of 100 proven bits cannot be met for larger models at the pinned library version. | The 124-bit challenge field caps the rounds before the queries. No parameter the library exposes raises that cap. |
| GPU prover | Not now | The prover is 2.3 times faster from two cheap CPU changes that have not been made. No GPU backend works with the pinned library. |
| Starknet route | Do not start | Nothing on Starknet can verify a custom AIR, proofs are megabytes, and the AIR is about to change. |

Three findings matter more than the decisions:

1. **The design's security target is out of reach as written.** `docs/DESIGN.md` asks for at least 100 bits by the proven FRI bound. In the published model used here, a proof of this system gets about 122 bits less the base-2 log of its committed cells, whatever the number of queries: 97 bits for the ResNet-20 shape and 94 for the largest model measured. The same model gives 55 bits to the parameters StarkWare ships as its 96-bit default.
2. **Proof size at real parameters is megabytes**, because every query opens every column and every operation of the model has columns of its own. The ResNet-20 shape has 3,525 columns and a 2.3 MB proof.
3. **More than half of the prover's time is this project's own single-threaded code**, not the proof library.

Nothing here is a security claim. The parameter arithmetic follows a published model that nobody has checked against the proof library, and it has had no outside review.

## How it was measured

- **Machine.** AMD Ryzen 7 3700X, 8 cores and 16 threads, about 60 GB of memory, Linux. One machine, so the times say how costs scale and compare, not what another machine would give.
- **Program.** `prover/examples/measure.rs`, built in release mode with the pinned nightly and no CPU-specific flags. Each measurement runs in a process of its own, so its peak memory is its own. Run it with:

  ```bash
  cargo run --release --example measure -- --out measurements.jsonl
  ```

- **Data.** Every number below is in `docs/measurements/m7.jsonl`, one JSON object per measurement.
- **Models.** Built in Rust with random weights. None is a trained model.

  | Spec | What it is |
  | --- | --- |
  | `mlp` | Dense layers 784 → 128 → 64 → 10 |
  | `dense:IN:OUT` | One dense layer |
  | `cnn:SIZE:WIDTH` | The shape of `examples/residual_cnn.py`: a convolution, a residual block, a strided convolution and a dense layer, on a 1 × SIZE × SIZE image |
  | `resnet:BLOCKS:WIDTH:SIZE` | A CIFAR-style residual network on a 3 × SIZE × SIZE image: a stem, three stages of BLOCKS residual blocks at WIDTH, 2 · WIDTH and 4 · WIDTH channels, with 1 × 1 strided convolutions on the shortcuts, and a dense layer |

  `resnet:3:16:32` has the convolutions of ResNet-20: 31 operations, 312,010 weights, 40.9 million multiplies. It ends in a dense layer over the flattened feature map where ResNet-20 pools, because there is no pooling.
- **Times.** Best of three runs for the size tables. "Prove" is the call that produces the proof from finished trace columns. "Inference" is this crate's own integer forward pass on one thread, the same pass the witness comes from. It is a yardstick and not a tuned inference engine: a real one would be many times faster, and the ratios below would be that much larger.
- **Peak memory.** The process's peak resident memory during the prove call, from `/proc/self/status`, after resetting the kernel's record.
- **Parameter sets.** `insecure-test` is the test set: 10 bits of proof of work, blowup 2, 3 queries. `unreviewed-draft-1` is the draft described under [Decision 2](#decision-2-production-proof-parameters): 22 bits of proof of work, blowup 4, 116 queries.

## Results

### Models

| Spec | Operations | Weights and biases | Multiplies | Tensor elements | Tallest table | Columns | Committed cells |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mlp` | 3 | 109,386 | 109,184 | 986 | 2^10 | 402 | 177,536 |
| `dense:1024:1024` | 1 | 1,049,600 | 1,048,576 | 2,048 | 2^12 | 342 | 1,191,168 |
| `dense:4096:4096` | 1 | 16,781,312 | 16,777,216 | 8,192 | 2^16 | 342 | 18,369,792 |
| `cnn:16:8` | 5 | 12,082 | 249,856 | 7,434 | 2^11 | 551 | 563,904 |
| `cnn:32:16` | 5 | 89,050 | 3,768,320 | 58,378 | 2^14 | 549 | 4,319,168 |
| `cnn:64:16` | 5 | 334,810 | 15,073,280 | 233,482 | 2^16 | 544 | 17,226,624 |
| `resnet:1:16:32` | 13 | 118,026 | 12,541,952 | 117,770 | 2^14 | 1,535 | 9,761,472 |
| `resnet:3:16:32` | 31 | 312,010 | 40,853,504 | 289,802 | 2^14 | 3,525 | 27,275,456 |
| `resnet:5:16:32` | 49 | 505,994 | 69,165,056 | 461,834 | 2^14 | 5,515 | 44,789,440 |
| `resnet:3:32:32` | 31 | 1,163,658 | 162,447,360 | 576,522 | 2^15 | 3,651 | 55,172,032 |
| `resnet:3:64:32` | 31 | 4,485,898 | 647,856,128 | 1,149,962 | 2^16 | 3,903 | 113,683,904 |
| `resnet:3:16:64` | 31 | 434,890 | 163,414,016 | 1,159,178 | 2^16 | 3,434 | 107,659,712 |
| `resnet:3:32:64` | 31 | 1,409,418 | 649,789,440 | 2,306,058 | 2^17 | 3,458 | 215,077,248 |

Tensor elements are the elements of every tensor of the model, input and output included. Committed cells are the heights of all columns added up, over the preprocessed, main and interaction trees.

### Time, memory and proof size

| Spec | Inference | Prove, test | Prove, draft | Verify, draft | Proof, test | Proof, draft | Peak memory, test | Peak memory, draft | Prove over inference, draft |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mlp` | 0.2 ms | 12 ms | 206 ms | 4.5 ms | 24 kB | 338 kB | 12 MB | 16 MB | 1,051x |
| `dense:1024:1024` | 1.8 ms | 35 ms | 237 ms | 5.6 ms | 24 kB | 382 kB | 37 MB | 53 MB | 132x |
| `dense:4096:4096` | 27.9 ms | 542 ms | 852 ms | 10.1 ms | 31 kB | 565 kB | 461 MB | 684 MB | 30x |
| `cnn:16:8` | 0.5 ms | 33 ms | 232 ms | 6.1 ms | 31 kB | 468 kB | 17 MB | 26 MB | 282x |
| `cnn:32:16` | 6.7 ms | 142 ms | 382 ms | 7.9 ms | 37 kB | 586 kB | 80 MB | 134 MB | 62x |
| `cnn:64:16` | 24.8 ms | 510 ms | 843 ms | 9.9 ms | 39 kB | 670 kB | 300 MB | 528 MB | 34x |
| `resnet:1:16:32` | 15.8 ms | 297 ms | 569 ms | 13.6 ms | 74 kB | 1,135 kB | 143 MB | 242 MB | 35x |
| `resnet:3:16:32` | 47.4 ms | 773 ms | 1,117 ms | 25.3 ms | 153 kB | 2,281 kB | 366 MB | 584 MB | 22x |
| `resnet:5:16:32` | 77.2 ms | 1,219 ms | 1,643 ms | 37.3 ms | 231 kB | 3,396 kB | 589 MB | 942 MB | 21x |
| `resnet:3:32:32` | 163.7 ms | 1,441 ms | 1,890 ms | 28.0 ms | 160 kB | 2,401 kB | 731 MB | 1,174 MB | 10x |
| `resnet:3:64:32` | 673.3 ms | 2,851 ms | 3,592 ms | 30.6 ms | 169 kB | 2,594 kB | 1,495 MB | 2,394 MB | 6x |
| `resnet:3:16:64` | 196.3 ms | 2,767 ms | 3,549 ms | 27.9 ms | 152 kB | 2,328 kB | 1,421 MB | 2,281 MB | 19x |
| `resnet:3:32:64` | 659.6 ms | 5,309 ms | 6,605 ms | 29.5 ms | 156 kB | 2,388 kB | 2,839 MB | 4,556 MB | 10x |

What the table shows:

- **Time and memory follow committed cells.** For the residual networks of 27 million cells and more, the draft set costs 31 to 41 ns and 22 bytes per cell, and the test set 25 to 28 ns and 14 bytes.
- **The draft set adds about 0.2 s of proof of work to every proof**, which is all of a small model's proving time. That is why the smallest models show ratios in the hundreds.
- **A convolutional network's cost follows its tensor elements, not its multiplies**: 75 to 100 cells for each element. A multiply costs 0.18 to 0.78 cells in the residual networks, less as channels widen. So `resnet:3:64:32`, with 648 million multiplies, proves in 3.6 s, six times its own unoptimized inference.
- **A dense layer costs about one cell a weight**, nearly all of it preprocessed.
- **Proof size follows columns, and columns follow depth.** Each operation brings about 115 columns. See [Proof size](#proof-size).
- **Verification takes 5 to 37 ms** under the draft set, and also follows the column count.

Setup, which computes the model commitment, took 4 ms to 1.0 s under the draft set. Building the trace columns from a witness took up to 0.26 s, and is not in the prove time.

### Where the cells go

Share of committed cells by kind of table:

| Spec | Matmul check | Rescale | Add | Activation | Input | Range |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp` | 86.3% | 5.2% | 0.0% | 3.0% | 4.6% | 0.9% |
| `dense:4096:4096` | 98.8% | 1.0% | 0.0% | 0.0% | 0.2% | 0.0% |
| `cnn:32:16` | 51.4% | 39.8% | 8.3% | 0.2% | 0.2% | 0.0% |
| `resnet:3:16:32` | 60.4% | 32.4% | 6.9% | 0.2% | 0.1% | 0.0% |
| `resnet:3:64:32` | 62.2% | 31.1% | 6.7% | 0.0% | 0.0% | 0.0% |
| `resnet:3:32:64` | 60.0% | 32.8% | 7.0% | 0.0% | 0.1% | 0.0% |

- In a dense layer the matmul check table is the weights: 93% of `dense:4096:4096`'s cells are preprocessed.
- In a convolutional network the matmul check table is mostly the unfold: each input element is read once for every window it is in, and each read is a lookup. About half of such a network's cells are in the interaction tree, a quarter preprocessed and a fifth in the main trace.
- Rescaling takes a third. That matches the nearest prior project, where rescaling and range checks dominate.

### Where the time goes

One prove call, in four parts. "Library" is the proof library's own `prove`: constraint evaluation, out-of-domain openings, FRI, proof of work and query openings. The other three build and commit one tree each, and their building is this project's code.

| Spec | Parameters | Preprocessed | Main | Interaction | Library | Total |
| --- | --- | --- | --- | --- | --- | --- |
| `dense:4096:4096` | test | 340 ms | 6 ms | 70 ms | 123 ms | 542 ms |
| `dense:4096:4096` | draft | 384 ms | 12 ms | 78 ms | 379 ms | 852 ms |
| `resnet:3:16:32` | test | 58 ms | 37 ms | 443 ms | 224 ms | 773 ms |
| `resnet:3:16:32` | draft | 79 ms | 55 ms | 486 ms | 471 ms | 1,117 ms |
| `resnet:3:64:32` | draft | 379 ms | 217 ms | 1,756 ms | 1,148 ms | 3,592 ms |
| `resnet:3:32:64` | draft | 681 ms | 453 ms | 3,345 ms | 1,950 ms | 6,605 ms |

The same call on fewer threads, with the test set so that proof of work does not blur it:

| Spec | Threads | Preprocessed | Main | Interaction | Library | Total | Speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `resnet:3:16:32` | 1 | 256 ms | 184 ms | 863 ms | 1,492 ms | 2,815 ms | 1.0x |
| `resnet:3:16:32` | 2 | 155 ms | 109 ms | 629 ms | 791 ms | 1,707 ms | 1.6x |
| `resnet:3:16:32` | 4 | 102 ms | 72 ms | 509 ms | 425 ms | 1,126 ms | 2.5x |
| `resnet:3:16:32` | 8 | 63 ms | 40 ms | 443 ms | 248 ms | 805 ms | 3.5x |
| `resnet:3:16:32` | 16 | 58 ms | 39 ms | 434 ms | 222 ms | 765 ms | 3.7x |
| `dense:4096:4096` | 1 | 784 ms | 29 ms | 157 ms | 814 ms | 1,785 ms | 1.0x |
| `dense:4096:4096` | 16 | 335 ms | 6 ms | 74 ms | 128 ms | 544 ms | 3.3x |

- **The library's part scales: 6.7 times on 16 threads. This project's parts do not.** The interaction tree, mostly the lookup columns, gains a factor of 2. On all cores it is the largest part of a convolutional network's proof.
- **Every proof rebuilds and recommits the preprocessed tree**, which depends on the model alone. For a dense layer that is 45% of the draft proving time.

Two changes were tried to see how much CPU headroom there is. Neither is in the code.

| Spec | As committed | Built for this CPU | And lookup columns on threads |
| --- | --- | --- | --- |
| `dense:4096:4096`, draft | 852 ms | 605 ms | 604 ms |
| `resnet:3:16:32`, draft | 1,117 ms | 624 ms | 480 ms |
| `resnet:3:64:32`, draft | 3,592 ms | 2,076 ms | 1,542 ms |

- **Built for this CPU.** The default build targets a generic x86-64 processor, so the library's SIMD backend runs without AVX2. Adding `-C target-cpu=native` gives 1.4 to 1.8 times, with no code change. The binary then runs only on processors like the one it was built on.
- **Lookup columns on threads.** About twenty lines that compute each table's lookup columns on its own thread, with the standard library and no new dependency. Proofs still verified.

Together they make the convolutional networks 2.3 times faster. The profiler could not be used: `perf` is disabled for unprivileged users on the development machine, and that setting was left alone.

### Proof size

A query opens one row of every column, so the proof holds queries × columns values of four bytes, plus Merkle paths and the FRI layers. Under the draft set the measured proofs come to 5.3 to 6.4 bytes per query per column for the residual networks, and up to 14 for the narrow models, where paths weigh more.

- **Column values are 72% of the ResNet-20 shape's 2.3 MB.**
- **The FRI fold step and last-layer size barely matter.** On the same model at 80 queries, fold steps 1 to 4 and last layers of 1 to 1,024 coefficients gave 1,546 to 1,590 kB.
- **Columns grow with depth because every operation has its own tables.** `resnet:5:16:32` has 5,515 columns and a 3.4 MB proof.

### The limits met on the way

- **A model has at most 64 operations.** `resnet:9:16:32`, the shape of ResNet-56, has 85.
- **A dense layer of 65,536 random inputs fails the accumulator bound**, as the quantization spec intends. `cnn:64:32` and `resnet:3:64:64` end in such a layer and could not be built. Limb-decomposed accumulators would lift this; they are deferred.
- **Proof of work is slow on this machine and varies from proof to proof.** Over 16 different proofs: 20 bits took about 0.17 s, 22 bits 0.2 s, 24 bits 0.33 s on average, and 26 bits 1.2 s on average and up to 3.6 s. The library's SIMD backend supports at most 32 bits.

## Decision 2: production proof parameters

This decision comes first because the other three lean on it.

### The arithmetic

The design says to size parameters by the proven FRI bound, because the library's own formula, proof-of-work bits plus log blowup times queries, rests on a conjecture whose strongest form was disproved in November 2025.

`tools/soundness_model.py` evaluates the round-by-round model of the Ethereum Foundation's soundness calculator, [soundcalc](https://github.com/ethereum/soundcalc), for this project's field and proof shapes. A proof's level in that model is the level of its weakest round. The rounds, in the order the protocol runs them:

| Round | Error in the model | What controls it |
| --- | --- | --- |
| Lookup and matmul challenges | (3 × lookup entries + the matmul checks' degrees) / q | Model size |
| Constraints combined with powers of a challenge | constraints / q | Nothing that matters: 114 bits or more |
| Out-of-domain point | about 4 × tallest table / q | Table height: 105 bits or more |
| All opened values combined with powers of a challenge, before FRI | (opened values − 1) × (γ · n + 1) / q | Columns and table height |
| Each FRI folding round | (γ · n + 1) / q at that round's size | Table height: 107 bits or more |
| Queries | (1 − γ)^queries × 2^−(proof-of-work bits) | The parameters |

Here q is the size of the challenge field, about 2^124. n is the tallest table's height times the blowup, and γ is the proximity parameter: (1 − rate) / 2 in the unique-decoding regime. The formulas are from Ben-Sasson, Carmon, Haböck, Kopparty and Saraf, "On Proximity Gaps for Reed–Solomon Codes" (ECCC TR25-169, November 2025), Corollary 1.4 and Theorem 4.2, and from Haböck's summary of FRI (ePrint 2022/1216), Theorem 8, as soundcalc implements them.

The transcription is tested against soundcalc's published report for ZKsync Airbender, a system over this same field: every round matches in both regimes.

### What it gives

For the measured proofs under the draft set, in bits:

| Spec | Tallest table | Opened values | Lookups and matmul | Batching | Queries | Weakest, unique decoding | Weakest, Johnson |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mlp` | 2^10 | 478 | 108.9 | 104.5 | 100.7 | 100.7 | 78.9 |
| `dense:1024:1024` | 2^12 | 386 | 106.8 | 102.8 | 100.7 | 100.7 | 77.2 |
| `dense:4096:4096` | 2^16 | 386 | 103.2 | 98.8 | 100.7 | 98.8 | 73.2 |
| `cnn:16:8` | 2^11 | 679 | 105.2 | 103.0 | 100.7 | 100.7 | 77.4 |
| `cnn:32:16` | 2^14 | 677 | 102.3 | 100.0 | 100.7 | 100.0 | 74.4 |
| `cnn:64:16` | 2^16 | 672 | 100.3 | 98.0 | 100.7 | 98.0 | 72.4 |
| `resnet:1:16:32` | 2^14 | 1,847 | 101.1 | 98.6 | 100.7 | 98.6 | 72.9 |
| `resnet:3:16:32` | 2^14 | 4,221 | 99.6 | 97.4 | 100.7 | 97.4 | 71.8 |
| `resnet:5:16:32` | 2^14 | 6,595 | 98.9 | 96.7 | 100.7 | 96.7 | 71.1 |
| `resnet:3:32:32` | 2^15 | 4,347 | 98.7 | 96.3 | 100.7 | 96.3 | 70.7 |
| `resnet:3:64:32` | 2^16 | 4,599 | 97.7 | 95.2 | 100.7 | 95.2 | 69.6 |
| `resnet:3:16:64` | 2^16 | 4,130 | 97.7 | 95.4 | 100.7 | 95.4 | 69.8 |
| `resnet:3:32:64` | 2^17 | 4,154 | 96.7 | 94.4 | 100.7 | 94.4 | 68.8 |

The batching figures are slightly too high. The opened values counted here are the ones in the proof, and the library adds one more for each column opened at two points. For DeiT-Tiny's shape that is 399 on top of 2,153, and 0.2 bits. The measuring program counts them since the [soundness audit](SOUNDNESS_AUDIT.md), and this table has not been measured again.

The lookup figure is a lower bound: it counts every pair of cells in the interaction tree as a lookup entry, and some are the matmul check's columns.

- **The query round can be set to any level. The rounds before it cannot.** The batching and lookup rounds depend only on the proof's shape and the field's size. More queries, more blowup and more proof of work leave them where they are. A larger blowup makes the batching round slightly worse.
- **The cap is about 122 bits less the base-2 log of the committed cells.** The batching error is roughly opened values × tallest table / q, and that product cannot be less than the cells committed. Each doubling of the model costs a bit. A model of 2^32 cells would be near 90.
- **Unique decoding is the better regime for this field.** The Johnson regime needs fewer queries for the same query round, but its batching round is about 25 bits worse. With a 124-bit field that puts every proof here between 69 and 79.
- **Sharing tables between layers would lift the cap by about a bit and no more.** It cuts columns but makes tables taller, and the product stays above the cell count. It would still cut proof size.

The library has no proof of work on the batching or out-of-domain challenges at the pinned version. StarkWare's own stack answers the lookup round with 24 bits of proof of work before the lookup challenges, in the Cairo AIR and not in the library, and its unpublished 2.4.0 adds 16 bits before the out-of-domain point. Nothing found adds any before batching.

### The settings compared

Each row gives the query round 100 bits under unique decoding, except the first, which is the default of StarkWare's Cairo prover.

| Spec | Proof of work | Blowup | Queries | Library's own count | Weakest round, unique decoding | Prove | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `resnet:3:16:32` | 26 | 2 | 70 | 96 | 55.1 (queries) | 2,524 ms | 1,404 kB | 366 MB |
| `resnet:3:16:32` | 22 | 2 | 188 | 210 | 99.0 (batching) | 990 ms | 3,517 kB | 367 MB |
| `resnet:3:16:32` | 22 | 4 | 116 | 254 | 97.4 (batching) | 1,108 ms | 2,281 kB | 583 MB |
| `resnet:3:16:32` | 22 | 8 | 94 | 304 | 96.1 (batching) | 1,370 ms | 1,907 kB | 1,038 MB |
| `resnet:3:16:32` | 22 | 16 | 86 | 366 | 95.1 (batching) | 1,949 ms | 1,805 kB | 1,942 MB |
| `resnet:3:32:64` | 26 | 2 | 70 | 96 | 55.1 (queries) | 6,336 ms | 1,473 kB | 2,830 MB |
| `resnet:3:32:64` | 22 | 2 | 188 | 210 | 96.0 (batching) | 5,556 ms | 3,676 kB | 2,833 MB |
| `resnet:3:32:64` | 22 | 4 | 116 | 254 | 94.4 (batching) | 6,656 ms | 2,388 kB | 4,540 MB |
| `resnet:3:32:64` | 22 | 8 | 94 | 304 | 93.2 (batching) | 9,116 ms | 2,019 kB | 8,079 MB |
| `resnet:3:32:64` | 22 | 16 | 86 | 366 | 92.1 (batching) | 14,243 ms | 1,917 kB | 15,042 MB |

These proofs were not verified: only a named set can be committed to.

- **Blowup 4 is the middle.** Against blowup 2 it gives a proof a third smaller for 12 to 20% more time and 60% more memory. Blowup 8 and 16 buy little more and cost memory steeply.
- **22 bits of proof of work.** Each bit saves 1.5 queries at blowup 4. 22 bits cost about 0.2 s; 26 bits average over a second on this machine.
- **StarkWare's default, 96 bits by the library's count, is 55 bits in this model**, and 57 in the Johnson regime. That is not a finding about their system, which states its level as conjectured. It shows how far apart the two accountings are.

### The decision

1. **`unreviewed-draft-1` is in the prover as a named set**: 22 bits of proof of work, blowup 4, 116 queries, fold step 1, last layer of one coefficient. It is the fewest queries that give the query round 100 bits in the unique-decoding regime. The name is chosen so that nobody reads it as a claim. `insecure-test` remains the default everywhere.
2. **It is not a production set, and nothing in the project should call it one.** Under it the model gives a small network 100 bits and the largest measured network 94. The model itself has not been checked against the library: it describes Reed–Solomon codes and a textbook protocol, and the library uses circle codes, its own commitment layout and its own query sampling.
3. **The design's line "at least 100 bits, sized by the proven FRI bound" should become two statements**: the query round is sized to 100 bits by the proven unique-decoding bound, and the level of a whole proof is that or the cap set by its size, whichever is lower, as `tools/soundness_model.py` computes it.
4. **Lifting the cap needs the library**, and the working rules forbid writing cryptography here. The routes, in order of how soon they could be taken:
   - Proof of work before the lookup and matmul challenges, using the library's own grinding. It lifts the lookup round only. It adds a nonce to the proof, which is a format change that needs the owner's agreement.
   - A library release with proof of work on the batching and out-of-domain challenges, or with batching by independent coefficients, which removes the factor of opened values altogether.
   - A larger challenge field, which the library does not offer.
5. **Before any real use**: an outside review of the constraints and of this arithmetic, as the design already requires.

## Decision 1: AIR or sum-check

**Stay with the AIR.**

- **Cost is not what limits the models that can be built.** The ResNet-20 shape proves in 1.1 s, and a network with 648 million multiplies in 3.6 s, on a desktop processor, before the two CPU changes above. The design's fear was an AIR too slow even with the randomized matmul check. For dense and convolutional layers that fear is not borne out.
- **What does hurt is not what a sum-check back end fixes first.** Proof size comes from per-operation columns, and is fixable within the AIR. The security cap comes from the size of the field.
- **There is nothing open to build a sum-check back end on, in this field.** As of Dec 14, 2026:

  | Candidate | State |
  | --- | --- |
  | Stwo's own sum-check, multilinear and GKR code | In the library, with no multilinear commitment, and the main prover does not use it |
  | Plonky3's sum-check, GKR and WHIR crates | Open source. Whether WHIR runs over M31 was not confirmed. |
  | DeepProve, Jolt Atlas | The two systems with the best published numbers. Neither licence allows building on them. |
  | DeepProve's public build, zkTorch, EZKL | Commit with KZG on BN254, which the Ethereum Foundation said on Dec 6, 2026 should be treated as insecure |

  A sum-check back end would mean a second prover library, which the working rules treat as a decision of its own.
- **The published sum-check numbers are for a different class of model.** DeepProve's repository reports GPT-2 at 512 tokens in 7.6 minutes on 24 cores with a 10.7 MiB proof. Jolt Atlas's reports GPT-2 at 16 tokens in 1.2 s on 32 cores with a 1.3 MiB proof. This project cannot prove a transformer at all yet, so there is no like-for-like comparison.

**When to revisit.** Any one of these:

- A target model needs more committed cells than memory allows. At 22 bytes a cell under the draft set, 60 GB holds about 2.7 billion cells. A rough extrapolation, not a measurement: a network with the activations of ResNet-18 at ImageNet size is about 2.3 million tensor elements, something like 250 million cells, the size of the largest model measured here. GPT-2 at 512 tokens would be several billion cells if the transformer gadgets, which do not exist, cost what the present ones do.
- Transformer support is taken on. That is where sum-check systems publish their best results, and where a cell for every weight in every proof weighs most.
- An open-source multilinear commitment over M31 appears and is maintained.

One point in sum-check's favour, as arithmetic from the same model and not a measurement: batching with multilinear coefficients costs the log of the number of functions where powers cost the number itself, about 8 bits better at this project's widths.

## Decision 3: GPU prover

**Not now.**

- **The CPU is not used up.** Sixteen threads give 3.7 times one thread. Two cheap changes give 2.3 times on top: building for the host CPU, and running this project's own lookup-column code on threads. Rebuilding the preprocessed tree in every proof is a third.
- **No GPU backend works with the pinned library.** As of Dec 14, 2026:

  | Backend | State |
  | --- | --- |
  | StarkWare's own repositories | CPU and SIMD backends only |
  | NitrooZK-stwo, the CUDA fork the nearest prior project uses | Based on Stwo 2.1.0, with a different Merkle layout, so a 2.3.0 verifier would not accept its proofs. It evaluates a custom AIR's constraints on the GPU only with a hand-written kernel for each component. |
  | icicle-stwo, Nethermind's stwo-gpu | Built on pre-1.0 Stwo. The second is archived. |

  Taking one up means switching library version, which is the owner's decision, and writing kernels for every table.
- **Memory would bind first.** The largest model measured peaks at 4.6 GB under the draft set and 15 GB at blowup 16. None of the GPU backends states its memory needs.
- **Proving takes seconds.** A GPU matters when proofs take minutes.

**When to revisit.** After the CPU changes, if the library's part dominates and target models take minutes; or when the library gains a GPU backend of its own.

## Decision 4: Starknet route

**Do not start.** The design's three free rules stay: exactly three trees, one preprocessed root, and every challenge from the one draw after the main trace.

- **The blocker found at the design review still stands.** Nothing deployed on Starknet verifies a custom Stwo AIR. The route is still: implement this AIR against the Cairo verifier's AIR trait, prove a run of that verifier, and verify that proof with a contract-callable verifier that does not exist.
- **Measured proofs are 0.3 to 3.4 MB under the draft set**, against a calldata limit the design review put at five thousand field elements. Recursion would be needed whatever else changed.
- **The proofs here use Blake2s**, and the design already notes that an algebraic hash only pays off once proofs are verified in Cairo.
- **The AIR is about to change.** A Cairo implementation written now would be written twice.
- **The Cairo verifier enforces 96 bits by the library's count.** Any parameter set sized by the proven bound passes that check easily; the check says nothing about the proven level.

One thing learned that helps the route later: StarkWare's Cairo AIR does proof of work before its lookup challenges, so adding the same here would move toward its verifier's shape and not away from it.

**When to revisit.** When StarkWare ships a Stwo verifier that contracts can call, or the owner makes on-chain verification a requirement.

## What to do next

A proposal for the owner, in order. None of it is started.

1. **Use the CPU.** Build for the host CPU, compute lookup columns on threads, and stop rebuilding the preprocessed tree where one process proves several inputs. Measured at 2.3 times for the first two. *Done at milestone 8.*
2. **Share tables between layers**, so that columns, proof size and verification time stop growing with depth, and the limit of 64 operations can go. This changes the table list in `commitment.json` and the arithmetizer identifier. *Done at milestone 9, in part: they grow at about a quarter of the rate. Sharing without limit costs the prover too much.*
3. **Decide on proof of work before the lookup challenges.** It changes `proof.bin`.
4. **The operations a first real model needs**: pooling first, since both residual networks here had to do without it.
5. **Outside review** before any parameter set loses the word "unreviewed".

## Not measured, not verified

- Any security level. The arithmetic is a model's, transcribed and cross-checked against one published report, and unreviewed.
- Whether the model's formulas apply to the library. The Circle STARKs paper, the S-two whitepaper, which reportedly has its own table of proven parameters, and the summary of FRI were not read: the site that hosts them refused automated fetches. The formulas come from soundcalc's source and from the two proximity-gap papers as a research pass read them.
- zkSecurity's August 2025 audit of stwo-cairo reportedly notes that the implemented protocol differs from the analysed one, that the library's Merkle layout has no known extractability proof, and that a channel bias costs up to four bits. This was read in a research pass and not re-read for this report.
- A trained model. All weights are random, so nothing here says what accuracy quantization leaves.
- A real inference engine as the yardstick. The ratios to inference are against this crate's single-threaded integer pass.
- Other machines. One desktop processor; no server, no ARM.
- Models beyond 215 million cells, or past the 64-operation limit.
- A profile below the four parts of a prove call. `perf` was not available.
- The two CPU changes as committed code. They were tried and removed.
- Any GPU backend, and any Starknet component. Those sections rest on reading repositories, not on running them.
- Pooling, batch dimensions and transformers, which do not exist here. The extrapolations to ResNet-18 and GPT-2 assume costs like the present ones.

## Sources

Read on Dec 14, 2026.

- [ethereum/soundcalc](https://github.com/ethereum/soundcalc): `soundcalc/proxgaps/unique_decoding.py`, `johnson_bound.py`, `soundcalc/pcs/fri.py`, `pcs.py`, `soundcalc/circuits/deep_ali.py`, `soundcalc/lookups/logup.py`, `reports/airbender.md`. Read directly.
- Ben-Sasson, Carmon, Haböck, Kopparty, Saraf, [On Proximity Gaps for Reed–Solomon Codes](https://eccc.weizmann.ac.il/report/2025/169/), ECCC TR25-169. Read in a research pass.
- Ben-Sasson, Carmon, Ishai, Kopparty, Saraf, [Proximity Gaps for Reed–Solomon Codes](https://eccc.weizmann.ac.il/report/2020/083/), ECCC TR20-083. Read in a research pass.
- [Proximity Gaps: What Happened and How Does It Affect our SNARKs](https://blog.zksecurity.xyz/posts/proximity-conjecture/), zkSecurity. Read in a research pass.
- [A security warning about the BN254 curve](https://blog.ethereum.org/2026/12/06/bn254-security-warning), Ethereum Foundation. Read directly.
- Stwo 2.3.0 source: `core/fri.rs`, `core/pcs/mod.rs`, `core/pcs/verifier.rs`, `core/pcs/quotients.rs`, `core/verifier.rs`, `prover/backend/simd/grind.rs`. Read directly.
- [starkware-libs/stwo-cairo](https://github.com/starkware-libs/stwo-cairo) and [starkware-libs/proving](https://github.com/starkware-libs/proving): default parameters and proof-of-work constants. Read in a research pass.
- [AntChainOpenLabs/NitrooZK-stwo](https://github.com/AntChainOpenLabs/NitrooZK-stwo), [ingonyama-zk/icicle-stwo](https://github.com/ingonyama-zk/icicle-stwo), [NethermindEth/stwo-gpu](https://github.com/NethermindEth/stwo-gpu). Read in a research pass.
- [Lagrange-Labs/deep-prove](https://github.com/Lagrange-Labs/deep-prove), [ICME-Lab/jolt-atlas](https://github.com/ICME-Lab/jolt-atlas), [uiuc-kang-lab/zk-torch](https://github.com/uiuc-kang-lab/zk-torch), [zkonduit/ezkl](https://github.com/zkonduit/ezkl), [Plonky3](https://github.com/Plonky3/Plonky3). Read in a research pass.
