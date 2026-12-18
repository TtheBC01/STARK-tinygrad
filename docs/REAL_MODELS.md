# From DeiT-Tiny to real models

Milestone 22 proved a pre-trained model of 5.7 million weights. Useful models are larger by one to
three orders of magnitude and use operations this package does not have. This document lists what is
missing, and notes what Anthropic's FlashProve, which proves a 400-billion-weight model, does that
bears on it.

It is a proposal, written on 2026-12-17. Nothing in it is built or decided. The sizes are judgement,
not measurement.

## Model families

| Key | Family | Examples |
| --- | --- | --- |
| E | Text encoders and classifiers | BERT, ModernBERT, Laya (421M), sentence-embedding models |
| D | Decoder language models | Llama 3.2 1B and up, Qwen, Mistral, Gemma, Phi |
| M | Mixture-of-experts decoders | Mixtral, Qwen-MoE, DeepSeek, Llama 4 |
| V | Vision beyond classification | segmentation, detection, diffusion U-Nets, EfficientNet |
| S | Speech | Whisper |

## What is missing

Size: S is a few days of work, M a milestone, L more than one milestone. "Prover" says whether the
Rust prover, the constraints and the formats change; Python-only changes are cheaper to test.

### Scale: without these, no real model fits

| # | Gadget | What it does | Needs it | Prover | Size |
| --- | --- | --- | --- | --- | --- |
| 1 | **Segmented proving** | Prove a model as a chain of segments of a few layers each, each its own proof, linked by a commitment to the activations that cross each boundary. Memory is bounded by the largest segment, not the model. Weights are loaded a segment at a time. | Everything above DeiT-Small | yes | L |
| 2 | **Cheaper rescales** | Rescales hold two thirds of DeiT-Tiny's committed cells. Options: saturation without a selector (already noted); a clamp written into the lookup key, as FlashProve does (low byte, plus a clamped high part); merging a rescale with the activation lookup after it. | All | yes | M |
| 3 | **Accumulators in limbs** | A dot product must stay below 2^30 in M31. At int8 the worst-case fan-in is just under 2^15. Wider activations or weights shrink that fast. Split accumulators into limbs, as `DESIGN.md` already names as the later fix. | D, M; E with wider numbers | yes | M |
| 4 | **Weights paid once per batch** | Weights sit in preprocessed columns, so each proof pays for all of them. Proving many inputs per call amortizes that; milestone 8 does it for runs of one model. It must still work with segments. | All | yes | M |
| 5 | **A faster backend** | The prover runs on the CPU. Whether Stwo 2.3.0 has a GPU backend that fits a 10 GB card is not known. Switching library or version needs the owner's approval. | Models above about 100M weights | yes | L, uncertain |

### Numbers

| # | Gadget | What it does | Needs it | Prover | Size |
| --- | --- | --- | --- | --- | --- |
| 6 | **Wider activations** | 12 to 16 bits between layers, with wider tables: SiLU or GELU keyed by 16 bits, and a softmax table finer than 256 entries of 8 bits. Static int8 is known to wreck large language models. FlashProve uses 12-bit activations and 16-bit table keys. | D, M; likely E | yes, and a spec change | L |
| 7 | **Group-wise weight scales** | A scale for each block of 32 to 128 weights, as GGUF Q8_0 and Q4_K, GPTQ and AWQ store them. Accumulate per group, rescale, then sum. This lets a published quantized checkpoint be imported as it is, rather than quantized again. | D, M | yes, and a spec change | M to L |
| 8 | **4-bit weights** | Weights in −8 to 7. Within int8 already; it pays off only with item 7. | D, M | small | S |

### Operations

| # | Gadget | What it does | Needs it | Prover | Size |
| --- | --- | --- | --- | --- | --- |
| 9 | **Token embedding** | The input is token ids; each position reads a row of the embedding table by its id. The table is large: 51M weights in Laya, 525M in Llama 3 8B. | E, D, M | yes | M |
| 10 | **Attention masks** | Softmax over a public subset of keys: causal (decoders), a sliding window (ModernBERT: 128 tokens in two layers of three), padding (any text shorter than the window). | E, D, M | yes | M |
| 11 | **Rotary positions** | Pairs of query and key channels are rotated by public cosines and sines that depend on the position: a 2 × 2 product with constants that change along the positions. | E (ModernBERT), D, M | yes | M |
| 12 | **Elementwise product of two computed tensors** | Gated feed-forward layers: SwiGLU, GeGLU. Also a router's gate in MoE, and squeeze-and-excitation blocks. Milestone 18 proves dot products of computed tensors; this is a simpler shape of the same check. | E, D, M, V | yes | S to M |
| 13 | **RMS normalization** | Layer normalization without the mean. A variant of milestone 20. | D, M | yes | S |
| 14 | **Grouped-query attention** | Several query heads read one key and value head. Probably expressible now with `st.take` and `st.concat` (copies are cheap), or by a mapping of groups in `st.channel_dot`. Not checked. | D, M | perhaps none | S |
| 15 | **Next-token check over a window** | One forward pass over the prompt and the reply, with a causal mask, proving that each reply token is the integer model's top choice at its position. No KV cache is needed. The output layer is vocabulary × width, the largest layer in the model (525M weights in Llama 3 8B), at every reply position. | D, M | yes | M |
| 16 | **Expert routing** | Top-k over router logits, then the chosen experts' weights read by a computed index. In a fixed-layout AIR the simple way proves every expert, at the cost of all of them; proving only the active ones needs weights looked up by expert. | M | yes | L |
| 17 | **Masked mean over positions** | The pooling a sentence encoder ends with, over the real tokens only. Probably average pooling with a public count. | E | small | S |
| 18 | **Upsampling, transposed convolution, dilation** | Nearest upsampling is a copy, which the copy table already proves. The other two change a convolution's wiring. | V | yes | S to M |
| 19 | **Recurrent and state-space layers** | LSTM, GRU, Mamba. Scans of elementwise products over long sequences. Not proposed. | S, others | yes | L |

### What given models need

| Model | Weights | Needs |
| --- | --- | --- |
| Laya (ModernBERT-large classifier) | 421M | 1, 9, 10, 11, 12, 17, and its head; likely 2 and 6 for cost and accuracy |
| Whisper tiny | 39M | 9, 10, 15; conv1d works as conv2d of height 1; cross-attention looks expressible with `st.channel_dot` |
| Llama 3.2 1B | 1.24B | 1, 3, 6, 9, 10, 11, 12, 13, 14, 15; 7 to import published weights |
| Mixtral, Llama 4 | 47B, 400B | all of the above, 16, and 5 |

Item 1 comes first whatever the target: every model in the last table is past what one proof can hold
on this machine.

## Notes from FlashProve

Read on 2026-12-17: Anthropic's [post](https://www.anthropic.com/research/provable-inference) of
2026-11-02, and the guides and integer-model document of
[anthropics/FlashProve](https://github.com/anthropics/FlashProve), version 0.16.0, Apache 2.0. The
technical report (`paper/paper.pdf`) was not read.

### What it is

- It proves Llama 4 Maverick (400B weights in a mixture of experts, 17B active per token, 4-bit) at
  about 110 tokens a second on one H100, in batches of 24 requests of up to 1,024 tokens. That is 70 to
  95 times what vLLM takes for the same requests.
- A proof is about 19 MB and takes 17 s to verify on 24 CPU threads.
- It hides the weights (zero-knowledge); the architecture is public.
- The proof system is a hash-based interactive oracle proof over Goldilocks (p = 2^64 − 2^32 + 1) and
  its cubic extension. It uses sum-check and lookups, with a proximity test, made non-interactive with
  BLAKE2b and Fiat–Shamir. It is not an AIR over M31.
- The verifier's soundness is proved in Lean. The C++ verifier and the CUDA prover are only tested
  against it.

### What carries over

1. **Prove after the fact, one forward pass per request.** The prompt and the reply go through the
   model once, with a causal mask, and every reply position is checked. There is no KV cache and no
   step-by-step decoding. This is item 15.
2. **Segments are how it fits on one GPU.** Weights are split into segments of layers, proved one at a
   time and streamed from 290 GB of host memory. This supports making item 1 the first step.
3. **Work grows with the weights a token uses, not the model.** For a mixture of experts, cost follows
   the experts that ran. That comes from sum-check, where work follows the weights read. An AIR with
   a fixed layout pays for every weight it might read. `DESIGN.md` planned sum-check as a backend
   behind the same three entry points, and milestone 7 said to look again when transformers came. At
   real sizes that question returns. Any change of library needs the owner's approval.
4. **The integer model is a written specification with exact formulas.** It defines rounding,
   clamping, an integer square root and the order of operations. The model is a partial function:
   its range conditions are stated, the prover refuses inputs outside them, and worst-case bounds are
   computed from the weights at commitment time. `QUANTIZER.md` and the static bounds at export do the
   same here.
5. **Tables.** FlashProve defines each table by exact float64 steps, so that every machine builds the
   same one; it found that common math libraries can disagree. Here the tables are stored as
   integers in the model and committed, so verification does not depend on a math library. Keep it
   that way.
6. **The number widths it found necessary.** 12-bit activations, weights up to 13 bits after the norm
   gains are folded in, 16-bit table keys, sums of squares up to 2^78 held in byte limbs, and a 64-bit
   field. These are items 3 and 6. Its clamp, written into a lookup key, saturates and checks a
   range in one lookup; that is an idea for item 2.
7. **Norm gains are folded into the next weights**, and the RMS norm's √d goes into the weights too.
   This is the approach milestone 20 took for layer normalization.
8. **A proof is about the integer model, and served text is not.** The integer model's top token
   differs from the floating-point model's at 6.81% of positions in FlashProve's measurement. No
   honest reply from two stock engines passed the exact-match check (0 of 96). FlashProve added a
   looser "clipped gap" policy, which it says vouches for much less. For generated text this project
   would face the same choice: generate with the integer model itself, or accept a tolerance and
   state plainly how weak it is.

### For the soundness audit

- **Say what a yes means, and what it does not.** FlashProve's `known-limits.md` lists both,
  including that a proof does not show which real model the provider committed to.
- **Malleability.** Some bytes of an honest FlashProve proof can be changed and it still verifies,
  for the same true claim. Check whether this prover's proofs are malleable, and say so either way.
- **A catalog of lying proofs at full size.** FlashProve tried 57 lying proofs at full size and notes
  how narrow that is. The breakage runs here are similar; the audit could collect them into one list
  that states which constraint each one hits.
- **The commitment binds everything.** FlashProve's commitment ID covers the configuration, the
  table digests and the weights. Check that this project's commitment binds every table, parameter
  and shape the verifier uses.
- **Printed bits are not a security level.** FlashProve says this of its own figures. The figure
  `MEASUREMENTS.md` gives here, about 122 bits less the log of the committed cells, is likewise
  unreviewed arithmetic.
- **Fiat–Shamir.** FlashProve names two published attacks on Fiat–Shamir, ePrint 2025/118 and
  2026/1838, that it has not examined against its protocol. Look at whether they apply to Stwo as
  used here.

### What does not carry over

- **Hiding the weights.** Stwo's core does not provide zero-knowledge, so private weights would need a
  change of proof system.
- **A Lean-proved verifier.** It is the strongest assurance FlashProve has, and is out of reach for
  this project as it stands.
- **The hardware.** FlashProve's prover needs an H100 with 80 GB, 290 GB of host memory beside it, and
  CUDA. This project's development machine has 60 GB of memory and a 10 GB card.
