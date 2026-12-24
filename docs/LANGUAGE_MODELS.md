# Proving a small language model's reply: a plan

Written on 2026-12-22, and approved by the owner the same day with the recommended answer to each of
the [decisions](#decisions-for-the-owner). Figures marked as estimates are estimates.

**[Step 1 is measured](#step-1-measured), and misses the bar**: the integer model picks the real
model's top token at 74% of reply positions, where the bar is 85%. The owner chose to go on to
step 2 with that integer model. **[Step 2 is measured](#step-2-measured)**: the released wheel
proves one pass over a prompt and its reply, 128 tokens, in 2.2 minutes and 24.6 GB, as 10 proofs
of 21 MB in all.

**The accuracy has had a plan of its own since, and it is done**:
[`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md). The integer model now agrees with the
real one at 85.0% of reply positions, which is the bar, and proves at the same cost: 131 seconds,
25.1 GB and a proof of 22.4 MB. It holds the first position of every text as constants and has
weights of up to 12 bits, which the prover takes. Steps 3 to 5 below are still to do.

The plan below is as it was approved; where a report differs from it, the report says so.

## Step 1, measured

On 2026-12-22 and 2026-12-23. **The bar is missed, so by the plan's own rule it stopped here** until
the owner said how to go on. On 2026-12-23 the owner chose step 2 with this integer model.

| On 2,901 reply positions of 50 held-out texts | Same top token as the real model | Perplexity |
| --- | ---: | ---: |
| The real model | | 1.75 |
| Its weights in int8, everything else in real numbers | 84.3% | 1.97, 12% more |
| **The integer model**, `max_bits=16` | **74.2%** | **2.54, 45% more** |
| The bar | at least 85% | at most 15% more |

The figures are in `docs/measurements/language_models.jsonl`.

**What was done**

- **The files** were downloaded at the revision the plan names. The weights' SHA-256,
  `5af571cb…ab8c`, is the one Hugging Face gives for the file.
- **The model** is [`examples/smollm2.py`](../examples/smollm2.py), with a reader for bfloat16
  weights that runs nothing in the file. RMS normalization and shared key and value heads are both
  written with layers the package has, so the quantization spec did not change.
- **It is the model.** With the published weights it was held to tinygrad's own `Transformer` on
  100 texts: the same top token at 9,421 of 9,423 positions, and scores within 0.07 of each other.
  The reference holds keys and values in float16, which accounts for a difference of that size.
  `tests/test_smollm2.py` holds a small one to the same model written out in numpy.
- **The texts** are 100 questions written for this, in `tools/smollm2_questions.txt`, each in the
  model's chat template with the reply tinygrad's `Transformer` gives when it always takes its top
  token. 63 replies end within 128 tokens and 37 are cut there. A text has 45 to 128 tokens.
- **Quantized** on the 48 texts of even number, with `percentile="least error"` and `max_bits=16`:
  968 operations, 21 minutes, 14.7 GB. The plan said 50; [50 ran out of memory](#where-an-outside-user-got-stuck).
- **Measured** on the 50 texts of odd number with `tools/measure_smollm2.py`, at the positions
  whose next token is the reply's. The real model's top token there is always the reply's, since
  the reply is what it wrote.

**Why it misses: two causes, about equal to the whole of it**

1. **The weights.** One power-of-two scale for a whole weight tensor costs 16 points with nothing
   else rounded.
2. **The residual stream.** At the first token of every text, the stream has one channel near
   26,000 after block 20, and two more near 2,000 and 900. At the other positions half its values
   are below 15, and the largest is near 800. Sixteen bits that hold 26,000 have a step of 1 for
   everything else. Rounding the stream
   alone that way costs 9 points. Cutting the large value off is not a way out: the model then picks
   the real model's token at 0.2% of positions.

The other tensors, in int8, cost about 3 points more, if the two causes multiply.

**What would recover it**, simulated in real numbers with `measure_smollm2.py simulate`: the real
model with only its weights or only its stream rounded. These say what a remedy can give at most,
not what an integer model with it would score.

| Weights | Stream | Same top token | Perplexity |
| --- | --- | ---: | ---: |
| int8, one scale a tensor (today) | exact | 84.3% | 1.97 |
| int8, one scale a row | exact | 95.1% | 1.76 |
| int8, one scale for each 32 weights | exact | 96.6% | 1.76 |
| 10 bits, one scale a tensor | exact | 95.4% | 1.78 |
| 12 bits, one scale a tensor | exact | 99.1% | 1.75 |
| exact | 16 bits (today) | 91.1% | 1.83 |
| exact | 20 bits | 99.4% | 1.75 |
| int8, one scale a row | 16 bits | 89.4% | 1.83 |
| int8, one scale a row | 20 bits | 94.7% | 1.76 |
| 12 bits, one scale a tensor | 20 bits | 99.0% | 1.75 |

Either remedy for the weights, with a stream of 20 bits, would pass the bar with room for what the
other tensors cost. Each is a change to the quantization spec and to the prover, and none is
designed.

**The top score is often tied in int8.** At the reply positions the largest of the 49,152 scores is
shared at 10.1% of them when the scores are int8, at 3.6% at 12 bits, and at 0.03% before the sums
are rounded. The output's shift is 6, so it could be 13 bits wide at most. The top choice of
[the new operation](#the-new-operation) should compare the sums.

**The integer model's own replies** to 20 held-out questions, always taking its top token, read as
English and are about as sensible as the real model's, which are often wrong. None is the real
model's reply word for word, and they part after a median of 2.5 tokens. The integer model repeats
itself more. Two examples:

| Question | The real model | The integer model |
| --- | --- | --- |
| How many days are there in a week? | "A week is approximately 31 days." | "In a week, there are 7 days." and then the same sentence again to the end |
| What is the tallest mountain on Earth? | "The tallest mountain on Earth is Mount Everest, located in the Himalayas…" | "The tallest mountain on Earth is the Atlas Mountains, located in the Atlas Range, in the Atlas Range Range…" |

### Where an outside user got stuck

In the order met. Item 7 is fixed, and none of the others yet. Items 1 to 10 are from step 1, 11
to 17 from step 2, and 18 and 19 from the accuracy plan.

1. **tinygrad 0.14.0, as pip installs it, cannot import its own language model module.**
   `tinygrad.llm.model` imports `tinygrad.llm.kernels`, which the package leaves out. Here the one
   missing file was read from tinygrad's source at the pinned commit; an outside user has no
   reference to hold their model to without doing the same.
2. **tinygrad's `generate` fails on the CUDA backend** unless `JIT=2` is set. Its other NVIDIA
   backend works as it is.
3. **No reader for the weights.** The published file is bfloat16, and the example needed 20 lines
   for it.
4. **No RMS normalization.** It can be written as a layer normalization of twice the width, as the
   example does, in five operations where one would do. Nothing in the documents says so.
5. **No shared key and value heads.** Copies do it, in eight operations a block.
6. **Quantizing is slow to start.** The first run compiles a kernel for every shape and a test on
   four texts did not finish in 28 minutes. Later runs took 8 minutes for 12 texts and 21 for 48.
7. **With 50 texts, four at a time, quantizing ran out of 55 GB, twice.** With 48 it peaked at 14.7.
   The main process held 6.6 GB when it was stopped, in the step that chooses the scales. A last
   batch smaller than the others is the difference, but that it is the cause was not checked.
   **Fixed on 2026-12-23**: the quantizer stacked a row for each tensor in one kernel, which
   tinygrad cannot prepare for two thousand rows. See
   [the other plan's report](LANGUAGE_MODEL_ACCURACY.md#the-quantizers-memory).
8. **Nothing says the model was spoiled.** `st.quantize` reports an error for each tensor, and the
   stream's was large, but nothing warns that one position's values set the scale for all the
   others. The user finds out only by measuring, with a tool like the one written here.
9. **No way to see the integer model's sums**, or any tensor but its output, for a batch. The tool
   uses the package's inner functions for it.
10. **No helper to write a reply.** The tool's loop takes about 0.7 seconds a token for 20 prompts
    at once.
11. **The output layer cannot be cut, and it sets the memory.** It is one operation, 576 channels to
    49,152 at each of 128 positions, and proving it alone takes 22.8 GB. No way of cutting the
    chain lowers that. It grows with the text's length, so a longer text would not fit this machine
    as the model is written.
12. **`max_elements` does not know what a vocabulary costs.** The README's way of cutting counts
    tensor elements. The embedding reads a table of 49,152 rows, and the segment it put the
    embedding in, with three and a half blocks, took the most memory, 24.6 GB. Cut after the first
    attention layer, that stretch takes 14.4 and 11.1 GB as two segments.
13. **An embedding cannot be a segment by itself.** `st.segment` refuses it, and says why, but
    nothing says where to cut instead.
14. **The statement is 6.3 MB of scores.** Whoever verifies needs the int8 score of every token at
    every position, and has to find the largest themselves. Nothing in the package says "the reply
    is the model's choice".
15. **The largest score is tied where it matters.** In the second text proved, another token shares
    the largest int8 score with the reply's token at 10 of 89 positions, and 7 tokens share it at
    one. The proof cannot say which of them the model picks.
16. **A run's files are large.** 2.8 GB of values for one text, written before proving. The model's
    files are 381 MB.
17. **A proof is 21 MB**, about 2 MB a segment, where the README says about 1.2.

Met in the accuracy plan, and written up there:

18. **The first position spoils a decoder's integer model**, and the cure is in how the model is
    written, not in the package: hold what the first token computes as constants. Nothing in the
    documents says so yet.
19. **`weight_bits` is needed for a language model**, and nothing tells the user that int8 weights
    are what holds the model at 85%.

### What the owner decides next

Decided on 2026-12-23: **step 2 with this integer model**, reported [below](#step-2-measured). The
other ways on were to plan the accuracy remedies first, or to stop.

## Step 2, measured

On 2026-12-23, with `tinystark` 0.1.0a2 installed from the release's wheel into an empty Python
3.14 environment, with numpy and tinygrad 0.14.0 and nothing from the repository. No prover code
changed and no CI ran.

**The released package proves a pass of the integer SmolLM2 over a prompt and its reply.**

| One text of 128 tokens, `unreviewed-draft-1` parameters | |
| --- | ---: |
| Segments, cut the README's way with `max_elements=10_000_000` | 10 |
| Setting the chain up, once for the model | 15 s, at most 9.9 GB |
| Running the chain, which writes the values to prove | 12 s, 2.8 GB of files |
| **Proving** | **130 s and 128 s** |
| **Peak memory of the prover** | **24.6 GB** |
| **The proof** | **21.1 MB** |
| Verifying | 1.5 s |
| The commitment | 267 kB |

The plan's estimate was 1 to 4 minutes and under 25 GB. Times are single runs on a Ryzen 7 3700X,
16 threads. The figures are in `docs/measurements/language_models.jsonl`.

**What was done**

- **The model** was the integer model step 1 saved, read with `st.load_quantized`, which exports it
  again and checks every layer: 22 s. It was quantized in step 1 with the repository's package,
  whose files are the wheel's, byte for byte. Quantizing was not repeated with the wheel.
- **The script** is [`tools/prove_smollm2.py`](../tools/prove_smollm2.py). It imports `tinystark`
  and numpy and nothing from the repository.
- **Two texts** were proved under the one commitment, each a held-out question in the chat template
  with the integer model's own reply from step 1: "Name three fruits.", 122 tokens with the reply
  ending inside the length and the rest filled with the end token, and "How many days are there in
  a week?", 128 tokens with the reply cut at the length.
- **The chain's output was the model's** for both texts, score for score.
- **Verified and refused.** Each proof was accepted with its own token ids and scores. It was
  refused with one score changed, with one token of the reply changed, and as a proof of the other
  text.
- **RMS normalization and shared key and value heads** are written with what is released, so
  neither has to wait for step 3.

**Where the cost is**

| Segment | Proving | Peak memory, proved alone | Proof |
| --- | ---: | ---: | ---: |
| The embedding and the first three and a half blocks | 22 s | 24.6 GB | 2.9 MB |
| Three and a half blocks, each of seven more | 10 to 11 s | 13.4 GB | 2.0 to 2.1 MB |
| The last two blocks and the final normalization | 6 s | 9.1 GB | 2.1 MB |
| The output layer | 26 s | 22.8 GB | 1.0 MB |

The 30 blocks are about 90 of the 130 seconds, the embedding about 12 and the output layer 26. The
two layers that are as large as the vocabulary set the memory. The embedding's share can be cut away from the blocks beside it: in a second chain,
with a cut after the first attention layer, the embedding's segment took 14.4 GB and the rest of
that stretch 11.1. The output layer cannot be cut, so 22.8 GB is the least this model takes at 128
tokens with the release.

**What the proof says, and how little.** The statement is the committed model's int8 score for
each of 49,152 tokens at each of 128 positions. In both texts the reply's token has the largest
score at every reply position. It has it alone at 86 of 88 positions in the first text and at 79
of 89 in the second, where up to 7 tokens share the largest score. So a reader can check that the
reply is among the model's top choices, not that it is the choice. That is what
[the top choice](#the-new-operation) is for, and why it should compare the sums before rounding.

**What it means for step 3**

- The top choice would replace 6.3 MB of public scores with 128 ids.
- It adds to the output layer's segment, which is already the one that cannot be made smaller. Its
  design has to count that memory first.
- A proof says the reply is the integer model's. That model agrees with the real one at 74% of
  positions, so the accuracy remedies still stand before a demonstration is worth showing.

### What the owner decides after step 2

- **Plan the accuracy remedies**: finer weights and a wider stream, as a plan of their own, since
  both change the quantization spec and the prover. Chosen on 2026-12-23: the plan is
  [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md), and it proposes neither a wider
  stream nor a spec change for the stream. **Done the same day**: 85.0% agreement, at the cost of
  proving that step 2 measured.
- **Design the top choice**, step 3, with this integer model as it is.
- **Stop here.**

## The short version

The aim is to go through what someone outside the project would go through: install the released
`tinystark`, take an open language model from Hugging Face, and end with a proof that a reply was
that model's, which a third person checks without the weights.

The plan does that with **SmolLM2-135M-Instruct**, in five steps. The first two change no prover
code and cost no CI. They find out the two things nobody knows yet:

1. **Does the model survive quantization?** Language models lose more to int8 than classifiers do.
   Step 1 measures it before anything is built, and the plan stops there if it does not.
2. **Where does an outside user get stuck?** Every place where the package or its documents were
   not enough is written down as it is met, and that list decides what steps 3 to 5 build.

The package has most of a decoder already, from the work on Laya. What it lacks is small in number
and one piece is real prover work: the operation that says which token the model picks.

## The outside user's path

This is the procedure the plan walks through, in order. The right-hand column is what is known
today, before trying.

| # | What the user does | With `v0.1.0a2` today |
| --- | --- | --- |
| 1 | `pip install` the wheel from the release | Works; tried on 2026-12-22 |
| 2 | Downloads the model's weights and tokenizer from Hugging Face | Theirs to do; nothing in the package fetches a model |
| 3 | Reads the weights without running anything in the file | No reader in the package. `examples/laya.py` has one for float16 and float32; these weights are bfloat16. tinygrad's `safe_load` names bfloat16; not tried |
| 4 | Writes the model in tinygrad with `tinystark.real` | Embedding, rotary positions, masked attention and gated feed-forward layers are there. RMS normalization and grouped-query attention are not, as such: [see below](#what-the-package-has-and-what-it-lacks) |
| 5 | Checks their model against a reference | tinygrad has its own `tinygrad.llm.model.Transformer`, which reads these shapes. Giving it the same weights makes a reference with no other framework |
| 6 | Turns texts into token ids | Outside the package, and outside what a proof says. Any tokenizer |
| 7 | `st.quantize(model, samples, max_bits=16)` on some texts | Works for an encoder. Not tried on a decoder |
| 8 | `st.export`, `st.segment`, `st.setup`: a commitment for one length | Works for an encoder of this size |
| 9 | Generates a reply with the integer model, a token at a time | No helper. A loop over `quantized.evaluate`; slow but simple |
| 10 | Proves one pass over the prompt and the reply | The pass can be proved. **The statement cannot yet say "this token was the model's choice"** |
| 11 | Gives someone the commitment, the ids and the proof; they run `st.verify` | Works |

## The model

All of these are on Hugging Face, open to download without an account, as read on 2026-12-22.

| | SmolLM2-135M-Instruct | SmolLM2-360M-Instruct | Qwen2.5-0.5B-Instruct | GPT-2 |
| --- | --- | --- | --- | --- |
| Publisher | Hugging Face | Hugging Face | Alibaba | OpenAI |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 | MIT |
| Weights, as its file counts them | 134.5 million | 361.8 million | 494.0 million | 137.0 million |
| Blocks × width | 30 × 576 | 32 × 960 | 24 × 896 | 12 × 768 |
| Heads (key and value heads) | 9 (3) | 15 (5) | 14 (2) | 12 |
| Vocabulary | 49,152 | 49,152 | 151,936 | 50,257 |
| Normalization, activation | RMS, SiLU | RMS, SiLU | RMS, SiLU | layer, GELU |
| Positions | rotary | rotary | rotary | learned |
| `model.safetensors` | 269 MB, bfloat16 | 724 MB, bfloat16 | 988 MB, bfloat16 | 548 MB, float32 |
| Answers questions | yes | yes | yes | no: it continues text |

**Recommended: SmolLM2-135M-Instruct**, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.

- It is the smallest model here that is built the way today's open models are: Llama's
  architecture, with RMS normalization, rotary positions, a gated feed-forward layer and
  grouped-query attention. What is built for it carries to Llama 3.2, Qwen and the rest.
- It answers a question, which is what a demonstration of "this reply came from this model" wants.
- Its vocabulary is a third of Qwen's. The last layer of a language model is vocabulary × width at
  every position, so that matters to cost: 28 million weights here against 136 million.
- Outside its embedding it has 106 million weights. Laya's encoder, which proves on this machine,
  has 344 million.

GPT-2 would need the least new work, since it uses layer normalization and learned positions, which
are built. But it is a 2019 design that nothing current shares, and it only continues text.

The cost of choosing the smallest: it is a weak model. Its replies are often wrong, as its own model
card says. A proof says the reply is the model's, not that it is right.

## What the package has, and what it lacks

| A decoder needs | State |
| --- | --- |
| Token embedding, a model whose input is ids | Built (`st.embedding`) |
| Rotary positions | Built (`st.rotary`). Which channels pair up differs between implementations; to be matched to the reference in step 1 |
| Attention that looks only backwards | Built: a mask of `st.softmax_average`, here a triangle |
| Gated feed-forward layer, SiLU | Built: `st.product`, and SiLU as an activation table |
| 16-bit residual stream | Built (`max_bits=16`) |
| Chains of segments, 512 tokens | Built |
| A text shorter than the commitment's length | Simpler than for an encoder: no token can see a later one, so whatever fills the end changes nothing before it |
| **Grouped-query attention** | Probably expressible now: three query heads read one key and value head, which is a copy with `st.take` and `st.concat`. Not checked |
| **RMS normalization** | Not built as such. It may be expressible now: the layer normalization of a tensor joined to its own negation has a mean of zero, and is the RMS normalization of the tensor, at twice the width. Not checked. A constraint of its own would be layer normalization's with the mean left out |
| **The output layer**, 576 to 49,152 at every position | An ordinary dense layer. Its size is new: 6.3 million outputs at 128 tokens |
| **The model's choice of token** | **Not built.** This is the one new operation: [below](#the-new-operation) |
| A helper to generate a reply | Not built. Python only |
| A reader for bfloat16 weights | Not built. Python only |

### The new operation

A proof today states the model's output. For a language model the useful statement is which token
the model picks at each position. So the model's last layer would be a new one, here called the
**top choice**: at each position, the id of the largest of the 49,152 scores.

The model's public output is then one id for each position, and the statement is small:

> The committed model, reading these token ids, picks these ids at each position.

The reader, outside the proof, compares the pick at each position of the reply with the token that
follows it. This is how Laya's example leaves the markers to the reader: nothing in the model reads
at places the input chooses.

Three things about it are not settled, and step 3 settles them from step 1's measurements:

- **At what precision the scores are compared.** In int8, many of 49,152 scores will be equal at the
  top. The choices are 16-bit scores, or comparing the sums before they are rounded.
- **Ties.** A rule is needed that an honest run always meets: for example the lowest id among the
  largest.
- **The cost.** One comparison for each score at each position, each a range lookup: about 6.3
  million at 128 tokens, an estimate.

It is a prover change and a file format change: a new kind of layer in `model.json`, and a new
arithmetizer version. It gets the full treatment, and its own approval when it is designed.

## What a proof would say, and what it would not

**It would say:** the model with this commitment, given the prompt's and the reply's token ids,
picks each token of the reply at its position.

**It would not say:**
- that the committed model is SmolLM2. The commitment is to the integer model. Anyone with the
  quantized files can check the commitment against them, and how closely the integer model follows
  the original is measured, not proved;
- that the reply is right, or what the original model would have said. FlashProve's authors found
  the same of theirs: the integer model's top token differed from the floating-point model's at
  6.81% of positions;
- anything about how text became ids, or about the chat template around the question;
- anything about a reply made by sampling. The reply has to be made by the integer model itself,
  always taking its top choice;
- anything about security. No parameter set here is reviewed.

## Steps

Each ends with a report, as usual.

**1. The model in Python, and the measurement.** No prover change, no CI.
- Download the files [listed below](#what-would-be-downloaded).
- Write the model with `tinystark.real`, as `examples/smollm2.py`, with a reader for its weights
  that runs nothing in the file and refuses an array that is missing, left over or of another shape.
- Check it against tinygrad's own `Transformer` with the same weights: the same top token at every
  position of some texts, and scores equal to within float error.
- Quantize it with `max_bits=16`, at 128 tokens.
- **Measure**, on texts not used to quantize it:
  - how often the integer model's top token is the real model's;
  - the integer model's perplexity against the real model's;
  - which of the two breaks it, if it breaks: int8 weights, or the tensors' widths;
  - how often the top score is tied, at 8, 12 and 16 bits and before rounding.
- Read twenty of the integer model's own replies beside the real model's.
- Start the list of where an outside user gets stuck.

**If the bar is missed, the plan stops here** with the measurement written up. The likely cure, a
scale for each group of weights, is a change to the quantization spec and a plan of its own.

**2. Prove what the release can prove.** No prover change, no CI.
- In a clean environment with the released wheel and nothing from the repository, as an outside user
  would have it: set up the model as a chain and prove one pass over a prompt and a reply, with the
  scores at every position as the output.
- Measure time, memory, proof size and verifying time.
- This proof's statement is weak, and the report says so: it gives int8 scores, in which the top is
  often tied. Its use is the cost, and the list of where the user got stuck.
- If RMS normalization or grouped-query attention cannot be written with what is released, this step
  says which, and they join step 3.

**3. The top choice.** A prover change and a format change, with the full treatment.
- The design first, as a section of this document, with the owner's approval before any code: the
  precision, the tie rule, the constraint and its cost.
- Then the operation in Python and in the prover. Every condition gets a negative test in the same
  change, and each is removed in turn to see a test fail.
- A constraint for RMS normalization only if step 2 showed the doubled layer normalization costs too
  much.
- One pull request.

**4. A reply, proved end to end.**
- A helper that generates a reply with the integer model.
- A prompt and its reply proved under one commitment of 128 tokens. Verified in a fresh process from
  the commitment, the ids and the proof alone.
- Refused: a reply with one token changed, a prompt with one token changed, the picks of another
  reply, and the proof of another prompt.
- Measurements, and one longer commitment if the first fits easily.

**5. The documents, written from the list.**
- `examples/smollm2.py` as something a reader can follow from top to bottom.
- A page, "Proving a language model's reply", that takes an outside user through the eleven steps
  above, with each place they would have got stuck either fixed or said plainly.
- The README. A release, `0.1.0a3`, if the owner wants one; running it needs its own go-ahead.

## What would be downloaded

From `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct`, at the revision above, into
`~/.cache/tinystark/smollm2/`, outside the repository:

| File | Size |
| --- | ---: |
| `model.safetensors` | 269,060,552 bytes |
| `tokenizer.json` | 2,104,556 bytes |
| `tokenizer_config.json` | 3,764 bytes |
| `config.json` | 861 bytes |
| `special_tokens_map.json` | 655 bytes |
| `generation_config.json` | 132 bytes |

271 MB in all. The repository also holds `training_args.bin`, which is a pickle, and 1.7 GB of ONNX
files. None of those is fetched.

The files are untrusted data. The weights are read by a reader that runs nothing in them, the JSON
files are parsed as JSON, and Python that touches them runs with `-I`. Their SHA-256 hashes are
written down when they arrive.

**The tokenizer** is run with the `tokenizers` package in a scratch environment, as for Laya. It is
not a dependency of the package: a proof is about ids. The chat template is short enough to write
out by hand in the example, so nothing is needed to run it.

**No dataset is downloaded**, if the owner agrees: [decision 3](#decisions-for-the-owner).

## Cost

- **CI:** none for steps 1 and 2. One pull request and its merge for step 3, one for steps 4 and 5
  together, and one run for a release if there is one. Five or six runs in all.
- **This machine:** step 1 is minutes on the GPU. Step 2's proof, as an estimate from Laya's figures
  scaled by width: 1 to 4 minutes and under 25 GB at 128 tokens. The output layer is what the
  estimate knows least about.
- **Disk:** 271 MB of downloads, and a few GB of quantized model and proofs outside the repository.

## Exit test

- Someone with the released wheel, the files from Hugging Face and the page from step 5 can make a
  proof of a reply without reading this project's source.
- A third person verifies it from the commitment, the ids and the proof.
- A reply with any one token changed is refused.
- The integer model meets the bar the owner sets in [decision 4](#decisions-for-the-owner).

## Risks and things not known

- **Quantization may wreck it.** One power-of-two scale for each weight tensor is coarser than what
  published 8-bit language models use, which have a scale for every 32 weights. Step 1 is there to
  find out cheaply.
- **A layer may be refused.** The exporter refuses a layer whose sums could reach the field's size.
  Laya's layers, at width 1,024, passed. The output layer is new.
- **Ties.** If the top score is often tied even at 16 bits, the top choice has to compare sums before
  rounding, which is a larger design.
- **The doubled normalization.** If RMS normalization by way of layer normalization costs too much,
  or its bounds refuse a 16-bit stream at twice the width, it needs a constraint of its own, and
  step 2 cannot run until step 3.
- **The model is weak.** A demonstration with a wrong answer, correctly proved, is still what the
  proof is for, but it reads oddly. The 360M model is the next size up.
- **Generation is slow.** The integer model runs a whole pass for each new token. Estimated at
  seconds a token on the GPU; not measured.
- **Not checked:** whether tinygrad's `Transformer` takes weights given by name from a safetensors
  file, since it is written to read GGUF files; and whether `safe_load` gives bfloat16 arrays that
  numpy can read.

## Not in this plan

- Replies made by sampling, or a tolerance for a reply made by another engine.
- Texts longer than 512 tokens, and reusing work between one token and the next.
- Models past 500 million weights.
- A scale for each group of weights, 4-bit weights, and reading GGUF files.
- Hiding the weights.

## Decisions for the owner

1. **The model.** *Recommended: SmolLM2-135M-Instruct.* The 360M model answers better and would cost
   about three times as much to prove, an estimate from its size. Qwen's costs more again, mostly in its vocabulary.
2. **The download**: the six files above, 271 MB, from Hugging Face, kept in
   `~/.cache/tinystark/smollm2/`.
3. **The texts to quantize and measure with.** *Recommended: written here.* About 100 questions
   made for the purpose, half to quantize with and half held out, each with the real model's own
   reply. That needs no dataset, and it is what an outside user would do with prompts like their
   own. The other way is a public dataset, which would be a second download to approve.
4. **The bar for step 1.** *Recommended:* the integer model's top token is the real model's at 85%
   or more of held-out positions, and its perplexity is within 15% of the real model's. FlashProve
   reports 93% for a far larger model with 12-bit activations, so 85% for a small one with int8
   weights is a guess at what is reachable, and the owner may want it elsewhere.
5. **The length.** *Recommended: 128 tokens first*, enough for a short question and a reply of a
   sentence or two. The chat template takes about 30 of them, an estimate. 256 or 512 once it works.
6. **The tokenizer**: `tokenizers`, in a scratch environment and not as a dependency, as for Laya.

Not asked now, and asked when they come: the top choice's design and its format change at step 3,
any change to the quantization spec, and a release.
