# Proving a language model's reply

This page takes you from a question to a proof that a language model wrote a reply to it, with a
model you download yourself. It uses SmolLM2-135M-Instruct, a small model of Llama's design that
Hugging Face published under Apache 2.0, and [`examples/smollm2.py`](../examples/smollm2.py),
which does every step below in one file.

> [!WARNING]
> This is a research prototype and makes no security claim. Nobody has independently reviewed
> the constraints or the proof parameters. Do not rely on a proof from this code.

## What you get, and what you do not

At the end you hold three files: a commitment to the model, a statement and a proof. Together
they say:

> The committed model, reading these token ids, picks these tokens.

The reply is the model's when the proof is accepted and each token of the reply is the token the
model picks at the position before it. Anyone can check both without the weights and without
running the model.

It does not say:

- **That the committed model is SmolLM2 as published.** It is an integer model made from it. At
  85% of a reply's positions it picks the token the published model picks, so its replies are its
  own: usually close, sometimes different. That figure is measured, not proved.
- **Anything about text.** A proof is about token ids. Turning a question into ids and ids into a
  reply is the tokenizer's work, and yours to trust or check.
- **Anything about a reply made by sampling.** The model always takes its largest score.
- **Anything about a text longer than the commitment.** A commitment is for one length, 128
  tokens here, the prompt and the reply together.

## What you need

- **The release `v0.1.0a3` or later, or the repository.** Earlier releases do not have the
  argmax, which is what makes a proof say which token the model picks. The release is a wheel
  for Linux on x86-64, with the prover in it. The example and the checking tool are files of the
  repository, and each runs by itself beside the installed package.
- **A GPU that tinygrad supports**, or patience: writing a reply runs the integer model once for
  each token.
- **About 25 GB of memory** to prove, and 3 GB of disk for one proof's working files.
- **The `tokenizers` package below 1.0.** Release 1.0.0 has no `encode`. The command below asks
  for an earlier one.

## The short way

With the release, in a Python environment of your own:

```bash
pip install https://github.com/TtheBC01/tinystark/releases/download/v0.1.0a3/tinystark-0.1.0a3-py3-none-manylinux_2_34_x86_64.whl "tokenizers<1"
```

```bash
curl -LO https://raw.githubusercontent.com/TtheBC01/tinystark/v0.1.0a3/examples/smollm2.py -LO https://raw.githubusercontent.com/TtheBC01/tinystark/v0.1.0a3/tools/smollm2_questions.txt -LO https://raw.githubusercontent.com/TtheBC01/tinystark/v0.1.0a3/tools/verify_reply.py
```

```bash
python smollm2.py FILES "What is the capital of France?" --questions smollm2_questions.txt --draft
```

Or in a clone of the repository, with the prover built as
[the README](../README.md#working-in-the-repository) says:

```bash
uv run --with "tokenizers<1" examples/smollm2.py FILES "What is the capital of France?" --draft
```

`FILES` is the folder you downloaded the model into (step 2). The first run makes the integer
model, which takes about 40 minutes and is kept in `smollm2-work/`; later runs go straight to the
reply.
Without `--draft` the proof uses the `insecure-test` parameters, which are faster to try and can
be forged.

The rest of this page is the same thing a step at a time, with what each step costs and where
it can go wrong.

## Step by step

### 1. Install

`pip install` the release, as above: the wheel has the package and the prover. Or clone the
repository and build the prover, as the README says. Every `st.` call on this page is the same
either way.

### 2. Download the model

Two files from <https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct>, into one folder:

| File | Size | SHA-256 |
| --- | ---: | --- |
| `model.safetensors` | 269 MB | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| `tokenizer.json` | 2.1 MB | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |

These are the files of revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, which is what was
measured here. Nothing in the package fetches a model: how you download is up to you.

### 3. Read the weights

`read_safetensors` in the example reads the file in 20 lines of numpy: a header that says where
each array is, and the arrays' bytes. Nothing in the file is run. The weights are bfloat16, which
is the upper half of a float32.

**The package has no reader of its own.** Copy this one; it also reads float16 and float32.

### 4. Write the model with `tinystark.real`

The model in the example is tinygrad's `nn` layers inside the functions of `tinystark.real`. The
package has a layer for most of what Llama needs: an embedding, rotary positions, masked
attention, a gated feed-forward layer, and the argmax. Three things it does not have, and how
the example writes each:

- **RMS normalization** is the layer normalization of a tensor joined to its own negation
  (`RmsNorm`). Five operations where one would do.
- **Shared key and value heads** are copies: each head is taken out and joined once for each
  query head that reads it (`spread`). Eight operations a block.
- **The first position is held as constants.** This matters more than it looks. A language model
  writes one very large value into its residual stream at the first position alone. A tensor has
  one scale, so that value sets the scale for every position, and the integer model is spoiled:
  it agreed with the real one at 74% of positions before this, and 80% after. Every text of this
  model begins with the same token, so what the model computes there is the same every time, and
  the example works it out once from the weights (`SmolLM2.fix_first`). The model then reads a
  text without its first token. **Nothing in the package warns you of this.** If you write
  another decoder, do the same.

The model ends as tinygrad would write it:

```python
real.argmax(real.conv2d(h, self.output), axis=1)
```

and gives the ids, shape and type that `layer(h).argmax(axis=1)` gives. In the integer model the
two are one operation, which compares the layer's exact sums: nothing is rounded between, and of
two equal sums the lower id is picked.

### 5. Check your model against a reference

Before quantizing, make sure the model you wrote is the model. The example is held to the same
network written out in numpy the way Hugging Face's `transformers` computes it
([`tests/test_smollm2.py`](../tests/test_smollm2.py), `llama`), on a small model with random
weights, and other tests show that the comparison notices a mistake of each of several kinds.

**tinygrad's own language model cannot be the reference as pip installs it.** tinygrad 0.14.0
leaves out a file that `tinygrad.llm.model` imports. Write the reference out, as the test does.

### 6. Turn text into token ids

```python
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("FILES/tokenizer.json")
ids = tokenizer.encode(chat("What is the capital of France?"), add_special_tokens=False).ids
```

`chat` in the example writes the question as the model's chat template does. This step is
outside the package and outside the proof.

### 7. Quantize

```python
quantized = st.quantize(model, samples, percentile="least error", max_bits=16, weight_bits=12, batch=4)
```

`samples` are texts like those the model will read. The example has the real model answer 48
questions and uses those prompts and replies (`quantize`).

- **`max_bits=16` and `weight_bits=12` are both needed.** With int8 alone the integer model
  agrees with the real one at 80% of a reply's positions; with 12-bit weights at 85%.
- **It takes about 25 minutes**, most of it tinygrad compiling a kernel for every shape, after
  some 17 for the real model to write its 48 replies. It is done once: `quantized.save` keeps it
  and `st.load_quantized` reads it back.
- **Nothing tells you whether the integer model is any good.** `quantized.report` gives an error
  for each tensor, and for the argmax the share of positions where the two models pick
  differently on the samples. Measure on texts you did not quantize with before you trust it:
  [`tools/measure_smollm2.py`](../tools/measure_smollm2.py) is how the figures here were made.

### 8. Commit to the model

```python
chain = st.segment(quantized.description, max_elements=10_000_000)
commitment = st.setup(chain, "work/model", parameters="unreviewed-draft-1")
```

The model is too large for one proof, so it is cut into ten segments, each a proof of its own.
This takes 16 seconds and 10 GB. The commitment is for texts of 128 tokens.

- **Two segments set the memory, and neither can be cut smaller.** The first, with the
  embedding's table of 49,152 rows, needs 25 GB. The last is the argmax alone, 21.6 GB, and it
  grows with the length of the text.
- **An embedding cannot be a segment by itself**: `st.segment` refuses that cut. If you choose
  the cuts yourself with `cuts=`, cut after the first attention layer: in an earlier measurement
  that made the first stretch two segments of 14 and 11 GB.

### 9. Write the reply with the integer model

The reply has to be the integer model's own, since that is the model the proof is about.
`write_replies` in the example does it: the model reads the text so far, and its pick at the
last position is the next token.

**It is slow: about 8 seconds a token**, because the whole model runs again for each one.
Nothing is kept from one pass to the next. [`tools/reply_smollm2.py`](../tools/reply_smollm2.py)
does the same from a saved model, for several prompts at once.

### 10. Prove one pass over the prompt and the reply

```python
picks = st.run_chain(chain, quantized.to_input(ids), "work/run")
proof = st.prove_chain("work/model", "work/run")
```

`ids` is the whole text without its first token, filled to 127 with the end token. Writing the
pass's values takes 12 seconds, and proving about two minutes and 25 GB.

- **The working files are large**: 2.6 GB for one text, written before proving.
- **The proof is 22 MB**, about 2 MB a segment.

### 11. Check it, anywhere

```bash
python verify_reply.py commitment.json statement.json proof.bin
```

In the repository the tool is `tools/verify_reply.py`.

The example leaves the three files in `smollm2-work/model/commitment.json`,
`smollm2-work/run/statement.json` and `smollm2-work/run/proof.bin`, and prints this command with
them. It needs those three files and no model. It checks the proof, and that each token of the reply
is the model's pick at the position before it, and exits with 0 only if both hold. It takes
under a second. In Python the first check is `st.verify(commitment, public_input=ids,
public_output=picks, proof=proof)`.

A commitment is a hash. To know that it is the commitment of a particular model, you need that
model's files: `python -m tinystark check-commitment commitment.json work/model`.

## What it costs

For one text of 128 tokens, with the `unreviewed-draft-1` parameters, on a 16-thread desktop
processor with 60 GB of memory. Single runs.

| | |
| --- | ---: |
| The real model's 48 replies and quantizing, once | 40 minutes |
| Committing to the model, once | 16 s, 10 GB |
| Writing a reply | about 8 s a token |
| Proving | 126 s, 25.2 GB |
| The proof | 22.4 MB |
| Verifying | 0.7 s |
| The statement | 1.3 kB |

## Where it is still rough

Said plainly, so that you do not find out the slow way:

- **The integer model is not the published model.** 85% agreement at reply positions means a
  reply of 60 tokens usually departs from the published model's somewhere, and from there on is
  its own. Where the remaining difference comes from has not been found.
- **One length for each commitment.** A longer text needs another commitment and more memory.
  256 tokens was not tried: the argmax's table would double, and by that count it does not fit
  60 GB.
- **No way to look inside the integer model.** `quantized.evaluate` gives its output. Its other
  tensors are reachable only through the package's inner functions.
- **Replies are written slowly**, as above, and one that has not ended by the commitment's
  length is cut there: asked for the capital of France, the model was still listing sights at
  token 128.
- **The example is not in the wheel.** It and the checking tool are single files to fetch from
  the repository, as above.

## Where the details are

- [`docs/LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md): the plan this page ends, with every
  measurement and each place an outside user got stuck.
- [`docs/LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md): why the first position is held
  as constants and the weights are 12 bits wide.
- [`docs/SEGMENTED_PROVING.md`](SEGMENTED_PROVING.md): chains of segments.
- [`docs/QUANTIZER.md`](QUANTIZER.md): how a model in real numbers becomes an integer one.
