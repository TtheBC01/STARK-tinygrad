# Soundness audit, December 2026

An audit of the verifier, of every constraint, and of the Python exporter and quantizer, at commit
`c3be10c` (arithmetizer `stark-tinygrad-air/m21`, proof format 3), done on 2026-12-17. The findings were
fixed the same day. After that the verifier's three files were [tried with random ones](#random-files),
which found more to fix, and [two papers on Fiat–Shamir](#the-two-papers-on-fiatshamir) were read.

**This is an internal audit, and not the outside review the design asks for.** It was done by the same
AI assistant that wrote most of the code, so a misunderstanding behind a constraint could also be
behind its audit. It makes no security claim.

## Result

**No way was found to prove a false output.** Every constraint was read against the statement it is
meant to enforce, every numeric bound was worked out again, and a search for second answers found none.

The verifier had six things to change. The first is a real gap in soundness, though no model proved so
far is large enough to reach it.

| # | Finding | Severity | Kind |
| --- | --- | --- | --- |
| 1 | Nothing limits the number of lookups, and the lookup argument fails at 2^31 − 1 | **High for larger models**; out of reach today | Soundness |
| 2 | `st.verify` returns `True` under the forgeable test parameters and says nothing | Medium | Misuse |
| 3 | One proof has many encodings that are all accepted | Low | Malleability |
| 4 | The command-line verifier and numpy can read one `io.npz` differently, in five ways | Low | Misreading |
| 5 | The security arithmetic counts too few opened values | Low: about 0.2 bits | Arithmetic |
| 6 | The design promises a command to check a commitment against its model, and there is none | Low | Missing tool |
| 11 | A commitment written by hand, with a number far outside the spec, stops the verifier with a crash where it should be refused | Low: never accepted | Robustness |

All seven are fixed. No constraint, arithmetizer or file format changed, and every commitment and proof
made before is still accepted. Number 11 and the fifth way of number 4 were found by random files, after
the first six were fixed.

The exporter and quantizer had [four more](#the-exporter-and-the-quantizer), all fixed. None of them
could make a false proof acceptable: at worst, `st.quantize` gave an int8 model of something other than
the model it was handed.

## Findings

### 1. Nothing limits the number of lookups

A lookup adds `1 / (z − value)` to a sum in a field of characteristic p = 2^31 − 1. If a value that is
in no table is looked up exactly p times, its terms add up to p / (z − value) = 0, and the sum balances
as if it had never been looked up. Every range check in the system rests on that not happening, so a
proof must hold fewer than p lookups.

No code checks this. The verifier accepts table lists of up to 1,024 operations in tables of up to
2^26 rows. A table list with 2^37 range lookups, 64 times p, passed `validate` when tried.

- **Today:** DeiT-Tiny makes 117,679,104 lookups, a little over a twentieth of p. 80,510,976 are range
  lookups. Smaller models make fewer. Nothing proved so far is affected.
- **Soon:** a model some 18 times DeiT-Tiny's size in one proof crosses the limit. By rough scaling,
  Laya is past it. Segmented proving would keep each segment below it, if the limit is checked.
- **What an attack would take:** the same bad value in exactly p lookups of one proof. No such forgery
  was built; it would need a proof far larger than this machine can make.

**Fixed** in `validate_bus_entries`. It counts everything the tables put on the bus, emissions as well as
reads, from the constraints themselves, adds the public values, and refuses a total of p or more. That
is more than the argument needs, and a new table cannot be forgotten. DeiT-Tiny has 134,270,952, a
sixteenth of the limit. Setup makes the same check before it builds anything. That early one saves time
and has no test of its own; the one in the verifier has.

### 2. `st.verify` says nothing about forgeable parameters

`st.setup` warns when it falls back to `insecure-test`. `st.verify` does not: given a commitment that
names those parameters, it returns `True`, with no warning. Someone who is sent a commitment and a
proof has no sign that the proof could be forged. The command-line verifier prints the parameters'
name, but says nothing of what it means.

**Fixed.** `st.verify` raises the same `InsecureParametersWarning` when it accepts such a proof, and the
command line says in words that anyone can forge one.

### 3. One proof has many encodings

`proof.bin` writes numbers in a variable length. The decoder also accepts them padded: 5 may be written
`05` or `85 00`. A proof altered that way was accepted. The statement proved is the same, so this
forges nothing, but anyone can turn a proof into a different file that is also accepted. A caller that
used a proof's hash to recognize it would be misled. The design says a proof must have one byte
string, and two checks already exist for that reason; this way round them was missed.

**Fixed.** `Proof::from_bytes` encodes the decoded proof again and refuses it if the bytes differ.

### 4. `io.npz` can read differently in numpy

Five files were made that the verifier accepted while numpy showed another output. The first was found by
the audit, three while fixing it, and the fifth by [random files](#random-files) after that fix.

**A key twice.** The `.npy` reader takes the first value of a key that its header repeats. numpy takes the last. A file
whose header gives the element type twice, first int8 and then uint8, was accepted: the verifier
checked an output of −3, and numpy showed 253.

**A member without `.npy`.** Beside `y.npy`, an archive may hold a member called `y`. The verifier read
the first, and numpy gives the second.

**Two directories.** A zip file says at its end where its directory is, and may say so twice, the second
time in a record for large archives. The zip library here read the one, and numpy the other.

**A directory inside the directory.** The same, with the second directory hidden in a field of the first
one's last entry, so that nothing else in the file looks out of place.

**A pickle in front.** A zip reader finds an archive from its end, and skips whatever is before the first
member. numpy looks at the first bytes instead: a file that does not begin as an archive is a pickle to
it. By default it refuses to load one. Called with `allow_pickle=True` it loads it, and shows whatever
the pickle holds: another output, in the file that was made. Loading a pickle can also run code. The
first fix did not close this.

`st.verify` is not affected, because it writes that file itself from the arrays it is given. It
concerns someone who runs the command-line verifier on an `io.npz` from a prover, then opens the file
with numpy.

**Fixed, twice.** The first fix took a header with its three keys, once each, and an archive with one
directory, at its end, whose members are each named once, as `<key>.npy`. Random files then showed it
still accepted files that numpy refuses to open, and the pickle above. Now every byte of the file has to
be accounted for: the members one after another from the first byte, each with its own header saying
what the directory says of it; then the directory, in the same order; then the end record. Nothing may
be compressed, encrypted, commented or named in a field, and where a zip64 record is present the end
record must agree with it. What the zip library returns for a member is also compared with the bytes
this walk found.

The first fix had a fault of its own, which was never committed. It refused a zip64 record unless the
end record's fields were full, and numpy writes one for any archive over 2 GiB, where they are not. An
honest archive between 2 and 4 GiB would have been refused. Archives that numpy wrote of 2.4 and 4.8 GiB
are read now.

### 5. The security arithmetic counts too few opened values

Where a column is opened at two points, Stwo adds a third term to the batch, to check that a short
column repeats as it should. `prover/examples/measure.rs` counts the values in the proof, so it misses
those. For DeiT-Tiny's shape that is 399 on top of 2,153, which lowers the batching round from 93.3 to
93.1 bits.

**Fixed** in the measuring program and in `tools/soundness_model.py`. The figures in
[`MEASUREMENTS.md`](MEASUREMENTS.md) were not measured again, and now say that they are slightly high.

### 6. There is no command to check a commitment

[`DESIGN.md`](DESIGN.md#reproducibility) says the project ships a command that recomputes a model's
commitment and compares it with a published one. It does not. That comparison is the only thing that
ties a proof to a particular model, for anyone who did not make the commitment. Running `st.setup` on
the model's files and comparing the two `commitment.json` files by hand does the same.

**Fixed.** `python -m stark_tinygrad check-commitment <commitment.json> <model dir>`, or
`st.check_commitment`, runs setup on a copy of the model's files and compares. It is in the Python
package, so the prover still has three entry points.

### 11. A number far outside the spec crashes the verifier

A rescale table gives two widths, and the check that they are within the spec added them first. In a
release build a sum of 32-bit numbers wraps round, so a width of 4,294,967,295 beside one of 11 passed
as 10. The verifier then stopped at an assertion further on, with exit code 101 and a message from
inside the program, where 1 and `REJECTED` are what it promises. Nothing was accepted. A count of a
table's rows could wrap the same way, for numbers no layer has.

Only a commitment written by hand has such numbers, and a commitment is not something a prover supplies.
Found by [random files](#random-files).

**Fixed.** The widths are compared one at a time, and the count cannot wrap. Both are refused as an
unusable commitment.

Known, and left as it is:

- **`info` in a commitment is not checked.** It describes each operation for a person reading the file.
  The verifier does not use it, and a proof is accepted whatever it says. The table list and the root
  are what a proof is bound to. `check-commitment` does compare `info`, since it compares the whole file.
- **Keys the verifier does not know** are ignored in a commitment's `config`, and a missing
  `lifting_log_size` is read as none. Neither changes what is verified.

## What was checked

### The statement

An accepted proof says that the committed integer model, on the public int8 input, gives the public
int8 output. It does **not** say:

- **which model was committed.** A commitment is a hash of tables. Whoever relies on one must trust
  where it came from, or run setup on the model's files and compare.
- **what the numbers mean.** The scales of the input and output, the class names, and how a photograph
  became int8 values are not in the commitment.
- **how close the int8 model is to the original.** That is measured, not proved.
- **anything about privacy.** Proofs hide nothing.

### The verifier's own checks

All of those listed in [`DESIGN.md`](DESIGN.md#what-the-verifier-must-check-itself) are there and in a
sound order. The parameters, the table list and both public tensors enter the transcript before any
challenge. The main trace is fixed before the lookup and matmul challenges, and the claimed sums before
the interaction trace. The sums that cross the bus for a matmul check are committed after the
challenges, but the constraints leave the prover no choice in them.

### The constraints

| Table | Why its output is the only one |
| --- | --- |
| Rescale | q and r are range-checked to at most 30 bits together, so the equation holds over the integers. Both selector bits at once give a distance of −257, which its range check refuses. |
| Add, scaled add | Both inputs are int8 by their lookups. The largest shifted sum is 2^29. |
| Matmul check, dot check | Inputs, weights and accumulators are fixed before the challenge. Each group of outputs has its own powers of it. |
| Softmax | Every distance from the claimed largest score is a table entry, and one selected score equals it. The total is at least 1. |
| Division | r and 2 · total − 1 − r are both non-negative. With at most 8,192 keys the two sides differ by less than p. |
| Layer normalization | The two conditions together leave one quotient, at the saturation bounds too. Setup keeps every term below 2^30, so a negative distance cannot pass as a small one. |
| Root | The equation holds modulo p and modulo 256, and its sides differ by far less than 256 · p. |
| Max pooling | The claimed largest is at least every element, and equals one that was read. |
| Copy, constant, activation, exponential, range | Only lookups; every entry is preprocessed. |

Padding rows read and emit nothing that counts. Each tensor element is emitted by one row, and reads
it as often as its committed count, so readers see one value.

### The search for second answers

Each gadget's equations were written again from the constraints, over the field, and every candidate
answer was tried: at zero, at the rounding and saturation edges, at the largest values setup allows,
and at random.

| Gadget | Cases | With a second answer |
| --- | --- | --- |
| Rescale and saturation | 420 | 0 |
| Add | 511 | 0 |
| Softmax's largest score | 3,000 | 0 |
| Softmax division | 11,359 | 0 |
| Layer normalization's quotient | 6,000 | 0 |
| Layer normalization's root | 900 | 0 |

The search can find forgeries. Without the check modulo 256, the root had a second answer in all 900
cases, and a rescale two bits past the limit had one in all 3 tried.

### Setup

The code that turns a model's files into preprocessed columns was read for every table: wiring, groups,
padding, shared tables, bus ids and read counts. It recomputes each convolution's and pooling's wiring
from the declared shape and refuses files that disagree.

### The proof library

How this project calls Stwo 2.3.0 was checked, along with the parts of its verifier that a caller could
misuse. Wrong numbers of opened values, queries or layers are refused, by an error or by a panic that
counts as a rejection. Short tables are "lifted" to the height of the tallest; a prover that fills the
copies differently gains nothing, because each copy must satisfy every constraint by itself.

## The exporter and the quantizer

A fault here cannot make a false proof acceptable: the verifier reads nothing that Python wrote but the
commitment. What it can do is commit a model other than the one intended, and then prove correct
statements about that. So the questions were whether the files say what the model computes, and whether
the int8 model is of the model that was handed in.

Read in full: `export.py`, `trace.py`, `run.py`, `quant.py`, `evaluate.py`, `ptq.py`, `real.py`,
`quantizer.py` and `bridge.py`.

### Findings

| # | Finding | Severity |
| --- | --- | --- |
| 7 | `st.quantize` compared its record with the model on the first batch of samples only | **Medium** |
| 8 | That comparison allowed a share of the largest output, so an offset could hide a difference | Low |
| 9 | A table entry of 1.9 in a `model.json` was read as 1 | Low |
| 10 | A description read back from its files was refused by `st.run` | Low: fails safe |

**7.** The quantizer calls the model once, notes its layers, and follows the notes from there on. A model that
does something else to other inputs, as one that branches on its data may, was quantized as whatever it
did to the first batch. The report did not show it, because it compares the int8 model with the notes.
Now every sample is compared, which costs one more pass of the model over the samples.

**8.** The comparison allowed a thousandth of the largest output. With an offset of 2,000 on every output, a
model that the recorder had misread by 0.58 passed, where its outputs vary by 1.7. Such a misreading is
possible: `h += 1` changes a tinygrad tensor and leaves it the same object. Now the allowance is a
thousandth of how much the outputs vary.

**9.** The prover refuses such a file. Only the Python reader rounded it. It now refuses it too.

**10.** The files do not say that an activation was left out, or the shape of a join. `st.run` compared the
two descriptions too literally. It now compares what is computed.

Known and left as it is: layer normalization in the int8 model leaves out `eps`. Where a position's
channels hardly vary, the two models differ. The report's error shows it, and the function's description
now says so.

### How it was checked

- **A separate reader of the files.** A program that shares no code with the package works out a model from
  `model.json` and `weights.npz`, in Python integers. 180 random graphs, with every kind of
  operation, gave the same output there, in `st.run` and in `st.evaluate_batch`. 36 of them were proved:
  each proof was accepted for that output, and refused with one element changed.
- **100 random real models** through `st.quantize`, with normalizations to fold, residuals, joins,
  attention and constants. Against the original model, the int8 outputs were off by 2% of their spread
  in the median, and 5% at worst. A mistake in folding or in scales would be far larger.
- **Trying to mislead it:** changing a tensor in place, changing weights after export, files with other
  numbers in them, and inputs outside the calibrated range.

## Random files

The verifier reads three files, and two of them come from whoever made the proof. Each was altered at
random, many times, and given to the command-line verifier.

**`io.npz`, against numpy.** An honest file was altered in the ways the two formats allow: two
directories and end records that name either, members twice or under names that could be taken for
another's, extra fields, flags, other compression, comments, bytes in between, headers with keys
repeated or spelled differently, and plain changes to bytes. For each file the verifier accepted, numpy
had to read exactly the proved values.

| Reader | Files | Accepted while numpy showed other values | Accepted while numpy refused the file |
| --- | --- | --- | --- |
| Before the audit | 30,000 | 137 | 2,031 |
| After the first fix | 150,000 | 0 (1 kind with `allow_pickle=True`) | 750 |
| Now | 750,000 | 0 | 0 |

About one file in thirty is still accepted. Those differ from the honest file only where no reader
cares: dates, the version that wrote it, the order of members, spaces in a header.

**The proof and the commitment.** 340,000 files: proofs with bytes changed, cut or added, random bytes,
and commitments with numbers, names and whole parts replaced. The verifier had to answer each with
`ACCEPTED` or `REJECTED`, within 30 seconds and 2 GiB, and accept nothing that says something else than
the honest file. Before the fix of number 11, three of the first 20,000 crashed it. Since, none did,
none ran long, and the only commitments accepted with a change were changed in `info` or in a key that
is not read.

About one altered proof in 2,400 makes Stwo's own verifier panic, at three places in its code that take
a list in the proof to be as long as it should be. The verifier here catches that and answers
`REJECTED`, as the design requires.

Not covered by this: a file a person would write to deceive another reader than numpy, and any
agreement between the verifier and numpy on files larger than the test's.

## The two papers on Fiat–Shamir

Both were read on 2026-12-17, from copies the project owner supplied. This is a reading by the same
assistant, and not a cryptographer's opinion.

**ePrint 2025/118**, Khovratovich, Rothblum and Soukhanov, *How to Prove False Statements: Practical
Attacks on Fiat-Shamir*. For the GKR protocol with a commitment to the witness, made non-interactive
with any hash function, it builds a circuit of which a false output can be proved. The circuit works
out, inside itself, the challenge its own proof will be given, from a digest of the circuit handed to it
as its witness. Its output is then made to pass the one check done at that challenge. A second
construction puts such a back door into any circuit without changing what it computes.

The paper names what made this possible: the party choosing the circuit is the adversary, the circuit is
rich enough to compute the hash, and GKR does not commit to the computation's intermediate values, so
the challenge can be known before anything depends on it.

*Does not apply as described.* There is no GKR here. The prover commits to every column of every table,
which is all the values of the computation, and the first challenge is drawn from a transcript that
already holds that commitment. A model that worked out its own challenge would have to hash a
commitment to its own working. That is a fixed point of the hash, which the paper's construction does
not give.

What cannot be said is that the models here are too simple. Whoever publishes a commitment chooses the
model, and layers of table lookups and additions can compute a hash function. The argument above rests
on what is committed, and not on what a model can express.

**ePrint 2026/1838**, Fenzi, *How to prove more false statements: Fiat–Shamir limitations on
(generated) R1CS*. It carries the attack over to protocols that do commit to everything, variants of
Spartan and Aurora, where the constraint system is *generated*: the statement names a program, the
verifier runs it to get the constraints, and the transcript holds the program and not what it produced.
The adversary's program works out the proof's first messages and challenges, and then produces a false
constraint system under which they verify. The paper states the remedy and proves it: put the generated
statement into the transcript, and soundness is that of the protocol without generation.

*Does not apply as described,* because the remedy is what the verifier already does:

- Before any challenge the transcript takes in the proof parameters, the root of the preprocessed
  columns, the names of the arithmetizer, the quantization and the statement, the whole table list, and
  the public input and output (`verify.rs`, `verify_checked` and `mix_statement`). Those are the
  constraint system itself. The root stands for the weights, the wiring and the tables, so this rests on
  the hash's collision resistance, as the rest of the proof does.
- The verifier runs no program from a commitment. It builds its constraints from the table list with
  fixed code, and a table list is a short list of kinds and sizes.
- A program is turned into a statement in one place, in Python, where the exporter and setup make a
  commitment from a tinygrad model. The verifier never sees that program. Someone who checks a
  commitment recomputes it from the model's files, which are data.

Both papers say that knowing of no attack is not a proof of security, and that holds here. Fiat–Shamir
with a concrete hash function remains an assumption of this project, as of every STARK in use.

**What follows for the design.** Whatever the verifier derives constraints from goes into the transcript
as the derived thing, before the first challenge, and a commitment never carries a program. Two pieces of
possible future work touch this directly. Proving a model in segments must put each boundary between
segments into both segments' transcripts before their challenges. A proof that verifies another proof
has a circuit that computes the hash function, which is the first paper's setting, and would need this
question asked again from the start.

## Milestone 24, the operations of a text encoder

Added on 2026-12-18, after the audit above, for the four operations milestone 24 put in the prover
(arithmetizer `stark-tinygrad-air/m24`). It was done as each was built, by the same assistant, in the
same way, and is no more independent than the rest.

### The constraints

| Table | Why its output is the only one |
| --- | --- |
| Product | Both inputs are int8 by their lookups, and the committed product is constrained to equal theirs: at most 2^14. A rescale table takes it as it takes a layer's accumulator. |
| Rotary | The element and its partner are int8 by their lookups, at preprocessed indices; cos and sin are preprocessed, at most 2^15 − 1. The committed sum is at most 2^23. |
| Softmax with a mask | No new constraint. A dropped key's cell has its flag off in the softmax table and in the dot check, so it is not read, not looked up, not counted, not totalled and not summed: the same as a cell past the end of a row, which the audit read. Every query keeps a key, so the total is at least 1. |
| Embedding | The id is read from the input and the value looked up under the key `channel × vocab + id`, whose base is preprocessed. Entries are preprocessed, as an activation table's are; a padding row's multiplicity is constrained to 0. |

**The statement.** A model's input may be token ids. The verifier then rejects any id that is negative
or not below the vocabulary's size, which the commitment states, and binds the ids, the size and the
word `ids` to the transcript before any challenge. Only embeddings may read ids, and setup refuses a
model where anything else does. With the key's layout an id outside the vocabulary has no entry in its
first or its last channel, so the check is a second safeguard as well as what keeps the statement
exact.

### The search for second answers

`tests/test_second_answers.py` gained the product and the rotary: the rescale and saturation of their
accumulators, with the quotient widths the package's own bounds give, at the extremes of every sign and
at random. 108 cases of the product and 116 of the rotary, none with a second answer.

### Removal checks

Each new condition was removed or altered in turn, in a copy of the repository: 14 for the product, 10
for the mask, 13 for the rotary, 16 for the embedding and ids, and 4 for the entries' parts. 53 of the
57 were caught on the first run. Each of the other four passed because another condition refused the
same cases, or, once, because no test used an operand of 3; each now has a case of its own, and all 57
are caught. The details are in `NOTES.md`, a section for each step.

## Milestone 25, wide tensors

Added on 2026-12-19, for what milestone 25 put in the prover (arithmetizer
`stark-tinygrad-air/m25`, quantization spec `stark-tinygrad-quant-v1`): tensors of 9 to 16 bits.
It was done as each step was built, by the same assistant, in the same way, and is no more
independent than the rest. The design is in [`WIDER_NUMBERS.md`](WIDER_NUMBERS.md).

### The constraints

| Table | Why its output is the only one |
| --- | --- |
| Rescale and add of a wide output | The saturate gadget of milestone 3, with −2^(b−1) and 2^(b−1) − 1 in place of −128 and 127. The width is a parameter of the table, so operations of different widths are in different tables. A plain add's saturation distance is checked to the width of its wider input, which a sum passes a bound by less than. |
| A wide output's range | A lookup in the identity on its width, a preprocessed table of 2^b rows, as an int8 output's activation table is its range check. |
| A reader's bound | Setup takes each layer's accumulator bound again for the width it reads, and refuses a reader whose bound fails, a tensor wider than its reader was made for, and a wide tensor given to an operation that reads int8 alone. A scaled add table states the widths it reads, and the verifier bounds its shifts by 29 − b. |
| Layer normalization of a wide tensor | Each value is in a range a lookup checks, and each equation's two sides stay far below p for values in those ranges, so it holds over the integers. The root's equation, up to 2^52, is eight columns of bytes with carries. The position's shift is proved from selectors, and the numerator's range depends on it, which refuses a second quotient 2^(31−t) away. |
| A boundary of a chain | A segment's commitment gives the width of each end, and two segments fit only where the writer's is the reader's. The verifier checks each wide public value against its width, and binds the word `wide`, the width and each value to the transcript. A chain's proof holds a wide boundary in a form of its own, and the verifier refuses one in the other form. |

**The statement.** A commitment names the spec its tables are of, and the verifier refuses one that
names the other; the transcript binds the name. A whole model's input and output stay int8, or its
input token ids; setup and a chain's commitment refuse a wide end.

**A finding.** A segment's wide input is range-checked by the verifier and not inside the proof. A
segment proved on an input of 2,048 at a boundary of 12 bits gives a proof that only that check
refuses; a test keeps it so. A segment's output is also range-checked inside the proof, by the lookup
of what wrote it. An int8 input was always so, and the same check covers both.

### The search for second answers

`tests/test_second_answers.py` gained the wide layer normalization, before it was built: the sums'
exactness in the field, the columns of the root's equation, the root, the position's shift and the
numerator, at 2,047 channels, against every other answer its equations allow. None has a second answer
with every check in place. With the scaled remainder's check, the numerator's range or the root's bytes
left out, the searches find second answers.

### Removal checks

Each new condition was removed or altered in turn, in a copy of the repository. Step 3, the widths:
22 of 22 caught. Step 4, the wide layer normalization: of 21 equations and 20 sets of range lookups,
34 caught. The seven not caught are range checks on values that other checks tie down as well: the
remainders of the element's shift and of the root, which the searches show no forgery needs, and the
top bytes of the three sums, of the offset sum and of the root. Without one of those five the limbs
could be field elements that still recompose to the value the bus carries; whether some choice of them
satisfies the equation in bytes with carries in range has not been searched. Step 5, the boundaries:
20 of 21 caught; the one not caught is the word `wide` in the transcript, which the commitment's widths
make redundant. Each of the eight stays, as the design has it. The details are in each step's report in
[`WIDER_NUMBERS.md`](WIDER_NUMBERS.md).

## Padding

Added on 2026-12-20, for what the plan in [`PADDING.md`](PADDING.md) put in the prover
(arithmetizer `stark-tinygrad-air/m26`): texts shorter than their commitment's length. It was done
as each step was built, by the same assistant, in the same way, and is no more independent than the
rest.

### The constraints

| Part | Why its output is the only one |
| --- | --- |
| A position's bit | The verifier finds the length from the public ids, and refuses ids that are not a text then the padding token, before anything else. It gives each position one tuple `(LENGTH, p, L)`, which the length table reads once. So the table's `L` is the verifier's bit, and no constraint is needed. |
| A cell's bit | Each real cell of a padded softmax table reads `(LIVE, key, l)`, which only the length table emits, as many times as setup counted cells with that key. So `l` is the key's bit. |
| Whether a cell takes part | `on = real · l + own · (1 − l)`, with `own` preprocessed and set only on a query's own key. With `l` a bit, `on` is the spec's: a key before the text's end, or the query's own. |
| A cell that does not take part | `(real − on) · weight = 0`: it weighs 0. The total and the dot check, which add every real cell's weight, then add the cells that take part and nothing else. |
| The largest score | `on` takes `real`'s place where a cell is chosen and as the multiplicity of the exponential lookup, so the largest is of a cell that takes part, and every such cell is within the table's distances of it. |
| A chain | A segment after the first with a padded softmax states the text's length, which the verifier holds to 1 to the text's positions and binds to the transcript. The chain's verifier finds it from the chain's ids and gives it; a chain's commitment is refused where such a segment's positions are not the ids' number. |

**The statement.** For a padded model: the committed model, on these ids, whose text is the ids
before the first padding token, gives this output, whose positions past the text mean nothing. Setup
refuses a padded model in which anything but attention mixes positions, so the outputs at the text's
positions are the model's on the text alone; a test holds that, exactly, at every length.

### The search for second answers

`tests/test_second_answers.py` gained the padded softmax, before it was built. On 400 runs of a few
keys, with windows, lengths and queries at random, it writes a run's equations over the field again
and tries every largest score. None has a second answer with every check in place. Without the
weight's check, second answers get in on 145 runs. Without `on` as the lookup's multiplicity, or
without a query's own key, honest runs have no answer, or another than the spec's.

### Removal checks

Each new condition was removed or altered in turn, in the working tree, with the files restored
after each.
- **Step 3**: 20 of 20 caught. Three needed sharper tests first: a prover who sets `on` as it likes,
  a largest score from a key past the text, and the commitment's rules on the length table, which
  other checks also refuse.
- **Step 4**: 7 of 8 caught. The one not caught is the length in a segment's transcript. Two lengths
  inside the text's positions give different bits, so the lookup sum refuses a proof of one checked
  as another without it. It stays, so that the statement is bound.

The details are in each step's report in [`PADDING.md`](PADDING.md).

## What was not checked

- **Stwo's cryptography**: FRI over circle codes, its lifting of short columns, and its field
  arithmetic. They are taken as given.
- **Whether the security model fits Stwo.** `tools/soundness_model.py` follows a published model of a
  textbook protocol. DeiT-Tiny's shape gets about 93 bits in it.
- **tinygrad itself.** A wrong result from it in a run gives a witness that cannot be proved. A wrong one
  while calibrating costs accuracy, which is measured.
- **The existing negative tests**, one by one.

## What keeps it so

- Each fix in the verifier and in Python has a negative test. The new conditions were also removed, one at
  a time, in a copy, and each time a test failed: the 47 on an archive's layout, the two on a
  commitment's numbers, 11 others in Rust and 11 in Python. So did each of five mistakes planted in the
  exporter, the batch evaluation and the bounds. Two of the 47 passed at first, because another
  condition refused the same files; each now has a file that it alone refuses.
- `tests/test_npz_reads_as_numpy.py` is the random `io.npz` files, 4,000 of them from a fixed seed, on
  every run of the tests. It reads them with the numpy that is installed, so it also notices if a later
  numpy reads a file differently.
- One test is run by hand, because it needs a file of several gigabytes: the reader on an archive that
  numpy wrote with zip64 records. Its description in `npy.rs` says how.
- `tests/test_second_answers.py` is the search for second answers, made smaller. It fails if a bound is
  raised past what the field can hold.
- `tests/test_independent_reader.py` is the separate reader, with 20 of the random graphs.

## What is left

1. Measure again, so that the security figures count every opened value.
2. Get an outside review before any security claim. This audit does not replace it.
3. Optional, to prepare for that review: read Stwo's source against the circle STARK paper and the
   assumptions of `tools/soundness_model.py`, and list each place where Stwo departs from the textbook
   protocol (the circle domain, lifted columns, its batching of openings), with whether the formula
   still covers it, is optimistic, or does not apply. An internal pass like this narrows what the
   reviewer has to look at. It is not independent and supports no security claim. Not started.
