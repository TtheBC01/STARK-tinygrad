//! Measures the prover against model size: time, peak memory and proof size.
//!
//! ```text
//! cargo run --release --example measure -- --out measurements.jsonl
//! cargo run --release --example measure -- --specs resnet:3:16:32 --params insecure-test
//! ```
//!
//! `--segments N[,N...]` measures each model as a chain of N segments, as
//! milestone 23 proves a model too large for one proof: it is cut where one
//! tensor alone crosses, near N equal shares of its tensor elements, and each
//! segment is set up, proved and verified in turn, with the previous one's
//! output as its input. One segment is the whole model, by the same steps.
//! See docs/SEGMENTED_PROVING.md.
//!
//! ```text
//! cargo run --release --example measure -- --specs deit:192:3:14:12:16 --segments 1,2,4,12 --params unreviewed-draft-1
//! ```
//!
//! `--raw POW:BLOWUP:QUERIES[:FOLD[:LAST]]` measures the prover with proof
//! parameters given as numbers: grinding bits, log2 of the blowup, FRI
//! queries, the FRI fold step and the log2 size of the last FRI layer. Only a
//! named parameter set can be committed to, so such a run has no commitment
//! and its proof is not verified. It is for comparing settings.
//!
//! Each measurement runs in a process of its own, so that its peak memory is
//! its own. The parent starts this same program once per measurement with
//! `--one`, and the child prints one line of JSON.
//!
//! A model is named by a spec:
//!
//! ```text
//! dense:IN:OUT            one dense layer
//! mlp                     784 -> 128 -> 64 -> 10
//! cnn:SIZE:WIDTH          the shape of examples/residual_cnn.py
//! resnet:BLOCKS:WIDTH:SIZE  a CIFAR-style residual network on a 3 x SIZE x SIZE
//!                         image: a stem, three stages of BLOCKS residual
//!                         blocks at WIDTH, 2 WIDTH and 4 WIDTH channels, and
//!                         a dense layer. resnet:3:16:32 has the convolutions
//!                         of ResNet-20.
//! resnetp:BLOCKS:WIDTH:SIZE  the same with the head a residual network
//!                         has: global average pooling, then a dense layer
//!                         from 4 WIDTH channels. resnetp:3:16:32 is the
//!                         layers of ResNet-20.
//! resnetq:BLOCKS:WIDTH:SIZE  resnetp with every residual add at two
//!                         scales: its inputs shifted by (0, 2) or (1, 0),
//!                         turn about, and the sum rescaled.
//! lenet                   the layers of LeNet-5 on a 1 x 32 x 32 image, as
//!                         examples/lenet5.py has them: two 5 x 5
//!                         convolutions, each followed by a 2 x 2 max
//!                         pooling, and three dense layers.
//! mobile:WIDTH:SIZE       a network of depthwise-separable convolutions on a
//!                         3 x SIZE x SIZE image: a 3 x 3 stem at WIDTH
//!                         channels, then six blocks of a depthwise 3 x 3
//!                         convolution and a 1 x 1 convolution, at WIDTH,
//!                         2 WIDTH and 4 WIDTH channels, then global average
//!                         pooling and a dense layer.
//! vgg:WIDTH:SIZE          a VGG-style network on a 3 x SIZE x SIZE image:
//!                         three stages of two 3 x 3 convolutions at WIDTH,
//!                         2 WIDTH and 4 WIDTH channels, each stage followed
//!                         by a 2 x 2 max pooling, and a dense layer.
//! scores:WIDTH:HEADS:SIDE  attention scores: queries and keys, each a
//!                         1 x 1 convolution of a WIDTH x SIDE x SIDE
//!                         input, and their channel dot in HEADS groups.
//!                         scores:192:3:14 is one block of DeiT-Tiny's, but
//!                         for its class token.
//! keys:WIDTH:HEADS:SIDE   the same with the keys added to the queries in
//!                         place of the channel dot: what scores costs
//!                         without it.
//! attention:WIDTH:HEADS:SIDE  scores with the softmax after them: values by
//!                         a third 1 x 1 convolution, averaged with the
//!                         scores' weights. One block's attention, but for
//!                         its output projection.
//! norm:WIDTH:SIDE         one layer normalization of WIDTH channels at
//!                         SIDE x SIDE positions.
//! vit:WIDTH:HEADS:SIDE:DEPTH:PATCH  a vision transformer: non-overlapping
//!                         patches of a three-channel image, SIDE x SIDE of
//!                         them, DEPTH blocks of layer normalization,
//!                         attention, layer normalization and two linear
//!                         layers with 4 WIDTH channels between, a last
//!                         normalization, the mean of the tokens and a dense
//!                         layer to 1,000. vit:192:3:14:12:16 is DeiT-Tiny,
//!                         but for its class token and position embedding.
//! deit:WIDTH:HEADS:SIDE:DEPTH:PATCH  the same with both: a class token
//!                         joined to the patches, a position embedding added,
//!                         and the dense layer reading the class token alone
//!                         in place of the mean. deit:192:3:14:12:16 is
//!                         DeiT-Tiny, with random weights.
//! modernbert:WIDTH:HEADS:TOKENS:DEPTH:INTER:VOCAB  a text encoder of
//!                         ModernBERT's shape: TOKENS token ids of a
//!                         vocabulary of VOCAB, their embedding and its layer
//!                         normalization, DEPTH blocks of attention with
//!                         rotary on the queries and keys and a gated
//!                         feed-forward layer of INTER channels, a last
//!                         normalization, the mean of the tokens and a dense
//!                         layer to 3. One block in three attends to every
//!                         token, the others to tokens at most 64 away, by a
//!                         mask; the first has no normalization before its
//!                         attention. modernbert:1024:16:128:28:2624:50368
//!                         is ModernBERT-large at 128 tokens, with random
//!                         weights.
//! modernbert:WIDTH:HEADS:TOKENS:DEPTH:INTER:VOCAB:wide  the same with the
//!                         widths of spec v1 that Laya's quantized model has:
//!                         the residual stream, its adds and the two
//!                         convolutions that write into them at 16 bits, the
//!                         gated products at 13 and 14 bits in turn, and the
//!                         layer normalizations of the stream wide. The
//!                         convolution that reads a product has random
//!                         weights of at most 8 in size, so that it fits its
//!                         bound at that width, as Laya's trained weights do.
//! modernbert:...:padded, modernbert:...:wide:padded  the same, padded: a
//!                         text of three quarters of TOKENS, then the padding
//!                         token, and every softmax padded. Its head is a
//!                         dense layer to 3 at every token in place of the
//!                         mean, which would mix the positions.
//! ```
//!
//! The weights are random. Nothing here is a trained model. The `resnet`
//! family has a dense layer over the whole feature map where the originals
//! pool; the `resnetp` family pools. Both use a strided 1 x 1 convolution on
//! the shortcut where a stage changes shape.
//!
//! "prove" prepares the model and proves, as one call does. "prepared" is
//! the proof alone from a model prepared beforehand, which is what each
//! further input of the same model costs.
//!
//! "inference" is this crate's own integer forward pass on one thread, which
//! is what the witness is computed from. It is a yardstick, not a tuned
//! inference engine.
//!
//! Memory is read from `/proc/self/status`, so the memory columns are empty
//! anywhere but Linux.

// The one JSON object a measurement prints has many fields.
#![recursion_limit = "256"]

use std::time::{Duration, Instant};

use serde_json::{json, Value};
use stwo::core::fri::FriConfig;
use stwo::core::pcs::PcsConfig;
use tinystark_prover::air::{column_log_sizes, constraint_count, size, TableSpec};
use tinystark_prover::chain::{verify_chain, ChainCommitment, ChainProof, Link};
use tinystark_prover::commitment::{named_parameters, PARAMETERS_INSECURE_TEST};
use tinystark_prover::model::{
    identity_table, relu_table, AddOp, Axis, ConstantOp, ConvShape, CopyOp, DotOp, EmbeddingOp,
    LinearOp, MacWiring, Matmul, MaxPoolOp, Model, ModelWitness, NormOp, Op, ProductOp, RotaryOp,
    SoftmaxOp, INT8_BITS,
};
use tinystark_prover::prove::{build_traces, prove_timed, setup, ModelProver, ProveTimings};
use tinystark_prover::verify::verify;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn int8(&mut self) -> i8 {
        (self.next() % 256) as u8 as i8
    }

    fn bias(&mut self) -> i32 {
        (self.next() % 4097) as i32 - 2048
    }
}

/// A shift that leaves a layer of random int8 weights with outputs spread
/// over the int8 range, so the model is not a degenerate one.
fn shift_for(fan_in: usize) -> u32 {
    ((fan_in as f64).sqrt() * 85.0).log2().ceil().max(1.0) as u32
}

/// Builds a model one operation at a time, naming tensors `t0`, `t1`, ...
struct Builder {
    rng: Lcg,
    ops: Vec<Op>,
    multiplies: u64,
    parameters: u64,
    /// Whether softmaxes are padded, in a padded model of text.
    padded: bool,
}

impl Builder {
    fn new(seed: u64) -> Self {
        Self {
            rng: Lcg(seed),
            ops: Vec::new(),
            multiplies: 0,
            parameters: 0,
            padded: false,
        }
    }

    fn tensor(t: usize) -> String {
        format!("t{t}")
    }

    /// The number of the tensor the next operation writes.
    fn next_tensor(&self) -> usize {
        self.ops.len() + 1
    }

    fn count(&mut self, op: &LinearOp) {
        self.multiplies += (op.c_out * op.window() * op.positions) as u64;
        self.parameters += (op.weight.len() + op.bias.len()) as u64;
    }

    /// A convolution padded so that a stride of 1 keeps the image's size.
    fn conv(
        &mut self,
        input: usize,
        channels: (usize, usize),
        hw: usize,
        kernel: usize,
        stride: usize,
        relu: bool,
    ) -> usize {
        self.conv_padded(input, channels, [hw, hw], kernel, stride, kernel / 2, relu)
    }

    /// A linear layer applied to every token: a 1 x 1 convolution.
    fn per_token(
        &mut self,
        input: usize,
        channels: (usize, usize),
        tokens: usize,
        relu: bool,
    ) -> usize {
        self.conv_padded(input, channels, [tokens, 1], 1, 1, 0, relu)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_padded(
        &mut self,
        input: usize,
        channels: (usize, usize),
        [h, w]: [usize; 2],
        kernel: usize,
        stride: usize,
        padding: usize,
        relu: bool,
    ) -> usize {
        let shape = ConvShape {
            c_in: channels.0,
            h,
            w,
            c_out: channels.1,
            kernel: [kernel, kernel],
            stride: [stride, stride],
            padding: [padding, padding],
        };
        let output = self.next_tensor();
        let weight = (0..shape.c_out * shape.groups())
            .map(|_| self.rng.int8())
            .collect();
        let bias = (0..shape.c_out).map(|_| self.rng.bias()).collect();
        let op = LinearOp::conv(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            shape,
            shift_for(shape.groups()),
            weight,
            bias,
            if relu { relu_table() } else { identity_table() },
        )
        .expect("a convolution within the accumulator bound");
        self.count(&op);
        self.ops.push(op.into());
        output
    }

    /// Global average pooling of a `channels` x `hw` x `hw` tensor, as the
    /// convolution it is: a group for each channel, one weight at every
    /// element, no bias, and no activation. `hw * hw` must be a power of
    /// two, which makes the weight 1 and the result the exact average.
    fn global_average(&mut self, input: usize, channels: usize, hw: usize) -> usize {
        let window = hw * hw;
        assert!(window.is_power_of_two() && window >= 2);
        let shape = ConvShape {
            c_in: channels,
            h: hw,
            w: hw,
            c_out: channels,
            kernel: [hw, hw],
            stride: [1, 1],
            padding: [0, 0],
        };
        let output = self.next_tensor();
        let op = LinearOp::grouped_conv(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            shape,
            channels,
            window.ilog2(),
            vec![1i8; channels * window],
            vec![0; channels],
            identity_table(),
        )
        .expect("an average within the accumulator bound");
        self.count(&op);
        self.ops.push(op.into());
        output
    }

    /// The mean over all positions, for any number of them: a weight of one
    /// and the nearest power of two.
    fn token_mean(&mut self, input: usize, channels: usize, side: usize) -> usize {
        let window = side * side;
        let shape = ConvShape {
            c_in: channels,
            h: side,
            w: side,
            c_out: channels,
            kernel: [side, side],
            stride: [1, 1],
            padding: [0, 0],
        };
        let output = self.next_tensor();
        let op = LinearOp::grouped_conv(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            shape,
            channels,
            window.ilog2().saturating_sub(3).max(1),
            vec![1i8; channels * window],
            vec![0; channels],
            identity_table(),
        )
        .expect("a mean within the accumulator bound");
        self.count(&op);
        self.ops.push(op.into());
        output
    }

    /// A depthwise 3 x 3 convolution: a group for each channel.
    fn depthwise(&mut self, input: usize, channels: usize, hw: usize, stride: usize) -> usize {
        let shape = ConvShape {
            c_in: channels,
            h: hw,
            w: hw,
            c_out: channels,
            kernel: [3, 3],
            stride: [stride, stride],
            padding: [1, 1],
        };
        let output = self.next_tensor();
        let weight = (0..channels * 9).map(|_| self.rng.int8()).collect();
        let bias = (0..channels).map(|_| self.rng.bias()).collect();
        let op = LinearOp::grouped_conv(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            shape,
            channels,
            shift_for(9),
            weight,
            bias,
            relu_table(),
        )
        .expect("a depthwise convolution within the accumulator bound");
        self.count(&op);
        self.ops.push(op.into());
        output
    }

    /// A max pooling of a `channels` x `hw` x `hw` tensor with a square
    /// kernel, a stride equal to it and no padding or activation.
    fn max_pool(&mut self, input: usize, channels: usize, hw: usize, kernel: usize) -> usize {
        let shape = ConvShape {
            c_in: channels,
            h: hw,
            w: hw,
            c_out: channels,
            kernel: [kernel, kernel],
            stride: [kernel, kernel],
            padding: [0, 0],
        };
        let output = self.next_tensor();
        let op = MaxPoolOp::new(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            shape,
            identity_table(),
        )
        .expect("a max pooling");
        self.ops.push(op.into());
        output
    }

    fn dense(&mut self, input: usize, n_in: usize, n_out: usize, relu: bool) -> usize {
        let output = self.next_tensor();
        let weight = (0..n_in * n_out).map(|_| self.rng.int8()).collect();
        let bias = (0..n_out).map(|_| self.rng.bias()).collect();
        let mut op = LinearOp::new(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            n_in,
            n_out,
            shift_for(n_in),
            weight,
            bias,
            MacWiring::dense(n_in, n_out),
            if relu { relu_table() } else { identity_table() },
        )
        .expect("a dense layer within the accumulator bound");
        op.matmul = Matmul::Check;
        self.count(&op);
        self.ops.push(op.into());
        output
    }

    /// The channel dot of two tensors of `channels` by `positions`.
    fn dot(
        &mut self,
        a: usize,
        b: usize,
        channels: usize,
        groups: usize,
        positions: usize,
    ) -> usize {
        let output = self.next_tensor();
        let op = DotOp::new(
            &format!("op{}", self.ops.len()),
            &Self::tensor(a),
            &Self::tensor(b),
            &Self::tensor(output),
            channels,
            groups,
            [positions, positions],
            shift_for(channels / groups),
            identity_table(),
        )
        .expect("a channel dot within the accumulator bound");
        self.multiplies += (channels * positions * positions) as u64;
        self.ops.push(op.into());
        output
    }

    /// A layer normalization of `channels` by `positions`, with one channel at
    /// a scale of 4 and gains that spread the result over int8.
    ///
    /// The gains are over 2^5. A wide layer's division would pass its bound
    /// with them, so there the shift is made smaller and the gains with it,
    /// which keeps the gains' size: halved gains over 2^4, and so on.
    fn norm(&mut self, input: usize, channels: usize, positions: usize) -> usize {
        let output = self.next_tensor();
        let mut scale = vec![1; channels];
        scale[channels / 2] = 4;
        let gain: Vec<i32> = (0..channels)
            .map(|_| 600 + (self.rng.next() % 800) as i32)
            .collect();
        let op = (0..=5)
            .find_map(|less| {
                NormOp::new(
                    &format!("op{}", self.ops.len()),
                    &Self::tensor(input),
                    &Self::tensor(output),
                    positions,
                    scale.clone(),
                    gain.iter().map(|g| g >> less).collect(),
                    5 - less,
                    identity_table(),
                )
                .ok()
            })
            .expect("a layer normalization within its bounds");
        self.parameters += channels as u64;
        self.ops.push(op.into());
        output
    }

    /// The same of a tensor of `input_bits` bits: a wide one, if it is
    /// wider than int8, with every scale 1.
    fn norm_of(
        &mut self,
        input: usize,
        channels: usize,
        positions: usize,
        input_bits: u32,
    ) -> usize {
        if input_bits == INT8_BITS {
            return self.norm(input, channels, positions);
        }
        let output = self.next_tensor();
        let gain: Vec<i32> = (0..channels)
            .map(|_| 600 + (self.rng.next() % 800) as i32)
            .collect();
        let op = (0..=5)
            .find_map(|less| {
                NormOp::wide(
                    &format!("op{}", self.ops.len()),
                    &Self::tensor(input),
                    &Self::tensor(output),
                    positions,
                    gain.iter().map(|g| g >> less).collect(),
                    5 - less,
                    input_bits,
                    identity_table(),
                )
                .ok()
            })
            .expect("a wide layer normalization within its bounds");
        self.parameters += channels as u64;
        self.ops.push(op.into());
        output
    }

    /// A linear layer applied to every token that reads a tensor of
    /// `input_bits` bits and writes one of `bits`, with random weights of at
    /// most `weight_max` in size, and a shift that spreads its outputs over
    /// its width as `shift_for` does over int8.
    fn per_token_wide(
        &mut self,
        input: usize,
        channels: (usize, usize),
        tokens: usize,
        [input_bits, bits]: [u32; 2],
        weight_max: u8,
    ) -> usize {
        let shape = ConvShape {
            c_in: channels.0,
            h: tokens,
            w: 1,
            c_out: channels.1,
            kernel: [1, 1],
            stride: [1, 1],
            padding: [0, 0],
        };
        let output = self.next_tensor();
        let span = 2 * u64::from(weight_max) + 1;
        let weight = (0..shape.c_out * shape.groups())
            .map(|_| ((self.rng.next() % span) as i64 - i64::from(weight_max)) as i8)
            .collect();
        let bias = (0..shape.c_out).map(|_| self.rng.bias()).collect();
        let narrower = (128 / (u32::from(weight_max) + 1)).ilog2() as i64;
        let shift =
            (shift_for(shape.groups()) as i64 + i64::from(input_bits) - i64::from(bits) - narrower)
                .max(1) as u32;
        let op = LinearOp::conv(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            shape,
            shift,
            weight,
            bias,
            identity_table(),
        )
        .and_then(|op| op.with_widths(input_bits, bits))
        .expect("a wide layer within the accumulator bound");
        self.count(&op);
        self.ops.push(op.into());
        output
    }

    /// A block of a transformer with layer normalization before each half.
    fn block(&mut self, input: usize, width: usize, heads: usize, tokens: usize) -> usize {
        let n = width * tokens;
        let h = self.norm(input, width, tokens);
        let [q, k, v] = [0, 1, 2].map(|_| self.per_token(h, (width, width), tokens, false));
        let scores = self.dot(q, k, width, heads, tokens);
        let average = self.softmax(scores, v, width, heads, tokens);
        let out = self.per_token(average, (width, width), tokens, false);
        let x = self.add_scaled(input, out, n, [0, 1], 1);
        let h = self.norm(x, width, tokens);
        let h = self.per_token(h, (width, 4 * width), tokens, true);
        let down = self.per_token(h, (4 * width, width), tokens, false);
        self.add_scaled(x, down, n, [0, 1], 1)
    }

    /// A tensor that is part of the model.
    fn constant(&mut self, len: usize) -> usize {
        let output = self.next_tensor();
        let values = (0..len).map(|_| self.rng.int8()).collect();
        let name = format!("op{}", self.ops.len());
        let op = ConstantOp::new(&name, &Self::tensor(output), values).expect("a constant");
        self.parameters += len as u64;
        self.ops.push(op.into());
        output
    }

    /// The positions of `a` and then those of `b`.
    fn join(&mut self, channels: usize, a: (usize, usize), b: (usize, usize)) -> usize {
        let output = self.next_tensor();
        let (first, second) = (Self::tensor(a.0), Self::tensor(b.0));
        let op = CopyOp::concat(
            &format!("op{}", self.ops.len()),
            &[(&first, channels, a.1), (&second, channels, b.1)],
            &Self::tensor(output),
            Axis::Positions,
        )
        .expect("two tensors of as many channels");
        self.ops.push(op.into());
        output
    }

    /// The first position of a tensor.
    fn first(&mut self, input: usize, channels: usize, positions: usize) -> usize {
        let output = self.next_tensor();
        let op = CopyOp::take(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            [channels, positions],
            &Self::tensor(output),
            Axis::Positions,
            0..1,
        )
        .expect("a tensor has a first position");
        self.ops.push(op.into());
        output
    }

    /// The softmax average of values of `channels` by `tokens`, by scores of as
    /// many queries as keys.
    fn softmax(
        &mut self,
        scores: usize,
        values: usize,
        channels: usize,
        groups: usize,
        tokens: usize,
    ) -> usize {
        self.softmax_masked(scores, values, channels, groups, tokens, None)
    }

    /// The same over the keys at most `reach` tokens from each query, or
    /// over every key.
    fn softmax_masked(
        &mut self,
        scores: usize,
        values: usize,
        channels: usize,
        groups: usize,
        tokens: usize,
        reach: Option<usize>,
    ) -> usize {
        let output = self.next_tensor();
        // The exponentials of scores at scale 4.
        let weights = (0..256)
            .map(|d| (255.0 * (-d as f64 / 16.0).exp()).round() as u8)
            .collect();
        let op = SoftmaxOp::new(
            &format!("op{}", self.ops.len()),
            [&Self::tensor(scores), &Self::tensor(values)],
            &Self::tensor(output),
            channels,
            groups,
            [tokens, tokens],
            weights,
            identity_table(),
        )
        .expect("a softmax within the spec");
        let op = match reach {
            None => op,
            Some(reach) => {
                let mask = (0..tokens * tokens)
                    .map(|at| ((at / tokens).abs_diff(at % tokens) <= reach) as u8)
                    .collect();
                op.with_mask(mask)
                    .expect("a window keeps each query's own key")
            }
        };
        let op = match self.padded {
            true => op.with_padding().expect("a softmax of a text over itself"),
            false => op,
        };
        self.multiplies += (channels * tokens * tokens) as u64;
        self.ops.push(op.into());
        output
    }

    fn add(&mut self, a: usize, b: usize, n: usize) -> usize {
        self.add_scaled(a, b, n, [0, 0], 0)
    }

    /// An add that shifts its inputs and rescales, or with no shifts the
    /// add of two tensors at one scale.
    fn add_scaled(
        &mut self,
        a: usize,
        b: usize,
        n: usize,
        input_shifts: [u32; 2],
        shift: u32,
    ) -> usize {
        self.add_wide(a, b, n, input_shifts, shift, [INT8_BITS; 3])
    }

    /// The same reading tensors of `bits[0]` and `bits[1]` bits and writing
    /// one of `bits[2]`.
    fn add_wide(
        &mut self,
        a: usize,
        b: usize,
        n: usize,
        input_shifts: [u32; 2],
        shift: u32,
        bits: [u32; 3],
    ) -> usize {
        let output = self.next_tensor();
        let op = AddOp::scaled(
            &format!("op{}", self.ops.len()),
            &Self::tensor(a),
            &Self::tensor(b),
            &Self::tensor(output),
            n,
            input_shifts,
            shift,
            relu_table(),
        )
        .and_then(|op| op.with_widths([bits[0], bits[1]], bits[2]))
        .expect("an add");
        self.ops.push(op.into());
        output
    }
}

impl Builder {
    /// An embedding of the model's input, token ids: its output is
    /// `width` channels at `tokens` positions.
    fn embedding(&mut self, vocab: usize, width: usize, tokens: usize) -> usize {
        let output = self.next_tensor();
        let rows = (0..vocab * width).map(|_| self.rng.int8()).collect();
        let op = EmbeddingOp::new(
            &format!("op{}", self.ops.len()),
            &Self::tensor(0),
            &Self::tensor(output),
            [vocab, width],
            tokens,
            rows,
        )
        .expect("an embedding within the spec");
        self.parameters += (vocab * width) as u64;
        self.ops.push(op.into());
        output
    }

    /// Rotary position encoding of `width` channels in heads of `head`, at
    /// `tokens` positions, with angles for `base` at a scale of 2^14.
    fn rotary(
        &mut self,
        input: usize,
        width: usize,
        head: usize,
        tokens: usize,
        base: f64,
    ) -> usize {
        let output = self.next_tensor();
        let half = head / 2;
        let one = (1 << 14) as f64;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for c in 0..width {
            let pair = c % head % half;
            let sign = if c % head < half { -1.0 } else { 1.0 };
            for p in 0..tokens {
                let angle = p as f64 / base.powf(2.0 * pair as f64 / head as f64);
                cos.push((angle.cos() * one).round() as i32);
                sin.push((sign * angle.sin() * one).round() as i32);
            }
        }
        let op = RotaryOp::new(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            [width, tokens],
            half,
            14,
            [cos, sin],
            identity_table(),
        )
        .expect("a rotary within the spec");
        self.multiplies += 2 * (width * tokens) as u64;
        self.ops.push(op.into());
        output
    }

    /// The product of two tensors of `n` elements, written in `bits` bits:
    /// shifted by 7 to int8, and by less to a wider tensor, down to 1 for
    /// 14 bits.
    fn product(&mut self, a: usize, b: usize, n: usize, bits: u32) -> usize {
        let output = self.next_tensor();
        let op = ProductOp::new(
            &format!("op{}", self.ops.len()),
            &Self::tensor(a),
            &Self::tensor(b),
            &Self::tensor(output),
            n,
            15 - bits,
            identity_table(),
        )
        .and_then(|op| op.with_bits(bits))
        .expect("a product within the spec");
        self.multiplies += n as u64;
        self.ops.push(op.into());
        output
    }

    /// The mean of `tokens` positions, a power of two, for each channel: a
    /// convolution with a group for each channel and a weight of one.
    fn mean(&mut self, input: usize, channels: usize, tokens: usize) -> usize {
        assert!(tokens.is_power_of_two() && tokens >= 2);
        let shape = ConvShape {
            c_in: channels,
            h: tokens,
            w: 1,
            c_out: channels,
            kernel: [tokens, 1],
            stride: [1, 1],
            padding: [0, 0],
        };
        let output = self.next_tensor();
        let op = LinearOp::grouped_conv(
            &format!("op{}", self.ops.len()),
            &Self::tensor(input),
            &Self::tensor(output),
            shape,
            channels,
            tokens.ilog2(),
            vec![1i8; channels * tokens],
            vec![0; channels],
            identity_table(),
        )
        .expect("a mean within the accumulator bound");
        self.count(&op);
        self.ops.push(op.into());
        output
    }

    /// A block of ModernBERT: attention with rotary and, but for one block in
    /// three, a window of 64 tokens; then a gated feed-forward layer. The
    /// first block has no normalization before its attention. `wide` makes
    /// the stream, what writes into it and the product wide, as Laya's
    /// quantized model has them; the block's input is then of 16 bits but
    /// for the first block's.
    #[allow(clippy::too_many_arguments)]
    fn modern_block(
        &mut self,
        input: usize,
        layer: usize,
        width: usize,
        heads: usize,
        tokens: usize,
        inter: usize,
        wide: bool,
    ) -> usize {
        let n = width * tokens;
        let global = layer.is_multiple_of(3);
        let (stream, product) = match wide {
            true => (16, 13 + (layer % 2) as u32),
            false => (INT8_BITS, INT8_BITS),
        };
        let input_bits = if layer == 0 { INT8_BITS } else { stream };
        let h = if layer == 0 {
            input
        } else {
            self.norm_of(input, width, tokens, input_bits)
        };
        let [q, k, v] = [0, 1, 2].map(|_| self.per_token(h, (width, width), tokens, false));
        let base = if global { 160_000.0 } else { 10_000.0 };
        let head = width / heads;
        let q = self.rotary(q, width, head, tokens, base);
        let k = self.rotary(k, width, head, tokens, base);
        let scores = self.dot(q, k, width, heads, tokens);
        let reach = (!global).then_some(64);
        let average = self.softmax_masked(scores, v, width, heads, tokens, reach);
        let x = if wide {
            let out = self.per_token_wide(average, (width, width), tokens, [8, stream], 127);
            self.add_wide(input, out, n, [0, 1], 1, [input_bits, stream, stream])
        } else {
            let out = self.per_token(average, (width, width), tokens, false);
            self.add_scaled(input, out, n, [0, 1], 1)
        };
        let h = self.norm_of(x, width, tokens, stream);
        let up = self.per_token(h, (width, inter), tokens, true);
        let gate = self.per_token(h, (width, inter), tokens, false);
        let gated = self.product(up, gate, inter * tokens, product);
        if wide {
            let down = self.per_token_wide(gated, (inter, width), tokens, [product, stream], 8);
            self.add_wide(x, down, n, [0, 1], 1, [stream; 3])
        } else {
            let down = self.per_token(gated, (inter, width), tokens, false);
            self.add_scaled(x, down, n, [0, 1], 1)
        }
    }
}

struct Built {
    model: Model,
    /// The model's input: int8 values, or token ids.
    input: Vec<i64>,
    multiplies: u64,
    parameters: u64,
    describe: String,
}

fn build(spec: &str) -> Result<Built, String> {
    let parts: Vec<&str> = spec.split(':').collect();
    let number = |i: usize| -> Result<usize, String> {
        parts
            .get(i)
            .and_then(|text| text.parse().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("{spec:?}: expected a positive number in place {i}"))
    };
    let seed = spec.bytes().fold(17u64, |h, b| h * 31 + b as u64);
    let mut b = Builder::new(seed);
    let (n_in, describe) = match parts[0] {
        "dense" => {
            let (n_in, n_out) = (number(1)?, number(2)?);
            b.dense(0, n_in, n_out, true);
            (n_in, format!("dense layer {n_in} -> {n_out}"))
        }
        "mlp" => {
            let widths = [784, 128, 64, 10];
            for (k, pair) in widths.windows(2).enumerate() {
                b.dense(k, pair[0], pair[1], k + 2 < widths.len());
            }
            (784, "MLP 784 -> 128 -> 64 -> 10".into())
        }
        "cnn" => {
            let (hw, width) = (number(1)?, number(2)?);
            let stem = b.conv(0, (1, width), hw, 3, 1, true);
            let inner = b.conv(stem, (width, width), hw, 3, 1, false);
            let sum = b.add(inner, stem, width * hw * hw);
            let down = b.conv(sum, (width, 2 * width), hw, 3, 2, true);
            let half = hw / 2;
            b.dense(down, 2 * width * half * half, 10, false);
            (
                hw * hw,
                format!("residual CNN, 1x{hw}x{hw} image, {width} channels"),
            )
        }
        family @ ("resnet" | "resnetp" | "resnetq") => {
            let pooled = family != "resnet";
            let scaled = family == "resnetq";
            let mut adds = 0;
            let (blocks, width, image) = (number(1)?, number(2)?, number(3)?);
            if image % 4 != 0 {
                return Err(format!("{spec:?}: the image side must be a multiple of 4"));
            }
            let mut at = b.conv(0, (3, width), image, 3, 1, true);
            let (mut channels, mut hw) = (width, image);
            for stage in 0..3 {
                for block in 0..blocks {
                    let shrink = stage > 0 && block == 0;
                    let (out, stride) = if shrink {
                        (2 * channels, 2)
                    } else {
                        (channels, 1)
                    };
                    let first = b.conv(at, (channels, out), hw, 3, stride, true);
                    let out_hw = hw / stride;
                    let second = b.conv(first, (out, out), out_hw, 3, 1, false);
                    let shortcut = if shrink {
                        b.conv(at, (channels, out), hw, 1, 2, false)
                    } else {
                        at
                    };
                    let n = out * out_hw * out_hw;
                    at = if scaled {
                        // Two pairs of scales, turn about.
                        let (input_shifts, shift) = [([0, 2], 2), ([1, 0], 1)][adds % 2];
                        b.add_scaled(second, shortcut, n, input_shifts, shift)
                    } else {
                        b.add(second, shortcut, n)
                    };
                    adds += 1;
                    (channels, hw) = (out, out_hw);
                }
            }
            if pooled {
                if !(hw * hw).is_power_of_two() {
                    return Err(format!(
                        "{spec:?}: the last feature map must be a power of two"
                    ));
                }
                let average = b.global_average(at, channels, hw);
                b.dense(average, channels, 10, false);
            } else {
                b.dense(at, channels * hw * hw, 10, false);
            }
            (
                3 * image * image,
                format!(
                    "residual network, 3x{image}x{image} image, {blocks} blocks a stage, {width} channels{}",
                    match family {
                        "resnet" => "",
                        "resnetp" => ", pooled head",
                        _ => ", pooled head, adds at two scales",
                    }
                ),
            )
        }
        "lenet" => {
            let first = b.conv_padded(0, (1, 6), [32, 32], 5, 1, 0, true);
            let pooled = b.max_pool(first, 6, 28, 2);
            let second = b.conv_padded(pooled, (6, 16), [14, 14], 5, 1, 0, true);
            let pooled = b.max_pool(second, 16, 10, 2);
            let fc1 = b.dense(pooled, 400, 120, true);
            let fc2 = b.dense(fc1, 120, 84, true);
            b.dense(fc2, 84, 10, false);
            (32 * 32, "the layers of LeNet-5, 1x32x32 image".into())
        }
        "mobile" => {
            let (width, image) = (number(1)?, number(2)?);
            if image % 4 != 0 || !(image * image / 16).is_power_of_two() {
                return Err(format!(
                    "{spec:?}: the image side must be a multiple of 4 and a power of two"
                ));
            }
            let mut at = b.conv(0, (3, width), image, 3, 1, true);
            let (mut channels, mut hw) = (width, image);
            // (output channels as a multiple of the width, stride)
            for (factor, stride) in [(1, 1), (2, 2), (2, 1), (4, 2), (4, 1), (4, 1)] {
                at = b.depthwise(at, channels, hw, stride);
                hw /= stride;
                at = b.conv(at, (channels, factor * width), hw, 1, 1, true);
                channels = factor * width;
            }
            let average = b.global_average(at, channels, hw);
            b.dense(average, channels, 10, false);
            (
                3 * image * image,
                format!("depthwise-separable network, 3x{image}x{image} image, {width} channels"),
            )
        }
        "vgg" => {
            let (width, image) = (number(1)?, number(2)?);
            if image % 8 != 0 {
                return Err(format!("{spec:?}: the image side must be a multiple of 8"));
            }
            let (mut at, mut channels, mut hw) = (0, 3, image);
            for stage in 0..3 {
                let out = width << stage;
                at = b.conv(at, (channels, out), hw, 3, 1, true);
                at = b.conv(at, (out, out), hw, 3, 1, true);
                at = b.max_pool(at, out, hw, 2);
                (channels, hw) = (out, hw / 2);
            }
            b.dense(at, channels * hw * hw, 10, false);
            (
                3 * image * image,
                format!(
                    "VGG-style network, 3x{image}x{image} image, {width} channels, three max poolings"
                ),
            )
        }
        "norm" => {
            let (width, side) = (number(1)?, number(2)?);
            let tokens = side * side;
            b.norm(0, width, tokens);
            (
                width * tokens,
                format!("layer normalization, {width} channels, {tokens} positions"),
            )
        }
        family @ ("vit" | "deit") => {
            let (width, heads, side) = (number(1)?, number(2)?, number(3)?);
            let (depth, patch) = (number(4)?, number(5)?);
            if width % heads != 0 {
                return Err(format!("{spec:?}: the heads must divide the width"));
            }
            let image = [side * patch; 2];
            let mut at = b.conv_padded(0, (3, width), image, patch, patch, 0, false);
            let mut tokens = side * side;
            if family == "deit" {
                let class = b.constant(width);
                at = b.join(width, (class, 1), (at, tokens));
                tokens += 1;
                let position = b.constant(width * tokens);
                at = b.add_scaled(at, position, width * tokens, [1, 0], 1);
            }
            for _ in 0..depth {
                at = b.block(at, width, heads, tokens);
            }
            at = b.norm(at, width, tokens);
            at = match family {
                "deit" => b.first(at, width, tokens),
                _ => b.token_mean(at, width, side),
            };
            b.dense(at, width, 1000, false);
            (
                3 * (side * patch).pow(2),
                format!(
                    "vision transformer, {depth} blocks, {width} channels, {heads} heads, {tokens} tokens"
                ),
            )
        }
        family @ ("scores" | "keys" | "attention") => {
            let (width, heads, side) = (number(1)?, number(2)?, number(3)?);
            if width % heads != 0 {
                return Err(format!("{spec:?}: the heads must divide the width"));
            }
            let queries = b.conv(0, (width, width), side, 1, 1, false);
            let keys = b.conv(0, (width, width), side, 1, 1, false);
            let tokens = side * side;
            match family {
                "keys" => {
                    b.add(queries, keys, width * tokens);
                }
                "scores" => {
                    b.dot(queries, keys, width, heads, tokens);
                }
                _ => {
                    let values = b.conv(0, (width, width), side, 1, 1, false);
                    let scores = b.dot(queries, keys, width, heads, tokens);
                    b.softmax(scores, values, width, heads, tokens);
                }
            }
            let what = match family {
                "scores" => "attention scores",
                "attention" => "attention",
                _ => "queries and keys with no scores",
            };
            (
                width * tokens,
                format!("{what}, {width} channels, {heads} heads, {tokens} tokens"),
            )
        }
        "modernbert" => {
            let (width, heads, tokens) = (number(1)?, number(2)?, number(3)?);
            let (depth, inter, vocab) = (number(4)?, number(5)?, number(6)?);
            if width % heads != 0 || (width / heads) % 2 != 0 || !tokens.is_power_of_two() {
                return Err(format!(
                    "{spec:?}: the heads must divide the width into an even number of \
                     channels each, and the tokens be a power of two"
                ));
            }
            let flags = &parts[7.min(parts.len())..];
            if flags.iter().any(|flag| !matches!(*flag, "wide" | "padded")) {
                return Err(format!(
                    "{spec:?}: {flags:?} are not \"wide\" or \"padded\""
                ));
            }
            let (wide, padded) = (flags.contains(&"wide"), flags.contains(&"padded"));
            b.padded = padded;
            let at = b.embedding(vocab, width, tokens);
            if padded {
                let Some(Op::Embedding(embedding)) = b.ops.pop() else {
                    unreachable!("the embedding was the last operation")
                };
                let embedding = embedding.with_pad(PAD).map_err(|e| format!("{e:?}"))?;
                b.ops.push(embedding.into());
            }
            let mut at = b.norm(at, width, tokens);
            for layer in 0..depth {
                at = b.modern_block(at, layer, width, heads, tokens, inter, wide);
            }
            let stream = if wide && depth > 0 { 16 } else { INT8_BITS };
            at = b.norm_of(at, width, tokens, stream);
            if padded {
                // A score for each token, as Laya's head has: the mean would
                // mix the positions.
                b.per_token(at, (width, 3), tokens, false);
            } else {
                at = b.mean(at, width, tokens);
                b.dense(at, width, 3, false);
            }
            let length = tokens * 3 / 4;
            let ids = (0..tokens)
                .map(|p| match (padded, p < length) {
                    (true, false) => PAD as i64,
                    (true, true) => 1 + (b.rng.next() % (vocab as u64 - 1)) as i64,
                    (false, _) => (b.rng.next() % vocab as u64) as i64,
                })
                .collect();
            let model = Model::new(b.ops).map_err(|e| format!("{spec:?}: {e:?}"))?;
            return Ok(Built {
                model,
                input: ids,
                multiplies: b.multiplies,
                parameters: b.parameters,
                describe: format!(
                    "text encoder of ModernBERT's shape, {depth} blocks, {width} channels, \
                     {heads} heads, {tokens} tokens, a vocabulary of {vocab}{}{}",
                    if wide { ", wide" } else { "" },
                    if padded {
                        format!(", padded, a text of {length}")
                    } else {
                        String::new()
                    }
                ),
            });
        }
        other => return Err(format!("unknown model family {other:?}")),
    };
    let input = (0..n_in).map(|_| b.rng.int8() as i64).collect();
    let model = Model::new(b.ops).map_err(|e| format!("{spec:?}: {e:?}"))?;
    Ok(Built {
        model,
        input,
        multiplies: b.multiplies,
        parameters: b.parameters,
        describe,
    })
}

/// A field of `/proc/self/status` in kilobytes, or `None` off Linux.
fn status_kb(field: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|line| line.starts_with(field))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// Resets the kernel's record of this process's peak memory to its present
/// memory, so that the next reading is the peak of what follows.
fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

fn peak_mb() -> Option<f64> {
    status_kb("VmHWM:").map(|kb| kb as f64 / 1024.0)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn kind(spec: &TableSpec) -> &'static str {
    match spec {
        TableSpec::Input { .. } => "input",
        TableSpec::Length { .. } => "length",
        TableSpec::Mac { .. } => "mac",
        TableSpec::MatmulCheck { .. } => "matmul_check",
        TableSpec::DotCheck { .. } => "dot_check",
        TableSpec::Softmax { .. } => "softmax",
        TableSpec::Division { .. } => "division",
        TableSpec::LayerNorm { .. } => "layer_norm",
        TableSpec::Root { .. } => "root",
        TableSpec::Exponential { .. } => "exponential",
        TableSpec::Rescale { .. } => "rescale",
        TableSpec::Argmax { .. } => "argmax",
        TableSpec::Add { .. } => "add",
        TableSpec::ScaledAdd { .. } => "scaled_add",
        TableSpec::Product { .. } => "product",
        TableSpec::Rotary { .. } => "rotary",
        TableSpec::Embedding { .. } => "embedding",
        TableSpec::Entries { .. } => "entries",
        TableSpec::MaxPool { .. } => "max_pool",
        TableSpec::Copy { .. } => "copy",
        TableSpec::Constant { .. } => "constant",
        TableSpec::Activation { .. } => "activation",
        TableSpec::Range { .. } => "range",
    }
}

/// Proof parameters from `POW:BLOWUP:QUERIES[:FOLD[:LAST]]`.
fn raw_config(text: &str) -> Result<PcsConfig, String> {
    let numbers: Vec<u32> = text
        .split(':')
        .map(|part| part.parse().map_err(|_| format!("{text:?}: not numbers")))
        .collect::<Result<_, _>>()?;
    let [pow_bits, log_blowup, n_queries, rest @ ..] = numbers.as_slice() else {
        return Err(format!(
            "{text:?}: expected POW:BLOWUP:QUERIES[:FOLD[:LAST]]"
        ));
    };
    let fold_step = rest.first().copied().unwrap_or(1);
    let log_last = rest.get(1).copied().unwrap_or(0);
    if !(1..=16).contains(log_blowup) || log_last > 10 || fold_step == 0 {
        return Err(format!("{text:?}: outside what the proof library accepts"));
    }
    Ok(PcsConfig {
        pow_bits: *pow_bits,
        fri_config: FriConfig::new(log_last, *log_blowup, *n_queries as usize, fold_step),
        lifting_log_size: None,
    })
}

/// One measurement, in this process. With `raw`, the proof parameters are
/// those numbers, nothing is committed to and the proof is not verified.
fn one(spec: &str, parameters: &str, raw: Option<&str>, runs: usize) -> Result<Value, String> {
    let config = match raw {
        Some(text) => raw_config(text)?,
        None => named_parameters(parameters)
            .ok_or_else(|| format!("unknown parameters {parameters:?}"))?,
    };
    let built = build(spec)?;
    let model = &built.model;

    let start = Instant::now();
    let witness = ModelWitness::honest_from_input(model, built.input.clone(), 0, &[]);
    let inference = start.elapsed();
    let io = witness.public_io();
    let activations: usize = (0..=model.ops.len()).map(|t| model.tensor_len(t)).sum();

    reset_peak();
    let start = Instant::now();
    // A raw run still needs the table list, which does not depend on the
    // proof parameters; the test set stands in, and its timing is dropped.
    let commitment = setup(
        model,
        if raw.is_some() {
            PARAMETERS_INSECURE_TEST
        } else {
            parameters
        },
    )?;
    let setup_time = raw.is_none().then(|| ms(start.elapsed()));
    let setup_peak = if raw.is_some() { None } else { peak_mb() };

    let start = Instant::now();
    let traces = build_traces(model, &witness).map_err(|e| format!("{e:?}"))?;
    let traces_time = start.elapsed();

    let resident = status_kb("VmRSS:").map(|kb| kb as f64 / 1024.0);
    let mut best: Option<(Duration, ProveTimings)> = None;
    let mut proof = None;
    let mut prove_peak = None;
    for _ in 0..runs {
        reset_peak();
        let start = Instant::now();
        let (p, timings) =
            prove_timed(model, config, &io, &traces).map_err(|e| format!("{e:?}"))?;
        let elapsed = start.elapsed();
        prove_peak = peak_mb();
        if best.as_ref().is_none_or(|(b, _)| elapsed < *b) {
            best = Some((elapsed, timings));
        }
        proof = Some(p);
    }
    let (prove_time, timings) = best.expect("at least one run");
    let proof = proof.expect("at least one run");

    // The same proof from a model prepared beforehand, as a caller with
    // several inputs would make it.
    let start = Instant::now();
    let prepared = ModelProver::new(model, config)?;
    let prepare_time = start.elapsed();
    let mut best_prepared: Option<(Duration, ProveTimings)> = None;
    let mut prepared_peak = None;
    for _ in 0..runs {
        reset_peak();
        let start = Instant::now();
        let (again, timings) = prepared
            .prove_timed(&io, &traces)
            .map_err(|e| format!("{e:?}"))?;
        let elapsed = start.elapsed();
        prepared_peak = peak_mb();
        if again.to_bytes() != proof.to_bytes() {
            return Err("a prepared model gave another proof".into());
        }
        if best_prepared.as_ref().is_none_or(|(b, _)| elapsed < *b) {
            best_prepared = Some((elapsed, timings));
        }
    }
    let (prepared_time, prepared_timings) = best_prepared.expect("at least one run");
    drop(prepared);
    let encoded = proof.to_bytes();
    let bytes = encoded.len();
    // FNV-1a over the proof's bytes. Not a commitment to anything: it is
    // here so that two builds of the prover can be seen to give one proof.
    let checksum = encoded.iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    // Every value opened at the out-of-domain point. The proof library
    // combines them all with powers of one challenge before FRI.
    let opened_values = proof
        .stark_proof
        .sampled_values
        .iter()
        .flatten()
        .flatten()
        .count();
    // And what it adds to them: for a column opened at two points, a third
    // term that checks the column repeats as a short one should.
    let batched_values = opened_values
        + proof
            .stark_proof
            .sampled_values
            .iter()
            .flatten()
            .filter(|samples| samples.len() == 2)
            .count();

    let mut verify_time = None;
    if raw.is_none() {
        let mut best = Duration::MAX;
        for _ in 0..runs.max(3) {
            let candidate = proof.clone();
            let start = Instant::now();
            let verdict = verify(&commitment, &io, candidate);
            best = best.min(start.elapsed());
            if let Err(e) = verdict {
                return Err(format!("the proof was not accepted: {e:?}"));
            }
        }
        verify_time = Some(ms(best));
    }

    // Cells by kind of table, from the table list alone. A table's share is
    // what the list gains when the table is appended to those before it.
    let mut by_kind: std::collections::BTreeMap<&str, [u64; 3]> = Default::default();
    let mut before = [0u64; 3];
    for (i, table) in commitment.tables.iter().enumerate() {
        let cells = size(&commitment.tables[..=i]).cells;
        let entry = by_kind.entry(kind(table)).or_default();
        for tree in 0..3 {
            entry[tree] += cells[tree] - before[tree];
        }
        before = cells;
    }
    // The degree of each checked operation's polynomial in the matmul
    // challenge, added up: one less than its output elements, over all its
    // groups. Every layer here is proved with the check.
    let matmul_degree: u64 = model
        .ops
        .iter()
        .map(|op| match op {
            Op::Linear(_) | Op::Dot(_) | Op::Softmax(_) => op.n_out() as u64 - 1,
            // An accumulator for each output at each position.
            Op::Argmax(op) => op.layer.n_out as u64 - 1,
            Op::Add(_)
            | Op::Product(_)
            | Op::Rotary(_)
            | Op::Embedding(_)
            | Op::MaxPool(_)
            | Op::Norm(_)
            | Op::Copy(_)
            | Op::Constant(_) => 0,
        })
        .sum();
    let total = size(&commitment.tables);
    let by_kind_total: [u64; 3] =
        std::array::from_fn(|tree| by_kind.values().map(|cells| cells[tree]).sum());
    assert_eq!(by_kind_total, total.cells, "tables counted one by one");
    let max_log = column_log_sizes(&commitment.tables)
        .iter()
        .flatten()
        .copied()
        .max()
        .unwrap_or(0);

    Ok(json!({
        "spec": spec,
        "model": built.describe,
        "parameters_name": raw.map_or(parameters.to_string(), |text| format!("raw {text}")),
        "verified": raw.is_none(),
        "fold_step": config.fri_config.fold_step,
        "log_last_layer": config.fri_config.log_last_layer_degree_bound,
        "pow_bits": config.pow_bits,
        "log_blowup": config.fri_config.log_blowup_factor,
        "n_queries": config.fri_config.n_queries,
        "threads": std::env::var("RAYON_NUM_THREADS").ok().and_then(|t| t.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from)),
        "ops": model.ops.len(),
        "tables": commitment.tables.len(),
        "weights_and_biases": built.parameters,
        "multiplies": built.multiplies,
        "tensor_elements": activations,
        "max_log_size": max_log,
        "columns": total.columns,
        "cells": total.cells,
        "cells_by_kind": by_kind,
        "opened_values": opened_values,
        "batched_values": batched_values,
        "constraints": constraint_count(&commitment.tables),
        "matmul_degree": matmul_degree,
        "inference_ms": ms(inference),
        "setup_ms": setup_time,
        "traces_ms": ms(traces_time),
        "prove_ms": ms(prove_time),
        "prove_preprocessed_ms": ms(timings.preprocessed),
        "prove_main_ms": ms(timings.main),
        "prove_interaction_ms": ms(timings.interaction),
        "prove_stark_ms": ms(timings.stark),
        "prepare_ms": ms(prepare_time),
        "prove_prepared_ms": ms(prepared_time),
        "prove_prepared_main_ms": ms(prepared_timings.main),
        "prove_prepared_interaction_ms": ms(prepared_timings.interaction),
        "prove_prepared_stark_ms": ms(prepared_timings.stark),
        "prove_prepared_peak_mb": prepared_peak,
        "verify_ms": verify_time,
        "proof_bytes": bytes,
        "proof_checksum": format!("{checksum:016x}"),
        "setup_peak_mb": setup_peak,
        "resident_before_prove_mb": resident,
        "prove_peak_mb": prove_peak,
        "runs": runs,
    }))
}

/// The operations after which `model` may be cut: those from which one tensor
/// alone crosses to the operations after them. That tensor is then the
/// operation's own output. As `st.cuts` in the Python package.
fn places(model: &Model) -> Vec<usize> {
    let ops = &model.ops;
    let mut last_read = std::collections::HashMap::new();
    for (k, op) in ops.iter().enumerate() {
        for name in op.input_names() {
            last_read.insert(name.to_string(), k);
        }
    }
    let mut live = vec![model.input_name().to_string()];
    let mut places = Vec::new();
    for (k, op) in ops.iter().enumerate().take(ops.len().saturating_sub(1)) {
        live.retain(|name| last_read[name] > k);
        if last_read.get(op.output()).is_some_and(|&last| last > k) {
            live.push(op.output().to_string());
        }
        if live.len() == 1 {
            places.push(k);
        }
    }
    places
}

/// Whether operations compute something: a segment of joins, parts and
/// constants alone is not a model the prover takes.
fn computes(ops: &[Op]) -> bool {
    ops.iter()
        .any(|op| !matches!(op, Op::Copy(_) | Op::Constant(_)))
}

/// Where to cut `model` into `segments`: at the places nearest to equal
/// shares of its tensor elements, the input counted with the first. A
/// model that begins with an embedding has its first cut after the
/// embedding and the layer after it: the embedding's table of entries is as
/// large as a block, whatever its tensor elements, and an embedding alone
/// computes nothing to be a segment of its own.
fn choose_cuts(model: &Model, segments: usize) -> Result<Vec<usize>, String> {
    let ops = &model.ops;
    if segments >= 2 && matches!(ops[0], Op::Embedding(_)) {
        let mut cuts = vec![1];
        cuts.extend(shares(model, segments - 1, 2)?);
        return Ok(cuts);
    }
    shares(model, segments, 0)
}

/// Cuts for `segments` segments from operation `from` on, at the places
/// nearest to equal shares of those operations' tensor elements.
fn shares(model: &Model, segments: usize, from: usize) -> Result<Vec<usize>, String> {
    let ops = &model.ops;
    let mut cumulative = Vec::with_capacity(ops.len());
    let mut total = model.n_in() as u64;
    for op in ops {
        total += op.n_out() as u64;
        cumulative.push(total);
    }
    let base = from.checked_sub(1).map_or(0, |k| cumulative[k]);
    let places: Vec<usize> = places(model).into_iter().filter(|&p| p >= from).collect();
    let mut cuts: Vec<usize> = Vec::new();
    for j in 1..segments as u64 {
        let target = base + (total - base) * j / segments as u64;
        let start = cuts.last().map_or(from, |&c| c + 1);
        let best = places
            .iter()
            .copied()
            .filter(|&p| p >= start && computes(&ops[start..=p]))
            // Leave a place for each segment still to come.
            .filter(|&p| places.iter().filter(|&&q| q > p).count() >= segments - 1 - j as usize)
            .min_by_key(|&p| cumulative[p].abs_diff(target))
            .ok_or_else(|| {
                format!("the model has too few places to cut for {segments} segments")
            })?;
        cuts.push(best);
    }
    if !computes(&ops[cuts.last().map_or(from, |&c| c + 1)..]) {
        return Err("the last segment would compute nothing".into());
    }
    Ok(cuts)
}

/// The most tensor elements a model may have for a chain's output to be
/// checked against the whole model's, whose witness that holds at once.
const CHECK_LIMIT: usize = 100_000_000;

/// The padding token of a padded model of text.
const PAD: usize = 0;

/// The model of `spec` proved as a chain of `segments`: each segment set up,
/// proved and verified in turn, on the previous one's output. Memory is
/// measured for each segment from its start. The whole model's weights are
/// held throughout, as they are built in memory here; a chain proved from
/// files would hold one segment's.
fn chain(spec: &str, parameters: &str, segments: usize) -> Result<Value, String> {
    if segments == 0 {
        return Err("a chain has at least one segment".into());
    }
    let config =
        named_parameters(parameters).ok_or_else(|| format!("unknown parameters {parameters:?}"))?;
    let built = build(spec)?;
    let (n_ops, n_places) = (built.model.ops.len(), places(&built.model).len());
    let activations: usize = (0..=n_ops).map(|t| built.model.tensor_len(t)).sum();
    let cuts = choose_cuts(&built.model, segments)?;
    // A padded model's text: its ids before the padding token.
    let text_length = built.model.text_length(&built.input);
    let mut parts: Vec<Vec<Op>> = Vec::new();
    let mut ops = built.model.ops;
    for &end in cuts.iter().rev() {
        parts.push(ops.split_off(end + 1));
    }
    parts.push(ops);
    parts.reverse();

    let mut input = built.input;
    let first_input = input.clone();
    let mut input_bits = INT8_BITS;
    let mut rows = Vec::new();
    let mut first_op = 0;
    let (mut commitments, mut links, mut proofs) = (Vec::new(), Vec::new(), Vec::new());
    for ops in parts {
        let count = ops.len();
        reset_peak();
        let resident = status_kb("VmRSS:").map(|kb| kb as f64 / 1024.0);
        // A segment after a wide boundary reads it as wide. One of a padded
        // text after the first, with a padded softmax, is given its length.
        let part_of_text = !ops.iter().any(|op| matches!(op, Op::Embedding(_)))
            && ops
                .iter()
                .any(|op| matches!(op, Op::Softmax(s) if s.padded));
        let model = match part_of_text {
            true => Model::part_of_text(ops, input_bits),
            false => Model::reading(ops, input_bits),
        }
        .map_err(|e| format!("a segment: {e:?}"))?;
        input_bits = model.output_bits();
        let start = Instant::now();
        let length = model.text_tokens().and(text_length);
        let witness = ModelWitness::honest_from_text(&model, input.clone(), 0, &[], length);
        let io = witness.public_io();
        let witness_time = start.elapsed();
        let start = Instant::now();
        let prepared = ModelProver::new(&model, config)?;
        let commitment = prepared.commitment(parameters)?;
        let prepare_time = start.elapsed();
        let start = Instant::now();
        let traces = build_traces(&model, &witness).map_err(|e| format!("{e:?}"))?;
        let traces_time = start.elapsed();
        drop(witness);
        let start = Instant::now();
        let (proof, _) = prepared
            .prove_timed(&io, &traces)
            .map_err(|e| format!("{e:?}"))?;
        let prove_time = start.elapsed();
        drop((prepared, traces));
        let peak = peak_mb();
        let mut verify_time = Duration::MAX;
        for _ in 0..3 {
            let start = Instant::now();
            let verdict = verify(&commitment, &io, proof.clone());
            verify_time = verify_time.min(start.elapsed());
            verdict.map_err(|e| format!("a segment's proof was not accepted: {e:?}"))?;
        }
        let total = size(&commitment.tables);
        let max_log = column_log_sizes(&commitment.tables)
            .iter()
            .flatten()
            .copied()
            .max()
            .unwrap_or(0);
        rows.push(json!({
            "first_op": first_op,
            "ops": count,
            "input_len": io.input.len(),
            "output_len": io.output.len(),
            "tables": commitment.tables.len(),
            "columns": total.columns,
            "cells": total.cells,
            "max_log_size": max_log,
            "witness_ms": ms(witness_time),
            "prepare_ms": ms(prepare_time),
            "traces_ms": ms(traces_time),
            "prove_ms": ms(prove_time),
            "verify_ms": ms(verify_time),
            "proof_bytes": proof.to_bytes().len(),
            "resident_before_mb": resident,
            "peak_mb": peak,
        }));
        first_op += count;
        proofs.push(proof.to_bytes());
        if rows.len() < cuts.len() + 1 {
            links.push(
                Link::of(&io.output, commitment.public_output.bits)
                    .ok_or("a boundary is outside its width")?,
            );
        }
        commitments.push(commitment);
        input = io.output.iter().map(|&v| v as i64).collect();
    }

    // The chain as `verify` takes it: the segments' commitments in one, and
    // the boundaries and proofs in one proof, verified as a whole.
    let (chain_verify_ms, chain_proof_bytes) = if rows.len() > 1 {
        let commitment = ChainCommitment::new(commitments)?;
        let proof = ChainProof { links, proofs };
        let bytes = proof.to_bytes();
        let decoded = ChainProof::from_bytes(&bytes).map_err(|e| e.to_string())?;
        let io = tinystark_prover::model::PublicIo {
            input: first_input.iter().map(|&v| v as i32).collect(),
            output: input.iter().map(|&v| v as i32).collect(),
            length: None,
        };
        let start = Instant::now();
        verify_chain(&commitment, &io, &decoded)
            .map_err(|e| format!("the chain was not accepted: {e}"))?;
        (Some(ms(start.elapsed())), Some(bytes.len()))
    } else {
        (None, None)
    };

    // The chain's output is the whole model's. The whole model's witness
    // is held for that, so a model larger than this is not checked.
    let whole = build(spec)?;
    let same = (activations <= CHECK_LIMIT).then(|| {
        ModelWitness::honest_from_input(&whole.model, whole.input.clone(), 0, &[])
            .public_io()
            .output
            .iter()
            .map(|&v| v as i64)
            .collect::<Vec<_>>()
            == input
    });
    let sum = |name: &str| rows.iter().map(|row| field(row, name)).sum::<f64>();
    let cells: [f64; 3] = std::array::from_fn(|tree| {
        rows.iter()
            .map(|row| row["cells"][tree].as_f64().unwrap_or(0.0))
            .sum()
    });
    Ok(json!({
        "spec": spec,
        "model": whole.describe,
        "parameters_name": parameters,
        "segments": rows.len(),
        "cuts": cuts,
        "places": n_places,
        "same_output_as_whole": same,
        "threads": std::env::var("RAYON_NUM_THREADS").ok().and_then(|t| t.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from)),
        "ops": n_ops,
        "weights_and_biases": whole.parameters,
        "multiplies": whole.multiplies,
        "tensor_elements": activations,
        "cells": cells,
        "witness_ms": sum("witness_ms"),
        "prepare_ms": sum("prepare_ms"),
        "traces_ms": sum("traces_ms"),
        "prove_ms": sum("prove_ms"),
        "verify_ms": sum("verify_ms"),
        "proof_bytes": sum("proof_bytes"),
        "peak_mb": rows.iter().map(|row| field(row, "peak_mb")).fold(f64::NAN, f64::max),
        "chain_verify_ms": chain_verify_ms,
        "chain_proof_bytes": chain_proof_bytes,
        "parts": rows,
    }))
}

fn print_chain_header() {
    println!(
        "{:<24} {:<20} {:>4} {:>12} {:>9} {:>9} {:>9} {:>9} {:>9}  same",
        "model", "parameters", "segs", "cells", "prepare", "prove", "verify", "proof", "peak"
    );
}

fn print_chain_row(value: &Value) {
    let cells: f64 = value["cells"]
        .as_array()
        .map(|c| c.iter().filter_map(Value::as_f64).sum())
        .unwrap_or(f64::NAN);
    println!(
        "{:<24} {:<20} {:>4} {:>12} {:>7.0}ms {:>7.0}ms {:>7.1}ms {:>7.0}kB {:>7.0}MB  {}",
        value["spec"].as_str().unwrap_or("?"),
        value["parameters_name"].as_str().unwrap_or("?"),
        field(value, "segments"),
        cells,
        field(value, "prepare_ms"),
        field(value, "prove_ms"),
        field(value, "verify_ms"),
        field(value, "proof_bytes") / 1e3,
        field(value, "peak_mb"),
        value["same_output_as_whole"],
    );
}

fn field(value: &Value, name: &str) -> f64 {
    value[name].as_f64().unwrap_or(f64::NAN)
}

fn print_header() {
    println!(
        "{:<18} {:<22} {:>3} {:>11} {:>12} {:>8} {:>9} {:>9} {:>9} {:>8} {:>9} {:>9}",
        "model",
        "parameters",
        "thr",
        "multiplies",
        "cells",
        "infer",
        "prove",
        "prepared",
        "verify",
        "proof",
        "peak",
        "ratio"
    );
}

fn print_row(value: &Value) {
    let cells: f64 = value["cells"]
        .as_array()
        .map(|c| c.iter().filter_map(Value::as_f64).sum())
        .unwrap_or(f64::NAN);
    println!(
        "{:<18} {:<22} {:>3} {:>11} {:>12} {:>6.1}ms {:>7.0}ms {:>7.0}ms {:>7.1}ms {:>6.0}kB {:>7.0}MB {:>8.0}x",
        value["spec"].as_str().unwrap_or("?"),
        value["parameters_name"].as_str().unwrap_or("?"),
        field(value, "threads"),
        field(value, "multiplies"),
        cells,
        field(value, "inference_ms"),
        field(value, "prove_ms"),
        field(value, "prove_prepared_ms"),
        field(value, "verify_ms"),
        field(value, "proof_bytes") / 1e3,
        field(value, "prove_peak_mb"),
        field(value, "prove_ms") / field(value, "inference_ms"),
    );
}

const DEFAULT_SPECS: &str = "mlp,dense:1024:1024,dense:4096:4096,cnn:16:8,cnn:32:16,cnn:64:32,\
                             resnet:1:16:32,resnet:3:16:32,resnet:5:16:32,resnet:3:32:32";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let runs: usize = option("--runs").and_then(|r| r.parse().ok()).unwrap_or(1);

    let segments = option("--segments");
    if let Some(spec) = option("--one") {
        let parameters = option("--params").unwrap_or_else(|| PARAMETERS_INSECURE_TEST.into());
        let result = match &segments {
            Some(n) => match n.parse() {
                Ok(n) => chain(&spec, &parameters, n),
                Err(_) => Err(format!("--segments {n:?} is not a number")),
            },
            None => one(&spec, &parameters, option("--raw").as_deref(), runs),
        };
        match result {
            Ok(value) => println!("{value}"),
            Err(message) => {
                eprintln!("{message}");
                std::process::exit(1);
            }
        }
        return;
    }

    let specs = option("--specs").unwrap_or_else(|| DEFAULT_SPECS.into());
    // Named sets, then raw settings marked by a leading "raw=".
    let mut settings: Vec<(String, Option<String>)> = Vec::new();
    if let Some(names) = option("--params") {
        settings.extend(names.split(',').map(|name| (name.to_string(), None)));
    }
    if let Some(raws) = option("--raw") {
        settings.extend(
            raws.split(',')
                .map(|raw| (format!("raw {raw}"), Some(raw.to_string()))),
        );
    }
    if settings.is_empty() {
        settings.push((PARAMETERS_INSECURE_TEST.into(), None));
    }
    let threads = option("--threads").unwrap_or_default();
    let out = option("--out");
    let program = std::env::current_exe().expect("this program's path");
    let mut lines = Vec::new();
    if let Some(counts) = &segments {
        if !settings.iter().all(|(_, raw)| raw.is_none()) {
            eprintln!("--segments takes named parameter sets, not --raw");
            std::process::exit(2);
        }
        print_chain_header();
        for spec in specs.split(',') {
            for (parameters, _) in &settings {
                for count in counts.split(',') {
                    let mut child = std::process::Command::new(&program);
                    child.args(["--one", spec, "--segments", count, "--params", parameters]);
                    if !threads.is_empty() {
                        child.env("RAYON_NUM_THREADS", &threads);
                    }
                    let output = child.output().expect("starting a measurement");
                    let text = String::from_utf8_lossy(&output.stdout);
                    match serde_json::from_str::<Value>(text.trim()) {
                        Ok(value) if output.status.success() => {
                            print_chain_row(&value);
                            lines.push(value.to_string());
                        }
                        _ => println!(
                            "{spec:<24} {parameters:<20} {count:>4} failed: {}",
                            String::from_utf8_lossy(&output.stderr).trim()
                        ),
                    }
                }
            }
        }
        if let Some(path) = out {
            std::fs::write(&path, lines.join("\n") + "\n").expect("writing the results");
            println!("wrote {path}");
        }
        return;
    }
    print_header();
    for spec in specs.split(',') {
        for (parameters, raw) in &settings {
            for threads in threads.split(',') {
                let mut child = std::process::Command::new(&program);
                child.args(["--one", spec, "--runs"]);
                child.arg(runs.to_string());
                match raw {
                    Some(raw) => child.args(["--raw", raw]),
                    None => child.args(["--params", parameters]),
                };
                if !threads.is_empty() {
                    child.env("RAYON_NUM_THREADS", threads);
                }
                let output = child.output().expect("starting a measurement");
                let text = String::from_utf8_lossy(&output.stdout);
                match serde_json::from_str::<Value>(text.trim()) {
                    Ok(value) if output.status.success() => {
                        print_row(&value);
                        lines.push(value.to_string());
                    }
                    _ => println!(
                        "{spec:<18} {parameters:<22} failed: {}",
                        String::from_utf8_lossy(&output.stderr).trim()
                    ),
                }
            }
        }
    }
    if let Some(path) = out {
        std::fs::write(&path, lines.join("\n") + "\n").expect("writing the results");
        println!("wrote {path}");
    }
}
