"""Provable inference for quantized tinygrad models.

    import tinystark as st

    def model(x):
        x = st.activation(st.linear(x, layer0), st.relu_table())
        return st.linear(x, layer1)

    description = st.export(model, input_shape=(784,))        # once per model
    commitment = st.setup(description, "model/")

    y, witness = st.run(model, x, description)                # per inference
    proof = st.prove(description, witness, "model/", "run/")

    assert st.verify(commitment, public_input=x.numpy(),      # anywhere
                     public_output=y.numpy(), proof=proof)

A trained model in real numbers is turned into one like that by `quantize`:
it is written with the layer functions of `real` in place of the ones here.

`quant` holds quantization spec v0: the normative numpy reference and the
tinygrad implementation that must match it bit for bit. See docs/DESIGN.md.
"""

from .bridge import (
    MATMUL_CHECK,
    MATMUL_ROWS,
    InsecureParametersWarning,
    Prover,
    ProverError,
    check_commitment,
    prove,
    prove_chain,
    setup,
    verify,
)
from . import real
from .chain import Chain, cuts, run_chain, segment
from .evaluate import evaluate_batch
from .export import ModelDescription, evaluate_ref, export
from .quant import (
    AddLayer,
    AddParams,
    ConcatLayer,
    ConstantLayer,
    ConvLayer,
    ConvParams,
    DenseLayer,
    DotLayer,
    DotParams,
    EmbeddingLayer,
    LayerNormLayer,
    LayerNormParams,
    LinearParams,
    MaxPoolLayer,
    MaxPoolParams,
    ArgmaxParams,
    ProductLayer,
    ProductParams,
    QuantError,
    RotaryLayer,
    RotaryParams,
    SoftmaxLayer,
    SoftmaxParams,
    TakeLayer,
    avg_pool_params,
    identity_table,
    relu_table,
    softmax_weights,
    table_from_function,
)
from .quantizer import Quantized, load_quantized, quantize
from .run import Witness, run
from .trace import (
    activation,
    add,
    avg_pool2d,
    channel_dot,
    concat,
    constant,
    conv2d,
    embedding,
    flatten,
    layer_norm,
    linear,
    max_pool2d,
    argmax,
    product,
    rotary,
    softmax_average,
    take,
)

#: As in pyproject.toml.
__version__ = "0.1.0a2"

__all__ = [
    "AddLayer",
    "AddParams",
    "Chain",
    "ConcatLayer",
    "ConstantLayer",
    "ConvLayer",
    "ConvParams",
    "DenseLayer",
    "DotLayer",
    "DotParams",
    "EmbeddingLayer",
    "ProductLayer",
    "ProductParams",
    "RotaryLayer",
    "RotaryParams",
    "add",
    "avg_pool2d",
    "avg_pool_params",
    "channel_dot",
    "check_commitment",
    "concat",
    "constant",
    "conv2d",
    "cuts",
    "embedding",
    "flatten",
    "InsecureParametersWarning",
    "LayerNormLayer",
    "LayerNormParams",
    "LinearParams",
    "MaxPoolLayer",
    "MaxPoolParams",
    "ArgmaxParams",
    "ModelDescription",
    "Prover",
    "ProverError",
    "QuantError",
    "Quantized",
    "SoftmaxLayer",
    "SoftmaxParams",
    "TakeLayer",
    "Witness",
    "activation",
    "evaluate_batch",
    "evaluate_ref",
    "export",
    "identity_table",
    "layer_norm",
    "linear",
    "load_quantized",
    "max_pool2d",
    "argmax",
    "prove",
    "product",
    "prove_chain",
    "quantize",
    "real",
    "relu_table",
    "rotary",
    "run",
    "run_chain",
    "segment",
    "setup",
    "softmax_average",
    "softmax_weights",
    "take",
    "MATMUL_CHECK",
    "MATMUL_ROWS",
    "table_from_function",
    "verify",
]
