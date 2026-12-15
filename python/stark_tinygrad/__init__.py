"""Provable inference for quantized tinygrad models.

    import stark_tinygrad as st

    def model(x):
        x = st.activation(st.linear(x, layer0), st.relu_table())
        return st.linear(x, layer1)

    description = st.export(model, input_shape=(784,))        # once per model
    commitment = st.setup(description, "model/")

    y, witness = st.run(model, x, description)                # per inference
    proof = st.prove(description, witness, "model/", "run/")

    assert st.verify(commitment, public_input=x.numpy(),      # anywhere
                     public_output=y.numpy(), proof=proof)

`quant` holds quantization spec v0: the normative numpy reference and the
tinygrad implementation that must match it bit for bit. See docs/DESIGN.md.
"""

from .bridge import MATMUL_CHECK, MATMUL_ROWS, Prover, ProverError, prove, setup, verify
from .export import ModelDescription, evaluate_ref, export
from .quant import (
    AddLayer,
    AddParams,
    ConvLayer,
    ConvParams,
    DenseLayer,
    LinearParams,
    MaxPoolLayer,
    MaxPoolParams,
    QuantError,
    avg_pool_params,
    identity_table,
    relu_table,
    table_from_function,
)
from .run import Witness, run
from .trace import activation, add, avg_pool2d, conv2d, flatten, linear, max_pool2d

__version__ = "0.0.0"

__all__ = [
    "AddLayer",
    "AddParams",
    "ConvLayer",
    "ConvParams",
    "DenseLayer",
    "add",
    "avg_pool2d",
    "avg_pool_params",
    "conv2d",
    "flatten",
    "LinearParams",
    "MaxPoolLayer",
    "MaxPoolParams",
    "ModelDescription",
    "Prover",
    "ProverError",
    "QuantError",
    "Witness",
    "activation",
    "evaluate_ref",
    "export",
    "identity_table",
    "linear",
    "max_pool2d",
    "prove",
    "relu_table",
    "run",
    "setup",
    "MATMUL_CHECK",
    "MATMUL_ROWS",
    "table_from_function",
    "verify",
]
