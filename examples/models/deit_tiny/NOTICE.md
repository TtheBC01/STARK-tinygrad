# The weights in this folder

`weights.npz` is made from the weights of DeiT-Tiny, published by Facebook AI
at https://github.com/facebookresearch/deit under the Apache License, Version
2.0, and taken from the timm project's copy,
https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k.

Copyright (c) 2015-present, Facebook, Inc. All rights reserved.

They have been changed: `examples/quantize_deit_tiny.py` rounded them to int8,
with other changes that come with that. The license is in
[`LICENSE-APACHE`](../../../LICENSE-APACHE).

The model is described in "Training data-efficient image transformers &
distillation through attention" by Hugo Touvron and others, 2021. Its authors
have no part in this project and have not endorsed it.
