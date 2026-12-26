<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# ONNX operators

These are the operators that `mxcc compile-onnx-pack` accepts. If a model uses an operator or a form that is not supported, `mxcc` stops and names the node and the reason.

## On the NPU

| Operator | Condition | Limits |
| --- | --- | --- |
| `Conv` | `group` is 1, and input channels times kernel size are at most 15,360 | One or two spatial axes, constant weight |
| `Gemm` | The weight is constant and has at most 15,360 inputs | Integers need whole `alpha` and `beta` |
| `MatMul` | The second input is a constant matrix with at most 15,360 rows | None |

If the condition is not met, the operator runs on the host.

## On the host

| Group | Operators without limits |
| --- | --- |
| Activations | `Relu`, `LeakyRelu`, `PRelu`, `Elu`, `Celu`, `Gelu`, `QuickGelu`, `Swish`, `Silu`, `HardSwish`, `HardSigmoid`, `Mish`, `Sigmoid`, `Tanh`, `Softplus`, `Clip`, `Softmax`, `LogSoftmax` |
| Elementwise | `Div`, `Sqrt`, `Reciprocal`, `Exp`, `Log`, `Erf`, `Sin`, `Cos`, `Tan`, `Abs`, `Max`, `Min`, `Equal`, `Less`, `LessOrEqual`, `Greater`, `GreaterOrEqual` |
| Normalization and reductions | `BatchNormalization`, `GroupNormalization`, `InstanceNormalization`, `LpNormalization`, `ReduceMean`, `ReduceSum`, `ReduceMax`, `ReduceMin` |
| Shapes | `Reshape`, `Flatten`, `Transpose`, `Squeeze`, `Unsqueeze`, `Concat`, `Split`, `Slice`, `Pad`, `DepthToSpace`, `SpaceToDepth`, `Upsample` |
| Others | `Constant`, `ConstantOfShape`, `Dropout`, `Expand`, `Gather`, `GatherND`, `GlobalAveragePool`, `Identity`, `Shape`, `Tile`, `Where` |

| Operator | Limits |
| --- | --- |
| `Add` | No UINT32 or UINT64 |
| `Sub` | No UINT32 or UINT64 |
| `Mul` | No 16-bit integers, UINT32 or UINT64 |
| `Pow` | Integers need constant whole exponents |
| `Cast` | FLOAT16, BFLOAT16 and DOUBLE are kept in FP32; no signed integers to UINT32 or UINT64 |
| `ConvTranspose` | One or two spatial axes, constant weight |
| `MaxPool` | No dilations, no `Indices` output |
| `AveragePool` | No dilations |
| `LayerNormalization` | Scale and bias of the full normalized shape or one element |
| `ReduceL2` | Needs axes; no integers |
| `Resize` | No `antialias` when an axis shrinks, no `tf_crop_and_resize`; integers with `nearest` only |
| `RNN` | `sequence_lens` only if all are equal to the length |
| `GRU` | `sequence_lens` only if all are equal to the length |
| `LSTM` | `sequence_lens` only if all are equal to the length |

`mxcc` also refuses:

- an `auto_pad` of `SAME_UPPER` or `SAME_LOWER` that would leave out more than one element;
- a broadcast `axis` of opset 6 and older that differs from today's broadcasting.

## Accuracy

Except for those under "Others", each operator gives the same results as ONNX Runtime 1.32.0 on small test models, with all operators on the host. The cases are in `crates/mxcc-emit/tests/data/onnx_ops.json`.

- The host computes in FP32, so integers are exact only up to 2^24.
- With NaN or infinite inputs, `Relu`, `Clip`, `Softmax`, `ReduceMax` and `ReduceMin` can differ from ONNX.
- Infinite constants become 1e30 or -1e30, except in packs with plan version 3.

## Runtime versions

A pack carries the lowest [plan version](../FORMAT_EXT.md#26-onnx-graph-plan-onnx_pack_planjson) that has all of its operators. A runtime that is too old refuses it.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
