<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization

Options of `mxcc compile-llm`. `mxcc compile` and `mxcc compile-onnx-pack` take `--weights` and `--bits 8` or `4` as well; `compile-onnx-pack` has only `minmax` and `mse`.

## Weights

Each output channel has one scale, and the zero point is 0.

| `--weights` | Method |
| --- | --- |
| `minmax` | Scale from the largest weight |
| `mse` (default) | Clip range with the smallest squared error, from 55 to 100 % of the largest weight |
| `smoothquant` | [SmoothQuant](https://arxiv.org/abs/2211.10438), then `mse`. `--smooth-alpha` sets the exponent: by default 0.85 with 8-bit and 0.50 with 4-bit weights, 0 with `--hadamard` |
| `gptq` | [GPTQ](https://arxiv.org/abs/2210.17323). Best with 4 bits; needs calibration data |

| Option | Effect |
| --- | --- |
| `--bits 2\|4\|8` | Width of the layers (default 4) |
| `--lm-head-bits 2\|4\|8` | Width of `lm_head` (default 4) |
| `--mixed-w8-layers LIST` | 8 bits for these layers: `edges`, `first2`, `last2`, `0,1,-1` or `0..2` |
| `--mixed-w8-projs LIST` | 8 bits for these projections, for example `down_proj,lm_head` |
| `--bits-map FILE` | Width per projection, see [below](#w6-planes-and-per-projection-widths---bits-map) |
| `--hadamard` | Rotate inputs and weights, which spreads outliers. `--hadamard-block N` sets the block size |
| `--no-w4-full-range` | Keep 4-bit GPTQ weights in -7 to 7. Llama and Qwen builds use -8 to 7 by default, Gemma 4 builds with `--w4-full-range` |

## Activations

8-bit inputs are scaled anew for every token, so rare large values don't cost resolution elsewhere. Outputs use a scale from the calibration, with 10 % headroom.

`mxcc compile` finds fixed scales from your samples; `--act` picks `minmax`, `mse`, `p99.9` or `p99.99` (default).

`--calib-tokens-file FILE` gives the calibration text as token IDs, separated by spaces or commas. `--calib-seq-len` sets the length of a sequence (default 256).

## 16-bit activations and outputs (`A16` / `O16`)

`--act-bits 16 --out-bits 16` uses 16-bit inputs and outputs. `--a16-projs` and `--o16-projs` choose the projections. These builds need calibration data, unless you pass `--allow-uncalibrated-a16`.

`--o16-out-headroom 2` or `4` widens the output range by this factor, so that values outside the calibrated range are not cut off. Each factor of 2 costs one bit of resolution. A scale that no longer fits is a compile error. [gemma4.md](gemma4.md#output-headroom) shows the effect on accuracy.

## W6 planes and per-projection widths (`--bits-map`)

`--bits-map FILE` sets the width of each projection:

```json
{"rules": [{"layers": "*", "role": "gate_up_proj", "bits": 6}, {"layers": "0,-1", "role": "o_proj", "bits": 8}]}
```

- `layers` is `*` or a list as in `--mixed-w8-layers`. A rule for `lm_head` ignores it.
- `role` is a projection name as in `--mixed-w8-projs`.
- `bits` is 2, 4, 6 or 8. 6 bits need 16-bit inputs and take 75 % of the space of 8 bits.

Later rules override earlier ones, and the map overrides the other width options. With `--fuse-qkv-mlp`, all parts of a fused projection need the same width.

## Importance matrices (`--imatrix`)

`--imatrix FILE` weights the quantization error with an importance matrix from llama.cpp's `llama-imatrix` (GGUF or the old `.dat`). It works for Llama and Qwen models and not with `--weights minmax`.

| llama.cpp tensor | Input of |
| --- | --- |
| `blk.{l}.attn_q.weight`, `attn_k`, `attn_v` | `q_proj`, `k_proj`, `v_proj` (`qkv_proj`) of layer `l` |
| `blk.{l}.attn_output.weight` | `o_proj` |
| `blk.{l}.ffn_gate.weight`, `ffn_up` | `gate_proj`, `up_proj` (`gate_up_proj`) |
| `blk.{l}.ffn_down.weight` | `down_proj` |
| `output.weight` (`token_embd.weight` with tied embeddings) | `lm_head` |

The compile stops if an entry has the wrong width or no tokens. Entries without a matching projection are reported and ignored, and projections without an entry are quantized as without the option.

| Option | Effect |
| --- | --- |
| `--imatrix-weight W` | Share of the matrix against the calibration data, 0 to 1 (default 1) |
| `--imatrix-lambda L` | Strength of the prior that GPTQ builds from the importance (default 1, 0 turns it off) |
| `--imatrix-out FILE` | Write the calibration statistics as a GGUF matrix that llama.cpp can read |

GPTQ builds with calibration data use this prior without `--imatrix` too. In three Qwen3-1.7B builds it lowered the KL divergence from the original model by 4 to 32 %. Gemma 4 builds don't use it.

The prior is on by default since v0.1.2, the 4-bit range -8 to 7 since v0.2.0. For the weights of an older pack, add `--imatrix-lambda 0` and `--no-w4-full-range`.

## Mixed-precision search (`--bits-search-budget`)

`--bits-search-budget BPW --bits-search-out FILE` writes a `--bits-map` file instead of a pack. It gives each projection the width that keeps the total error smallest while the weights take at most `BPW` bits on average. It works for Llama and Qwen models.

| Option | Effect |
| --- | --- |
| `--bits-search-widths LIST` | Widths to choose from (default `8,6,4`) |
| `--bits-search-sensitivity FILE` | Your own error values: a JSON list of `{"layer": 3, "role": "qkv_proj", "bits": 6, "kl": 0.0012}`, or a matrix from `llama-imatrix --dkl-probe` |

Without `--bits-search-sensitivity` the search estimates the error from the calibration data or the importance matrix, so it needs one of them.

## Not supported

- Several scales per output channel (group sizes such as 32, 64 or 128).
- Automatic mixed precision for vision and audio encoders.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
