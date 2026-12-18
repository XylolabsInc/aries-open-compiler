<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization

Weight quantization, block Walsh-Hadamard rotation, 8-bit and 16-bit (`PL_HL_S8S8`) activations, calibration, and unsupported precision modes in `aries-open-compiler` (`crates/mxcc-quant/`, `crates/mxcc-calib/`, `crates/mxcc-emit/src/llm.rs`).

## Weight quantization (INT8 / INT4 per-channel)

Weight quantizers emit symmetric per-output-channel scales (`zero_point = 0`) over `[OC, K]` (`qmax = 127` for INT8 `[-127, 127]`, `qmax = 7` for INT4 clamped to `[-7, 7]`; signed 4-bit `-8` fits the wire format but is not emitted by `mxcc-quant`):

| CLI `--weights` | Method | Mechanism | Best fit |
| --- | --- | --- | --- |
| `minmax` | Per-channel MinMax | `scale = max(absmax / qmax, 1e-8)` per output row | Fast baseline and smoke builds |
| `mse` (default) | Per-channel MSE clip | 19-step grid over `clip_ratio in [0.55 ..= 1.00]` minimizing squared weight error per OC | General INT8 CNNs and W4/W8 LLM projections |
| `smoothquant` | SmoothQuant (`arXiv:2211.10438`, 2022) | `s_j = max(\|X_j\|)^alpha / max(\|W_j\|)^(1 - alpha)`, scaling `X' = X / s` and `W' = W * s` (`default alpha = 0.85` W8, `0.50` W4; `0.0` with `--hadamard`) | Transformer projections with activation channel outliers |
| `gptq` | Second-order GPTQ (`arXiv:2210.17323`, 2022) | Calibration Hessian `H = X^T X + damp * diag` with block Cholesky error compensation (`damp_percent`, `actorder`, `block_size`) | High-sensitivity 4-bit or 8-bit Linear layers |

Analytical bias correction (`bias_correction = true` by default) shifts quantized biases using calibration channel means to cancel mean drift.

## Orthogonal block Walsh-Hadamard rotation (`--hadamard`)

`mxcc compile-llm --hadamard` (with optional `--hadamard-block <pow2>`, default `2048`) applies an orthogonal block Walsh-Hadamard transform to weight input channels before quantization and sets `hadamard_block_v1` (`FLAG_HAS_HADAMARD_ROTATION`, `MXQP v2`) so `aries-open-runtime` applies the matching online FWHT to activations before projection. SmoothQuant defaults to `alpha = 0.0` when `--hadamard` is enabled.

## Supported precision schemes

| Scheme | Weights (`0xFF4C`) | Activations (`@IPT` / SRAM) | Post-MAC (`0xFF44`) | Silicon status |
| --- | --- | --- | --- | --- |
| `W8A8` | INT8 (`[-127, 127]`, `4,096 B` per `64 x 64` tile) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 |
| `W4A8` (`W4xA8`) | INT4 (`[-7, 7]` in `[-8, 7]` wire format, `2,048 B`/tile, OC-pair `(2*c, 2*c+1)`, `MAC_EXEC` bit 14 `0x4000`) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 |
| `W8A16` / `W4A16` / `O16` (`--act-bits 16`, `--out-bits 16`, `--a16-projs`, `--o16-projs`) | INT8 or INT4 (`0xFF4C`) | Signed 16-bit planar `PL_HL_S8S8` (`128 B` per 64-ch tile, `V = 256 * hi_s8 + lo_s8`, `[-32768, +32639]`); emits `MXQP v2` (`a16_s8s8_v1`) | `O16` shifts `byte[496]` by `+8` (`exp = byte[496] + nib - 15`) | Bit-exact on MLA100 (`30/30` Phase-2A probes; requires calibration unless `--allow-uncalibrated-a16`) |
| Mixed LLM (`W4A8 + W8 head`) | INT4 transformer layers (`--bits 4`) + INT8 `lm_head` (`--lm-head-bits 8`) | Homogeneous dynamic A8 (or per-projection A16/O16) | Per-channel `out_scale` on hidden projections, uniform `out_scale` on `lm_head` | Bit-exact Layer-0 7/7 + full 32-layer `skt/A.X-3.1-Light` on MLA100 |

## Activation calibration and homogeneous dynamic A8 scaling

### Static activation calibration (vision / ONNX path)

`crates/mxcc-calib/src/eval.rs` runs an FP32 reference forward pass over user `.npy` tensors (`[S, C, H, W]` or `[1, C, H, W]`) to compute symmetric scalar scales `max(threshold / 127, 1e-6)`:

- `minmax`: observes all elements.
- `p99.99` (default): deterministic strided sampling (up to `16,384` values/image, target `65,536` per tensor).
- `mse`: squared-error threshold search on sampled activations.

### Homogeneous dynamic A8 scaling (LLM path)

Static activation scales struggle on autoregressive LLMs because BOS token sinks dwarf normal decode magnitudes. Because Llama/Qwen/Gemma linear projections are bias-free (`Y = X @ W^T`), `(c * X) @ W^T = c * (X @ W^T)`:

1. Calibration tracks per-projection peak gain `gain_max = max_t (max(|y_t|) / max(|x_t|))` (and optional per-OC peaks on hidden projections).
2. Each subgraph compiles with `in_scale = 1 / 127` and `out_scale = (gain_max * 1.10) / 127` (10% headroom).
3. Before each projection, host normalizes `x_norm = x_t / a_t` (`a_t = max(|x_t|)`) into `[-127, +127]`, runs the fixed `0xFF44` NPU GEMM, and rescales outputs by `a_t`.
4. `lm_head` uses one uniform scalar `out_scale` across all logits to preserve argmax ordering; hidden projections use per-channel `0xFF44` `out_scales` (`encode_post_mac_params_per_channel`) with automatic shift-headroom rescaling when a 64-channel block's exponent span exceeds `15`.

## What is not supported yet

1. Internal FP16 MAC activations (`0x8003` boundary FP16 is supported by `aries-open-runtime` on precompiled vendor `.mxq` files, while `mxcc` emits `A8` or integer `PL_HL_S8S8` `A16`/`O16` activations).
2. Automated `W4V8`-style multimodal mixed-precision schedules across vision encoders, DeepStack projectors, and audio frontends.
3. Sub-channel group quantization (`group_size < K`, e.g., `g32`/`g64`/`g128`): `0xFF44` applies one scale per output channel across full `K`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
