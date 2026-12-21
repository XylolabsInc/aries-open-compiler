<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization

Weight quantization, activation calibration, homogeneous dynamic A8 scaling, and unsupported precision modes in `aries-open-compiler` (`crates/mxcc-quant/`, `crates/mxcc-calib/`, `crates/mxcc-emit/src/llm.rs`).

## Supported weight quantization (INT8 / INT4 per-channel)

Weight quantizers use one scale per output channel over `[OC, K]` and a zero point of zero. INT8 uses `[-127, 127]`, and INT4 defaults to `[-7, 7]`.

| CLI `--weights` | Method | Mechanism | Best fit |
| --- | --- | --- | --- |
| `minmax` | Per-channel MinMax | `scale = max(absmax / qmax, 1e-8)` per output row | Fast baseline and smoke builds |
| `mse` (default) | Per-channel MSE clip | 19-step grid over `clip_ratio in [0.55 ..= 1.00]` minimizing squared weight error per OC | General INT8 CNNs and W4/W8 LLM projections |
| `smoothquant` | SmoothQuant (`arXiv:2211.10438`, 2022) | Computes `s_j = max(\|X_j\|)^alpha / max(\|W_j\|)^(1 - alpha)`, scales `X' = X / s` and `W' = W * s` before quantization (`default alpha = 0.85` W8, `0.50` W4; `--smooth-alpha 0.0` disables) | Transformer projections with activation channel outliers |
| `gptq` | Second-order GPTQ (`arXiv:2210.17323`, 2022) | Cholesky error compensation with activation order and damping of 1% of the mean calibration Hessian diagonal | High-sensitivity 4-bit or 8-bit Linear layers |

LLM GPTQ uses the full calibration Hessian through input width 2,048. With Hadamard and at least one calibration row per input column, W4 uses the full Hessian through width 6,144. This captures correlations across the full input of Qwen3-1.7B `down_proj`. Other wide projections use block-diagonal Hessians.

`mxcc compile-llm --weights gptq --w4-full-range` fits W4 weights on `[-8, 7]` using both signed extrema to set the scale search range. Code `-8` is experimental pending MLA100 validation. The option applies only to W4 projections, including those in mixed-precision packs.

Analytical bias correction (`bias_correction = true` by default) shifts quantized biases using calibration channel means to cancel mean drift.

## Supported precision schemes (`W8A8` and `W4A8`)

| Scheme | Weights (`0xFF4C`) | Activations (`@IPT` / SRAM) | Post-MAC (`0xFF44`) | Silicon status |
| --- | --- | --- | --- | --- |
| `W8A8` | INT8 (`[-127, 127]`, `4,096 B` per `64 x 64` tile) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 (`mxcc` probes & `skt/A.X-3.1-Light` W8A8) |
| `W4A8` (`W4xA8`) | INT4 (default `[-7, 7]`, `2,048 B` per `64 x 64` tile, OC-pair `(2*c, 2*c+1)`, `MAC_EXEC` bit 14 `0x4000`) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 (`mxcc` probes & `skt/A.X-3.1-Light` W4A8) |
| Mixed LLM (`W4A8 + W8 head`) | INT4 transformer layers (`--bits 4`) + INT8 `lm_head` (`--lm-head-bits 8`) | Signed INT8 with homogeneous dynamic A8 scaling | Per-channel output scales on hidden projections, uniform `out_scale` on `lm_head` | Bit-exact Layer-0 7/7 + full 32-layer `skt/A.X-3.1-Light` on MLA100 |

## Activation calibration and homogeneous dynamic A8 scaling

### Static activation calibration (vision / ONNX Path)

`crates/mxcc-calib/src/eval.rs` runs an FP32 reference forward pass over user `.npy` tensors (`[S, C, H, W]` or `[1, C, H, W]`) to compute symmetric scalar activation scales `max(threshold / 127, 1e-6)`:

- `minmax`: observes all elements.
- `p99.99` (default percentile): deterministic strided sampling (up to `16,384` values/image, target `65,536` per tensor).
- `mse`: squared-error optimal threshold search on sampled activations.

### Homogeneous dynamic A8 scaling (LLM Path)

Static activation scales break on autoregressive LLMs because early tokens (BOS token sinks) have orders-of-magnitude larger peaks than decode tokens: a wide static scale crushes normal tokens into a few INT8 levels, while a tight scale clips outliers.

Llama linear projections have zero bias (`Y = X @ W^T`), so `(c * X) @ W^T = c * (X @ W^T)`. `mxcc compile-llm` uses this directly without changing fixed `0xFF44` multipliers:

1. Calibration tracks per-projection peak gain `gain_max = max_t (max(|y_t|) / max(|x_t|))` (and optional per-OC peaks on hidden projections).
2. Each subgraph compiles with `in_scale = 1 / 127` and `out_scale = (gain_max * 1.10) / 127` (10% headroom).
3. At runtime, before each token projection, the host computes `a_t = max(|x_t|)`, normalizes `x_norm = x_t / a_t` across `[-127, +127]`, runs the fixed `0xFF44` NPU GEMM, and multiplies the output by `a_t`.
4. `lm_head` uses one uniform scalar `out_scale` across all `102,400` logits to avoid inter-channel shift clipping while preserving logit order; hidden projections use per-channel `0xFF44` `out_scales` (`encode_post_mac_params_per_channel`) with automatic shift-headroom rescaling when a 64-channel block's exponent span exceeds `15`.

## 16-bit activations and outputs (`A16` / `O16`)

`mxcc compile-llm --act-bits 16 --out-bits 16` compiles `W8A16`/`W4A16` projections with 16-bit `PL_HL_S8S8` inputs and outputs (encoding in [isa.md](isa.md)); `--a16-projs` and `--o16-projs` select them per projection. 16-bit builds need calibrated output scales (`--calib-tokens-file`) unless `--allow-uncalibrated-a16` is passed.

`--o16-out-headroom` (`1`, `2` or `4`; default `1`) widens the output step of every O16-output projection by that factor, trading one output bit of resolution per factor of 2 for range, so values outside the calibrated range do not clip. The instruction streams do not change. The parameters are encoded at the calibrated scales. Each O16 post-MAC tile then raises its `byte[496]` base by as much of `log2` of the factor as the limits allow after the raise (base at most `63`, every lane shift `base + nibble - 15` at most `48`). Its multipliers take the rest, divided with half-up rounding, so every lane keeps its scale to within that rounding. A multiplier that would round to zero, or be more than 1/64 off, is a compile error. The compiler and the cached simulator (`CachedAriesLinear`) refuse O16 tiles outside these limits; `AriesVm` evaluates any tile the way the silicon does, so recorded silicon runs replay on it. `mxcc validate` refuses them too, whether `@MMA` marks the file as O16 or the `@OPT` output shape does (two bytes per channel). For O8 tiles without the PWL LUT, a `byte[496]` base above `63` is a compile error, and so is an O8 lane shift `base + nibble - 7` above `48`. Measured effect on Gemma 4 `E2B`: [gemma4.md](gemma4.md).

## W6 planes and per-projection widths (`--bits-map`)

`mxcc compile-llm --bits-map FILE` sets weight widths per projection from JSON: `{"rules": [{"layers": "*", "role": "gate_up_proj", "bits": 6}, ...]}`. `layers` takes `*` or the `--mixed-w8-layers` syntax, `role` the `--mixed-w8-projs` role names (a rule on `lm_head` ignores `layers`), and `bits` is 2, 4, 6 or 8. Later rules override earlier ones, and the map takes precedence over `--bits`, `--lm-head-bits` and the `--mixed-w8-*` options. With `--fuse-qkv-mlp`, a rule on a member role (`v_proj`) or on the fused role (`qkv_proj`) must leave every member of the fused group with one width, or the compile stops with an error. Without `--bits-map` the output is byte-identical to builds before the option existed.

6 bits builds W6 planes: codes in `[-34, 29]` (`qmax = 29` for the MinMax, MSE and GPTQ scale bases) split into a W4 plane and a W2 plane that the NPU accumulates in one GEMM over `2K` inputs `[4q ; q]` (format in [FORMAT_EXT.md](../FORMAT_EXT.md#w6-planes-weight_bits--6)). W6 needs 16-bit input activations; the host quantizes inputs to `|q| <= 8159` (input scale `1/8159`), and its `i30` guard bounds every partial sum of both planes with `max_n sqrt(sum_k max(c^2, 16 h^2))`. Each projection takes 3,072 B per `64 x 64` tile, 75 % of W8. On the MLA100 card these programs match `CpuSim` exactly: the four layer-0 W6 projections of Qwen3-1.7B at 64 rows and at one row, and a W6 `lm_head`, cold and warm (`fw 1.2.8`, 2026-12-21).

## What is not supported yet

Quantization features not yet implemented in `aries-open-compiler`:

1. `W4V8`-style mixed-precision vision/multimodal schedules: automated per-layer mixed precision across vision encoders, DeepStack projectors, and audio frontends (as in `Qwen3-VL` `*-W4V8.mxq` bundles) is not implemented in `mxcc`.
2. `weightGrid` / sub-channel group quantization (`group_size < K`): `mxcc-quant` uses one scale per output channel across full `K` via `0xFF44`; sub-channel scales (`g32`/`g64`/`g128`) are not supported yet.
3. Orthogonal rotations (Hadamard / QuaRot / SpinQuant-style transforms): online or offline rotation matrices folded into weights and activations are not implemented.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
