# Quantization

Weight quantization, activation calibration, homogeneous dynamic A8 scaling, and unsupported precision modes in `aries-open-compiler` (`crates/mxcc-quant/`, `crates/mxcc-calib/`, `crates/mxcc-emit/src/llm.rs`).

## Supported Weight Quantization (INT8 / INT4 Per-Channel)

All supported weight quantizers produce symmetric per-output-channel scales (`zero_point = 0`) over `[OC, K]` (`qmax = 127` for INT8 `[-127, 127]`, `qmax = 7` for INT4 `[-8, 7]`) (`source: this repository's source code crates/mxcc-quant/src/quantize.rs; public papers arXiv:2210.17323, arXiv:2211.10438`):

| CLI `--weights` | Method | Mechanism | Best fit |
| --- | --- | --- | --- |
| `minmax` | Per-channel MinMax | `scale = max(absmax / qmax, 1e-8)` per output row | Fast baseline and smoke builds |
| `mse` (default) | Per-channel MSE clip | 19-step grid search over `clip_ratio in [0.55 ..= 1.00]` minimizing squared weight reconstruction error per output channel | General INT8 CNNs and W4/W8 LLM projections |
| `smoothquant` | SmoothQuant migration | Computes per-input-channel migration vector `s_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)`, scales `X' = X / s` and `W' = W * s` prior to quantization (`default alpha = 0.85` for W8, `0.50` for W4; `--smooth-alpha 0.0` disables) | Transformer projections with activation channel outliers |
| `gptq` | Second-order GPTQ | Uses calibration Hessian `H = X^T X + damp * diag` with block Cholesky error compensation (`damp_percent`, `actorder`, `block_size`) | High-sensitivity Linear layers under 4-bit or 8-bit quantization |

Optional analytical bias correction (`bias_correction = true` by default) shifts quantized biases using calibration channel means to cancel mean quantization drift.

## Supported Precision Schemes (`W8A8` and `W4A8`)

| Scheme | Weights (`0xFF4C`) | Activations (`@IPT` / SRAM) | Post-MAC (`0xFF44`) | Silicon status |
| --- | --- | --- | --- | --- |
| `W8A8` | INT8 (`[-127, 127]`, `4,096 B` per `64 x 64` tile) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 (`mxcc` probes & `skt/A.X-3.1-Light` W8A8) |
| `W4A8` (`W4xA8`) | INT4 (`[-8, 7]`, `2,048 B` per `64 x 64` tile, OC-pair `(2*c, 2*c+1)`, `MAC_EXEC` bit 14 `0x4000`) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 (`mxcc` probes & `skt/A.X-3.1-Light` W4A8) |
| Mixed LLM (`W4A8 + W8 head`) | INT4 transformer layers (`--bits 4`) + INT8 `lm_head` (`--lm-head-bits 8`) | Signed INT8 with homogeneous dynamic A8 scaling | Per-channel output scales on hidden projections, uniform `out_scale` on `lm_head` | Bit-exact Layer-0 7/7 + full 32-layer `skt/A.X-3.1-Light` on MLA100 |

## Activation Calibration and Homogeneous Dynamic A8 Scaling

### Static Activation Calibration (Vision / ONNX Path)

`crates/mxcc-calib/src/eval.rs` runs an FP32 reference forward pass over user-supplied `.npy` calibration tensors (`[S, C, H, W]` or `[1, C, H, W]`) and computes symmetric scalar activation scales `max(threshold / 127, 1e-6)` using one of three observers (`source: this repository's source code crates/mxcc-calib/src/eval.rs`):

- `minmax`: observes all tensor elements.
- `p99.99` (default percentile): deterministic strided sampling (up to `16,384` values/image, target `65,536` per tensor).
- `mse`: squared-error optimal threshold search on sampled activations.

### Homogeneous Dynamic A8 Scaling (LLM Path)

Static activation scales fail on autoregressive LLMs because early tokens (such as BOS token sinks) exhibit orders-of-magnitude larger activation peaks than normal decode tokens: a static scale sized for outliers crushes normal tokens into a few INT8 levels, while a tight static scale clips outlier tokens (`source: aries-open-compiler commit b92a448, 5ded10d, 23bd88e on feat/compile-llm-ax31`).

Because Llama-family linear projections have zero bias (`Y = X @ W^T`), they are homogeneous of degree 1: `(c * X) @ W^T = c * (X @ W^T)`. `mxcc compile-llm` exploits this property directly on hardware without changing the fixed `0xFF44` multipliers:

1. Calibration tracks the per-projection peak gain `gain_max = max_t (max(|y_t|) / max(|x_t|))` (and optional per-output-channel peak gains for hidden projections).
2. Each subgraph is compiled with normalized input scale `in_scale = 1 / 127` and output scale `out_scale = (gain_max * 1.10) / 127` (10% headroom).
3. At runtime, before each token projection, the host computes that token's exact dynamic peak `a_t = max(|x_t|)`, normalizes `x_norm = x_t / a_t` to span the full `[-127, +127]` INT8 range, executes the fixed `0xFF44` NPU GEMM, and multiplies the dequantized output by `a_t`.
4. `lm_head` uses a uniform scalar `out_scale` across all `102,400` vocabulary logits (`commit 23bd88e`), avoiding inter-channel shift clipping while preserving logit ordering; hidden projections can use per-channel `0xFF44` `out_scales` (`encode_post_mac_params_per_channel`) with automatic shift-headroom rescaling when a 64-channel block's exponent span exceeds `15`.

## What Is Not Supported Yet

Quantization features that `aries-open-compiler` does **not** currently implement (`source: this repository's source code crates/mxcc-quant/, crates/mxcc-isa/`):

1. **16-bit activations (`W4A16`, `W8A16`, internal FP16 MAC activations)**: `MAC_EXEC regs[9]` (16-bit activation mode) has not been decoded for compiler emission. While `aries-open-runtime` handles `0x8003` IEEE-754 FP16 boundary tensors for precompiled vendor `.mxq` files, `mxcc` emits INT8 (`A8`) activations only.
2. **`W4V8`-style mixed-precision vision/multimodal schedules**: Automated per-layer mixed precision across vision encoders, DeepStack projectors, and audio frontends (as seen in `Qwen3-VL` `*-W4V8.mxq` bundles) is not yet implemented in `mxcc`.
3. **`weightGrid` / sub-channel group quantization (`group_size < K`)**: Hardware weight packing in `mxcc-quant` uses one scale per output channel across the full `K` dimension (per-channel scaling via `0xFF44`). Sub-channel group-wise weight scales (`g32`/`g64`/`g128`) are not supported yet.
4. **Orthogonal rotations (Hadamard / QuaRot / SpinQuant-style transforms)**: Online or offline rotation matrices folded into attention/MLP weights and activations are not implemented in `mxcc`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
