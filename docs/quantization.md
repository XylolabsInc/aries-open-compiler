<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization

Weight quantization, activation calibration, homogeneous dynamic A8 scaling, and unsupported precision modes in `aries-open-compiler` (`crates/mxcc-quant/`, `crates/mxcc-calib/`, `crates/mxcc-emit/src/llm.rs`).

## Supported weight quantization (INT8 / INT4 per-channel)

Weight quantizers use one scale per output channel over `[OC, K]` and a zero point of zero. INT8 uses `[-127, 127]`. INT4 uses `[-7, 7]`, except that `mxcc compile-llm --weights gptq` uses `[-8, 7]` by default on Llama-family and Qwen models.

| CLI `--weights` | Method | Mechanism | Best fit |
| --- | --- | --- | --- |
| `minmax` | Per-channel MinMax | `scale = max(absmax / qmax, 1e-8)` per output row | Fast baseline and smoke builds |
| `mse` (default) | Per-channel MSE clip | 19-step grid over `clip_ratio in [0.55 ..= 1.00]` minimizing squared weight error per OC | General INT8 CNNs and W4/W8 LLM projections |
| `smoothquant` | SmoothQuant (`arXiv:2211.10438`, 2022) | Computes `s_j = max(\|X_j\|)^alpha / max(\|W_j\|)^(1 - alpha)`, scales `X' = X / s` and `W' = W * s` before quantization (`default alpha = 0.85` W8, `0.50` W4; `--smooth-alpha 0.0` disables) | Transformer projections with activation channel outliers |
| `gptq` | Second-order GPTQ (`arXiv:2210.17323`, 2022) | Cholesky error compensation with activation order and damping of 1% of the mean calibration Hessian diagonal | High-sensitivity 4-bit or 8-bit Linear layers |

LLM GPTQ uses the full calibration Hessian through input width 2,048. With Hadamard and at least one calibration row per input column, W4 uses the full Hessian through width 6,144. This captures correlations across the full input of Qwen3-1.7B `down_proj`. Other wide projections use block-diagonal Hessians.

`mxcc compile-llm --weights gptq` fits W4 weights of Llama-family and Qwen models on `[-8, 7]`, with both signed extrema setting the scale search range, and so do the W4 candidates of `--bits-search-budget`. The range applies only to W4 projections, including those in mixed-precision packs. With `--hadamard` and at least one calibration row per input column, it also routes rotated W4 projections up to width 2,048 through the same dense Hessian solver as the wide ones. Gemma 4 builds use `[-8, 7]` only with `--w4-full-range`, Raon-1-nano builds stay on `[-7, 7]`, and with `--imatrix` but no calibration inputs, GPTQ projections that have an imatrix entry fall back to the clip search on `[-7, 7]`. Code `-8` ran bit-exact on MLA100 silicon in Global8 W4 programs, at 1 and 64 rows and input widths 2,048 and 6,144. On a Qwen3-1.7B W4A16 mixed-W8 build with the calibration prior, CpuSim KL on 256-token WikiText-2 and chat inputs fell 15 % (95 % interval -28 % to -2 %) against `[-7, 7]`; on 1,024-token windows the change was not significant (-6.7 %, -17 % to +6 %). `--no-w4-full-range` keeps `[-7, 7]` and gives the codes and pack bytes of GPTQ builds made before this default. `--w4-full-range` is still accepted and restates the default.

Analytical bias correction (`bias_correction = true` by default) shifts quantized biases using calibration channel means to cancel mean drift.

## Supported precision schemes (`W8A8` and `W4A8`)

| Scheme | Weights (`0xFF4C`) | Activations (`@IPT` / SRAM) | Post-MAC (`0xFF44`) | Silicon status |
| --- | --- | --- | --- | --- |
| `W8A8` | INT8 (`[-127, 127]`, `4,096 B` per `64 x 64` tile) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 (`mxcc` probes & `skt/A.X-3.1-Light` W8A8) |
| `W4A8` (`W4xA8`) | INT4 (`[-7, 7]`, or `[-8, 7]` with Llama and Qwen `compile-llm --weights gptq`, `2,048 B` per `64 x 64` tile, OC-pair `(2*c, 2*c+1)`, `MAC_EXEC` bit 14 `0x4000`) | Signed INT8 (`0x0007`) | Per-channel `i24` bias + Q0.16 mult + 4-bit shift nibble + `byte[496]` base shift | Bit-exact on MLA100 (`mxcc` probes & `skt/A.X-3.1-Light` W4A8) |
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

`mxcc compile-llm --bits-map FILE` sets weight widths per projection from JSON: `{"rules": [{"layers": "*", "role": "gate_up_proj", "bits": 6}, ...]}`. `layers` takes `*` or the `--mixed-w8-layers` syntax, `role` the `--mixed-w8-projs` role names (a rule on `lm_head` ignores `layers`), and `bits` is 2, 4, 6 or 8. Later rules override earlier ones, and the map takes precedence over `--bits`, `--lm-head-bits` and the `--mixed-w8-*` options. With `--fuse-qkv-mlp`, a rule on a member role (`v_proj`) or on the fused role (`qkv_proj`) must leave every member of the fused group with one width, or the compile stops with an error. The pack records the map file's SHA-256 and rules in `xylo_quant.bits_map` ([FORMAT_EXT.md](../FORMAT_EXT.md#importance-matrix-and-width-map-imatrix-bits_map)); its subgraphs are those of the same build without the record. Without `--bits-map` the output is byte-identical to builds before the option existed. `--bits-search-budget` ([below](#mixed-precision-search---bits-search-budget)) writes such a map for a byte budget.

6 bits builds W6 planes: codes in `[-34, 29]` (`qmax = 29` for the MinMax, MSE and GPTQ scale bases) split into a W4 plane and a W2 plane that the NPU accumulates in one GEMM over `2K` inputs `[4q ; q]` (format in [FORMAT_EXT.md](../FORMAT_EXT.md#w6-planes-weight_bits--6)). W6 needs 16-bit input activations; the host quantizes inputs to `|q| <= 8159` (input scale `1/8159`), and its `i30` guard bounds every partial sum of both planes with `max_n sqrt(sum_k max(c^2, 16 h^2))`. Each projection takes 3,072 B per `64 x 64` tile, 75 % of W8. On the MLA100 card these programs match `CpuSim` exactly: the four layer-0 W6 projections of Qwen3-1.7B at 64 rows and at one row, and a W6 `lm_head`, cold and warm (`fw 1.2.8`, 2026-12-21).

## Importance matrices (`--imatrix`)

`mxcc compile-llm --imatrix FILE` reads a llama.cpp importance matrix (`llama-imatrix` output) in the GGUF format (`general.type = "imatrix"`, F32 tensors `<name>.in_sum2` and `<name>.counts`, and the optional `imatrix.probe` block) or the legacy `.dat` format. For each weight tensor the file holds the sum over calibration tokens of the square of every input column and the token count, so `in_sum2[j] / counts` is the mean square input of column `j`. Entries map to projection inputs of Llama and Qwen models by llama.cpp tensor name:

| llama.cpp tensor | Input of |
| --- | --- |
| `blk.{l}.attn_q.weight`, `attn_k`, `attn_v` | `q_proj`, `k_proj`, `v_proj` (`qkv_proj`) of layer `l` |
| `blk.{l}.attn_output.weight` | `o_proj` |
| `blk.{l}.ffn_gate.weight`, `ffn_up` | `gate_proj`, `up_proj` (`gate_up_proj`) |
| `blk.{l}.ffn_down.weight` | `down_proj` |
| `output.weight` (`token_embd.weight` with tied embeddings) | `lm_head` |

Entries that describe one input must agree to within `1e-3` of their largest value. An entry with a width other than the projection's input width, or with a token count of zero, stops the compile. Entries of layers outside the build, expert tensors and other tensor kinds are counted as unused and reported, projections without an entry keep the clip search they would use without `--imatrix` (GPTQ still gives them the calibration prior below), and the Gated DeltaNet and ShortConv (LFM2/LFM3) mixer projections have no mapping. Gemma 4 builds refuse the option.

The importance moves into the basis the quantizer sees. With `--hadamard`, every input block is rotated by a normalized Walsh-Hadamard block `H`, and the diagonal of `H diag(d) H^T` is the mean of `d` over the block: rotation flattens per-column importance within a block, and only differences between blocks remain (the imatrix has no cross-column terms). The SmoothQuant fold then divides the importance of column `j` by `s_j^2`.

- MSE clip search (`mse`, `smoothquant`, and GPTQ without calibration inputs): each output channel's clip ratio minimizes `sum_j c_j (w_j - s q_j)^2` with `c = (1 - W) * calib / mean(calib) + W * imatrix / mean(imatrix)`. `calib` is the calibration mean square input in the same basis (uniform weights without calibration), and `W` is `--imatrix-weight` (default `1`). `W = 1` with uniform importance gives the codes of the unweighted search.
- GPTQ: the initial clip search uses the same blend with `diag(H)` as `calib`. Before damping, the Hessian gets the prior `c * R^T diag(d) R`. `d` is the same blend in the unrotated basis, with the calibration's own unrotated mean square input as `calib` (an input without an imatrix entry uses `calib` alone). `R` is the `--hadamard` rotation followed by the SmoothQuant fold, and `c` makes the prior's diagonal average `lambda * mean(diag(H))`. The diagonal of the prior is the block mean above, but the prior keeps the off-diagonal terms, so it still follows `d` when one rotation block spans the whole input. It costs one Walsh-Hadamard transform of `d` per projection. Activation order follows the diagonal of the Hessian with the prior. `lambda` is `--imatrix-lambda` (default `1`, and `0` turns the prior off). The closed-form scale refit of W4 and W2 projections still uses the calibration inputs alone.
- `--weights minmax` has no search to weight and refuses `--imatrix`.

Without `--imatrix`, calibrated GPTQ builds add the same prior with `d` set to the calibration's own unrotated mean square input, at strength `--imatrix-lambda` (default `1`), and leave the clip search as it is. The prior regularizes a Hessian estimated from a few thousand calibration tokens with the rotated image of its own unrotated diagonal. Since this became the default, GPTQ builds and `--bits-search-budget` maps differ from those of earlier compilers; `--imatrix-lambda 0` leaves the prior out and gives the codes and pack bytes of builds without it (W4 GPTQ builds also need `--no-w4-full-range` for the bytes of compilers before the full-range default). Builds without calibration tokens, Gemma 4 builds and Raon-1-nano builds go without the prior. `--imatrix-lambda` without `--imatrix` needs `--weights gptq`, and packs record the strength in `xylo_quant.gptq_prior`. Adding `--imatrix FILE` blends the imatrix into `d` as above; `--imatrix-weight` needs `--imatrix`.

Measured on real Qwen3-1.7B Global8 packs (GPTQ, `--hadamard`, A16/O16, `--o16-out-headroom 4`), scored by CpuSim against the FP32 logits of the unquantized model, with a paired bootstrap over token positions for the 95 % interval:

| Build | Eval | KL, `--imatrix-lambda 0` | KL, default (strength 1) | Change (95 % interval) |
| --- | --- | ---: | ---: | ---: |
| W8A16, 1,024 calibration tokens | 256 WikiText-2 + 256 chat tokens | 0.00140 | 0.00108 | -23 % (-38 % to -4 %) |
| W6 on every projection, W8 `lm_head`, 8,192 calibration tokens | 1,024 WikiText-2 tokens | 0.00668 | 0.00536 | -20 % (-28 % to -11 %) |
| same | 1,024 chat tokens | 0.01209 | 0.01163 | -4 % (-19 % to +16 %) |
| W4 on every projection, W8 `lm_head`, 8,192 calibration tokens | 256 WikiText-2 + 256 chat tokens | 0.1766 | 0.1204 | -32 % (-43 % to -20 %) |

Packs that were built and published before this default keep their bytes: the default only applies when a pack is compiled again. Rebuilding a published recipe with `--imatrix-lambda 0`, plus `--no-w4-full-range` for W4 GPTQ recipes built without `--w4-full-range`, reproduces its pack byte for byte (the Qwen3-1.7B W8A16 pin test does this). A rebuild with the default prior has the same programs and new weights, so it needs a fresh accuracy and parity check before it replaces a published pack.

`--imatrix-out FILE` writes the calibration statistics of a build, with any `--weights`, as a GGUF imatrix: `in_sum2` and `counts` of the unrotated inputs under the names above, `imatrix.datasets` set to the calibration file name, `imatrix.chunk_size` to `--calib-seq-len` and `imatrix.chunk_count` to the chunks used. The file follows llama.cpp's layout (GGUF v3, tensor data aligned to 32 bytes at the offsets llama.cpp's GGUF reader checks); `llama-imatrix --in-file FILE --show-statistics` reads it, and the tests read it back with the compiler's reader. Packs record the imatrix in `xylo_quant.imatrix` ([FORMAT_EXT.md](../FORMAT_EXT.md#importance-matrix-and-width-map-imatrix-bits_map)). GPTQ builds with `--imatrix-lambda 0` and without `--imatrix` (and with `--no-w4-full-range` if they have W4 projections), and builds with other `--weights` without `--imatrix`, keep the bytes of builds without these options.

## Mixed-precision search (`--bits-search-budget`)

`mxcc compile-llm ... --bits-search-budget BPW --bits-search-out FILE` writes a `--bits-map` file instead of a pack. It gives each projection one width from `--bits-search-widths` (default `8,6,4`; `2` only when listed; `6` only for projections with 16-bit inputs) so that the summed sensitivity is smallest while the NPU weights take at most `BPW / 8` bytes per weight over every projection, `lm_head` included (W8 1 B, W6 0.75 B, W4 0.5 B, W2 0.25 B per weight). With `--fuse-qkv-mlp`, `qkv_proj` and `gate_up_proj` get one width each.

- Proxy sensitivity (default): the search calibrates like a build, quantizes every projection at every width with the configured `--weights` and `--imatrix`, and scores the relative output error `tr(dW H dW^T) / tr(W H W^T)`. `H` is the second moment of up to 256 calibration inputs in the rotated, SmoothQuant-folded basis, plus the diagonal of the prior that GPTQ adds. The ratio does not depend on the scale of the weights or the inputs, so projections of different shapes compare on one axis: the share of the projection's output energy that quantization noise replaces. Without calibration tokens `H` is the imatrix diagonal; the proxy needs `--calib-tokens-file` or `--imatrix`.
- External sensitivity (`--bits-search-sensitivity FILE`): a JSON array of `{"layer": 3, "role": "qkv_proj", "bits": 6, "kl": 0.0012}` rows (`layer` is `-1` or absent for `lm_head`, short role names such as `qkv` and `gate_up` work, negative `kl` counts as `0`), or a GGUF imatrix with an `imatrix.probe` block (`llama-imatrix --dkl-probe`). A probe row is the degrade-one KL divergence of one tensor at one llama.cpp type (`q2_K`); the search scales it by `4^(b_type - b)` for width `b` and averages several rows of one tensor. A fused projection without a row of its own takes the sum of its members' rows. The widest width without data counts as `0`, and other widths without data are no candidates, so a projection without data keeps the widest width.

The choice is the exact optimum of this multiple-choice knapsack on a byte grid (the common divisor of all projection sizes, at most 2^18 cells; a coarser grid rounds sizes up), followed by a greedy fill of what remains of the budget. The file has one rule per role and width with its layers listed, sorted by role and width, with the `lm_head` rule last, and the same inputs give the same file. Gemma 4 builds refuse the option.

## What is not supported yet

Quantization features not yet implemented in `aries-open-compiler`:

1. `W4V8`-style mixed-precision vision/multimodal schedules: automated per-layer mixed precision across vision encoders, DeepStack projectors, and audio frontends (as in `Qwen3-VL` `*-W4V8.mxq` bundles) is not implemented in `mxcc`.
2. `weightGrid` / sub-channel group quantization (`group_size < K`): `mxcc-quant` uses one scale per output channel across full `K` via `0xFF44`; sub-channel scales (`g32`/`g64`/`g128`) are not supported yet.
3. Orthogonal rotations (Hadamard / QuaRot / SpinQuant-style transforms): online or offline rotation matrices folded into weights and activations are not implemented.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
