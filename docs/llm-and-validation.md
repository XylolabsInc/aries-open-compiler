<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# LLM compilation and silicon micro-probe validation

LLM compilation (`mxcc compile-llm`), the 17-probe MLA100 silicon micro-suite (`mxcc probe-suite`), live MLA100 results, and vision lowering status in `aries-open-compiler`.

## `mxcc compile-llm` path

`crates/mxcc-emit/src/{llm,gemma4}.rs` and `crates/mxcc-target/src/gemm.rs` compile Hugging Face `.safetensors` checkpoints (Llama, Qwen3, Qwen3.5 GDN, and Gemma 4) into `.mxqpack` (`MXQP` v1/v2) bundles with no vendor binaries. For Gemma 4 specifics, see [gemma4.md](gemma4.md).

### Reference target: `skt/A.X-3.1-Light`

| Parameter | Value |
| --- | ---: |
| Architecture | `LlamaForCausalLM` (Apache-2.0, 7.26B parameters) |
| Layers (`num_hidden_layers`) | `32` |
| `hidden_size` / `intermediate_size` | `4,096` / `10,880` |
| Attention heads / KV heads / `head_dim` | `32` / `32` (MHA) / `128` |
| `vocab_size` / `max_position_embeddings` | `102,400` / `32,768` |
| `rope_theta` / `rms_norm_eps` | `500,000.0` / `1e-5` |
| Compiled NPU subgraphs | `225` (1-core: `32 x 7 + lm_head`) or `258` / `516` / `1,032` (vertically fused 2/4/8-core `--fuse-qkv-mlp --oc-shards N`), spanning all 4 LPDDR4X banks |

### Compact hardware loop emission (`compile_aries_gemm`)

To compile projections up to `102,400 x 4,096` (`lm_head`) while keeping per-core IMEM under `6 KiB`, `compile_aries_gemm()` emits `BR_6b` (`BLT`) hardware ping-pong loops:

- Param SRAM chunking: pads `0xFF44` blobs to 4 KiB multiples (`>= 4096 B`) and loads up to `128` OC-tiles (`64 KiB`) per outer pass with `r54 = 0x0060_0040` and mid-stream reload barriers (`gate`/`up` = `170` OC-tiles, `lm_head` = `1,600` OC-tiles).
- Single-mode compliance: `emit_prologue()` places `CTRL_77 r45=0`, `CTRL_77 r44=1`, and `MOVI r5, 0` right after `single_core_engine_init()`, with `SRAM_08` in `9, a, d, e` order.
- Weight SRAM super-chunks: tiles `K` into up to `32` K-tiles (`2,048` ICs = `64 KiB` W4 or `128 KiB` INT8) ping-ponged across `SRAM_WEIGHT_B0`/`B1` with Act Bank A/B double buffering.
- Optional `--fuse-qkv-mlp --oc-shards N` (`2`/`4`/`8`) shards output channels across cores (`129` waves x `8` cores at 8-core); `--prefill-rows M` emits dual-variant MXQv8 (`decode_m1` + `prefill_m{M}`) carriers (`MXQP v2` `batched_gemm_v1`).

### Live MLA100 results (`skt/A.X-3.1-Light`)

Linear projections and `lm_head` run on ARIES; RMSNorm, RoPE, SwiGLU, and cached attention run on host (SmoothQuant + homogeneous dynamic A8). Batch-1 greedy results on MLA100 (`aries-open-driver@a1bfa28`, `mxcc` v4 and `b92a448` for 1-core W8A8, AVX-512 host ops on fused builds, `fw 1.2.8`, IOMMU `DMA`, MTP off; from `XylolabsInc/npu-benchmarks`):

| Quantization arm | Prompt | Resident DDR (MiB) | Load (s) | Decode (tokens/s) | Total / NPU / Host (ms/tok) | Bit-exact / output check |
| --- | --- | ---: | ---: | ---: | --- | --- |
| W4A8 + W8 head, 4-core fused + `--mmap-imem` (`516` subgraphs) | KO / EN chat (16 out) | 3,497.31 | 3.51 | 14.70 / 14.69 | 68.05 / 66.93 / 1.12 (68.08 / 66.90 / 1.18) | Coherent KO/EN; bit-identical vs 2-core and 8-core fused |
| W4A8 + W8 head, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | KO / EN chat (16 out) | 3,521.31 | 3.44 | 14.51 / 14.46 | 68.93 / 67.30 / 1.63 (69.18 / 67.44 / 1.74) | Coherent KO/EN; bit-identical vs 2-core and 4-core fused |
| W4A8 + W8 head, 2-core fused + `--mmap-imem` (`258` subgraphs) | KO / EN chat (16 out) | 3,489.31 | 4.05 | 14.08 / 14.07 | 71.00 / 69.86 / 1.14 (71.05 / 69.87 / 1.18) | Coherent KO/EN; bit-identical vs 4-core and 8-core fused |
| W4A8 + W8 head, 1-core `--parallel-qkv` (`225` subgraphs) | EN / KO chat (16 out) | 3,483.25 | 4.28 | 11.87 / 11.84 | 84.27 / 81.66 / 2.61 (84.47 / 81.73 / 2.74) | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W8A8, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | EN / KO chat (9 / 16 out) | 6,593.31 | 6.51 | 8.37 / 8.36 | 119.48 / 117.87 / 1.60 (119.60 / 117.94 / 1.67) | Clean EOS on EN chat (`Seoul.`); Layer-0 7/7 bit-exact |
| W8A8, 1-core (`225` subgraphs, `b92a448`) | EN / KO (16 out) | 6,546.94 | 9.30 (`8.57` KO) | 6.56 / 6.54 | 152.37 / 149.42 / 2.95 (152.97 / 149.46 / 3.51) | Answers `Seoul.` on capital prompt; Layer-0 7/7 bit-exact |

Vendor `qbcompiler` v1.5 emits fused single-file MXQv8 graphs with on-chip attention and norms (run by `aries-open-runtime`; see [aries-open-runtime LLM docs](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md)). Moving `mxcc` to fused on-chip MXQv8 LLM graphs still requires `0xFF48` polynomial coefficient formulas for `RMSNorm`/`Softmax`/`SiLU` and `@RMI`-indexed on-chip KV-cache attention ([isa.md](isa.md#what-is-still-open)).

## 17-probe silicon micro-suite (`mxcc probe-suite`)

`crates/mxcc-target/src/probes.rs` emits 17 self-contained `.mxq` fixtures with reference INT8/FP32 inputs and expected outputs (additional suites: `probe-suite-p2`, `probe-suite-a16`, `probe-suite-g2`):

| # | Probe name | What it isolates |
| ---: | --- | --- |
| 1 | `00_pure_halt` | Cold boot + `0x0081_FFC0` DONE doorbell + `FENCE` + 7x `HALT` |
| 2 | `01a_dma_minimal` | Minimal `u=0` DDR -> ActSRAM -> `u=5` ActSRAM -> DDR 64 B loopback |
| 3 | `01b_dma_init_sram08` | 48-word engine init + `SRAM_08` `ch=0x9/0xe` 128 B loopback |
| 4 | `01c_dma_u1_params_weights` | `u=1` Param SRAM (`0x0090_0000`) + Weight SRAM (`0x00B2_0000`) DMA + 64 B loopback |
| 5 | `01d_u3_handoff_only` | `u=0` -> `SRAM_08 ch=0xa` -> `u=3` sync + `u=1` weights -> `u=5` loopback |
| 6 | `02a_gemm_64x64_i8_id_r5_ch30` | 64x64 INT8 identity `X * I = X` (`Bank B1`, `ch=0x3` flags `0x00`) |
| 7 | `02b_gemm_64x64_i8_id_r5_ch34` | 64x64 INT8 identity `X * I = X` (`Bank B1`, `ch=0x3` `DEP_CH3_COMMIT_FLAG`) |
| 8 | `02c_gemm_64x64_i8_id_r5_b0` | 64x64 INT8 identity `X * I = X` (`Bank B0` first-MAC) |
| 9 | `03_gemm_64x64_i8_known` | 4x64x64 INT8 GEMM with per-channel `i24` bias, Q0.16 mult, shift nibbles |
| 10 | `04_gemm_64x64_w4_known` | 4x64x64 W4xA8 GEMM confirming `OC_pair_B32` `(2*c, 2*c+1)` and `MAC_EXEC` bit 14 |
| 11 | `05_gemm_256x256_tiled` | Multi-tile 1x256x256 INT8 GEMM (4 K-tiles 2-pass Bank A/B + 4 OC-tiles) |
| 12 | `06_gemm_256x256_w4_tiled` | Multi-tile 1x256x256 W4xA8 GEMM (4 K-tiles 2-pass Bank A/B + 4 OC-tiles) |
| 13 | `07_gemm_256x256_loop_w4` | `compile_aries_gemm` 1x256x256 W4xA8 confirming `BR_6b` OC ping-pong loop |
| 14 | `08_gemm_4096x4096_i8_ax31` | `skt/A.X-3.1-Light` `q/k/v/o` 1x4096x4096 INT8 (2 K-chunks, 64 OC-tiles) |
| 15 | `09_gemm_4096x4096_w4_ax31` | `skt/A.X-3.1-Light` `q/k/v/o` 1x4096x4096 W4xA8 (2 K-chunks, 64 OC-tiles) |
| 16 | `10_gemm_10880x4096_w4_ax31` | `skt/A.X-3.1-Light` `gate/up` 1x4096x10880 W4xA8 (170 OC-tiles -> Param SRAM reload) |
| 17 | `11_gemm_4096x10880_w4_ax31` | `skt/A.X-3.1-Light` `down` 1x10880x4096 W4xA8 (170 K-tiles = 6 super-chunks) |

All 17 micro-probes passed bit-exact against host simulation on MLA100 (`fw 1.2.8`, `max_err = 0`, `cos = 1.000000`, `77.01 ms` end-to-end suite wall time), alongside all 14 Layer-0 `skt/A.X-3.1-Light` projections (`40.03 ms` W4A8 and `73.17 ms` W8A8 end-to-end; per-projection NPU compute times `262..635 us` W4 and `372..977 us` W8).

## Vision lowering status

`mxcc` supports ONNX import, `0xFF48` depthwise packing, residual/SE/Split/Concat/Resize IR lowering, `--yolo-heads`, `decode-yolo`/`score-yolo`, and packed host simulation for `ResNet-50`, `MobileNetV2`, `EfficientNet-B0`, and `YOLOv8n`. General ONNX vision exports remain marked `programStatus = host-reference-only` for host-emulated container checks until full native Conv2D/VEC/SFU graph lowering lands.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
