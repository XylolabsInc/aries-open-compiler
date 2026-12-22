<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# LLM compilation (`skt/A.X-3.1-Light`) and silicon micro-probe validation

How `mxcc compile-llm` lowers an LLM, what runs on the NPU and the host, and the 17-probe MLA100 silicon micro-suite (`mxcc probe-suite`). Measurements below name the commits they ran on.

## `mxcc compile-llm` Path

`crates/mxcc-emit/src/llm.rs` and `crates/mxcc-target/src/gemm.rs` compile HF `LlamaForCausalLM` `.safetensors` shards directly into a `.mxqpack` (`MXQP` v1) bundle with zero vendor binaries.

### Architecture target: `skt/A.X-3.1-Light`

| Parameter | Value |
| --- | ---: |
| Architecture | `LlamaForCausalLM` (Apache-2.0, 7.26B parameters) |
| Layers (`num_hidden_layers`) | `32` |
| `hidden_size` / `intermediate_size` | `4,096` / `10,880` |
| Attention heads / KV heads / `head_dim` | `32` / `32` (MHA) / `128` |
| `vocab_size` / `max_position_embeddings` | `102,400` / `32,768` |
| `rope_theta` / `rms_norm_eps` | `500,000.0` / `1e-5` |
| Compiled NPU subgraphs | `225` resident `.mxq` subgraphs in 1-core per-projection builds (`32 x 7 = 224` projections + `1` `lm_head`), or `258` / `516` / `1,032` sharded subgraphs in vertically fused 2/4/8-core builds (`--fuse-qkv-mlp --oc-shards N`), spanning all 4 LPDDR4X banks |

### Compact hardware loop emission (`compile_aries_gemm`)

To compile projections up to `102,400 x 4,096` (`lm_head`) without overflowing per-core IMEM, `compile_aries_gemm()` emits `BR_6b` (`BLT`) hardware ping-pong loops:

- Param SRAM chunking: pads `0xFF44` param blobs to 4 KiB page multiples (`>= 4096 B`); single-tile (`K <= 64, N <= 64`) and 1-OC-tile (`chunk_oc == 1`) Single streams load a `4096 B` page into `SRAM_PARAM_BASE` (`0x0090_0000`) with `r54 = 0x0060_0040`, while wider multi-tile chunks load up to `128` OC-tiles (`128 x 512 B = 64 KiB`) per outer pass with `r54 = 0x0060_0040` and mid-stream Param SRAM reload barriers (`gate_proj`/`up_proj` `10,880` = `170` OC-tiles, `lm_head` `102,400` = `1,600` OC-tiles).
- Single-mode compliance: `emit_prologue()` emits adjacent `CTRL_77 r45=0`, `CTRL_77 r44=1`, and `MOVI r5, 0` immediately after `single_core_engine_init()`, and both single-tile and multi-tile emitters declare `SRAM_08` in `9, a, d, e` order (`ch=0x9` before `ch=0xd`).
- Weight SRAM super-chunks: tiles `K` into up to `32` K-tiles (`2,048` ICs = `64 KiB` W4 or `128 KiB` INT8) ping-ponged across `SRAM_WEIGHT_B0` (`0x00B0_0000`) and `SRAM_WEIGHT_B1` (`0x00B2_0000`), with Act Bank A/B double buffering (`0x0010_0000` / `0x0040_0000`).
- IMEM stays under `6 KiB` even for the `102,400 x 4,096` `lm_head`.
- Optional `--fuse-qkv-mlp --oc-shards N` (`2`/`4`/`8`) vertically fuses QKV/MLP projections and partitions output channels into 64-aligned shards (`258` / `516` / `1,032` subgraphs; `129` waves x `8` cores at 8-core) for parallel core dispatch.

### 16-bit activations and outputs

`--act-bits 16 --out-bits 16` (or `--a16-projs` / `--o16-projs`) emits `A16`/`O16` projections, and `--o16-out-headroom 1|2|4` widens the O16 output range of those projections; see [quantization.md](quantization.md#16-bit-activations-and-outputs-a16--o16).

### NPU vs host operator split and live MLA100 results

All 7 linear projections per layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) and `lm_head` run on ARIES; RMSNorm, RoPE, SwiGLU, and cached attention run on host (SmoothQuant + homogeneous dynamic A8).

Batch-1 greedy measurements on MLA100 (`aries-open-driver` before v0.1.0 (2026-12-15), `mxcc` v4 and, for 1-core W8A8, a development build before v0.1.0 (2026-12-16), AVX-512 host ops on fused builds, `fw 1.2.8`, IOMMU `DMA`, MTP off; from `XylolabsInc/npu-benchmarks`):

| Quantization arm | Prompt | Resident DDR (MiB) | Load (s) | Decode (tokens/s) | Total / NPU / Host (ms/tok) | Bit-exact / Output check |
| --- | --- | ---: | ---: | ---: | --- | --- |
| W4A8 + W8 head, 4-core fused + `--mmap-imem` (`516` subgraphs) | KO / EN chat (16 out) | 3,497.31 | 3.51 | 14.70 / 14.69 | 68.05 / 66.93 / 1.12 (68.08 / 66.90 / 1.18) | Coherent KO/EN; bit-identical vs 2-core and 8-core fused |
| W4A8 + W8 head, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | KO / EN chat (16 out) | 3,521.31 | 3.44 | 14.51 / 14.46 | 68.93 / 67.30 / 1.63 (69.18 / 67.44 / 1.74) | Coherent KO/EN; bit-identical vs 2-core and 4-core fused |
| W4A8 + W8 head, 2-core fused + `--mmap-imem` (`258` subgraphs) | KO / EN chat (16 out) | 3,489.31 | 4.05 | 14.08 / 14.07 | 71.00 / 69.86 / 1.14 (71.05 / 69.87 / 1.18) | Coherent KO/EN; bit-identical vs 4-core and 8-core fused |
| W4A8 + W8 head, 1-core `--parallel-qkv` (`225` subgraphs) | EN / KO chat (16 out) | 3,483.25 | 4.28 | 11.87 / 11.84 | 84.27 / 81.66 / 2.61 (84.47 / 81.73 / 2.74) | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W8A8, 8-core fused + `--mmap-imem` (`1,032` subgraphs) | EN / KO chat (9 / 16 out) | 6,593.31 | 6.51 | 8.37 / 8.36 | 119.48 / 117.87 / 1.60 (119.60 / 117.94 / 1.67) | Clean EOS on EN chat (`Seoul.`); Layer-0 7/7 bit-exact |
| W8A8, 1-core (`225` subgraphs, 2026-12-16 build) | EN / KO (16 out) | 6,546.94 | 9.30 (`8.57` KO) | 6.56 / 6.54 | 152.37 / 149.42 / 2.95 (152.97 / 149.46 / 3.51) | Answers `Seoul.` on capital prompt; Layer-0 7/7 bit-exact |

These runs used older `mxcc` and `aries-rt` builds, and the row labels keep their `pack-llm` flags. Current `pack-llm` maps IMEM by default (`--no-mmap-imem` turns it off) and has no `--parallel-qkv` flag.

Vendor `qbcompiler` v1.5 emits fused single-file MXQv8 graphs with on-chip attention/norms and `@IVG` prefill/decode splitting (executed by `aries-open-runtime`; see [aries-open-runtime LLM docs](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md)). Moving `mxcc` to fused on-chip MXQv8 graphs requires decoding `VEC_EXEC` (`0x14`), `SFU` (`0x18`), and multi-core coordinator barriers ([isa.md](isa.md#what-is-still-open)).

## 17-Probe silicon micro-suite (`mxcc probe-suite`)

`crates/mxcc-target/src/probes.rs` emits 17 self-contained `.mxq` fixtures with reference INT8/FP32 inputs and expected outputs (4 KiB-aligned `@RLC` `kind=1/2/5/6` regions, `4096 B` cold Param SRAM loads, adjacent post-init `CTRL_77` + `MOVI r5, 0`, and `9, a, d, e` `SRAM_08` order):

| # | Probe name | What it isolates |
| ---: | --- | --- |
| 1 | `00_pure_halt` | Cold boot + `0x0081_FFC0` DONE doorbell + `FENCE` + 7x `HALT` control |
| 2 | `01a_dma_minimal` | Minimal scoreboard-fixed `u=0` DDR -> ActSRAM -> `u=5` ActSRAM -> DDR 64 B loopback |
| 3 | `01b_dma_init_sram08` | 48-word engine init + `SRAM_08` `ch=0x9/0xe` 128 B loopback |
| 4 | `01c_dma_u1_params_weights` | `u=1` Param SRAM (`0x0090_0000`) + Weight SRAM (`0x00B2_0000`) DMA + 64 B loopback |
| 5 | `01d_u3_handoff_only` | `u=0` -> `SRAM_08 ch=0xa` -> `u=3` sync + `u=1` weights -> `u=5` loopback without `MAC_EXEC` |
| 6 | `02a_gemm_64x64_i8_id_r5_ch30` | 64x64 INT8 identity `X * I = X` (`Bank B1`, `ch=0x3` flags `0x00`) |
| 7 | `02b_gemm_64x64_i8_id_r5_ch34` | 64x64 INT8 identity `X * I = X` (`Bank B1`, `ch=0x3` `DEP_CH3_COMMIT_FLAG`) |
| 8 | `02c_gemm_64x64_i8_id_r5_b0` | 64x64 INT8 identity `X * I = X` (`Bank B0` first-MAC test) |
| 9 | `03_gemm_64x64_i8_known` | Non-trivial 4x64x64 INT8 GEMM with per-channel `i24` bias, Q0.16 mult, and shift nibbles |
| 10 | `04_gemm_64x64_w4_known` | Non-trivial 4x64x64 W4xA8 GEMM confirming `OC_pair_B32` `(2*c, 2*c+1)` and `MAC_EXEC` bit 14 |
| 11 | `05_gemm_256x256_tiled` | Multi-tile 1x256x256 INT8 GEMM (4 K-tiles 2-pass Bank A/B + 4 OC-tiles) |
| 12 | `06_gemm_256x256_w4_tiled` | Multi-tile 1x256x256 W4xA8 GEMM (4 K-tiles 2-pass Bank A/B + 4 OC-tiles) |
| 13 | `07_gemm_256x256_loop_w4` | `compile_aries_gemm` 1x256x256 W4xA8 confirming `BR_6b` OC ping-pong loop |
| 14 | `08_gemm_4096x4096_i8_ax31` | `skt/A.X-3.1-Light` `q/k/v/o` shape 1x4096x4096 INT8 (2 K-chunks, 64 OC-tiles) |
| 15 | `09_gemm_4096x4096_w4_ax31` | `skt/A.X-3.1-Light` `q/k/v/o` shape 1x4096x4096 W4xA8 (2 K-chunks, 64 OC-tiles) |
| 16 | `10_gemm_10880x4096_w4_ax31` | `skt/A.X-3.1-Light` `gate/up` shape 1x4096x10880 W4xA8 (170 OC-tiles -> Param SRAM reload) |
| 17 | `11_gemm_4096x10880_w4_ax31` | `skt/A.X-3.1-Light` `down` shape 1x10880x4096 W4xA8 (170 K-tiles = 6 super-chunks) |

All 17 micro-probes passed bit-exact against host simulation on MLA100 (`fw 1.2.8`, `max_err = 0`, `cos = 1.000000`, `77.01 ms` total suite wall time including model setup, DMA upload, and dispatch), alongside all 14 real Layer-0 `skt/A.X-3.1-Light` weight projections (`40.03 ms` W4A8 and `73.17 ms` W8A8 end-to-end suite wall times including setup and DMA upload; per-projection NPU compute times are `262..635 us` for W4 and `372..977 us` for W8, as listed in [FORMAT.md](../FORMAT.md)).

## Vision lowering status

`mxcc` supports ONNX import, compact `0xFF48` depthwise packing, residual/SE/Split/Concat/Resize IR lowering, `--yolo-heads`, `decode-yolo` / `score-yolo`, and packed host sim for `ResNet-50`, `MobileNetV2`, `EfficientNet-B0`, and `YOLOv8n`. Because native `VEC_EXEC`, `SFU`, depthwise, and non-1x1 conv opcodes remain open, `mxcc compile` marks its `.mxq` output `programStatus = host-reference-only`: it runs in `mxcc sim` and `mxcc check`, not on the card. To run an ONNX model on the card, use `mxcc compile-onnx-pack`, which puts dense `Conv2d`, `Linear` and `Gemm` layers on the NPU and the remaining ops on the host, and run the bundle with `aries-rt pack-onnx`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
