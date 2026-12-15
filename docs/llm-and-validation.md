# LLM Compilation (`skt/A.X-3.1-Light`) and Silicon Micro-Probe Validation

Clean-room LLM compilation (`mxcc compile-llm`), the 17-probe MLA100 silicon micro-suite (`mxcc probe-suite`), and vision lowering status in `aries-open-compiler`.

Repository branch context: `main` (`2057c70`) contains the container codec, `xylo_ext`/`.mxqpack`, ONNX frontend, quantizers, and initial 2-D DMA ISA. The silicon-confirmed `MAC_EXEC` GEMM emitter, 17-probe micro-suite, and `mxcc compile-llm` (`skt/A.X-3.1-Light`) live on `feat/compile-llm-ax31` (`23bd88e`); expanded CNN/YOLOv8 lowering and host emulation live on `feat/vision-lowering-emu` (`3ccef68`) (`source: this repository's git history`).

## Clean-Room LLM Path (`mxcc compile-llm`)

`crates/mxcc-emit/src/llm.rs` and `crates/mxcc-target/src/gemm.rs` compile Hugging Face `LlamaForCausalLM` checkpoints directly from `.safetensors` shards into a `.mxqpack` (`MXQP` v1) bundle without vendor compiler binaries (`source: aries-open-compiler feat/compile-llm-ax31`).

### Architecture Target: `skt/A.X-3.1-Light`

| Parameter | Value |
| --- | ---: |
| Architecture | `LlamaForCausalLM` (Apache-2.0, 7.26B parameters) |
| Layers (`num_hidden_layers`) | `32` |
| `hidden_size` / `intermediate_size` | `4,096` / `10,880` |
| Attention heads / KV heads / `head_dim` | `32` / `32` (MHA) / `128` |
| `vocab_size` / `max_position_embeddings` | `102,400` / `32,768` |
| `rope_theta` / `rms_norm_eps` | `500,000.0` / `1e-5` |
| Compiled NPU subgraphs | `225` resident `.mxq` subgraphs (`32 x 7` projections + `lm_head`) spanning all 4 LPDDR4X banks |

### Compact Hardware Loop Emission (`compile_aries_gemm`)

To compile projections up to `102,400 x 4,096` (`lm_head`) without overflowing per-core IMEM, `compile_aries_gemm()` emits hardware `BR_6b` (`BLT`) ping-pong loops (`source: crates/mxcc-target/src/gemm.rs`):

- Param SRAM chunking: loads up to `128` OC-tiles (`128 x 512 B = 64 KiB`) into `SRAM_PARAM_BASE` (`0x0090_0000`) per outer pass, issuing mid-stream Param SRAM reload barriers for wide outputs (`gate_proj`/`up_proj` `10,880` = `170` OC-tiles, `lm_head` `102,400` = `1,600` OC-tiles).
- Weight SRAM super-chunks: tiles `K` into up to `32` K-tiles (`2,048` input channels = `64 KiB` W4 or `128 KiB` INT8) ping-ponged between `SRAM_WEIGHT_B0` (`0x00B0_0000`) and `SRAM_WEIGHT_B1` (`0x00B2_0000`), with activation Bank A/B double buffering (`0x0010_0000` / `0x0040_0000`).
- IMEM footprint stays under `6 KiB` even for the `102,400 x 4,096` `lm_head`.
- Optional `--oc-shards N` (`2`/`4`/`8`) partitions output channels into 64-aligned shards for parallel core dispatch.

### NPU vs Host Operator Split and Live MLA100 Results

All 7 linear projections per layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) and `lm_head` execute on ARIES; RMSNorm, RoPE, SwiGLU, and cached attention execute on the host (with SmoothQuant migration and homogeneous dynamic A8 scaling).

Batch-1 greedy measurements on MLA100 (`aries-open-driver@a1bfa28`, `mxcc@b92a448`, `fw 1.2.8`, IOMMU `DMA`, MTP off) (`source: XylolabsInc/npu-benchmarks docs/mobilint-mla100.md, data/mobilint-mla100.csv`):

| Quantization arm | Prompt | Resident DDR (MiB) | Load (s) | Decode (tokens/s) | Total / NPU / Host (ms/tok) | Bit-exact / Output check |
| --- | --- | ---: | ---: | ---: | --- | --- |
| W4A8 + W8 LM head (`ax31_light_w4a8_lm8.mxqpack`) | EN (7 in / 16 out) | 3,482.94 | 4.53 | 9.01 | 111.03 / 108.14 / 2.88 | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W4A8 + W8 LM head (`ax31_light_w4a8_lm8.mxqpack`) | KO chat (11 in / 16 out) | 3,482.94 | 3.92 | 8.80 | 113.65 / 110.06 / 3.59 | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |
| W8A8 (`ax31_light_w8a8.mxqpack`) | EN (7 in / 16 out) | 6,546.94 | 9.30 | 6.56 | 152.37 / 149.42 / 2.95 | Answers `Seoul.` on capital prompt; Layer-0 7/7 bit-exact (`max_err = 0`) |
| W8A8 (`ax31_light_w8a8.mxqpack`) | KO chat (11 in / 16 out) | 6,546.94 | 8.57 | 6.54 | 152.97 / 149.46 / 3.51 | Layer-0 7/7 projections bit-exact (`max_err = 0`, `cos = 1.000000`) |

Relationship to MXQv8 single-graph LLMs: vendor `qbcompiler` v1.5 emits fused single-file MXQv8 graphs with on-chip attention/norms and `@IVG` prefill/decode splitting (executed by `aries-open-runtime`; see [aries-open-runtime LLM docs](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md)). Moving `mxcc` from per-projection `.mxqpack` execution to fused on-chip MXQv8 graphs requires decoding `VEC_EXEC` (`0x14`), `SFU` (`0x18`), and multi-core coordinator barriers (tracked in [isa.md](isa.md#what-is-still-unknown)).

## 17-Probe Silicon Micro-Suite (`mxcc probe-suite`)

`crates/mxcc-target/src/probes.rs` generates 17 self-contained `.mxq` test fixtures paired with reference INT8/FP32 inputs and expected outputs (`source: crates/mxcc-target/src/probes.rs; XylolabsInc/npu-benchmarks docs/mobilint-mla100.md`):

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

All 17 micro-probes passed bit-exact against host simulation on MLA100 (`fw 1.2.8`, `max_err = 0`, `cos = 1.000000`, `77.01 ms` total runtime), alongside all 14 real Layer-0 `skt/A.X-3.1-Light` weight projections (`40.03 ms` W4A8, `73.17 ms` W8A8).

## Vision Lowering Status (`feat/vision-lowering-emu`)

`feat/vision-lowering-emu` adds ONNX import, compact `0xFF48` depthwise packing, residual/SE/Split/Concat/Resize IR lowering, `--yolo-heads` extraction, `decode-yolo` / `score-yolo` evaluators, and packed host simulation for `ResNet-50`, `MobileNetV2`, `EfficientNet-B0`, and `YOLOv8n`. Because native `VEC_EXEC`, `SFU`, depthwise, and non-1x1 convolution instructions are still open, those vision exports are currently marked `programStatus = host-reference-only` for host-emulated container/transport validation rather than direct NPU execution (`source: aries-open-compiler feat/vision-lowering-emu`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
