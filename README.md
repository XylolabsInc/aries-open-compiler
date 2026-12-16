<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">aries-open-compiler</h1>

<p align="center"><b>An open ONNX-to-MXQ compiler for Mobilint ARIES (MLA100) NPUs, written in Rust</b></p>

<p align="center">
  <img alt="Mobilint ARIES MLA100" src="https://img.shields.io/badge/Mobilint-ARIES%20MLA100-0B4F9C">
  <img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-B7410E?logo=rust&amp;logoColor=white">
  <img alt="ONNX input" src="https://img.shields.io/badge/ONNX-input-005CED?logo=onnx&amp;logoColor=white">
  <img alt="MXQ v7 / v8" src="https://img.shields.io/badge/MXQ-v7%20%2F%20v8-41B9B9">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

`aries-open-compiler` (`mxcc`) compiles ONNX models into `.MXQ` v7/v8 containers for Mobilint ARIES (MLA100 / `aries-rb`) NPUs in Rust with zero vendor compiler binaries. It includes a byte-identical `.MXQ` codec, a 64-bit ARIES disassembler and static validator, an ONNX frontend with fusion passes, INT8/INT4 quantizers (MinMax, MSE clip, SmoothQuant, GPTQ), an MLA100 memory planner and lowering backend, and a host INT8/INT4 simulator. Outputs target [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) and [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver).

## Workspace layout

| Crate | Purpose |
| --- | --- |
| `crates/mxcc-container` | `.MXQ` v7 and v8 parser, serializer, wrapping byte-sum integrity, pure-Rust MsgPack codec |
| `crates/mxcc-ext` | Backward-compatible `@MMA` `xylo_ext` metadata codec and `.mxqpack` (`MXQP` v1) streaming/MoE bundler |
| `crates/mxcc-isa` | 64-bit ARIES instruction decoder/encoder, IMEM bootstrap emitter, static checker, container differ |
| `crates/mxcc-onnx` | ONNX protobuf importer (`prost`) and synthetic model generator |
| `crates/mxcc-ir` | SSA graph IR, static shape inference, fusion passes (`Conv+BN+Act`, `RMSNorm`, `SwiGLU`, `GQA`) |
| `crates/mxcc-quant` | Per-channel INT8/INT4 quantizers (MinMax, MSE clip, SmoothQuant, GPTQ), bias correction, `0xFF4C`/`0xFF44`/`0xFF48` packers |
| `crates/mxcc-calib` | Float32 reference evaluator, `.npy` reader/writer, activation and Hessian calibrator |
| `crates/mxcc-target` | `Target` trait and `AriesMla100` (`aries-rb`) DDR allocator, multi-core partitioner, ISA lowering |
| `crates/mxcc-sim` | Standalone 64-bit ARIES ISA functional simulator (`AriesVm`), bit-exact for the supported opcodes (unsupported sub-ops fail with `UnsupportedSubOp`), with sparse multi-bank DDR/SRAM/DMA modeling, approximate calibrated latency estimator, and Chrome Trace exporter |
| `crates/mxcc-emit` | End-to-end compile pipeline, host simulation facade, float accuracy comparator |
| `crates/mxcc` | `mxcc` CLI binary |

## Build

Requires Rust 1.98+ (Edition 2024).

```sh
cargo build --release
./target/release/mxcc --help
```

## CLI commands

```sh
# Compile an ONNX model to an ARIES .mxq container
mxcc compile model.onnx -o model.mxq --calib calib.npy --weights mse --bits 8 --mode all

# Compile with GPTQ or SmoothQuant (INT8 or INT4, MXQv7 or MXQv8)
mxcc compile model.onnx -o model_v8.mxq --weights gptq --bits 8 --mode global8 --mxq-version 8

# Inspect container headers, tensors, blobs, @MMA JSON, and 64-bit ISA disassembly
mxcc inspect model.mxq --mma --isa --isa-limit 32 --relocs

# Byte-identical container round-trip check
mxcc roundtrip model.mxq

# Static address-space, relocation, checksum, and ISA consistency check
mxcc validate model.mxq

# Structural and ISA word diff between two .mxq files
mxcc diff a.mxq b.mxq --isa

# Run 64-bit ARIES ISA simulation (bit-exact for the supported opcodes; unsupported sub-ops fail with UnsupportedSubOp) with approximate latency and Chrome Trace export
mxcc sim model.mxq --inputs x.npy --outputs ./out/ --latency --json --trace trace.json
mxcc sim model.mxq --input x.npy -o y.npy

# Compare float32 ONNX output against simulated ARIES INT8/INT4 output
mxcc check model.onnx model.mxq --samples 4 --min-cosine 0.999

# Generate synthetic ONNX graphs (linear, conv, conv-bn-relu, mlp, transformer, residual, inverted, se, pyramid)
mxcc testgen transformer -o transformer.onnx

# Compile YOLOv8n detection heads, simulate raw HWC bytes, decode DFL boxes, and score COCO AP
mxcc compile yolov8n.onnx --yolo-heads -o yolov8n.mxq --calib calib.npy --bits 8 --weights mse --act p99.99 --mode all
mxcc sim yolov8n.mxq --input image.npy --runtime-input image.f32 --raw-output out.i8
mxcc decode-yolo yolov8n.mxq out.i8 -o decoded.npy
mxcc score-yolo yolov8n.mxq instances.json manifest.tsv -o detections.json

# Compile a LlamaForCausalLM safetensors checkpoint (e.g., skt/A.X-3.1-Light) into a fused 8-core .mxqpack
mxcc compile-llm --model-dir ./A.X-3.1-Light -o ax31_w4a8_8c.mxqpack \
  --bits 4 --lm-head-bits 8 --weights mse --smooth-alpha 0.50 --oc-shards 8 --fuse-qkv-mlp

# Emit the single-core MLA100 DMA and GEMM silicon micro-probe suite
mxcc probe-suite -o ./probes/

# Attach or inspect backward-compatible @MMA xylo_ext metadata on an .mxq file
mxcc ext-attach model.mxq --ext xylo_ext.json -o model_ext.mxq
mxcc ext-inspect model_ext.mxq

# Build or verify a unified .mxqpack bundle (from files or a Hugging Face *-aries-rb directory)
mxcc pack-hf-bundle Qwen3-1.7B-aries-rb/ -o qwen3.mxqpack --chunk-mib 64 --compress lz4
mxcc inspect-bundle qwen3.mxqpack --verify
```

## Status

| Area | Current state |
| --- | --- |
| `.MXQ` v7/v8 container parse and serialize | Byte-identical round-trip across 6 public `mobilint/*` Hugging Face `.mxq` files (525.9 MB total) |
| Static validator (`mxcc validate`) | Zero errors across all 6 public `.mxq` files (10.3M 64-bit instruction words, 387K relocations) |
| Weight packing (`0xFF4C`) and post-MAC stripes (`0xFF44`) | Silicon-confirmed INT8 `[OC/64, IC/64, KH, KW, 64_ic, 64_oc]`, W4 `(2c, 2c+1)` OC-pair packing, and 64-byte planar `i24`/Q0.16 stripes with per-channel output scaling |
| IMEM bootstrap (`0xFF14`) | Bit-exact match with public single-core and global-core 128-byte bootstrap programs |
| End-to-end ONNX compile and host sim (`mxcc check`) | Cosine >= 0.999 vs FP32 on synthetic linear, conv, conv-bn-relu, MLP, transformer block, and public AlexNet ONNX |
| Image classifiers | Batch-one NCHW FP32 ResNet-50, MobileNetV2, and EfficientNet-B0 ONNX exports compile through logits (`residual`, `inverted`, `se` fixtures cover skip adds, compact `0xFF48` depthwise convs, scalar Clip/ReLU6, spatial mean, squeeze/excitation) |
| YOLOv8n detection | `--yolo-heads` lowers the six pre-DFL box/class heads with static channel `Split`/`Concat` and nearest `Resize`; `decode-yolo` runs host DFL/grid/sigmoid and `score-yolo` computes class-aware NMS and COCO AP |
| Vision calibration and host dump | `--calib images.npy --weights mse --act p99.99` accepts finite C-order float32 `[S,C,H,W]` inputs; `mxcc sim --runtime-input x.f32 --raw-output y.i8` emits logical HWC inputs and raw signed `@OPT` bytes |
| LLM native GEMM bundles | `mxcc compile-llm` compiles streaming HF `LlamaForCausalLM` checkpoints into SmoothQuant W8A8/W4A8 `.mxqpack` bundles with per-channel `0xFF44` scales, uniform `lm_head` scaling, vertical QKV/MLP fusion, and 8-core `--oc-shards` |
| Functional simulator (`crates/mxcc-sim`) | Bit-exact for the supported opcodes (unsupported sub-ops fail with `UnsupportedSubOp`): 64-bit ARIES ISA VM (`W8`/`W4`/`W2`, 640 B inline PWL LUT, `3x3` Conv2D, `VEC_EXEC`, `SFU_EXEC`, sparse 4-bank / 16 GiB DDR, `Global4`/`Global8` `0x70` barriers, fail-loud unknown opcodes, approximate latency + Perfetto trace); see [docs/simulator.md](docs/simulator.md) |
| Physical MLA100 silicon execution | Bit-exact on live MLA100 silicon: 17/17 micro-probes (DMA, INT8/W4 GEMM up to `10880x4096`), 14/14 real `skt/A.X-3.1-Light` Layer-0 W4/W8 projections, and full 32-layer `skt/A.X-3.1-Light` (7.26B) generation across 1-core per-projection (`225` subgraphs) and vertically fused 2/4/8-core (`258` / `516` / `1,032` subgraphs) builds; general ONNX vision streams stay `host-reference-only` until vector/pool/depthwise lowering lands; see [docs/llm-and-validation.md](docs/llm-and-validation.md) |

## Documentation

- [docs/README.md](docs/README.md): compiler docs index and ARIES stack cross-links.
- [docs/container-format.md](docs/container-format.md): `.mxq` v7/v8 sections, checksums, `@MMA xylo_ext`, and `.mxqpack` (`MXQP` v1).
- [docs/isa.md](docs/isa.md): decoded 64-bit ARIES ISA, scoreboard, `MAC_EXEC`, `0xFF44`/`0xFF4C`/`0xFF14`/`0x8003`, relocations, and open unknowns.
- [docs/simulator.md](docs/simulator.md): `mxcc-sim` ISA VM architecture, opcode coverage table (bit-exact for the supported opcodes; unsupported sub-ops fail with `UnsupportedSubOp`), approximate latency model, and `mxcc sim` CLI usage.
- [docs/quantization.md](docs/quantization.md): INT8/INT4 per-channel quantization, MinMax/MSE/SmoothQuant/GPTQ, homogeneous dynamic A8 scaling, and unsupported formats.
- [docs/llm-and-validation.md](docs/llm-and-validation.md): `skt/A.X-3.1-Light` `compile-llm`, 17-probe micro-suite, and vision lowering status.
- [docs/gemma4.md](docs/gemma4.md): Gemma 4 (`E2B`, `E4B`, `12B`) text decoder and vision/audio/unified multimodal sidecar compilation, `MXQP v2` `--hadamard` guard, and validation scope.
- [FORMAT.md](FORMAT.md) and [FORMAT_EXT.md](FORMAT_EXT.md): wire-level `.MXQ` and `.mxqpack` format specs.

## License

`Apache-2.0`. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
