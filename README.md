<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">aries-open-compiler</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

<p align="center"><b>Rust ONNX-to-MXQ compiler (<code>mxcc</code>) for Mobilint ARIES (MLA100) NPUs</b></p>

<p align="center"><a href="docs/README.md">Docs</a> · <a href="docs/isa.md">ISA</a> · <a href="docs/simulator.md">Simulator</a> · <a href="docs/quantization.md">Quantization</a> · <a href="docs/llm-and-validation.md">LLM &amp; silicon</a> · <a href="docs/gemma4.md">Gemma 4</a> · <a href="FORMAT.md">FORMAT.md</a></p>

Compiles ONNX models and Hugging Face LLMs to `.MXQ` v7/v8 containers and `.mxqpack` bundles for Mobilint ARIES (MLA100 / `aries-rb`) NPUs in Rust with no vendor compiler binaries. Outputs run on [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) and [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver).

Install the prebuilt Linux `x86_64` binary in one command (no Rust toolchain needed):

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/aries-open-compiler/main/scripts/install.sh | bash -s -- --prebuilt
```

## Install and first run

Prebuilt Linux `x86_64` binaries need no Rust toolchain (`--prebuilt`); building from source requires Rust 1.98+ (Edition 2024). No NPU hardware is needed to build, compile, validate, or host-simulate.

```sh
git clone https://github.com/XylolabsInc/aries-open-compiler.git && cd aries-open-compiler
./scripts/install.sh --prebuilt      # downloads verified Linux x86_64 release tarball to ~/.local/bin
./scripts/install.sh                 # or builds release mxcc from source and installs to ~/.local/bin/mxcc
./scripts/quickstart.sh              # synthetic ONNX -> compile -> validate -> FP32 cosine check
```

## Workspace layout

| Crate | Purpose |
| --- | --- |
| `crates/mxcc-container` | `.MXQ` v7/v8 parser, serializer, wrapping byte-sum checksums, pure-Rust MsgPack |
| `crates/mxcc-ext` | Backward-compatible `@MMA` `xylo_ext` metadata and `.mxqpack` (`MXQP` v1/v2) bundler |
| `crates/mxcc-isa` | 64-bit ARIES ISA encoder/decoder, IMEM bootstrap emitter, static validator, container differ |
| `crates/mxcc-onnx` | ONNX protobuf importer (`prost`) and synthetic graph generator |
| `crates/mxcc-ir` | SSA IR, shape inference, fusion passes (`Conv+BN+Act`, `RMSNorm`, `SwiGLU`, `GQA`) |
| `crates/mxcc-quant` | Per-channel INT8/INT4 quantizers (MinMax, MSE clip, SmoothQuant, GPTQ), bias correction, `0xFF4C`/`0xFF44`/`0xFF48` packers |
| `crates/mxcc-calib` | FP32 reference evaluator, `.npy` I/O, activation and Hessian calibrator |
| `crates/mxcc-target` | `Target` trait, `AriesMla100` (`aries-rb`) DDR allocator, multi-core partitioner, ISA lowering |
| `crates/mxcc-sim` | 64-bit ARIES ISA VM (`AriesVm`), sparse multi-bank DDR/SRAM/DMA model, latency estimator, Chrome Trace export |
| `crates/mxcc-emit` | End-to-end compile pipeline, simulator facade, FP32 accuracy comparator |
| `crates/mxcc` | `mxcc` CLI binary |

## CLI usage

```sh
# Compile ONNX (INT8/INT4, MSE/GPTQ/SmoothQuant, MXQv7/v8)
mxcc compile model.onnx -o model.mxq --calib calib.npy --weights mse --bits 8 --mode all
mxcc compile model.onnx -o model_v8.mxq --weights gptq --bits 8 --mode global8 --mxq-version 8
mxcc compile-onnx-pack model.onnx -o model.mxqpack --calib calib.npy

# Inspect, round-trip, validate, diff, simulate, and compare against FP32
mxcc inspect model.mxq --mma --isa --isa-limit 32 --relocs
mxcc roundtrip model.mxq && mxcc validate model.mxq && mxcc diff a.mxq b.mxq --isa
mxcc sim model.mxq --inputs x.npy --outputs ./out/ --latency --json --trace trace.json
mxcc check model.onnx model.mxq --samples 4 --min-cosine 0.999
mxcc testgen transformer -o transformer.onnx

# YOLOv8n detection heads, raw simulation, DFL decode, and COCO AP scoring
mxcc compile yolov8n.onnx --yolo-heads -o yolov8n.mxq --calib calib.npy --bits 8 --weights mse --act p99.99 --mode all
mxcc sim yolov8n.mxq --input image.npy --runtime-input image.f32 --raw-output out.i8
mxcc decode-yolo yolov8n.mxq out.i8 -o decoded.npy
mxcc score-yolo yolov8n.mxq instances.json manifest.tsv -o detections.json

# Compile a Hugging Face LLM checkpoint into a fused 8-core .mxqpack
mxcc compile-llm --model-dir ./Qwen3-1.7B -o qwen3_1p7b_w4a8_8c.mxqpack \
  --bits 4 --lm-head-bits 8 --weights mse --smooth-alpha 0.50 --oc-shards 8 --fuse-qkv-mlp

# Silicon probes, @MMA xylo_ext metadata, and .mxqpack bundles
mxcc probe-suite -o ./probes/
mxcc ext-attach model.mxq --ext xylo_ext.json -o model_ext.mxq && mxcc ext-inspect model_ext.mxq
mxcc pack-hf-bundle Qwen3-1.7B-aries-rb/ -o qwen3.mxqpack --chunk-mib 64 --compress lz4
mxcc inspect-bundle qwen3.mxqpack --verify
```

## Status

| Area | Current state |
| --- | --- |
| `.MXQ` v7/v8 codec & validator | Byte-identical round-trip and zero structural errors (`mxcc_isa::validate_container`) across 6 public `mobilint/*` HF `.mxq` files (525.9 MB, 10.3M instructions, 387K relocs). `mxcc validate` also enforces [MLA100 rules 1 to 5](docs/simulator.md#silicon-rules-and-archived-replay) on runnable code. |
| Weight & bootstrap formats | Silicon-confirmed `0xFF4C` INT8/W4 packing, `0xFF44` planar `i24`/Q0.16 post-MAC stripes, and bit-exact 128-byte `0xFF14` single/global IMEM bootstrap |
| ONNX compile & vision | Cosine >= 0.999 vs FP32 on synthetic blocks and AlexNet; ResNet-50, MobileNetV2, EfficientNet-B0 (`0xFF48` depthwise, skip adds, SE) and YOLOv8n (`--yolo-heads`, DFL, COCO AP) compile and host-simulate |
| LLM native GEMM bundles | `compile-llm` compiles streaming HF `LlamaForCausalLM`, Qwen3/3.5, and Gemma 4 checkpoints ([docs/gemma4.md](docs/gemma4.md)) into SmoothQuant W8A8/W4A8/W8A16 `.mxqpack` bundles with QKV/MLP fusion and 8-core `--oc-shards` |
| Functional simulator (`mxcc-sim`) | Bit-exact on supported 64-bit ARIES opcodes (`W8`/`W4`/`W2`, PWL LUT, `3x3` Conv2D, `VEC_EXEC`, `SFU_EXEC`, sparse 4-bank 16 GiB DDR, `Global4`/`Global8` `0x70` barriers; unsupported sub-ops fail with `UnsupportedSubOp`); [docs/simulator.md](docs/simulator.md) |
| Live MLA100 silicon | Bit-exact on 17/17 micro-probes (DMA, INT8/W4 GEMM up to `10880x4096`), 14/14 `skt/A.X-3.1-Light` Layer-0 projections, and full 32-layer `skt/A.X-3.1-Light` (7.26B) across 1/2/4/8-core (`225`/`258`/`516`/`1,032` subgraphs); general ONNX vision streams stay `host-reference-only` ([docs/llm-and-validation.md](docs/llm-and-validation.md)) |

Format specs: [docs/container-format.md](docs/container-format.md), [FORMAT.md](FORMAT.md), [FORMAT_EXT.md](FORMAT_EXT.md).

## Quickstart for Agents

Copy-pasteable non-interactive compile and simulation loop (no hardware needed; see [AGENTS.md](AGENTS.md)):

```sh
# 1. Install and run full workspace tests
./scripts/install.sh --check
cargo clippy --workspace --all-targets -- -D warnings

# 2. Fast end-to-end compiler + simulator smoke (linear, conv, transformer)
./scripts/quickstart.sh linear

# 3. Validate and inspect any generated container or bundle
mxcc validate model.mxq
mxcc inspect-bundle model.mxqpack --verify
mxcc sim model.mxq --inputs x.npy --outputs ./out/ --latency --json
```

- Every emitted `.mxq` must pass `mxcc validate` (enforces MLA100 ISA rules 1 to 5) and `mxcc check` before hardware execution.
- Use `mxcc sim --json` and `aries-rt pack-llm --cpu-sim` to catch quantization or layout regressions off-device before touching MLA100.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
