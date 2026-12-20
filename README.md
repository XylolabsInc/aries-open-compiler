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

`mxcc` compiles ONNX models and Hugging Face checkpoints for Mobilint ARIES
(MLA100). Run its `.mxq` files and `.mxqpack` bundles with
[aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime).

## Install and first run

On Linux x86-64, use Git, Bash, curl, tar and `sha256sum` or `shasum`. The
installer checks the release archive and puts `mxcc` in `~/.local/bin` by default.

```sh
git clone --depth 1 https://github.com/XylolabsInc/aries-open-compiler.git && cd aries-open-compiler &&
./scripts/install.sh --prebuilt &&
MXCC="${PREFIX:-$HOME/.local}/bin/mxcc" ./scripts/quickstart.sh linear
```

For the CLI examples below, run `export PATH="${PREFIX:-$HOME/.local}/bin:$PATH"`.

## Quickstart for agents

From the checkout, build with Bash, Rust 1.98+ (Cargo), a C compiler and Make.
Use a fresh prefix to test the binary you just built.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/aries-open-compiler.XXXXXX") &&
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$prefix/target}" ./scripts/install.sh --prefix "$prefix" &&
MXCC="$prefix/bin/mxcc" ./scripts/quickstart.sh linear
```

The script compiles a generated ONNX layer, validates the MXQ and compares
four simulated samples with FP32. Expect exit 0 and `mxcc quickstart PASS (linear)`
for a mean cosine of at least 0.99. Stop on a nonzero exit. The simulator runs on
the host even if `test -c /dev/aries0` finds a Linux device node (0 present,
1 absent). See [AGENTS.md](AGENTS.md) for workspace tests.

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
mxcc score-yolo yolov8n.mxq instances.json manifest.tsv \
  --confidence 0.001 --nms-iou 0.7 --max-det 100 -o detections.json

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

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
