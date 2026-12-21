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

`mxcc` compiles models for the Mobilint ARIES NPU (MLA100 card). It turns
ONNX graphs and Hugging Face LLM checkpoints (such as Llama, Qwen3, Qwen3.5
and Gemma 4) into `.mxqpack` bundles that
[aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) runs
on the card. It also reads, validates and diffs `.mxq` files, and includes a
functional simulator of the NPU, so you can check compiled output against
FP32 without a card.

## Requirements

Rust 1.98 or newer and a C compiler (for the bundled zstd). `mxcc` builds and
runs on Linux and macOS and never opens the card.

## Install

```sh
git clone https://github.com/XylolabsInc/aries-open-compiler.git
cd aries-open-compiler
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
```

`install.sh` builds `mxcc` in release mode and copies it to `~/.local/bin`.
`--prefix DIR` installs under `DIR` instead, and `--check` runs the workspace
tests afterwards. `--prebuilt` downloads the Linux x86-64 binary from the
latest GitHub release instead of building; that release (v0.1.0, 2026-12-18)
is older than `main` and has no `compile-onnx-pack` command.

## First run

```sh
./scripts/quickstart.sh linear
```

The script generates a one-layer ONNX model, compiles it to an INT8 `.mxq`,
validates the file and compares four simulated samples with FP32. It prints
`mxcc quickstart PASS (linear)` when the mean cosine similarity is at least
0.99. Other test models: `conv`, `conv-bn-relu`, `mlp`, `transformer`,
`residual`, `inverted`, `se`, `pyramid`.

## Compile an ONNX model for the card

```sh
mxcc compile-onnx-pack model.onnx -o model.mxqpack --calib calib.npy
mxcc check-onnx-pack model.onnx model.mxqpack
aries-rt pack-onnx model.mxqpack --inputs input.npy --cpu-sim
```

`calib.npy` holds float32 calibration samples with the batch on axis 0;
without `--calib`, `mxcc` calibrates on 4 synthetic samples. Dense `Conv2d`,
`Linear` and `Gemm` layers run on the NPU. Depthwise convolutions,
elementwise ops, normalization, `Concat`, `Split`, `Slice` and `Resize` run on
the host. `check-onnx-pack` compares the simulated bundle with FP32, and
`aries-rt pack-onnx --cpu-sim` runs it on the host CPU; drop `--cpu-sim` to
run it on the card.

`mxcc compile` writes a plain `.mxq` instead. Those files are marked
host-reference-only and run in `mxcc sim` and `mxcc check`, not on the card.

## Compile an LLM

```sh
mxcc compile-llm --model-dir ./Qwen3-1.7B -o qwen3-1.7b-w8a16.mxqpack \
  --bits 8 --lm-head-bits 8 --act-bits 16 --out-bits 16 \
  --core-mode global8 --prefill-batch 64 --fuse-qkv-mlp --mxq-version 8 \
  --calib-tokens-file calib.txt
aries-rt pack-llm qwen3-1.7b-w8a16.mxqpack --chat --prompt "Hello"
```

`--model-dir` is a Hugging Face checkpoint directory (`config.json` and
`*.safetensors`). `calib.txt` holds calibration token IDs from the model's
tokenizer, separated by spaces or commas. This builds 8-bit weights with
16-bit activations for all 8 cores. Linear projections and `lm_head` run on
the NPU; norms, RoPE, activations and attention run on the host. See
[docs/quantization.md](docs/quantization.md) for 4-bit, 6-bit and mixed
widths, and [docs/gemma4.md](docs/gemma4.md) for Gemma 4 and its vision and
audio encoders. Ready-built bundles are in the
[Hugging Face collection](https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038).

## Other commands

`mxcc <command> --help` lists every option.

```sh
mxcc inspect model.mxq --mma --isa --relocs   # header, metadata, disassembly
mxcc validate model.mxq                       # container and ISA checks
mxcc diff a.mxq b.mxq                         # structural diff
mxcc roundtrip model.mxq                      # byte-identical re-serialization
mxcc sim model.mxq --inputs x.npy --outputs out/
mxcc inspect-bundle pack.mxqpack --verify
mxcc eval-llm-kl --model-dir ./Qwen3-1.7B --pack qwen3-1.7b-w8a16.mxqpack \
  --tokens-file heldout.txt
```

## Quickstart for agents

From the checkout, with Rust 1.98+ and a C compiler, build into a fresh prefix
and run the smoke test. No card or download is needed.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/aries-open-compiler.XXXXXX") &&
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$prefix/target}" ./scripts/install.sh --prefix "$prefix" &&
MXCC="$prefix/bin/mxcc" ./scripts/quickstart.sh linear
```

Expect exit 0 and `mxcc quickstart PASS (linear)` as the last line. Stop on
any other exit. Workspace tests and lint commands are in
[AGENTS.md](AGENTS.md).

## Workspace

| Crate | Contents |
| --- | --- |
| `crates/mxcc-container` | `.mxq` v7/v8 parser and writer, checksums, MsgPack |
| `crates/mxcc-ext` | `xylo_ext` metadata and the `.mxqpack` bundler |
| `crates/mxcc-isa` | ARIES 64-bit ISA encoder, decoder and static validator |
| `crates/mxcc-onnx` | ONNX importer and test-model generator |
| `crates/mxcc-ir` | IR, shape inference and fusion passes |
| `crates/mxcc-quant` | INT8, INT4 and INT2 weight quantizers (MinMax, MSE, SmoothQuant, GPTQ) and packers |
| `crates/mxcc-calib` | FP32 reference evaluator and calibration |
| `crates/mxcc-target` | MLA100 memory allocator, core partitioner and ISA lowering |
| `crates/mxcc-sim` | NPU functional simulator and timing model |
| `crates/mxcc-emit` | Compile pipelines for ONNX, LLMs and Gemma 4 |
| `crates/mxcc` | The `mxcc` binary |

## Documentation

- [docs/quantization.md](docs/quantization.md): weight and activation
  widths, quantizers, calibration and mixed precision.
- [docs/gemma4.md](docs/gemma4.md): Gemma 4 decoders and multimodal sidecars.
- [docs/llm-and-validation.md](docs/llm-and-validation.md): LLM lowering and
  the silicon micro-probes.
- [docs/simulator.md](docs/simulator.md): the functional simulator and
  `mxcc sim`.
- [docs/isa.md](docs/isa.md), [docs/container-format.md](docs/container-format.md),
  [FORMAT.md](FORMAT.md), [FORMAT_EXT.md](FORMAT_EXT.md): ISA and file formats.
- [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite): the
  driver, runtime and compiler together, with measured results.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong
Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
