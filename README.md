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

## Quickstart for humans

On Linux x86-64 you need only curl and tar. This installs `mxcc` in `~/.local/bin`, makes a small convolution model, compiles it for the card and compares the result with the original on a simulated NPU:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/aries-open-compiler/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
mxcc testgen conv -o conv.onnx
mxcc compile-onnx-pack conv.onnx -o conv.mxqpack
mxcc check-onnx-pack conv.onnx conv.mxqpack
```

```text
CheckOnnxPack (2 sample(s)): mean_cos=0.999991 min_cos=0.999987 mean_pcc=0.999988 min_pcc=0.999983
```

A cosine near 1 means the 8-bit bundle gives almost the same output as the float model.

Next, [compile your own ONNX model](#compile-an-onnx-model-for-the-card) or [an LLM](#compile-an-llm). To run the result on an MLA100 you need [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime).

On macOS, or to build it yourself, install Rust 1.98 or newer and a C compiler, clone this repository and run `./scripts/install.sh`.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/aries-open-compiler for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
mxcc quickstart PASS (linear)
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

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

`mxcc compile` writes a single file for `mxcc sim` and `mxcc check` instead. It
holds no card program, and `aries-rt` refuses it.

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
mxcc diff a.mxq b.mxq                         # exit code 0: identical, 1: they differ, 2: a file cannot be read or wrong arguments
mxcc roundtrip model.mxq                      # byte-identical re-serialization
mxcc sim model.mxq --inputs x.npy --outputs out/
mxcc inspect-bundle pack.mxqpack --verify
mxcc eval-llm-kl --model-dir ./Qwen3-1.7B --pack qwen3-1.7b-w8a16.mxqpack \
  --tokens-file heldout.txt
```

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
