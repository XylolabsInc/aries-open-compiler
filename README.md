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

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/aries-open-compiler for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names.
4. Run the smoke test. It should end with:
   mxcc quickstart PASS (linear)
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Compile my model.onnx to INT8 and report how close the simulated output is to FP32."
- "Build a pack of a small Llama or Qwen3 model and tell me its size and which weights are 4-, 6- or 8-bit."

The compiler and its simulator never open a card. Running the result needs an MLA100 and aries-open-runtime, and the agent asks before it does that. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Quickstart (for agents)

`mxcc` never opens the card, so the build and the smoke test need no driver,
device or model download. Check the host:

```sh
uname -s              # Linux or Darwin
rustc --version       # rustc 1.98.0 or newer (rust-version in Cargo.toml)
command -v cc         # a path such as /usr/bin/cc (the bundled zstd is C)
df -Pk . | awk 'NR==2 {print ($4 >= 2097152) ? "disk-ok" : "need 2 GiB"}'   # disk-ok
```

Build release `v0.3.0` into a fresh prefix. `install.sh` runs
`cargo build --locked`, so the crates come from the committed `Cargo.lock`.

```sh
export CARGO_HOME="$(mktemp -d)"   # shared or NFS hosts: one crate cache per job
git clone --branch v0.3.0 --depth 1 https://github.com/XylolabsInc/aries-open-compiler.git
cd aries-open-compiler
prefix=$(mktemp -d "${TMPDIR:-/tmp}/mxcc.XXXXXX")
./scripts/install.sh --prefix "$prefix"   # prints Installed: <prefix>/bin/mxcc
"$prefix/bin/mxcc" --version              # mxcc 0.3.0
```

Smoke test, no device:

```sh
MXCC="$prefix/bin/mxcc" ./scripts/quickstart.sh linear
```

Expect exit 0 and `mxcc quickstart PASS (linear)` as the last line. The
script compiles a generated one-layer ONNX model to INT8, runs `mxcc validate`
and fails unless the simulated output matches FP32 at a mean cosine of 0.99
or more. On Linux x86-64 the line before it ends in
`(4 sample(s)): mean_cos=0.997147, min_cos=0.988770, rmse=0.096631, max_abs=0.951053, argmax_matches=4/4`.
Workspace tests and Clippy are in [AGENTS.md](AGENTS.md).

Running a bundle on the card needs the device, the
[driver](https://github.com/XylolabsInc/aries-open-driver) and
[aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime).
Build `model.mxqpack` as in
[Compile an ONNX model for the card](#compile-an-onnx-model-for-the-card),
then:

```sh
# needs the device
aries-rt pack-onnx model.mxqpack --inputs input.npy
```

Common failures:

- `error: rustc 1.93.1 is not supported by the following packages:` (any rustc below 1.98) → `rustup update stable`.
- `Missing cargo (install Rust 1.98+ via rustup, or rerun with --prebuilt on Linux x86_64).` → install Rust with rustup, or on Linux x86-64 add `--prebuilt --version v0.3.0` to `install.sh`.
- `Prebuilt tarballs ship for Linux x86_64 only.` → drop `--prebuilt` and build from source.
- `mxcc not found. Run ./scripts/install.sh first.` → set `MXCC="$prefix/bin/mxcc"` or put `$prefix/bin` on `PATH`.
- `failed to unpack package` ... `File exists (os error 17)` → two builds share one `CARGO_HOME` on NFS; give each its own, as in the first install line.

Outputs:

- `mxcc`: `$prefix/bin/mxcc` (`~/.local/bin/mxcc` without `--prefix`).
- Build tree: `target/` in the checkout, or `$CARGO_TARGET_DIR`; about 0.9 GiB after the release build, with the binary at `release/mxcc`.
- Crate sources: `$CARGO_HOME/registry` (default `~/.cargo`).
- `quickstart.sh` works in a `mktemp -d` directory under `$TMPDIR` and deletes it on exit. Compiled files go where `-o` points.

### Slow start (for humans)

`mxcc` runs on your own machine and writes the files that aries-open-runtime
loads onto the card. You need Rust 1.98 or newer and a C compiler.

1. Clone the repository (`main`, or a release tag such as `v0.3.0`).
2. `./scripts/install.sh` builds `mxcc` and copies it to `~/.local/bin`; add
   that to `PATH`. `--prefix DIR` installs elsewhere, `--check` also runs the
   tests, and `--prebuilt` downloads the Linux x86-64 release binary instead.
3. `./scripts/quickstart.sh linear` compiles a generated test model and checks
   it in the simulator. Other test models: `conv`, `conv-bn-relu`, `mlp`,
   `transformer`, `residual`, `inverted`, `se`, `pyramid`.

Then [compile your own ONNX model](#compile-an-onnx-model-for-the-card) or
[an LLM](#compile-an-llm).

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
