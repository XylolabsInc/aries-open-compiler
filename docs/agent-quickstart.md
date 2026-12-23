<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up aries-open-compiler with a coding agent

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/aries-open-compiler for me.
1. Read its README.md, AGENTS.md and docs/agent-quickstart.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow the steps in docs/agent-quickstart.md with the release they name.
4. Run the smoke test. It should end with:
   mxcc quickstart PASS (linear)
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Compile my model.onnx to INT8 and report how close the simulated output is to FP32."
- "Build a pack of a small Llama or Qwen3 model and tell me its size and which weights are 4-, 6- or 8-bit."

The compiler and its simulator never open a card. Running the result needs an MLA100 and aries-open-runtime, and the agent asks before it does that. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](../AGENTS.md) has the rules for working on the code.

## Steps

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
Workspace tests and Clippy are in [AGENTS.md](../AGENTS.md).

Running a bundle on the card needs the device, the
[driver](https://github.com/XylolabsInc/aries-open-driver) and
[aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime).
Build `model.mxqpack` as in
[Compile an ONNX model for the card](../README.md#compile-an-onnx-model-for-the-card),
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
