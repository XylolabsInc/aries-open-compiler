<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `aries-open-compiler`.

## Repository map

- `crates/mxcc-container`, `crates/mxcc-ext`: `.MXQ` v7/v8 codec, MsgPack `@MMA`, `xylo_ext`, and `.mxqpack` (`MXQP` v1/v2) bundler.
- `crates/mxcc-isa`, `crates/mxcc-target`: 64-bit ARIES ISA encoder/decoder, validator (MLA100 rules 1 to 5), DDR allocator, and lowering.
- `crates/mxcc-onnx`, `crates/mxcc-ir`, `crates/mxcc-quant`, `crates/mxcc-calib`: ONNX importer, SSA IR/fusion, INT8/INT4 quantizers, calibration.
- `crates/mxcc-sim`, `crates/mxcc-emit`, `crates/mxcc`: ISA VM simulator, end-to-end emitter, and `mxcc` CLI.
- `scripts/`: `install.sh` (build + install `mxcc`) and `quickstart.sh` (zero-input `testgen -> compile -> validate -> check` smoke).
- Key specs: [FORMAT.md](FORMAT.md), [FORMAT_EXT.md](FORMAT_EXT.md), [docs/simulator.md](docs/simulator.md), [docs/gemma4.md](docs/gemma4.md).

## Standard commands

```sh
./scripts/install.sh
./scripts/quickstart.sh linear
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
```

## Operational rules

- Never skip `mxcc validate` on generated `.mxq` containers; it enforces the MLA100 silicon ISA rules.
- Always test lowering, quantization, and packing edits with `mxcc check` / `mxcc sim` / `mxcc inspect-bundle --verify` off-device first.
- Keep `crates/mxcc-sim` deterministic: unsupported sub-ops must return `UnsupportedSubOp` rather than silently succeeding.
- Keep commits signed (`git commit -S`) and update the `compiler` submodule pointer in `aries-open-suite` right after pushing `main`.
