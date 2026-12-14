# aries-open-compiler

`aries-open-compiler` (`mxcc`) compiles ONNX models into `.MXQ` v7 and v8 containers for Mobilint ARIES (MLA100 / `aries-rb`) NPUs in Rust. It provides a byte-identical `.MXQ` container codec, a 64-bit ARIES instruction disassembler and static checker, an ONNX frontend with graph fusion passes, INT8/INT4 quantizers (MinMax, MSE clip, SmoothQuant, GPTQ), an ARIES MLA100 memory planner and lowering backend, and a host INT8/INT4 simulator.

## Workspace layout

| Crate | Purpose |
| --- | --- |
| `crates/mxcc-container` | `.MXQ` v7 and v8 parser, serializer, wrapping byte-sum integrity, clean-room MsgPack codec |
| `crates/mxcc-isa` | 64-bit ARIES instruction decoder/encoder, IMEM bootstrap emitter, static checker, container differ |
| `crates/mxcc-onnx` | ONNX protobuf importer (`prost`) and synthetic model generator |
| `crates/mxcc-ir` | SSA graph IR, static shape inference, and fusion passes (`Conv+BN+Act`, `RMSNorm`, `SwiGLU`, `GQA`) |
| `crates/mxcc-quant` | Per-channel INT8/INT4 quantizers (MinMax, MSE clip, SmoothQuant, GPTQ), bias correction, ARIES `0xFF4C`/`0xFF44`/`0xFF48` packers |
| `crates/mxcc-calib` | Float32 reference graph evaluator, `.npy` reader/writer, activation and Hessian calibrator |
| `crates/mxcc-target` | `Target` trait and `AriesMla100` (`aries-rb`) DDR allocator, multi-core partitioner, and ISA lowering |
| `crates/mxcc-emit` | End-to-end compilation pipeline, host INT8/INT4 simulator, and float accuracy comparator |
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

# Run host INT8/INT4 simulation directly from packed container blobs
mxcc sim model.mxq --input x.npy -o y.npy

# Compare float32 ONNX output against simulated ARIES INT8/INT4 output
mxcc check model.onnx model.mxq --samples 4 --min-cosine 0.999

# Generate synthetic ONNX graphs (linear, conv, conv-bn-relu, mlp, transformer)
mxcc testgen transformer -o transformer.onnx
```

## Status

| Area | Current state |
| --- | --- |
| `.MXQ` v7/v8 container parse + serialize | Byte-identical round-trip across 6 public `mobilint/*` Hugging Face `.mxq` files (525.9 MB total) |
| Static validator (`mxcc validate`) | Zero errors across all 6 public `.mxq` files (10.3M 64-bit instruction words, 387K relocations) |
| Weight packing (`0xFF4C`) and post-MAC stripes (`0xFF44`) | Matches public `mobilint/AlexNet` ONNX + `.mxq` layouts (`[OC/64, IC/64, KH, KW, 64_ic, 64_oc]` and 64-byte planar `i24`/Q0.16 stripes) |
| IMEM bootstrap (`0xFF14`) | Bit-exact match with public single-core and global-core 128-byte bootstrap programs |
| End-to-end ONNX compile + host sim (`mxcc check`) | Cosine >= 0.999 vs FP32 on synthetic linear, conv, conv-bn-relu, MLP, transformer block, and public AlexNet ONNX |
| Physical MLA100 silicon execution | Pending hardware card arrival; see Day-1 bringup checklist in [FORMAT.md](FORMAT.md) |

## Documentation

- [FORMAT.md](FORMAT.md) documents the clean-room `.MXQ` v7/v8 container format, weight/parameter layouts, 64-bit ISA decoding, and the Day-1 silicon confirmation checklist.
- [ORIGINS.md](ORIGINS.md) records every public source used during clean-room engineering.

## License

Dual-licensed under MIT or Apache-2.0. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.).
