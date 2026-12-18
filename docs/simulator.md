<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# ARIES functional simulator (`crates/mxcc-sim`)

`mxcc-sim` is a standalone Rust functional simulator for Mobilint ARIES (MLA100 / `aries-rb`) `.mxq` v7 and v8 binaries. It executes the 64-bit ARIES instruction stream against modeled DDR, per-core SRAM, DMA, MAC, VEC, SFU, and multi-cluster barrier state, matching MLA100 silicon bit-for-bit (`max_err = 0`) across the compiler's emitted instruction set.

## Architecture

| Module | Role |
| --- | --- |
| `crates/mxcc-sim/src/numerics.rs` | Signed `i30` saturating MAC accumulation, `i24` bias, Q0.16 multiplier and paired-shift round-half-up requantization, `W8`/`W4`/`W2` `0xFF4C` unpacking, `PL_HL_S8S8` `A16`/`O16`, 512 B / 640 B `0xFF44` decoding, and 4x16 PWL LUT (`fl=0x03`) |
| `crates/mxcc-sim/src/ddr.rs` | Sparse 4 KiB-paged multi-bank DDR (`4` banks / `16 GiB` default, up to `8` banks / `32 GiB` in 36-bit space `0x8_0000_0000..0xF_FFFF_FFFF`), read/write counters, and `@RLC`/`@INB` relocation |
| `crates/mxcc-sim/src/sram.rs` | Per-core local SRAM (`Act 0A..2B`, `Dummy`, `IMEM`, `Param` 64 KiB, `LUT`, `Weight B0/B1`) and cluster global SRAM (`Global IMEM`, `Scratch`, `Cluster L2`, `Broadcast`, per-core IMEM apertures) |
| `crates/mxcc-sim/src/dma.rs` | 64-bit DMA decoder/engine for 1D/2D strided DDR <-> SRAM transfers (including 4 KiB Single Param pages), local IMEM loads, `DMA_SYNC`, doorbells, and cluster kickoff MMIO |
| `crates/mxcc-sim/src/vm.rs` | `AriesVm` 64-bit executor for cold `0xFF14` boot, warm `0xFF40` re-entry, `Single`/`Global4`/`Global8` cooperative scheduling, `0x70`/`0x0410` barriers, and deadlock detection |
| `crates/mxcc-sim/src/latency.rs` | Approximate calibrated latency estimator (`approximate = true`) and Chrome Trace / Perfetto JSON exporter (`--trace`) |
| `crates/mxcc-sim/src/plan.rs` | Graph-level `@MMA.mxcc_sim` host evaluator for `host-reference-only` containers and `mxcc-emit::sim` |
| `crates/mxcc-sim/src/io.rs` | `.npy` (`f32`, `i8`, `u8`), raw `.bin`/`.i8`/`.f32`, and stdin (`-`) tensor I/O driven by `@IPT`/`@OPT` |

## Fail-loud policy

`AriesVm` never skips an unimplemented opcode or flag. Unknown opcodes, unmodeled sub-ops, bad descriptors, out-of-bounds SRAM/DDR addresses, zero-padding execution, or barrier deadlocks return a structured `SimError` with core name, PC, opcode, and raw words (`UnknownOpcode`, `UnsupportedSubOp`, `MalformedDescriptor`, `HostReferenceOnly`, `DdrOutOfBounds`, `InvalidSramAddress`, `InvalidPc`, `ZeroPadExecuted`, `Deadlock`, `StepLimitExceeded`).

## Accuracy and coverage

Silicon parity rows compare against recorded MLA100 (`fw 1.2.8`) probe outputs (`crates/mxcc-sim/tests/golden_silicon.rs`). Opcodes use `hi[31:24]` numbering matching [isa.md](isa.md).

| Feature / opcode | Encoding (`hi[31:24]`) | Simulator status | MLA100 silicon parity |
| --- | --- | --- | --- |
| `DYN_DEP_00` / `DYN_DEP_02` | `0x00`, `0x02` | Supported | `max_err = 0` (`p2_06`, 128/128) |
| `DEP_FIRST`/`MID`/`LAST`, `SRAM_08` | `0x04`, `0x05`, `0x06`, `0x08` | Supported (`9, a, d, e` ordering) | `max_err = 0` (all probes) |
| `DMA_2D` / `DMA_SYNC` / doorbells | `0x0C` | Supported (DDR, local SRAM, 4 KiB Param, L2, bcast, IMEM load, cluster kickoff) | `max_err = 0` (`01a..01d`, `p2_18`, `p2_19`) |
| `MAC_EXEC` Linear / GEMM `W8xA8` | `0x10..0x13`, `regs[6] bits[15:14]=00` | Supported (`i30` sat accum, `i24` bias, Q0.16 + shift) | `max_err = 0` (`02a..03`, `05`, `08`, 7/7 Layer-0 W8) |
| `MAC_EXEC` Linear / GEMM `W4xA8` | `0x10..0x13`, `regs[6] bits[15:14]=01` (`0x4000`) | Supported (`OC_pair_B32`, `[-8, 7]` wire format) | `max_err = 0` (`04`, `06`, `07`, `09..11`, 7/7 Layer-0 W4, `p2_19`) |
| `MAC_EXEC` Linear / GEMM `W2xA8` | `0x10..0x13`, `regs[6] bits[15:14]=10` (`0x8000`) | Supported (`{-2,-1,0,+1}` LSB->MSB, `<< 12`) | `max_err = 0` (`p2_03b/f/g`, 128/128) |
| `MAC_EXEC` `A16`/`O16` (`PL_HL_S8S8`) and batched `M >= 1` | `0x10..0x13`, `regs[0]` `0x2000`/`0x1000`, `r63`, `regs[9]` `0x80`/`0x1_0080` | Supported (mismatched `r63`/`regs[0]` fails loudly) | `max_err = 0` (`30/30` Phase-2A probes; batched G2 probes) |
| `MAC_EXEC` fused ReLU / 640 B PWL LUT | `0x10..0x13`, `fl=0x01`, `fl=0x03` | Supported (4x16 bins, round-half-up) | `max_err = 0` (`p2_01`, `p2_02`, 64/64) |
| `MAC_EXEC` 2D Conv2D `3x3` `s=1, p=1` | `0x10..0x13`, `regs[7]=0x01010101`, `regs[8]=0x02020000` | Supported (`W8`/`W4`/`W2`, multi-pass K-accum) | `max_err = 0` (`p2_04`, 1024/1024) |
| `MAC_EXEC` `regs[6]=0xC000`, `fl=0x08` upsample, bad `regs[9]` | `0x10..0x13` unmodeled modes | Fails loudly (`UnsupportedSubOp`) | Out of scope |
| `VEC_EXEC` 1x1 copy, MaxPool, 2D strided copy | `0x14..0x17`, `fl=0x00`/`0x10` | Supported (with kernel-bounds guard) | `max_err = 0` (`p2_08a/b`, `p2_12` active) |
| `VEC_EXEC` 3x3 DWConv and AvgPool (`0xFF48`) | `0x14..0x17`, `fl=0x18`/`0x80` | Supported (17-line DWConv and 12-line AvgPool headers) | `max_err = 0` (`p2_09` 256/256, `p2_10` 64/64) |
| `VEC_EXEC` elementwise (`fl=0x30`) and other flags | `0x14..0x17` unmodeled flags | Fails loudly (`UnsupportedSubOp`) | Out of scope (`0xFF48` coeff format open) |
| `SFU_EXEC` zero-fill and engine-init prime | `0x18..0x1B`, `fl=0x12`, `fl=0x10` | Supported | `max_err = 0` (`p2_13`, 64/64) |
| `SFU_EXEC` Norm / Softmax / LUT (`0x08/48/68/e0/e8/f3`) | `0x18..0x1B` unmodeled flags | Fails loudly (`UnsupportedSubOp`) | Out of scope (`0xFF48` coeff format open) |
| `MOVI`, `MOVI_PAIR`, `MOV_PAIR`, `MOV_REG` | `0x20`, `0x24`, `0x2C`, `0x2E` | Supported (`r0=0`, `r1=1`) | `max_err = 0` (all probes) |
| Scalar ALU (`ALU_IMM`, `ALU_REG`) | `0x48`, `0x49`, `0x4C`, `0x4D` | Supported (`add`, `sub`, `mul`, `and`, `shl`, `shr`) | `max_err = 0` (`p2_07`, 64/64) |
| `BRANCH`, `NOP_STALL`, `BEQ`, `BLT`, `FENCE` | `0x68`, `0x6A`, `0x6B`, `0x6C` | Supported (cold `0xFF14` + warm `0xFF40`) | `max_err = 0` (`07..11`, `p2_06`) |
| Multi-cluster barriers (`Global4` / `Global8`) | `0x70` (`0x03c8`/`0x03d0`/`0x0820`/`0x1800`/`0x0410`) | Supported (cooperative scheduler + deadlock guard) | `max_err = 0` (`p2_18`..`p2_20`) |
| `CTRL_77` scalar control op | `0x77` | Supported (reserved-bit check fails loudly) | `max_err = 0` (`p2_07`, Single post-init) |
| `HALT` / any other major opcode | `0x7C` / others | `HALT` supported; others fail with `UnknownOpcode` | `max_err = 0` |

Automated suites (`cargo test --workspace`) run 17/17 Phase-1 probes (cold/warm and multi-bank relocated), 14/14 Layer-0 `skt/A.X-3.1-Light` projections, 15/15 synthetic Llama `.mxqpack` subgraphs, 19/19 gated Phase-2/`Global4`/`Global8` probes, and `A16`/`O16` + batched `G2` probes at `max_err = 0` with `< 2 MiB` resident host pages.

## Approximate calibrated latency model

Latency numbers from `mxcc-sim` are approximate estimates (`approximate: true`), not cycle-accurate hardware timings. The estimator tracks overlapped per-engine clocks (DMA load/store, MAC, VEC, SFU, scalar/barrier) plus a mode-specific launch term fitted to MLA100 (`fw 1.2.8`) measurements:

| Parameter | Default value | Calibration anchor |
| --- | ---: | --- |
| Warm / cold single-core launch | `46.0 us` / `58.0 us` | Minimal probes (`46..52 us` warm, `55..85 us` cold) |
| Warm / cold `Global4` launch | `52.0 us` / `84.0 us` | `p2_18`, `p2_19` (`54..60 us` warm, `87..98 us` cold) |
| Warm / cold `Global8` launch | `67.0 us` / `120.0 us` | `p2_20` (`72 us` warm, `127 us` cold) |
| Per-core / aggregate multi-core DDR read | `46,000` / `58,500 B/us` | `A.X-3.1-Light` Layer-0 single-core (`262..977 us`) and 32-layer fused runs (`66.90..117.94 ms`) |
| DDR write / on-chip SRAM DMA rate | `28,000` / `128,000 B/us` | DMA loopback and local IMEM scatter probes |
| `64x64` MAC tile / post-MAC vector | `0.048 us` / `0.12 us` | Tiled GEMM and Conv2D compute/bandwidth overlap |

## CLI usage (`mxcc sim`)

```sh
# Execute a compiled .mxq program on AriesVm with .npy or raw .bin/.i8 inputs
mxcc sim model.mxq --inputs x.npy --outputs ./out_dir/ --latency

# Machine-readable JSON with cold + warm approximate latency estimates
mxcc sim model.mxq --inputs x.bin --raw-i8 --latency --warm --json

# Export an approximate Chrome Trace / Perfetto JSON timeline
mxcc sim model.mxq --inputs x.npy --trace timeline.json --latency

# Read raw INT8 from stdin and write raw INT8 to file
cat input.i8 | mxcc sim model.mxq --inputs - --raw-i8 --raw-output out.i8

# Force ISA VM execution (fails loudly on host-reference-only containers)
mxcc sim model.mxq --inputs x.npy --engine vm --mode auto
```

Flags: `--inputs <FILE1[,FILE2...]>` (repeatable; `-` for stdin; `.npy` `f32`/`i8`/`u8`, raw `.bin`/`.i8`/`.f32`), `--outputs <DIR>` (`<name>.npy`, `<name>.i8.npy`, `<name>.bin`), `--latency`, `--warm`, `--json`, `--trace <PATH.json>`, `--engine auto|vm|plan`, `--mode auto|single|global4|global8`, plus legacy `--input`, `-o/--output`, `--raw-output`, and `--runtime-input`.

## License

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
