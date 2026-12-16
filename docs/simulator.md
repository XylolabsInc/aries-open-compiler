<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# ARIES Functional Simulator (`crates/mxcc-sim`)

`mxcc-sim` is a standalone Rust functional simulator for Mobilint ARIES (MLA100 / `aries-rb`) `.mxq` v7 and v8 binaries. It executes the 64-bit ARIES instruction stream directly against modeled DDR, per-core SRAM, DMA, MAC, VEC, SFU, and multi-cluster barrier state, matching MLA100 silicon outputs bit-for-bit (`max_err = 0`) across the emitted compiler instruction set.

## Architecture

| Module | Role |
| --- | --- |
| `crates/mxcc-sim/src/numerics.rs` | Wide `i64` MAC accumulation, `i24` bias addition, Q0.16 multiplier and paired-shift requantization, `W8`/`W4` (`[-8, 7]` wire format)/`W2` `0xFF4C` tile unpacking, 512 B / 640 B `0xFF44` parameter decoding, and inline 4x16 PWL activation LUT evaluation (`fl=0x03`, round-half-up) |
| `crates/mxcc-sim/src/ddr.rs` | Sparse 4 KiB-paged multi-bank DDR model (`4` banks / `16 GiB` default, configurable up to `8` banks / `32 GiB` in the 36-bit physical space `0x8_0000_0000..0xF_FFFF_FFFF`), bank read/write counters, and MXQv7 `@RLC` (`kind=1/2/5/6`) / MXQv8 `@INB` relocation patching |
| `crates/mxcc-sim/src/sram.rs` | Per-core local SRAM (`Act 0A..2B`, `Dummy`, `IMEM`, `Param` 64 KiB, `LUT`, `Weight B0/B1`) and cluster global SRAM (`Global IMEM`, `Scratch`, `Cluster L2`, `Broadcast`, and per-core IMEM write apertures) |
| `crates/mxcc-sim/src/dma.rs` | Strict 64-bit DMA decoder and transfer engine for 1D/2D strided DDR <-> SRAM copies (including 4 KiB Single Param SRAM page loads), local-core IMEM loads, `DMA_SYNC`, local/global completion doorbells, and cluster kickoff MMIO |
| `crates/mxcc-sim/src/vm.rs` | `AriesVm` 64-bit instruction-stream executor supporting cold `0xFF14` boot, warm `0xFF40` re-entry, `Single` / `Global4` / `Global8` cooperative scheduling, `0x70` intra-cluster and `0x0410` inter-cluster barriers, and deadlock detection |
| `crates/mxcc-sim/src/latency.rs` | Approximate calibrated latency estimator (`approximate = true`) and Chrome Trace / Perfetto JSON exporter (`--trace`) |
| `crates/mxcc-sim/src/plan.rs` | Graph-level `@MMA.mxcc_sim` host evaluator for `host-reference-only` containers and `mxcc-emit::sim` callers |
| `crates/mxcc-sim/src/io.rs` | `.npy` (`f32`, `i8`, `u8`), raw `.bin`/`.i8`/`.f32`, and stdin (`-`) tensor I/O driven by `@IPT` / `@OPT` metadata |

## Fail-Loud Policy

`AriesVm` never guesses or silently skips an unimplemented instruction. Any unknown major opcode, unimplemented sub-opcode or flag combination, malformed descriptor, out-of-range SRAM/DDR address, zero-padding execution, or barrier deadlock returns a structured `SimError` carrying the core name, PC, opcode, and raw 32-bit instruction words:

- `SimError::UnknownOpcode { core, pc, opcode, raw_words }`
- `SimError::UnsupportedSubOp { core, pc, unit, detail, raw_hi, raw_lo }`
- `SimError::MalformedDescriptor { core, pc, message }`
- `SimError::HostReferenceOnly` (raised when `--engine vm` or `AriesVm::load_mxq` receives a `programStatus=host-reference-only` container)
- `SimError::DdrOutOfBounds`, `SimError::InvalidSramAddress`, `SimError::InvalidPc`, `SimError::ZeroPadExecuted`, `SimError::Deadlock`, `SimError::StepLimitExceeded`

## Accuracy and Coverage Table

Silicon parity comparisons below are against recorded MLA100 (`fw 1.2.8`) hardware probe outputs (`crates/mxcc-sim/tests/golden_silicon.rs`). Opcodes use `hi[31:24]` numbering matching [isa.md](isa.md).

| Feature / Opcode | Encoding (`hi[31:24]`) | Simulator Status | MLA100 Silicon Parity |
| --- | --- | --- | --- |
| `DYN_DEP_00` / `DYN_DEP_02` | `0x00`, `0x02` | Supported (dynamic scoreboard decode) | `max_err = 0` (`p2_06`, 128/128 exact) |
| `DEP_FIRST` / `DEP_MID` / `DEP_LAST` / `SRAM_08` | `0x04`, `0x05`, `0x06`, `0x08` | Supported (including `9, a, d, e` region ordering) | `max_err = 0` (all probes) |
| `DMA_2D` / `DMA_SYNC` / doorbells | `0x0C` | Supported (DDR, local SRAM, 4 KiB Param pages, L2, bcast, IMEM load, cluster kickoff) | `max_err = 0` (`01a..01d`, `p2_18`, `p2_19`) |
| `MAC_EXEC` Linear / GEMM `W8xA8` | `0x10..0x13`, `regs[6] bits[15:14]=00` | Supported (`i64` accum, `i24` bias, Q0.16 + shift) | `max_err = 0` (`02a..03`, `05`, `08`, 7/7 Layer-0 W8) |
| `MAC_EXEC` Linear / GEMM `W4xA8` | `0x10..0x13`, `regs[6] bits[15:14]=01` (`0x4000`) | Supported (`OC_pair_B32` `(2c, 2c+1)`, `[-8, 7]` wire format) | `max_err = 0` (`04`, `06`, `07`, `09..11`, 7/7 Layer-0 W4, `p2_19`) |
| `MAC_EXEC` Linear / GEMM `W2xA8` | `0x10..0x13`, `regs[6] bits[15:14]=10` (`0x8000`) | Supported (`{-2,-1,0,+1}` LSB->MSB, `<< 12` byte offset) | `max_err = 0` (`p2_03b`, `p2_03f`, `p2_03g`, 128/128 exact) |
| `MAC_EXEC` fused ReLU | `0x10..0x13`, `fl=0x01` | Supported (`max(0, x)`) | `max_err = 0` (`p2_01`, 64/64 exact) |
| `MAC_EXEC` inline 640 B PWL LUT | `0x10..0x13`, `fl=0x03`, `byte[496]\|0x80` | Supported (4x16 bins, round-half-up) | `max_err = 0` (`p2_02`, 64/64 exact) |
| `MAC_EXEC` 2D Conv2D `3x3` `s=1, p=1` | `0x10..0x13`, `regs[7]=0x01010101`, `regs[8]=0x02020000` | Supported (`W8`/`W4`/`W2`, multi-pass K-accum) | `max_err = 0` (`p2_04`, 1024/1024 exact) |
| `MAC_EXEC` `regs[6]=0xC000`, `fl=0x08` upsample, `r63!=0` | `0x10..0x13` unmodeled flags | Fails loudly (`UnsupportedSubOp`) | Out of v1 scope |
| `VEC_EXEC` 1x1 copy, vertical MaxPool, 2D strided copy | `0x14..0x17`, `fl=0x00` | Supported (including kernel-bounds guard) | `max_err = 0` (`p2_08a` 64/64, `p2_08b` 256/256, `p2_12` 256/256 active) |
| `VEC_EXEC` 3x3 DWConv and AvgPool (`0xFF48`) | `0x14..0x17`, `fl=0x18` | Supported (17-line DWConv and 12-line AvgPool headers) | `max_err = 0` (`p2_09` 256/256, `p2_10` 64/64) |
| `VEC_EXEC` elementwise (`fl=0x30`) and other flags | `0x14..0x17`, `fl!=0x00/0x18` | Fails loudly (`UnsupportedSubOp`) | Out of v1 scope (`0xFF48` coeff format open) |
| `SFU_EXEC` ActSRAM zero-fill and engine-init prime | `0x18..0x1B`, `fl=0x12`, `fl=0x10` | Supported | `max_err = 0` (`p2_13`, 64/64 exact) |
| `SFU_EXEC` Norm / Softmax / LUT (`0x08/48/68/e0/e8/f3`) | `0x18..0x1B` other flags | Fails loudly (`UnsupportedSubOp`) | Out of v1 scope (`0xFF48` coeff format open) |
| `MOVI` / `MOVI_PAIR` / `MOV_PAIR` / `MOV_REG` | `0x20`, `0x24`, `0x2C`, `0x2E` | Supported (`r0=0`, `r1=1` hardware constants) | `max_err = 0` (all probes) |
| Scalar ALU (`ALU_IMM`, `ALU_REG`) | `0x48`, `0x49`, `0x4C`, `0x4D` | Supported (`add`, `sub`, `mul`, `and`, `shl`, `shr`) | `max_err = 0` (`p2_07`, 64/64 exact) |
| `BRANCH` / `NOP_STALL` / `BEQ` / `BLT` / `FENCE` | `0x68`, `0x6A`, `0x6B`, `0x6C` | Supported (cold `0xFF14` + warm `0xFF40` re-entry) | `max_err = 0` (`07..11`, `p2_06`, all probes) |
| Multi-cluster barriers (`Global4` / `Global8`) | `0x70` (`0x03c8`/`0x03d0`/`0x0820`/`0x1800`/`0x0410`) | Supported (cooperative scheduler + deadlock detection) | `max_err = 0` (`p2_18` 256/256, `p2_19` 256/256); `Global8` simulated bit-exact vs CPU ref (`p2_20` 512/512) |
| `CTRL_77` scalar control op | `0x77` (`hi = 0x7700_0000 \| (reg & 0x3F)`) | Supported (reserved-bit check fails loudly) | `max_err = 0` (`p2_07`, all Single probes post-init `r45=0` / `r44=1`) |
| `HALT` | `0x7C` | Supported | `max_err = 0` (all probes) |
| Any other major opcode | all other `0x00..0x7F` | Fails loudly (`UnknownOpcode`) | Enforced by unit and regression tests |

Coverage summary across automated suites (`cargo test --workspace`):

- 17/17 Phase-1 silicon micro-probes (`00_pure_halt` through `11_gemm_4096x10880_w4_ax31`): pass strict Single MXQv7 compliance validation (`@RLC` `kind=1/2` 4 KiB-aligned + `kind=5/6`, 4 KiB Param SRAM pages with `r54=0x0060_0040`, `SRAM_08` `9, a, d, e` order, adjacent post-init `CTRL_77 r45=0/r44=1` + `MOVI r5, 0`) and run `max_err = 0` on default and multi-bank `@RLC`-relocated DDR bases (cold boot and warm re-entry).
- 14/14 full-shape Layer-0 `skt/A.X-3.1-Light` projections (`q/k/v/o` `4096x4096`, `gate/up` `4096x10880`, `down` `10880x4096`, W4A8 and W8A8): `max_err = 0` against packed reference.
- 15/15 synthetic 2-layer Llama `.mxqpack` subgraphs (`compile_llama_to_mxqpack`): `max_err = 0` between `AriesVm` and `simulate_mxq`.
- 18/18 passing Phase-2.5 and `Global4` probes (`p2_01..p2_04`, `p2_06..p2_10`, `p2_12`, `p2_13`, `p2_18`, `p2_19`): `max_err = 0` against recorded MLA100 silicon outputs.
- Multi-bank DDR relocation (`4` banks / `16 GiB` sparse address space), MXQv7 `@RLC` and MXQv8 `@INB`, and 4-subgraph sequential chains: `max_err = 0` with low host RAM footprint (`< 2 MiB` resident pages).

## Approximate Calibrated Latency Model

All latency values reported by `mxcc-sim` are **approximate** estimates, not cycle-accurate hardware timings. Every CLI printout, JSON object (`approximate: true`), and Chrome Trace file includes an explicit approximate-estimate notice.

The model tracks overlapped per-engine clocks (DMA load, DMA store, MAC, VEC, SFU, scalar/barrier) per core and adds a mode-specific launch/bootstrap term. Default `LatencyCalibration` constants are fitted to MLA100 (`fw 1.2.8`) measurements:

| Parameter | Default Value | Calibration Anchor |
| --- | ---: | --- |
| Warm single-core launch | `46.0 us` | Minimal probes (`46..52 us` warm) |
| Cold single-core launch + `0xFF14` boot | `58.0 us` | Minimal probes (`55..85 us` cold) |
| Warm / cold `Global4` launch | `52.0 us` / `84.0 us` | `p2_18` and `p2_19` (`54..60 us` warm, `87..98 us` cold) |
| Warm / cold `Global8` launch | `56.0 us` / `92.0 us` | Dual-cluster bootstrap + inter-cluster barrier overhead |
| Per-core DDR read rate | `46,000 B/us` | `A.X-3.1-Light` Layer-0 single-core projections (`262..635 us` W4, `372..977 us` W8) |
| Aggregate multi-core DDR read cap | `58,500 B/us` | Full 32-layer `A.X-3.1-Light` NPU time (`66.90..67.44 ms` W4A8+lm8, `117.87..117.94 ms` W8A8) |
| DDR write / on-chip SRAM DMA rate | `28,000 B/us` / `128,000 B/us` | DMA loopback and local IMEM scatter probes |
| `64x64` MAC tile / post-MAC vector | `0.048 us` / `0.12 us` | Tiled GEMM and Conv2D compute vs bandwidth overlap |

## CLI Usage (`mxcc sim`)

```sh
# Execute a compiled .mxq program on AriesVm with raw .bin/.i8 or .npy inputs
mxcc sim model.mxq --inputs x.npy --outputs ./out_dir/ --latency

# Emit machine-readable JSON with cold + warm approximate latency estimates
mxcc sim model.mxq --inputs x.bin --raw-i8 --latency --warm --json

# Export an approximate Chrome Trace / Perfetto JSON timeline
mxcc sim model.mxq --inputs x.npy --trace timeline.json --latency

# Read raw INT8 input from stdin and write raw INT8 bytes to a file
cat input.i8 | mxcc sim model.mxq --inputs - --raw-i8 --raw-output out.i8

# Force ISA VM execution (fails loudly on host-reference-only containers)
mxcc sim model.mxq --inputs x.npy --engine vm --mode auto
```

Supported flags:

- `--inputs <FILE1[,FILE2...]>` (also repeatable; pass `-` for stdin; accepts `.npy` `f32`/`i8`/`u8`, raw `.bin`/`.i8`/`.f32`, with shape/scale inferred from `@IPT`).
- `--outputs <DIR>` writes `<name>.npy` (FP32), `<name>.i8.npy` (INT8), and `<name>.bin` (raw INT8) for each `@OPT` tensor.
- `--latency` prints the approximate calibrated timing breakdown (marked approximate).
- `--warm` runs a second warm re-entry pass (`0xFF40` resident) after cold boot.
- `--json` prints structured JSON on stdout (`outputs`, `ddr_allocated_pages`, `approximate_latency`).
- `--trace <PATH.json>` writes a Chrome Trace / Perfetto JSON timeline (`approximate: true`).
- `--engine auto|vm|plan` selects the ISA VM (`vm`), `@MMA.mxcc_sim` graph evaluator (`plan`), or automatic routing (`auto`).
- `--mode auto|single|global4|global8` selects the cluster execution topology.
- Legacy flags `--input`, `-o/--output`, `--raw-output`, and `--runtime-input` remain supported.

## License

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
