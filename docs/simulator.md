<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# ARIES functional simulator (`crates/mxcc-sim`)

`mxcc-sim` is a standalone Rust functional simulator for Mobilint ARIES (MLA100 / `aries-rb`) `.mxq` v7 and v8 binaries. It executes the 64-bit ARIES instruction stream directly against modeled DDR, per-core SRAM, DMA, MAC, VEC, SFU, and multi-cluster barrier state, with bit-exact comparisons against the MLA100 captures listed below.

## Architecture

| Module | Role |
| --- | --- |
| `crates/mxcc-sim/src/numerics.rs` | Wide `i64` MAC accumulation, `i24` bias addition, Q0.16 multiplier and paired-shift requantization, `W8`/`W4` (`[-8, 7]` wire format)/`W2` `0xFF4C` tile unpacking, 512 B / 640 B `0xFF44` parameter decoding, and inline 4x16 PWL activation LUT evaluation (`fl=0x03`, round-half-up) |
| `crates/mxcc-sim/src/ddr.rs` | Sparse 4 KiB-paged multi-bank DDR model (`4` banks / `16 GiB` default, configurable up to `8` banks / `32 GiB` in the 36-bit physical space `0x8_0000_0000..0xF_FFFF_FFFF`), bank read/write counters, and MXQv7 `@RLC` (`kind=1/2/5/6`) / MXQv8 `@INB` relocation patching |
| `crates/mxcc-sim/src/sram.rs` | Per-core local SRAM (`Act 0A..2B`, `Dummy`, `IMEM`, `Param` 64 KiB, `LUT`, `Weight B0/B1`) and cluster global SRAM (`Global IMEM`, `Scratch`, `Broadcast`, and per-core IMEM write apertures; accesses to the `Cluster L2` window fail) |
| `crates/mxcc-sim/src/dma.rs` | Strict 64-bit DMA decoder and transfer engine for 1D/2D strided DDR <-> SRAM copies (including 4 KiB Single Param SRAM page loads), local-core IMEM loads, `DMA_SYNC`, local/global completion doorbells, and cluster kickoff MMIO |
| `crates/mxcc-sim/src/vm.rs` | `AriesVm` 64-bit instruction-stream executor supporting cold `0xFF14` boot, warm `0xFF40` re-entry, `Single` / `Global4` / `Global8` cooperative scheduling, `0x70` intra-cluster and `0x0410` inter-cluster barriers, and deadlock detection |
| `crates/mxcc-sim/src/latency.rs` | Approximate calibrated latency estimator (`approximate = true`) and Chrome Trace / Perfetto JSON exporter (`--trace`) |
| `crates/mxcc-sim/src/timing/` | Execution capture, hazard checking, cycle replay and offline calibration (`--cycle`, `sim-fit`) |
| `crates/mxcc-sim/src/plan.rs` | Graph-level `@MMA.mxcc_sim` host evaluator for `host-reference-only` containers and `mxcc-emit::sim` callers |
| `crates/mxcc-sim/src/io.rs` | `.npy` (`f32`, `i8`, `u8`), raw `.bin`/`.i8`/`.f32`, and stdin (`-`) tensor I/O driven by `@IPT` / `@OPT` metadata |

## Fail-loud policy

`AriesVm` never guesses or silently skips an unimplemented instruction. Any unknown major opcode, unimplemented sub-opcode or flag combination, malformed descriptor, out-of-range SRAM/DDR address, zero-padding execution, or barrier deadlock returns a structured `SimError` carrying the core name, PC, opcode, and raw 32-bit instruction words:

- `SimError::UnknownOpcode { core, pc, opcode, raw_words }`
- `SimError::UnsupportedSubOp { core, pc, unit, detail, raw_hi, raw_lo }`
- `SimError::MalformedDescriptor { core, pc, message }`
- `SimError::HostReferenceOnly` (raised when `--engine vm` or `AriesVm::load_mxq` receives a `programStatus=host-reference-only` container)
- `SimError::DdrOutOfBounds`, `SimError::InvalidSramAddress`, `SimError::InvalidPc`, `SimError::ZeroPadExecuted`, `SimError::Deadlock`, `SimError::StepLimitExceeded`
- `SimError::ClusterL2Unresponsive` for any access to the cluster L2 window (`0x0900_0000..0x0A00_0000`). The card was given one such access, a 4 KiB `Global4` controller copy from L2 offset 0 to the broadcast scratch, and the dispatch timed out after 500 ms. The same copy from the global scratch had just run clean, and only the source immediate differed. No L2 read or write has completed on the card, so the VM does not model the window as memory.

## Silicon rules and archived replay

`mxcc validate` and the probe validator run the same five MLA100 rules on runnable loader and instruction streams in MXQv7 and MXQv8. The VM checks the rules as it executes. Both also check the [start-up credits and `r54`](isa.md#mac-feed-and-weight-credits), because the VM runs MAC, VEC and SFU words without waiting for dependency credits.

1. A counted loop cannot contain a reachable `FENCE`.
2. A DMA transfer with multiple lines under 64 bytes requires contiguous source and destination strides. DMA controls such as controller kicks have no transfer geometry.
3. `SRAM_08` accepts 1 MiB slot bases and `0x101000` on channels 3 and 0xE.
4. A counted loop cannot contain a reachable unit-0 `DMA_SYNC`.
5. An independent unit-1 weight fill at a MAC and a replayed MAC with `r51 = 0` require an observed descriptor or replay, respectively.

A replay is the MAC's geometry together with the core mode and the weight, input and output widths it ran with. A clean run in one mode or width clears no other. Each entry of `rule5_clean.txt` is `[core mode, weight bits, input bits, output bits, [opcode, M, K, r52, r53, r56, r60, r61]]`. The census reads the mode from the container and the widths from `regs[6]` and `r63`, so every entry has a receipt that names them. An entry with mode `unknown` would clear nothing.

`Global4` has few entries: W8 A8/O8 at `M = 4` and K = 64, and W8 A16/O16 at K = 256, 384, 1,536 and 4,096. Every other `Global4` program with a replayed MAC is refused until it has run with a receipt, and so are `Single` programs at K values that ran only in `Global8`.

The validator traces each FF14 loader to its IMEM load and checks the loaded FF40 at the next PC with the loader's register values. It checks warm entry at word zero separately. The static DMA and SRAM checks follow scalar writes and branches and reject geometry they cannot prove safe. The replay also checks the original MXQ streams and documented call ordering.

The historical A16 numerical fixtures include 28 carriers without a clean rule 5b precedent. The `probe-suite-a16` command checks all 60 carriers before it writes anything. It exports the other 32, leaves the 28 out of the manifest and lists them by name. Any other validation or layout fault refuses the whole export.

#### Archived replay gate

Place the unpacked W1, W3a, W3a2, W3b2, W4, W4b, W4c, W5, W5b, W5b2, W5c, W5d and W6W captures, the architecture captures amac, adma, dma2, mac2, o8k and mac2n, the aries-offload captures off-f3sm, off-cmax, off-e0, off-e8, off-v10, off-v12 and off-v38, and the field captures gs-fsb, gs-b14s, gs-acc, gs-b14x, gs-b14p, gs-pp, gs-pp2, gs-a8s, gs-dw, gs-dwh, gs-gbp and gs-gbt, the start-up captures start3, start8 and start9, and the replay grid captures grid2 and grid2-long, under `$MLA100_CORPUS_DIR/mla100-corpus-<suite>/`. Each needs `stage-<suite>/` with the manifests and probe files, alongside `mla100-corpus-<suite>-work/run*/` with `results.jsonl` and the `outputs/` dumps. If W4c is in a separate corpus, set `MLA100_W4C_CORPUS_DIR` to its parent corpus. To keep the corpus and pack readers out of some directories, set `MLA100_EXCLUDED_DIRS` to a comma-separated list of directory names. Directories with those names below a capture's stage or run directory, or below a directory the census scans, are refused or skipped. Directories above that root and file names never match, and pack files named in `MLA100_RULE5_PACKS` are read as given. It is empty by default.

```sh
(
  : "${MLA100_CORPUS_DIR:?set the unpacked corpus directory}"
  export MLA100_CORPUS_DIR
  cargo test -p mxcc-sim --release --test archived_silicon -- --nocapture
)
```

The gate requires every designated run and checks each recorded ID, round, mode, call list and dump. Only the two recorded cold faults are permitted. It compares 16,263 defined records including the 35 fitted initial-state observations, plus 29 W4c records reported separately. A named check requires the 25 W4 and 13 W4b records whose FF44 tiles exceed the compiler's post-MAC limits (raw bases 70, 78, 126 and 127, lane shifts 49 to 71 before the 6-bit wrap) to replay bit-exact. W1 P2 and the W5-family captures replay in order. W3 power soaks use cold calls. W5b stops after 39 completed canaries and the recorded fault. W5b2 replays 114 canaries and 4,521 measurements. W5c replays 53 canaries and 2,525 measurements. Its five shifted-preload carriers are unverified diagnostics, accounting for five canary and 13 measurement entries outside the capture. W5d adds 134 canaries and 262 ordered triples of seed, pipeline and readback, with 31 calls per entry. All 262 pipeline results match the measured outputs. W6W, reported separately, runs 18 resident-weight probes and four controls once as canaries and then on 64 inputs each, 1,430 entries of 31 calls. A probe's entry on input 0 follows a different program, and its cold call can read weights that program left behind, so the gate skips those 36 cold calls and requires every other call, including all 42,900 warm calls, to match. The architecture captures are also reported separately: the arch-mac, arch-dma and arch-gap DMA, MAC, O8 and 4- and 8-row MAC programs, 891 records of 31 calls replayed one program at a time, of which 864 must match byte for byte and 27 u1 weight-load baselines write no output. The rule 5 census reads them too, which added the four 4- and 8-row replay geometries to `rule5_clean.txt`. The aries-offload captures (SFU F3 exp and reciprocal tables, the VEC column-max chain, two-plane E0 and E8 operations after the seeds that set their state, and the VEC 0x10, 0x12 and 0x38 programs) replay in capture order on one VM per window. Every call is compared, except in the E0 and E8 windows, whose first record is a canary that recurs on its own output from state an earlier program left on the card; it runs but is not compared. The other 183 records are exact. E0 and E8 match only with the split output bias read as an unsigned low byte and a signed high byte. The field captures (2026-12-22) hold the probes of the [MAC input shifts](isa.md#input-shifts), of record bytes that do nothing, and of VEC 0x18 with 4, 8 and 16 taps along a row and 2, 8, 16 and 32 taps down a column, most of them on 16-bit pixels. The last two, gs-gbp in `Single` and gs-gbt in `Global8`, write several MAC chains into one output region with one commit and sum them with VEC 0x18. All 132 records match on every call. The first start-up capture, start8, runs four GEMMs with the start-up, completion, loader and controller words this compiler emits next to the ones it emitted before, 201 calls each, and all nine records match. Two more records hold the start-up that also starts VEC and SFU, once in `Single` and once in `Global8`, 1,001 calls each. Only the start-up is new in them. Both match. The last three hold that start-up together with the completion and loader words this compiler emits and, in the cluster modes, its controller words, once in each of the three core modes, 201 calls each, and they match too. None of the five uses VEC or SFU after the start-up. The two grid captures hold 92 GEMMs from `mxcc probe-suite-char --replay-grid`, with K up to 16,384 in one and to 32,768 in the other. They ran the replays that models use in modes and widths without a receipt, and they match on every call too. See [W5 format](char-suite/w5-format.md) for state handling and the distinction between byte and hash comparisons.

#### Rule 5 pack gate

Set `MLA100_RULE5_PACKS` to the 25 silicon-run pack paths separated by the platform's search-path delimiter. Set `MLA100_RULE5_PACK_INVENTORY` to the reviewed private inventory with one SHA-256 fingerprint of the first MiB of each pack per line. The gate verifies the inventory and runs every subgraph variant that ran on the card, cold and warm, with production rule 5 enforcement. It fails unless 2,341 subgraphs and 3,974 variants each complete both runs.

Thirteen of the packs are model packs. The other twelve are probe packs with a few layers or projections. Six of them were built to give rule 5b silicon precedent for 29 replay geometries it refused before: decode GEMMs at K = 2,048 (W8A8), 2,560, 3,072, 8,192, 9,728 and 14,336, a W8A8 `M = 64` GEMM at K = 2,048, the Gemma 4 vision gate and down projections (K = 768 and 3,072), and three `M = 128` vision prefill geometries at K = 768 (the gate and query projections of the first vision layer). Each of those geometries ran on the card in its production decode or prefill path, cold and warm, with exact CpuSim parity, before it entered the clean set. The probe packs' other prefill variants carry only replays that other entries clear. Three more ran W4 weights with code −8 at K = 2,048 and 6,144, and W6 planes (W4 and W2 passes in one accumulation) at K = 4,096, 12,288 and 16,384, at 64 rows and at one row, with exact parity. The tenth holds six SmolVLA projections at W8 A16 O16: K = 64, 768 and 1,024 in `Global8` and K = 384 in `Global4`, at one row and in batches of 64 or 128 rows. All 24 records from the card were exact, cold and warm. The last two packs ran on the card in part, and the census and the gate read only the variants that ran: seven one-row projections of Qwen3.8-27B with W2, W4 and W6 weights at K = 5,120, 10,240, 17,408 and 34,816, and six more SmolVLA projections, among them a `Single` one at K = 768 and 64 rows.

```sh
(
  : "${MLA100_RULE5_PACKS:?set the reviewed pack list}"
  : "${MLA100_RULE5_PACK_INVENTORY:?set the reviewed pack inventory}"
  export MLA100_RULE5_PACKS MLA100_RULE5_PACK_INVENTORY
  cargo test -p mxcc-sim --release --test rule5_packs -- --nocapture
)
```

Workspace tests print a skip message when the corresponding inputs are unset. Empty or partially configured inputs fail. The `--ignored` entry points require their inputs even when the environment is empty.

The census checks the replay manifests and results plus the W3c and W3c3 prefixes through their recorded cold faults. If these two captures are in a supplemental archive, set `MLA100_RULE5_EXTRA_CORPUS_DIR` to its parent. Regeneration requires the same pack list and inventory. It refuses to drop any pair or geometry from the compiled data or an existing output file and lists the missing keys.

```sh
cargo run -p mxcc-sim --release --example rule5_census -- --write-clean "$RULE5_OUTPUT"
```

### W4b numerical model

For A16 GEMM, add each 64-input dot to the running sum and clamp to signed i30. Carry the sum across passes. Within each pass of `n` tiles, move zero-based slot `floor((n-1)/2)` to the front, or to the end when the pass writes the output. Keep the other slots in order. The two odd passes of `N11_w8a16o16_w4b_m4_kt64_block{0,1}_n1` distinguish these directions. Shorter moves still fit the captures.

For FF44, select the gain by the sign after adding the i24 bias. Let `P` be the signed product and `d` be 7 for O8 or 15 for O16. The shift count is `e = max(0, (byte[496] & 63) + nibble - d) & 63`. Keep `P` at zero shift and round half up through shift 48. For shifts 49 to 63 the result is −1 when `P` is negative and bit `e-17` of `P` is clear, otherwise zero. The W4b N9 programs test products on both sides of −2³⁷, −2³⁸ and −2³⁹.

The VM evaluates every FF44 tile this way. The compiler keeps the hardware limits (base at most 63, lane shift at most 48) for O8 and O16 tiles; `mxcc validate` and the cached evaluator refuse O16 tiles outside them. The W4 and W4b N9 probes exceed them on purpose: `probe-suite-char` compiles those tiles with a zero base, writes the recorded base bytes back, and accepts the O16 limit findings during validation for N9 probes only.

`mxcc probe-suite-char --w4c --out <directory>` generates nine probes that distinguish the remaining distance models. The manifest lists the model first (`.exp.bin`), then alternatives in `.alt1.bin`, `.alt2.bin` order. The 64-tile N11 case distinguishes all candidates. `limit2` through `limit7` cap the move at that many slots. `reset_after_two` leaves the first two reset slots in place. `interior_exchange` moves the middle slot just one place earlier on passes with both incoming and outgoing carry.

## Accuracy and coverage table

Silicon parity comparisons below are against recorded MLA100 (`fw 1.2.8`) hardware probe outputs (`crates/mxcc-sim/tests/golden_silicon.rs`). Opcodes use `hi[31:24]` numbering matching [isa.md](isa.md).

| Feature / Opcode | Encoding (`hi[31:24]`) | Simulator Status | MLA100 Silicon Parity |
| --- | --- | --- | --- |
| `DYN_DEP_00` / `DYN_DEP_02` | `0x00`, `0x02` | Supported (dynamic scoreboard decode) | `max_err = 0` (`p2_06`, 128/128 exact) |
| `DEP_FIRST` / `DEP_MID` / `DEP_LAST` / `SRAM_08` | `0x04`, `0x05`, `0x06`, `0x08` | Supported (including `9, a, d, e` region ordering) | `max_err = 0` (all probes) |
| `DMA_2D` / `DMA_SYNC` / doorbells | `0x0C` | Supported (DDR, local SRAM, 4 KiB Param pages, bcast, IMEM load, cluster kickoff); cluster L2 refused | `max_err = 0` (`01a..01d`, `p2_18`, `p2_19`) |
| `MAC_EXEC` Linear / GEMM `W8xA8` | `0x10..0x13`, `regs[6] bits[15:14]=00` | Supported (`i64` accum, `i24` bias, Q0.16 + shift) | `max_err = 0` (`02a..03`, `05`, `08`, 7/7 Layer-0 W8) |
| `MAC_EXEC` Linear / GEMM `W4xA8` | `0x10..0x13`, `regs[6] bits[15:14]=01` (`0x4000`) | Supported (`OC_pair_B32` `(2c, 2c+1)`, `[-8, 7]` wire format) | `max_err = 0` (`04`, `06`, `07`, `09..11`, 7/7 Layer-0 W4, `p2_19`) |
| `MAC_EXEC` Linear / GEMM `W2xA8` | `0x10..0x13`, `regs[6] bits[15:14]=10` (`0x8000`) | Supported (`{-2,-1,0,+1}` LSB->MSB, `<< 12` byte offset) | `max_err = 0` (`p2_03b`, `p2_03f`, `p2_03g`, 128/128 exact) |
| `MAC_EXEC` fused ReLU | `0x10..0x13`, `fl=0x01` | Supported (`max(0, x)`) | `max_err = 0` (`p2_01`, 64/64 exact) |
| `MAC_EXEC` inline 640 B PWL LUT | `0x10..0x13`, `fl=0x03`, `byte[496]\|0x80` | Supported (4x16 bins, round-half-up) | `max_err = 0` (`p2_02`, 64/64 exact) |
| `MAC_EXEC` 2D Conv2D `3x3` `s=1, p=1` | `0x10..0x13`, `regs[7]=0x01010101`, `regs[8]=0x02020000` | Supported (`W8`/`W4`/`W2`, multi-pass K-accum) | `max_err = 0` (`p2_04`, 1024/1024 exact) |
| `MAC_EXEC` `regs[6]=0xC000/0xE000` and `fl=0x08` upsample | `0x10..0x13` selected descriptors | Resident signed bytes and two-bit aliases, horizontal expansion | W1 P2, W5W and W5b2 weight tags |
| `VEC_EXEC` 1x1 copy, vertical MaxPool, 2D strided copy | `0x14..0x17`, `fl=0x00` | Supported (including kernel-bounds guard) | `max_err = 0` (`p2_08a` 64/64, `p2_08b` 256/256, `p2_12` 256/256 active) |
| `VEC_EXEC` 3x3 DWConv and AvgPool (`0xFF48`) | `0x14..0x17`, `fl=0x18` | Supported (17-line DWConv and 12-line AvgPool headers; 16-bit pixels with bit 13 of the record word: one 1 x 8 window with O8 output, or one KH x 1 window at a 64-line row step with 8 taps and O8 or 2, 8, 16 or 32 taps and O16) | `max_err = 0` (`p2_09` 256/256, `p2_10` 64/64, gs-dw 9/9, gs-dwh 8/8, gs-gbp 5/5) |
| `MAC_EXEC` [input shifts](isa.md#input-shifts) | `regs[0]` bit 14, `regs[9]` bits 15:11 | Supported in the measured forms, others refused | gs-b14s, gs-acc, gs-b14x, gs-b14p, gs-pp, gs-pp2, gs-a8s |
| `VEC_EXEC` `fl=0x30` | `0x14..0x17` | Two observed P2-11 output values and a constrained P2-15 zero response. Unresolved intermediate reads fail loudly. | W1 P2 and W5 through W5d |
| `SFU_EXEC` ActSRAM zero-fill and start-up fill | `0x18..0x1B`, `fl=0x12`, `fl=0x10` | Supported | `max_err = 0` (`p2_13`, 64/64 exact) |
| `SFU_EXEC` add, multiply and PWL (`0x08/48/68/e0/e8/f3`) | `0x18..0x1B` selected flags | Selected 64-lane geometries. Active E8 products other than the five measured W5d (shift, Mx, My) tuples require `--experimental-e8`. | W1 P2 and [W5 through W5d](char-suite/w5-format.md) |
| `MOVI` / `MOVI_PAIR` / `MOV_PAIR` / `MOV_REG` | `0x20`, `0x24`, `0x2C`, `0x2E` | Supported (`r0=0`, `r1=1` hardware constants) | `max_err = 0` (all probes) |
| Scalar ALU (`ALU_IMM`, `ALU_REG`) | `0x48`, `0x49`, `0x4C`, `0x4D` | Supported (`add`, `sub`, `mul`, `and`, `shl`, `shr`) | `max_err = 0` (`p2_07`, 64/64 exact) |
| `BRANCH` / `NOP_STALL` / `BEQ` / `BLT` / `FENCE` | `0x68`, `0x6A`, `0x6B`, `0x6C` | Supported (cold `0xFF14` + warm `0xFF40` re-entry) | `max_err = 0` (`07..11`, `p2_06`, all probes) |
| Multi-cluster barriers (`Global4` / `Global8`) | `0x70` (`0x03c8`/`0x03d0`/`0x0820`/`0x1800`/`0x0410`) | Supported (cooperative scheduler + deadlock detection) | `max_err = 0` (`p2_18` 256/256, `p2_19` 256/256, `p2_20` 512/512) |
| `CTRL_77` scalar control op | `0x77` (`hi = 0x7700_0000 \| (reg & 0x3F)`) | Supported (reserved-bit check fails loudly) | `max_err = 0` (`p2_07`, all Single probes post-init `r45=0` / `r44=1`) |
| `HALT` | `0x7C` | Supported | `max_err = 0` (all probes) |
| Any other major opcode | all other `0x00..0x7F` | Fails loudly (`UnknownOpcode`) | Enforced by unit and regression tests |

Coverage summary across automated suites (`cargo test --workspace`):

- 17/17 silicon micro-probes (`00_pure_halt` through `11_gemm_4096x10880_w4_ax31`): pass strict Single MXQv7 compliance validation (`@RLC` `kind=1/2` 4 KiB-aligned + `kind=5/6`, 4 KiB Param SRAM pages with `r54=0x0060_0040`, `SRAM_08` `9, a, d, e` order, adjacent post-init `CTRL_77 r45=0/r44=1` + `MOVI r5, 0`) and run `max_err = 0` on default and multi-bank `@RLC`-relocated DDR bases (cold boot and warm re-entry).
- 14/14 full-shape Layer-0 `skt/A.X-3.1-Light` projections (`q/k/v/o` `4096x4096`, `gate/up` `4096x10880`, `down` `10880x4096`, W4A8 and W8A8): `max_err = 0` against packed reference.
- 15/15 synthetic 2-layer Llama `.mxqpack` subgraphs (`compile_llama_to_mxqpack`): `max_err = 0` between `AriesVm` and `simulate_mxq`.
- 19/19 passing `P2`, `Global4`, and `Global8` probes (`p2_01..p2_04`, `p2_06..p2_10`, `p2_12`, `p2_13`, `p2_18..p2_20`): `max_err = 0` against recorded MLA100 silicon outputs.
- Multi-bank DDR relocation (`4` banks / `16 GiB` sparse address space), MXQv7 `@RLC` and MXQv8 `@INB`, and 4-subgraph sequential chains: `max_err = 0` with low host RAM footprint (`< 2 MiB` resident pages).

## Approximate calibrated latency model

All latency values reported by `mxcc-sim` are approximate estimates, not cycle-accurate hardware timings. Every CLI printout, JSON object (`approximate: true`), and Chrome Trace file includes an explicit approximate-estimate notice.

The model tracks overlapped per-engine clocks (DMA load, DMA store, MAC, VEC, SFU, scalar/barrier) per core and adds a mode-specific launch term. Default `LatencyCalibration` constants are fitted to MLA100 (`fw 1.2.8`) measurements:

| Parameter | Default Value | Calibration Anchor |
| --- | ---: | --- |
| Warm single-core launch | `46.0 us` | Minimal probes (`46..52 us` warm) |
| Cold single-core launch + `0xFF14` boot | `58.0 us` | Minimal probes (`55..85 us` cold) |
| Warm / cold `Global4` launch | `52.0 us` / `84.0 us` | `p2_18` and `p2_19` (`54..60 us` warm, `87..98 us` cold) |
| Warm / cold `Global8` launch | `67.0 us` / `120.0 us` | `p2_20` (`72 us` warm, `127 us` cold) |
| Per-core DDR read rate | `46,000 B/us` | `A.X-3.1-Light` Layer-0 single-core projections (`262..635 us` W4, `372..977 us` W8) |
| Aggregate multi-core DDR read cap | `58,500 B/us` | Full 32-layer `A.X-3.1-Light` NPU time (`66.90..67.44 ms` W4A8+lm8, `117.87..117.94 ms` W8A8) |
| DDR write / on-chip SRAM DMA rate | `28,000 B/us` / `128,000 B/us` | DMA loopback and local IMEM scatter probes |
| `64x64` MAC tile / post-MAC vector | `0.048 us` / `0.12 us` | Tiled GEMM and Conv2D compute vs bandwidth overlap |

## CLI usage (`mxcc sim`)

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
- `--cycle <CAL.json>` captures and replays native execution using a cycle calibration; `--cycle-trace <PATH.json>` exports its timeline. W5 SFU/VEC and P2 upsample operations have no fitted affine timing costs yet and return an error with those calibrations. `mxcc sim-fit` fits the archived timing corpus.
- `--experimental-e8` permits extrapolated E8 products outside the [W5d measurements](char-suite/w5-format.md#e0-and-e8). The CLI labels affected outputs and sets `extrapolated_e8` in JSON if either the cold or warm dispatch used extrapolation.
- `--engine auto|vm|plan` selects the ISA VM (`vm`), `@MMA.mxcc_sim` graph evaluator (`plan`), or automatic routing (`auto`).
- `--mode auto|single|global4|global8` selects the cluster execution topology.
- Legacy flags `--input`, `-o/--output`, `--raw-output`, and `--runtime-input` remain supported.

### Replay with the fitted cycle calibration

Pass the fitted platform explicitly. The default device-only platform applies to the seed calibration. The fitted calibration records the identity used for the archived fit.

```sh
fit=crates/mxcc-sim/src/timing/calibration/mla100_fw128_fit.json
jq -e '.platform' "$fit" > "$PLATFORM_JSON"
mxcc sim "$MODEL_MXQ" --inputs "$INPUT" --cycle "$fit" --cycle-platform "$PLATFORM_JSON"
```

Silicon dispatch traces of three LLM packs (Qwen3-1.7B, Gemma-4-E2B-it and Gemma-4-12B-it) give the time from submit to completion for 50 program and batch-size pairs and 3.45 M timed dispatches. The table scores the replayed HALT plus a per-dispatch host term. Each pack is held out in turn. Only the host term is fitted on the other two packs for this table. The calibration has not changed since this page reported median errors of 16 to 20 % in five of the six pack and phase pairs. Those figures scored the HALT on the completion lattice plus the calibration's `host.*.submit_residual_ns` (3.59 µs for `Global8`). The lower medians below, 1.7 to 17.3 %, come from scoring with the fitted host term instead. Signed error is (predicted − measured) / measured, so a positive value means the model is slower than the silicon. In the table, the right-hand column uses the chip DDR read cap lowered to the W1 value discussed below.

| Pack (held out) | Phase | HALT + host term: median / p90 abs error | Signed p10 to p90 | HALT + host term at 54.4 B/cycle: median / p90 abs error |
| --- | --- | ---: | --- | ---: |
| Qwen3-1.7B | decode | 7.8 / 14.0 % | −14.0 to +6.7 % | 2.5 / 6.0 % |
| Qwen3-1.7B | prefill, `M = 64` batches | 10.8 / 14.5 % | −14.5 to +0.4 % | 2.2 / 6.2 % |
| Gemma-4-E2B-it | decode | 15.6 / 64.0 % | −13.4 to +64.0 % | 4.2 / 11.0 % |
| Gemma-4-E2B-it | prefill, `M = 64` batches | 11.9 / 36.5 % | −13.0 to +36.5 % | 3.1 / 11.4 % |
| Gemma-4-12B-it | decode | 17.3 / 18.5 % | −18.5 to −10.7 % | 5.2 / 5.8 % |
| Gemma-4-12B-it | prefill, `M = 128` batches | 1.7 / 5.5 % | −5.5 to −0.2 % | 11.4 / 13.4 % |

No device-only error is reported. The traces have no device-side timestamps, so device time cannot be measured on its own, and subtracting the fitted host term from the measured time would score the device against a residual of the same fit.

The host term is a fitted per-dispatch residual. It is not part of the device prediction, is not stored in the calibration and is separate from `host.*.submit_residual_ns`. It absorbs both the runtime's submit cost and part of the model's DDR under-prediction. Fitted on all three packs with this calibration, it is 37.76 µs for `Global8`. For comparison, a non-blocking `Global8` submit takes about 13.5 µs to return in the same traces (the median time from submit to the call's return on dispatches submitted without waiting: 13.5 µs for Qwen3-1.7B, 13.4 µs for Gemma-4-E2B-it and 14.1 µs for Gemma-4-12B-it; 7.6 µs for `Global4`), and the measured times sit about 19 to 24 µs above the replayed HALT when the cap is set to 52 B/cycle. At 54.4 B/cycle the replay misses less DDR time, so the term falls to 25.72 µs. The `Global4` term is 22.96 µs, or 22.01 µs at 54.4 B/cycle. Both `Global4` programs are in Gemma-4-E2B-it, so the `Global4` term rests on that pack alone. When Gemma-4-E2B-it is held out, its `Global4` dispatches use the `Global8` term fitted on the other two packs plus 0.06 µs, the `Global4` − `Global8` difference of the microbenchmark submit residuals. Every row in the table is therefore held out.

Most of the Gemma-4-E2B-it tail comes from that borrowed `Global4` term. Its `Global4` gate dispatches, about a sixth of its decode dispatches, take 31 µs on silicon, 23 µs of it beyond the replayed HALT, but are scored with 43.55 µs of host time, so they come out about 66 % slow. Scored with the `Global4` term fitted on all three packs instead (22.96 µs, which uses this pack and so is not a held-out figure), the decode p90 falls from 64.0 % to 38.8 % and the prefill p90 from 36.5 % to 23.5 %. Most of what remains is the small `Global8` projection that follows each gate, 37 µs on silicon and about 40 % slow: the 43.49 µs `Global8` term, which also absorbs DDR under-prediction on large dispatches, is too large for it.

The replay reads DDR faster than the silicon. The chip DDR read cap (`ddr.chip.read` and `ddr.chip.combined`) is an assumed 64 B/cycle in the default file; `mla100_fw128_arch.json` has the [measured value](#line-window-and-stream-terms). On LLM decode, the LM head dispatches stream 156 to 202 MB each at 62 to 64 GB per second, about 50 B/cycle at 1250 MHz, for any host offset from 0 to 38 µs. The W1 bandwidth probe `g2_18b` moves 64 MiB with a `Global8` DMA across four DDR banks in a 1063 µs warm driver window, 50.5 B/cycle wall-clock. It replays in 895 µs at 64 B/cycle (−15.8 %), in 1043 µs at 54.4 B/cycle (−1.9 %) and in 1109 µs at 51 B/cycle (+4.3 %); at 51 B/cycle the replayed device time is longer than the whole measured window, host time included.

The cap stays at 64 B/cycle. The W1 value is the cap at which `g2_18b` leaves the same time beyond its replayed HALT as the median of the other nine W1 `Global8` warm cases at that cap: 54.4 B/cycle, with 20.0 µs beyond HALT. A fixed 15 µs target gives 54.1 B/cycle, a fixed 20 µs target 54.4, and the median of the eight cases `g2_13` to `g2_16d` 54.5. At 54.4 B/cycle every decode and `M = 64` row above improves, but on the archive with the W3c4 ladders the median validation C-series slope score rises from 9.69 % at 64 B/cycle to 12.64 % at 54.4 and 14.15 % at 51, with the p90 at 37.26 % throughout. A cap change was accepted only if that score did not get worse, so it was not made. At 54.4 B/cycle the validation submit/wait p90 stays at 69.05 % warm and 53.89 % cold, and the W1 host path medians still pass.

Lowering the cap would also hurt `M = 128` prefill. The median error is 1.7 % at 64 B/cycle but the replay over-predicts by 11.4 % at 54.4 B/cycle and 17.2 % at 51. On two Gemma-4-12B-it `M = 128` programs that differ mainly in chunk count (16 and 60 per core), silicon takes 158.2 µs per chunk, against 159.1 µs in the replay at 64 B/cycle and 181.1 µs at 54.4. The intercept inferred from pairs that share an input and differ in weight size is about 15 µs higher for a 196 KB `M = 64` input and about 111 µs higher for a 983 KB `M = 128` input than for a 3 to 4 KB decode input. In the replay the same estimate is 23 to 30 µs higher at `M = 64` and 22 to 29 µs lower at `M = 128` across the caps above. The 12B pair already reads the input once per output chunk. Other 12B programs with the same output size show little extra delay as input size grows after accounting for DDR traffic. The cause of the intercept remains open.

These findings carry post-hoc choices. Changing only the cap was considered after a fit that also moved the activation and weight DMA latencies was seen to break the C-series slope scores, the list of candidate parameters was informed by all three LLM packs, and the W1 rule was set after 51 B/cycle was seen to overshoot `g2_18b`. Taking the cap from W1 rather than from the LLM traces reduces that dependence but does not remove it.

`mxcc sim-fit --corpus DIR --split SPLIT.json` refuses an archive whose manifests differ from the frozen split. The calibration in the repository was fitted on `mla100_fw128_split.json`. An archive that also holds the W3c4 loop-count ladders needs `mla100_fw128_split_w3c4.json`, which adds their two manifest digests and leaves every shape's fold unchanged. W3c4 records join their shapes' folds. Every W3c4 program except the C5 8 × 8 copy has a training shape; that one is a validation shape and has no prediction yet, so the validation C-series slope score stays at 9.69 % median and 37.26 % p90. Like W3c and W3c3, W3c4 is scored per window and kept out of the pooled train and validation rows. Its training records still enter the host submit residual, which moves the `Single` residual from 3.39 to 3.47 µs and the validation submit/wait p90 from 68.51 to 69.05 % warm and from 53.39 to 53.89 % cold.

### Arch-probe MAC terms (opt-in)

`crates/mxcc-sim/src/timing/calibration/mla100_fw128_arch.json` is `mla100_fw128_fit.json` with 19 MAC and MAC output terms refitted to the arch-mac programs (`mxcc probe-suite-char --arch-mac`), plus the arch-gap terms described below. Only those terms and `fit_rev` differ, so pass the file's own `platform` to `--cycle-platform`. `mla100_fw128_fit.json` stays the default.

The card ran the 21 arch-mac programs (seven C3 shapes at W8, W4 and W2) at 1, 4, 16 and 64 iterations under firmware 1.2.8 and the stock open driver, 30 warm calls per program and round, with every output exact. The warm driver windows show three things:

- Each K tile after the first in a MAC pass costs its weight bytes at 64 B/cycle plus about 11 cycles, so about 75 cycles at W8, 43 at W4 and 27 at W2. A pass with one K tile costs the same at every width.
- With 16 A8 rows, W2 runs as slowly as W4 (0.81 against 0.82 µs per iteration). The affine MAC cost cannot express that limit, so this shape was left out of the fit. The arch-gap floor below now covers it.
- A program that runs past the second completion level (about 21 µs) finishes 13.06 µs (12.17 to 13.96) after its replayed HALT, not at the next level of the 10.4 µs lattice in `completion.*`. That lattice was fitted under an earlier open driver, and the default calibration keeps it. The arch-gap section below gives this file completion terms for the stock driver.

| Term | Value | 95 % interval |
| --- | ---: | --- |
| `mac.L.kt.W*.A8.O16` | weight bytes per tile / 64 + 10.82 cycles | 8.18 to 13.46 for the constant |
| `mac.L.kt.W*.A16.O16` | weight bytes per tile / 64 + 30.82 cycles, set later (see "Line window and stream terms") | none |
| Pass with one K tile (`mac.L.m0` + `mac.L.kt`), A8 | 155.92 cycles | 139.36 to 172.48 |
| The same, A16 | 130.92 cycles, set later | none |
| `mac.L.row.W*.A16.O16` | 2.21 cycles/row | 1.00 to 3.41 |
| `out.L.out_row.O16` | 3.96 cycles/row | 3.60 to 4.33 |
| `mac.L.row.W*.A8.O16` | 0, held (1.5 since the arch-gap fit below) | none |

The fit replays each program in the exploratory hazard mode and minimizes the squared relative error of eight A8 per-iteration slopes, the same shapes' 16-iteration windows at half weight, and the nine A16 64-iteration windows, whose shorter runs end on the lattice. Its five free values are the four in the table and the completion offset. The intervals come from the Gauss-Newton covariance. `cargo test -p mxcc-sim --test arch_timing` replays the programs from the generator: the nine A8 slope errors go from −60 to +78 % with the default calibration to −0.8 to +4.5 % with this file, and the A16 windows land within −5.9 to +4.4 % with the later A16 tile cost.

The arch-dma programs ran in the same session. Where a u0 load lands relative to the u5 store of the same iteration (another window, the window 3 MiB from the store's, or the store's own window) moved the 64-iteration window by at most 1 µs at 64 to 2,048 B lines. The replay shows no difference either, and `arch_timing` checks it. From 256 B to 1 KiB lines the load and store loop grows from 28 to 40.5 µs at 64 iterations, while a load alone grows by 1.75 µs and a store alone by 2 µs, so lines of 1 KiB and more no longer overlap. The arch-gap windows place the change between 256 and 384 B.

#### Arch-gap terms

`mxcc probe-suite-char --arch-gap dma|mac|o8` generates the follow-up programs for these gaps. `dma` runs the same load and store loop at 384, 512, 640 and 768 B lines, up to 256 iterations, with single-unit u0 and u5 loops at the same sizes. `mac` runs resident loops at 32 and 64 A8 rows with 2, 12 and 16 K tiles per pass at W8, W4 and W2, to show how the activation-side limit grows with rows. `o8` runs one O8 shape with 16 K tiles per pass (64 rows, K = 2048), whose O16 twin is in `mac`. The replayed passes of the new MAC programs write r52 = 0, the value the non-releasing MACs of model packs carry, so each replay geometry is already in `rule5_clean.txt`. Each suite starts with arch-mac or arch-dma programs as byte-identical anchors. `cargo run --release -p mxcc-sim --example arch_gap_predict -- dma|mac|o8` prints the warm HALT of every program under both calibrations, the driver window that implies and the per-iteration slope. `ArchGap::MacNew` in `mxcc-target` builds the same loops at 4 and 8 rows with 2 and 8 K tiles per pass. Its four replay geometries are in `rule5_clean.txt` since these programs ran clean on the card; it stays a library generator.

The card ran the four suites under firmware 1.2.8 and the stock open driver, 30 warm calls per program and round (two rounds in the main phase), with every output exact. Four findings are in `mla100_fw128_arch.json`:

- Each K tile after the first costs at least a floor that grows with the number of A8 rows, whatever the weight width. Slope differences between tile counts put it at about 32, 35, 56 to 60 and 89 to 91 cycles at 4, 8, 32 and 64 rows, which a line of 27.18 + 0.982 cycles per row fits. That is close to one 64 B activation line per row per cycle plus a constant. So W2 runs as slowly as W4 from 16 rows up, and at 64 rows all three widths take the same time. The replay charges each tile after the first in a pass max(`kt`, `floor` + `floor_row` × rows), with rows capped at the measured 64. Both terms are optional and only this file has them.
- O8 output runs at the O16 tile time. At 64 rows and 16 K tiles per pass the O8 loop takes 2.60, 2.58 and 2.60 µs per iteration at W8, W4 and W2, against 2.79, 2.77 and 2.79 µs for its O16 twin. Both calibrations predicted 1.14 µs. The O8 tile terms now equal the O16 weight side, the one-tile O8 pass keeps its earlier fixed cost, and its per-row term is zero as for O16.
- An O16 MAC pass costs about 1.5 cycles per A8 row on top of the arch-mac terms, which held that term at zero. Over 19 loops at 16 to 64 rows whose replay the MAC passes bound, the card exceeds the replay without it by 1.47 cycles per row and pass on average. The O8 twin at 64 rows does not pay it: it runs 0.19 µs per iteration faster than its O16 twin, close to 1.5 cycles × 64 rows × 2 passes. Without this term the replay also hides two-tile MAC passes under the previous iteration's output store and came out 12 to 18 % fast at 32 and 64 rows.
- A u0 load and a u5 store stop overlapping between 256 and 384 B lines. From 384 to 768 B the loop costs 0.370 to 0.409 µs per iteration between 64 and 256 iterations, 84 to 87 % of a load alone plus a store alone. With `dma.pair.serial_line` at 256, a u0 and a u5 transfer on the same core whose lines both exceed 256 B run one after the other. Shorter lines still overlap, and no other unit pair changes.

| Term | Value | 95 % interval |
| --- | ---: | --- |
| `mac.L.floor.A8` | 27.18 cycles per tile | 23.76 to 30.60 |
| `mac.L.floor_row.A8` | 0.982 cycles per row and tile | 0.906 to 1.057 |
| `mac.L.row.W*.A8.O16` | 1.5 cycles per row and pass | 1.36 to 1.58 |
| `mac.L.kt.W*.A8.O8` | the O16 value | assumed |
| `mac.L.row.W*.A8.O8` | 0 | assumed |
| `dma.pair.serial_line` | 256 B | 256 to 384 B |

The floor line is a least-squares fit to the per-tile costs where the weight side no longer decides (W2 and W4 at 32 rows, all widths at 64, W2 at 4 and 8), with intervals from its standard errors. `arch_timing` checks the arch-gap programs too. The 21 MAC and O8 slopes that the MAC passes bound, six of them at 4 and 8 rows, land within −0.9 to +3.4 %, against −65 to −25 % with the default calibration. The two-tile loops at 32 and 64 rows land within −5.1 to −2.0 %, and with their 64-iteration windows the 4 and 8 row loops within −0.7 to +3.4 %. Over all 54 MAC programs the median error was 1.2 % and the p90 4.3 % when these terms were fitted. The 384 to 768 B load and store loop came out 4.3 to 9.3 % slow, where the default is 42 to 45 % fast; the terms in the next section bring it to −4.7 to +0.2 %.

The file also carries completion terms for the stock open driver, fitted on the warm driver windows of all 348 arch-mac, arch-dma and arch-gap programs against their HALT replayed with this file. Up to 3.75 µs of HALT a program completes at 11 µs (116 programs), past that at 22 µs (55 programs), and once HALT plus 13.86 µs is later, at that time (175 programs with at least 8 µs of HALT; 95 % interval of the median 13.73 to 14.27 µs). The optional `completion.tail_ns` expresses this: with it, the lattice stops after its second level and `driver_completion_ns` becomes the later of that level and HALT plus the tail. Over the 348 programs the median error is 2.6 % and the p90 10.0 %, against 6.6 % and 78.3 % with the earlier lattice, whose 1.93 µs threshold puts programs of 2 to 3.75 µs on the 21.4 µs level. The largest errors are programs near the threshold that complete at 12 to 13 µs. `arch_timing` uses these terms for its windows.

| Term | Value | Basis |
| --- | ---: | --- |
| `completion.phase_ns` | 11,000 ns | first-level windows, 1 µs timer |
| `completion.period_ns` | 11,000 ns | second level at 22 µs |
| `completion.threshold_ns` | 3,750 ns | 4 of 152 programs under 6 µs of HALT on the other side |
| `completion.tail_ns` | 13,860 ns | 13,730 to 14,270 ns |

Before the line-window terms below, single u0 loads at 384 to 768 B came out 14 % fast in this file.

Scored with `sim-fit` on the archive with the W3c4 ladders, the arch-gap terms alone leave the C-series slope scores at the default's 9.69 % median and 37.26 % p90 in validation (7.77 and 18.58 % in training), because no C-series slope group is limited by multi-tile A8 MACs or by a wide u0 and u5 pair. Whole-program errors improve a little: the validation warm submit/wait error goes from 10.11 / 69.05 % to 9.80 / 66.77 % (median / p90) and the training warm driver median from 4.42 to 2.73 %. On the held-out LLM table above the file moves each median by at most 0.1 points and each p90 by at most 1.0 point (Gemma-4-E2B-it decode, 64.0 to 65.0 %), because those dispatches wait on DDR. That is not the improvement on held-out decode and `M = 64` required to replace the default.

#### Line window and stream terms

The C4 loops of the W3a2 capture time one transfer of 1 to 64 lines at 64 B to 4 KiB per line. A cost per line plus a rate misses them by 10 % rms and up to 25 %: four 64 B lines take only 17 cycles longer than one, but 64 lines take 30 cycles each. A limit on lines in flight fits both. Up to eight lines fly at once, each keeps its slot for its flight time, and lines share the bus. That leaves 1.2 % rms and 3.2 % at most over 31 load slopes, and the same for the store. Limits of 6, 7 and 10 lines leave 3 to 5 %; nine cannot be told from eight with these line counts.

| Term | u0 and u1 loads | u5 store |
| --- | ---: | ---: |
| `window` | 8 lines | 8 lines |
| `flight` | 246.68 cycles | 202.15 cycles |
| `flight_head`, first 256 B of a line | 4.44 B/cycle | 10.53 B/cycle |
| `flight_body`, rest of the line | 42.69 B/cycle | 26.04 B/cycle |
| `gap`, least spacing of lines | 8.07 cycles | 8.32 cycles |
| `rate`, bus share of one core | 50.65 B/cycle | 25.28 B/cycle |

The result is the shortest time a transfer can take. When cores share the DDR, lines wait for the bus while others fly, so the replay hides the flight time and a transfer takes its share of the bus. The five new terms are optional and come together; only `mla100_fw128_arch.json` has them.

The chip read cap in this file is now measured. A `Global8` DMA over four banks at 1, 2, 4 and 8 passes of 16 MiB takes 262.83 µs per pass (95 % 262.38 to 263.28), or 51.06 B/cycle. It was an assumed 64 B/cycle.

`dma.pair.overlap` goes with these. It starts the later of a serialized u0 and u5 pair 52 cycles into the earlier one's flight and keeps the pair in program order.

Local SRAM belongs to one core, so this file gives a cluster four times and the chip eight times the 256 B/cycle assumed for a core. The default file has 256 B/cycle for all cores together, and then eight cores that run 16-bit MAC passes at 64 or 128 rows wait for each other.

A K tile costs 20 cycles more on A16 input than on A8, and a MAC pass 45 fewer. The earlier fit shared one tile cost between the two, and only the A8 loops pinned it down. The two values were picked by hand from a small scan against the `Single` projections in the table below (500 warm calls each). Several points score about the same, and that row is a fit and not a check. The pack dispatches were not used and improve slightly. The A16 MAC loops stay within 6 %, and `Global8` programs hardly move because DDR limits them.

`Single` programs that reload an activation slot have no ordering proof that the strict hazard check accepts. The file therefore replays in the exploratory mode, which orders them itself and reports the added cycles. The `Global4` and `Global8` programs below pass the strict check too.

| Compared with the card | Before | With these terms |
| --- | ---: | ---: |
| C4 loop slopes, 64 of them, median error | 9.0 % | 1.1 % |
| Load and store pair, 384 to 768 B, worst slope | +9.3 % | −4.7 % |
| 64 MiB `Global8` stream, window 1,064 µs | 909 µs | 1,067 µs |
| One-row dispatches of Llama-3.2-1B, Qwen3-4B and Llama-3.1-8B packs, median / worst | 17.1 / 19.9 % | 1.3 / 2.4 % |
| `M = 64` dispatches of the last two, median / worst | 15.7 / 21.5 % | 3.2 / 3.7 % |
| Gemma-4-12B-it `M = 128`, four projections, median / worst | 3.0 / 4.4 % | 2.4 / 4.9 % |
| `Single` projections of Qwen3-1.7B and Qwen3-4B, 14 of them, W8 and W4, median / worst | 12.6 / 30.5 % | 2.5 / 25.0 % |

The dispatch rows compare the cold HALT plus 24.1 µs of host time with the median time from submit to completion in one traced run per pack. The 24.1 µs is the intercept of the 1B pack's own decode dispatches; nothing else was fitted to these packs. The replay stays 1 to 2 % fast on most one-row dispatches because decode streams at 50.1 B/cycle, slightly below the pure stream.

The replay grid programs give the time for each further 64 input channels, from their warm driver windows. No term was fitted to them, but the batched rows are what showed the shared SRAM budget to be wrong: with it they were 15 to 32 % slow. The one-row programs were not used for any term.

| `Global8`, A16 O16, three output tiles per core | Card | Replay |
| --- | ---: | ---: |
| W8, 1 row, K = 384 to 16,384 | 1.569 µs | −0.3 % |
| W6, 1 row, K = 384 to 7,168 | 1.231 µs | −3.3 % |
| W8, 64 rows, K = 384 to 1,792 | 2.497 µs | +5.8 % |
| W6, 64 rows, K = 256 to 896 | 3.343 µs | −3.0 % |
| W8, 128 rows, K = 256 to 896 | 3.527 µs | +4.0 % |
| W6, 128 rows, K = 256 to 512 | 5.500 µs | −7.6 % |

W6 weights are a W4 and a W2 plane of K channels each, so there the time covers one tile of both.

The card column is the slope over every K that ran, and the replay column the slope between the two K given.

Known misses: `Single` GEMMs with only three to five output tiles come out 5 to 48 % fast, with 1 to 15 µs of fixed time missing; 256 B lines that cross a 4 KiB page about 22 % fast, VEC and SFU loops have no fitted fixed cost and can be far off, and MAC rows above 64 use the 64-row floor.

The default stays `mla100_fw128_fit.json`. This file replays with measured DDR terms and is the one to use for pack timing.

### Opt-in LLM pack dispatch estimate

After `timing::replay`, call `timing::PackDispatchProfile::mla100_fw128(h8_us, reread_us).estimate(&trace, &report)` on the same Global8 or Global4 W8A16O16 dispatch. It estimates the time from submit to completion in µs, excluding host input and output transfers. The example takes a model, row count, H8, R and an optional measured time in µs. This invocation scores the cold E2B gate with the fit from Qwen and 12B.

```sh
cargo run --release -p mxcc-sim --example pack_dispatch -- "$E2B_GATE_MXQ" 1 24.326428 27.349056 31.27
```

* Compute `D = max(report.ns / 1000, T_ddr / B)` and return `D + H(mode) + R × rereads_input`. Use raw cold or warm HALT. The maximum avoids charging DDR service twice. Sum all `Step.traffic` DDR reads and writes across cores, including code, repeated activations, weights, parameters and stores. W1 `g2_18b` gives `B = 67,108,864 B / 1,063 µs`, using the median of 800 warm driver windows without subtracting host time.
* Mark a reread when local u0 DDR reads exceed the total padded input bytes times the number of local cores reading them. For each training Global8 program, let `y` be its median submit-to-done time. Take weighted medians of `y − D` separately for one-pass programs (`H8`) and rereaders (`H8 + R`), with weight `1 / (programs in pack × y)`. All three fits give positive `R`.
* Set `H4 = H8 − 2 µs`. Global4 starts one global core and Global8 starts two. The pack runtime submits without `ARIES_OPEN_OP_USE_CQ`, so the traces took the [open driver's non-CQ start path](https://github.com/XylolabsInc/aries-open-driver/blob/v0.1.0/aries_core.c#L640-L649), which has two explicit 1 µs delays per started core. The [CQ path](https://github.com/XylolabsInc/aries-open-driver/blob/v0.1.0/aries_core.c#L631-L639) has one. The 2 µs adjustment omits readback latency and uses no E2B measurements.

Each fold uses the other two packs. The scores use the same 3,448,980 dispatches as above, including single-row jobs in prefill, and cold HALT at 1250 MHz. Errors are percentages. Absolute columns give median / p90 and signed columns give p10 to p90.

| Held out | Phase | H8 / R (µs) | Replay + host abs | Replay + host signed | Estimate abs | Estimate signed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | decode | 26.381495 / 28.408706 | 7.75 / 14.03 | −14.03 to +6.66 | 1.28 / 3.79 | −1.66 to +3.38 |
| Qwen3-1.7B | prefill M64 | same | 10.78 / 14.49 | −14.49 to +0.44 | 2.02 / 6.43 | −6.42 to +1.98 |
| Gemma-4-E2B-it | decode | 24.326428 / 27.349056 | 15.57 / 63.95 | −13.39 to +63.95 | 1.92 / 11.78 | −11.39 to +2.19 |
| Gemma-4-E2B-it | prefill M64 | same | 11.94 / 36.46 | −13.05 to +36.46 | 4.03 / 16.06 | −16.06 to +1.64 |
| Gemma-4-12B-it | decode | 26.381495 / 25.293990 | 17.34 / 18.50 | −18.50 to −10.71 | 0.49 / 1.23 | −0.42 to +1.09 |
| Gemma-4-12B-it | prefill M128 | same | 1.72 / 5.52 | −5.52 to −0.18 | 1.30 / 4.57 | −4.57 to +0.17 |

The p90 rises for nine of 71 program and phase pairs. Seven also have higher medians. The table omits the `layer_` prefix and `_proj.mxq` suffix.

| Pack | Phase | M | Program | Replay + host (%) | Estimate (%) |
| --- | --- | ---: | --- | ---: | ---: |
| Qwen | prefill | 64 | `00_o` | 2.67 / 7.87 | 3.36 / 10.47 |
| E2B | decode | 1 | `04_qkv` | 1.02 / 3.49 | 1.24 / 4.19 |
| E2B | decode | 1 | `19_q` | 3.12 / 4.88 | 1.27 / 5.03 |
| E2B | prefill | 1 | `04_qkv` | 1.20 / 4.96 | 1.22 / 5.68 |
| E2B | prefill | 1 | `19_q` | 3.09 / 4.98 | 1.28 / 5.18 |
| E2B | prefill | 64 | `00_qkv` | 3.76 / 7.51 | 7.25 / 13.14 |
| E2B | prefill | 64 | `00_o` | 6.09 / 12.14 | 7.22 / 14.16 |
| E2B | prefill | 64 | `04_qkv` | 2.10 / 6.57 | 2.65 / 7.26 |
| E2B | prefill | 64 | `19_q` | 2.17 / 4.97 | 2.46 / 6.51 |

All three packs informed the design. Keeping `R` was a post-hoc choice. It lowers all three prefill medians and improves 12B prefill from 1.95 / 5.80 % with `R = 0` and refitted hosts. The same comparison shows a cost on E2B. Decode rises from 1.89 / 11.55 % to 1.92 / 11.78 % and prefill p90 from 15.68 % to 16.06 %. Only four training programs determine `R` when 12B is held out. The estimate still underpredicts the median time for 12B M128 `00_qkv` by 87.48 µs.

The estimator leaves `mla100_fw128_fit.json`, the 64 B/cycle cap and all replay outputs unchanged. On the archive including W3c4 the validation C-series slope errors remain 9.69 / 37.26 %.

## License

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
