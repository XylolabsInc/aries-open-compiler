# 64-Bit ARIES Instruction Set Architecture (Decoded Reference)

Decoded 64-bit Mobilint ARIES (MLA100 / `aries-rb`) ISA on `main` (`d900098`): hardware scoreboard, GEMM/probe emission, native payloads (`0xFF4C`, `0xFF44`, `0xFF14`, `0x8003`), relocations, and open fields (`crates/mxcc-isa/src/isa.rs`, `crates/mxcc-quant/src/pack.rs`, `crates/mxcc-target/src/{gemm,probes}.rs`).

## Word Format and Register File

Fixed-width 64-bit little-endian words `(lo: u32, hi: u32)`, major opcode in `hi[31:24]`.

- Scalar register file: 64 32-bit registers `r0..r63`. `r0` is hardwired zero; `r1` holds constant `1` in single-line 1-D DMA (`dma_load_1d_contig` / `dma_store_1d_contig`). `MAC_EXEC` addresses `r0..r31` via 5-bit fields.
- Program counter: byte-addressed, 8-byte aligned (`BRANCH` / `BEQ` / `BLT` encode `target_byte_pc` in `lo`).

## Local Core SRAM Map

Confirmed on MLA100 silicon across all 17 micro-probes:

| Local core address | Constant | Role |
| --- | --- | --- |
| `0x0000_0000`, `0x0010_0000`, `0x0020_0000` | `SRAM_ACT_0A`, `1A`, `2A` | Activation SRAM Bank A slots (inputs, intermediate activations, MAC outputs) |
| `0x0030_0000`, `0x0040_0000`, `0x0050_0000` | `SRAM_ACT_0B`, `1B`, `2B` | Activation SRAM Bank B slots (double-buffered ping-pong) |
| `0x0060_0040` | `SRAM_DUMMY_SCRATCH` | Scratch address for cold-start drain, engine init, and completion epilogue |
| `0x0080_0000` | `SRAM_IMEM_BASE` | Local core instruction memory (global coordinator uses `0x0880_0000`) |
| `0x0081_FFC0` | `SRAM_DONE_DOORBELL` | Completion doorbell written by 6-word epilogue to flip `NPU_DONE_TOGGLE` |
| `0x0090_0000` | `SRAM_PARAM_BASE` | `0xFF44` post-MAC param SRAM (`64 KiB` / `128` OC-tiles per chunk) |
| `0x00A0_0000` | `SRAM_LUT_BASE` | `0xFF48` activation lookup-table SRAM |
| `0x00B0_0000`, `0x00B2_0000` | `SRAM_WEIGHT_B0`, `SRAM_WEIGHT_B1` | Double-buffered Weight SRAM banks (`B0`/`B1` ping-pong, `128 KiB` stride) |

## Hardware Scoreboard (`0x04`, `0x05`, `0x06`)

Async units (DMA load/store, MAC, VEC, SFU, sync units) synchronize via `DEP_FIRST` (`0x04`), `DEP_MID` (`0x05`), and `DEP_LAST` (`0x06`):

```text
hi = (opcode << 24) | ((ch & 0xF) << 20) | (flags & 0x000F_FFFF)
lo = ((SIGNAL as u32) << 16) | (WAIT as u32)
```

| Bitmask | Constant | Hardware Unit / Barrier |
| --- | --- | --- |
| `0x0001` | `DEP_MAC0` | MAC engine 0 |
| `0x0002` | `DEP_MAC1` | MAC engine 1 (`DEP_MAC_ENG = 0x0003`) |
| `0x0004` | `DEP_MAC_OUT` | MAC post-processor output stage |
| `0x0008` | `DEP_VEC` | Vector / pool unit (`0x14`) |
| `0x0010` | `DEP_SFU` | Special function unit (`0x18`) |
| `0x0020` | `DEP_DMA_ACT_LOAD` | DMA unit 0 (DDR -> Activation SRAM) |
| `0x0040` | `DEP_DMA_SYS_LOAD` | DMA unit 1 (DDR -> IMEM / Param / LUT / Weight SRAM) |
| `0x0100` | `DEP_SYNC_ACT_MAC` | Sync unit 3 (Activation SRAM -> MAC barrier) |
| `0x0200` | `DEP_SYNC_MAC_OUT` | Sync unit 4 (MAC -> Activation SRAM / DMA store barrier) |
| `0x0400` | `DEP_DMA_STORE` | DMA unit 5 (Activation SRAM -> DDR) |
| `0xC000` | `DEP_SRAM_REGION` | `SRAM_08` region hazard/coherency tracker bits |

On `DEP ch=0x3` (MAC post-processor), bit 18 (`DEP_CH3_COMMIT_FLAG = 0x04_0000`, `hi = 0x0434_0000` / `0x0634_0000`) commits final INT8 output to Activation SRAM on the last K-pass (probes `02a..02c`, `05..06`).

## Opcode Table

| Opcode (`hi[31:24]`) | Mnemonic | Status | Decoded Encoding and Semantics |
| --- | --- | --- | --- |
| `0x04`, `0x05`, `0x06` | `DEP_FIRST`, `DEP_MID`, `DEP_LAST` | Silicon-confirmed | Scoreboard dependency descriptor `lo = (SIGNAL << 16) | WAIT`; channel `hi[23:20]`, flags `hi[19:0]` |
| `0x08` | `SRAM_08` | Silicon-confirmed (channels `0x9..0xe`) | Region coherency tracker: `hi = 0x0800_0000 | (ch<<20) | (r_slot<<14) | (r_um<<8) | (r_z<<2) | (r_addr>>4)`, `lo = ((r_addr&0xF)<<28) | (r_len<<22) | 0x0801`. Channels: `0x9` `u=0` ActLoad (`umask=0x20`), `0xa/0xb` `u=3` Act->MAC (`0x0`/`0x100`), `0xd` `ch=0x3` MAC out (`0x4`), `0xe` `u=5` Store (`0x400`) |
| `0x0C` | `DMA_2D` / `DMA_SYNC` | Silicon-confirmed | 6-reg 2-D strided DMA: `hi = 0x0C00_0000 | (u<<21) | (r_src<<15) | (r_sstr<<9) | (r_len<<3) | (r_lines>>3)`, `lo = ((r_lines&7)<<29) | (r_dst<<23) | (r_dstr<<17) | (bank_src<<8) | bank_dst`. Banks: `8` = DDR, `0` = SRAM. `DMA_SYNC(u)`: `hi = 0x0C00_0000 | (u<<21)`, `lo = 0x0001_0000` |
| `0x10..0x13` | `MAC_EXEC` | Silicon-confirmed (Linear/1x1 INT8 & W4) | 10-register MAC (`bits[63:58] = 0b000100`); details below |
| `0x14` | `VEC_EXEC` | Major op confirmed on `main` | Vector / pooling / depthwise execution (not yet lowered on `main`; unmerged branch `feat/isa-truth-global4-mixed-v2` confirms `0x00`/`0x10`/`0x18`/`0x80` modes bit-exact and `0x30` zero-hang) |
| `0x18` | `SFU` | Major op confirmed on `main` | Special function unit execution (init word `0x1801_080E_009C_2010` on `main`; unmerged branch `feat/isa-truth-global4-mixed-v2` confirms `0x12` bit-exact and `0x08`/`0x48`/`0x68`/`0xe0`/`0xe8`/`0xf3` zero-hang) |
| `0x20` | `MOVI` | Silicon-confirmed | `r[hi[5:0]] = lo` (relocation `L0` target) |
| `0x24` | `MOVI_PAIR` | Silicon-confirmed | `r[hi[11:6]] = lo[31:16]; r[hi[5:0]] = lo[15:0]` |
| `0x2C`, `0x2E` | `MOV_PAIR`, `MOV_REG` | Silicon-confirmed | Register-to-register move (`0x2E`: `rd = hi[5:0], rs = lo[31:26]`; `0x2C`: dual move) |
| `0x30`, `0x32` | `LOOP_AGEN` | Major op confirmed | Address generation / loop update family |
| `0x48` | `ALU_IMM` | Silicon-confirmed (`+`, `<<`, `>>`) | `hi[23:16]` subop (`0x00` add, `0x20` shl, `0x40` shr), `rs = hi[11:6]`, `rd = hi[5:0]`, `imm = lo` |
| `0x4C`, `0x4D`, `0x50` | `ALU_REG` | Major op confirmed | Register-register scalar arithmetic |
| `0x54`, `0x56` | `PARAM_CFG` | Major op confirmed | Post-MAC parameter fetch configuration (maps not established) |
| `0x68` | `BRANCH` / `NOP_STALL` | Silicon-confirmed | Unconditional jump to byte-PC `lo`; `0x6800_0040_0000_0000` is `NOP_STALL` |
| `0x6A`, `0x6B` | `BEQ`, `BLT` | Silicon-confirmed | Conditional branch (`r[hi[11:6]] == / < r[hi[5:0]]` -> `target_byte_pc = lo`); drives `BR_6b` hardware GEMM loops |
| `0x6C` | `FENCE` | Silicon-confirmed | Pipeline and DMA completion barrier |
| `0x70` | `CTRL` / `GLOBAL_70` | Major op confirmed on `main` | Sub-fields not established on `main`; unmerged branch `feat/isa-truth-global4-mixed-v2` confirms `0x70` = `GLOBAL_70` cluster barrier (`lo = (sig << 16) | wait`), `0x00`/`0x02` = `DYN_DEP`, and `MAC_EXEC` W2 (`0x8000`) |
| `0x77` | `CTRL_77` | Silicon-confirmed | Scalar control op `hi = 0x7700_0000 | (reg & 0x3F)`, `lo = mode`; Single streams emit `7700002d_00000000` (`r45=0`) and `7700002c_00000001` (`r44=1`) immediately after `single_core_engine_init()` |
| `0x7C` | `HALT` | Silicon-confirmed | Program terminator (7 consecutive `0x7C00_0000_0000_0000` words at end of stream) |

## `MAC_EXEC` 10-Register Format (`0x10..0x13`)

`MAC_EXEC` packs 10 5-bit register indices (`r0..r31`) into bits `57:8` (`shift = 53 - i * 5` for `i = 0..9`), major opcode `0b000100` in bits `63:58`, and 8-bit `flags` in `lo[7:0]` (`0x00` = linear, `0x01` = ReLU, `0x20` = engine-init dummy cycle; probes `02a..11`):

| Slot | Bits | Register Contents |
| --- | --- | --- |
| `regs[0]` | `[57:53]` | `0xFF44` Param SRAM 64 B-line pointer: `(layer_base_line << 16) | cur_oc_tile_line` |
| `regs[1]` | `[52:48]` | `H_out` (`M`, number of token rows) |
| `regs[2]` | `[47:43]` | `W_out * K_tiles_this_pass` (`K_tiles_this_pass` for 1-D linear) |
| `regs[3]` | `[42:38]` | K-accumulation progress (`0` on Pass 1 / single-pass; `total_K_tiles - 1` on final pass) |
| `regs[4]` | `[37:33]` | `oc_tile` index (`0 .. N/64 - 1`) |
| `regs[5]` | `[32:28]` | Total `K` input channels (multiple of 64) |
| `regs[6]` | `[27:23]` | Weight SRAM offset & precision: INT8 = `(weight_sram_off << 10)`; W4xA8 = `(weight_sram_off << 11) | 0x4000` (`MAC_WEIGHT_W4_FLAG`, bit 14) |
| `regs[7]` | `[22:18]` | Convolution kernel/padding configuration (`r0 = 0` for 1x1 / linear) |
| `regs[8]` | `[17:13]` | `((K_tiles_this_pass - 1) << 16)` |
| `regs[9]` | `[12:8]` | 16-bit activation configuration (`r0 = 0` for INT8 activations) |

## Native Payload Formats

### `0xFF4C` Weight Packing (INT8 and W4 Adjacent OC Pairs)

Native MAC tile is `64` OCs x `64` ICs (probes `03..11`, `crates/mxcc-quant/src/pack.rs`):

- INT8 (`W8xA8`): `[OC / 64, IC / 64, KH, KW, 64_ic, 64_oc]` (`4,096` B per `64 x 64` tile; innermost 64 bytes hold 64 OCs for one IC). Multi-tile linear layers (`IC >= 128`, e.g., FC layers) use 2-way even/odd `ic_blk` bank interleaving (`[0, 2, 4, ..., 1, 3, 5, ...]`) per up-to-32-block (`2,048` IC) super-tile so Pass 1 reads Bank A (even K-tiles) and Pass 2 reads Bank B (odd K-tiles).
- INT4 (`W4xA8`, `OC_pair_B32`): `32` B per IC lane (`2,048` B per `64 x 64` tile). Byte `ii * 32 + c` (`c in 0..32`) packs adjacent OC pair `(2*c, 2*c + 1)` as signed 4-bit two's complement (`[-8, 7]` wire format; `mxcc-quant` clamps emitted weights to `[-7, 7]`):
  - Low nibble `byte & 0x0F`: even OC `2 * c`
  - High nibble `(byte >> 4) & 0x0F`: odd OC `2 * c + 1`

### `0xFF44` Post-MAC Parameters (Stripe-7 `byte[496] = blk_min_sh + 23`)

`512` B per 64 OCs across 8 channel-planar 64-byte stripes (probes `03..11`, `crates/mxcc-quant/src/pack.rs`):

| Byte offset | Stripe | Content |
| --- | --- | --- |
| `+0x000 .. +0x0BF` | `0..2` | 24-bit signed two's-complement accumulator bias (`i24`, planar `b0[64]`, `b1[64]`, `b2[64]`) |
| `+0x0C0 .. +0x13F` | `3..4` | 16-bit unsigned normalized Q0.16 positive multiplier (`[32768..65535]`, planar `lo[64]`, `hi[64]`) |
| `+0x140 .. +0x1BF` | `5..6` | 16-bit unsigned normalized Q0.16 negative multiplier (`[32768..65535]`, planar `lo[64]`, `hi[64]`) |
| `+0x1C0 .. +0x1DF` | `7` (`[448..479]`) | Packed 4-bit per-channel relative shift nibbles (`0..15`): byte `448 + lane / 2` stores `(odd_nib << 4) | even_nib` |
| `+0x1F0` (`496`) | `7` (`byte[496]`) | Per-tile hardware base shift `base_shift_hw = blk_min_sh + 23` (`ARIES_POST_MAC_SHIFT_OFFSET = 23`; bytes `480..495` and `497..511` are zero) |

Silicon-confirmed effective post-MAC scaling equation:

```text
eff_scale = mult_u16 * 2^-(byte[496] + nib - 7)
          = (mult_u16 / 65536) * 2^-(byte[496] + nib - 23)
```

Identity check (`eff_scale = 1.0`): `mult_u16 = 32768`, `nib = 0`, `byte[496] = 22` (`32768 * 2^-(22 + 0 - 7) = 32768 * 2^-15 = 1.0`). When per-channel shift exponents in a 64-OC tile span more than `15`, `encode_post_mac_params_per_channel()` clamps `nib` to `15` and rescales `mult_u16` down by `2^(blk_min_sh + nib - raw_shift)`.

### `0xFF14` IMEM Bootstrap, Engine Priming, and Completion Doorbell

- Modern 128-byte `0xFF14` bootstrap (`emit_imem_bootstrap`): 9 active words (`BRANCH 0x40`, `MOVI r8 = ddr_prog`, `NOP_STALL`, `MOVI_PAIR r6=0x1000, r7=chunks`, `MOVI r9 = 0x0080_0000 / 0x0880_0000`, `DEP u=1`, `DMA_LOAD u=1 DDR[r8]->IMEM[r9]`, `FENCE`, `BRANCH 0x08`) load `0xFF40` into IMEM and jump to word 1, preserving a re-entry branch.
- Legacy self-overwriting `0xFF14` bootstrap (`> 128 B`, e.g., `320 B`): older models overwrite `0x0880_0000` without restoring a re-entry trampoline on `HALT`, requiring IMEM reload before every call.
- 48-word `single_core_engine_init()`: runs two dummy MAC cycles (`flags = 0x20`) plus `VEC` (`0x14`) and `SFU` (`0x18`) init cycles, drains scoreboard tokens (`0x0278`), and primes `ch=0x9`. Single streams immediately follow it with `CTRL_77` (`7700002d_00000000`, `7700002c_00000001`) and `MOVI r5, 0`.
- 6-word `single_core_done_epilogue()`: drains DMA stores (`u=5`) and writes `SRAM_DONE_DOORBELL` (`0x0081_FFC0`) via `u=1` before `FENCE` + 7 `HALT` words so firmware toggles `NPU_DONE_TOGGLE`.

### Single-Mode MXQv7 Compliance and `Global4`/`Global8` Transition

A Single-mode stream dispatched on core 0 right after a `Global4` or `Global8` cluster job stalls in `wait_done` (`core_st = 0x001B_0000`, `toggle = 0`) if it skips standard Single-mode cold-start and container invariants, even though the same stream succeeds from a fresh device reset. Observed root-cause defects in an earlier probe (`@RLC` kinds `3`/`4` instead of `5`/`6`, sub-4 KiB I/O offsets, `SRAM_08` output `ch=0xd` declared before input `ch=0x9`, `512 B` cold Param SRAM load, and omitted post-init `CTRL_77` + early `r5=0`) were fixed without driver or runtime changes and confirmed on MLA100 silicon (`5/5` consecutive `Global4 -> Single`, `Single -> Global4 -> Single`, `MobileNetV2 Global4 -> Single`, and `Global8 -> Single`, all bit-exact with zero timeouts).

`mxcc validate` (`crates/mxcc-isa/src/validate.rs`) rejects regressions across four checks:

1. Mode-matched `@RLC`/`@INB` region kinds map `Weights` to kind `5`/`6`, `Params`/`Lut`/`Instructions` to kind `6` (never `3`/`4`), and 4 KiB-align I/O regions (kinds `1`/`2`).
2. `SRAM_08` descriptors in Single streams declare input `ch=0x9` before output `ch=0xd` (order `9, a, d, e`).
3. Cold `u=1` Param SRAM (`0x0090_0000`) DMA transfers (and post-init single-line Param SRAM loads in streams without a prior cold Param load) set `r54 = 0x0060_0040` and load `4096 B` pages (`>= 4096 B` total).
4. Streams using `single_core_engine_init()` emit adjacent `CTRL_77 r45=0` (`7700002d_00000000`) and `CTRL_77 r44=1` (`7700002c_00000001`) immediately after `engine_init`, followed immediately by `r5=0` whenever standalone `MOVI r5, 0` appears before the first `MAC_EXEC`.

### `0x8003` Tensor Boundary Format

`@IPT`/`@OPT` tensors with `dtype_code = 0x8003` encode little-endian IEEE-754 binary16 (`f16`, 2 bytes/element) rather than scaled INT16: contiguous `[seq_len, channels]` for 1-token/static tensors and 64-channel `tiled64` `[C / 64, seq_len, 64]` (128-byte slices) for multi-token dynamic multimodal tensors.

## Relocations (`@RLC` / `@INB`)

Relocation tables patch 64-bit instruction words at `byte_offset = word_index * 8`:

- `L0`: adds `delta_lo` to `MOVI` (`0x20`) `lo` 32-bit DDR offset.
- `L1`: adds `bank_delta` to `DMA_LOAD` (`0x0C`) 4-bit `bank_src` (`lo[11:8]`).
- `L2`: adds `bank_delta` to `DMA_STORE` (`0x0C`) 4-bit `bank_dst` (`lo[3:0]`).

## What Is Still Unknown

Parts of the ARIES ISA not yet decoded to bit-exact compiler emission:

1. `0x14` `VEC_EXEC` and `0x18` `SFU` lowering on `main`: probes on unmerged branch `feat/isa-truth-global4-mixed-v2` confirm core `VEC`/`SFU` modes (`copy`, `MaxPool`, `AvgPool`, 3x3 depthwise, `SFU` table/norm), `W2` (`0x8000`), and `DYN_DEP` (`0x00`/`0x02`), while `main` does not yet lower `Add`, SE broadcast multiply, `Softmax`, `RMSNorm`, or `RoPE`, so `skt/A.X-3.1-Light` runs non-linear layers on host while linear GEMMs run on NPU.
2. Non-1x1 `MAC_EXEC` conv and depthwise fields on `main`: `regs[7]`/`regs[8]` 3x3 stride-1 conv and `0xFF48` depthwise launch are probed on `feat/isa-truth-global4-mixed-v2` (not yet merged to `main`); 128 bytes before SiLU depthwise weights in `EfficientNet-B0` and full 16-bit activation mode (`regs[9]`) remain open.
3. `0x54` / `0x56` `PARAM_CFG`: full sub-opcode and register maps remain open (`0x77` `CTRL_77` is on `main`; `0x70` `GLOBAL_70` cluster barrier is confirmed on unmerged branch `feat/isa-truth-global4-mixed-v2`).
4. Multi-core `Global4` / `Global8` coordinator sync emission on `main`: `aries-open-runtime` runs precompiled `Global4`/`Global8` graphs bit-exact, and unmerged branch `feat/isa-truth-global4-mixed-v2` confirms `Global4` gang-dispatch via `0x70` `GLOBAL_70` barriers, while compiler emission targeting Cluster 0 global IMEM `0x1_0880_0000` and Cluster 1 global IMEM `0x1_1880_0000` (core-relative `0x0880_0000`) is still open on `main`.
5. On-chip dynamic KV-cache attention emission: how precompiled MXQv8 `decoder.mxq` streams read BAR4 `@RMI` (`seq_len`, `cache_end`) to index causal masks, RoPE tables, and `@CAD` KV appends is not decoded for `mxcc` emission.
6. Hardware accumulator rounding edge cases: saturation and halfway-tie rounding match host sim bit-exact across all 17 micro-probes and 14 Layer-0 projections, without exhaustive sweeps across negative multipliers and extreme 24-bit accumulator overflows.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
