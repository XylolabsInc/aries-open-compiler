<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# 64-bit ARIES instruction set architecture (decoded reference)

Decoded reference for the 64-bit Mobilint ARIES (MLA100 / `aries-rb`) ISA, covering the hardware scoreboard, native payload formats (`0xFF4C`, `0xFF44`, `0xFF48`, `0xFF14`, `0x8003`), Single-mode MXQv7 compliance, `Global4`/`Global8` gang-dispatch, `A16`/`O16` activations, relocations, and open fields (`crates/mxcc-isa/src/{isa,validate}.rs`, `crates/mxcc-quant/src/pack.rs`, `crates/mxcc-target/src/{gemm,probes,probes_p2,probes_a16,probes_g2}.rs`).

## Word format and register file

Instructions are fixed-width 64-bit little-endian words `(lo: u32, hi: u32)` with the major opcode byte in `hi[31:24]`. The program counter is byte-addressed and 8-byte aligned (`BRANCH`/`BEQ`/`BLT` encode `target_byte_pc` directly in `lo`).

- Scalar register file: 64 32-bit registers `r0..r63`. `r0` is hardwired zero; `r1` is used as constant `1` in single-line 1-D DMA (`dma_load_1d_contig` / `dma_store_1d_contig`). `MAC_EXEC`, `VEC_EXEC`, and `SFU_EXEC` address `r0..r31` via ten 5-bit register slots.
- Hardware-reserved implicit registers (`r5`, `r48..r63`):
  - `r5`: `SRAM_08 ch=0xd` OC-tile slot index consumed by `MAC_OUT`.
  - `r48..r53`: MAC input release (`r51=1, r48=addr, r52=bytes`) and output commit (`r50=1, r49=addr, r53=bytes`) descriptors.
  - `r54..r57`: DMA/VEC/SFU SRAM base (`r54`/`r55`) and byte-length (`r56`/`r57`) descriptors.
  - `r58..r61`: MAC activation input/output SRAM bases (`r58`/`r59`) and row byte strides (`r60`/`r61`).
  - `r62`: `SRAM_08` / DMA slot selector.
  - `r63`: packed 16-bit half-words `((out_lo_tiles << 16) | in_lo_tiles)` (`0` for 8-bit activations; `HI -> LO` plane stride `M` in 64-byte tiles for `M`-row `A16`/`O16` `PL_HL_S8S8`; `0x0001_0001` for 128 B width on `VEC`/`SFU`).

## Local and global core SRAM map

Confirmed on MLA100 silicon across Phase-1 (`17/17`, plus `85/85` cold/Global4/Global8 sweeps), Phase-2 (`20` gated pass, `10` diagnostic zero-hang, `0` fail), and Phase-2A (`30/30` `A16`/`O16` probes). The 10 diagnostic-only Phase-2 probes (`p2_03e_mac_r6_c000`, `p2_05b_mac_upsample_fl08`, `p2_11_vec_elem_fl30`, `p2_12_vec_strided_copy_fl00` [256 active bytes exact; 256 gap bytes untouched], `p2_13_sfu_fill_fl12` [64/64 exact zeros], `p2_14_sfu_lut_flf3`, `p2_15_sfu_norm_fle0_vec30_fle8`, `p2_16a/b/c_sfu_llm_fl{08,48,68}`) complete without hanging while their exact scaling/tap formulas remain open.

| Core address | Constant | Role |
| --- | --- | --- |
| `0x0000_0000`, `0x0010_0000`, `0x0020_0000` | `SRAM_ACT_0A`, `1A`, `2A` | Activation SRAM Bank A slots (`128 KiB` physical slot limit enforced by batched compiler) |
| `0x0030_0000`, `0x0040_0000`, `0x0050_0000` | `SRAM_ACT_0B`, `1B`, `2B` | Activation SRAM Bank B slots (double-buffered ping-pong) |
| `0x0060_0040` | `SRAM_DUMMY_SCRATCH` | Scratch address for cold-start drain, engine init, and completion epilogue |
| `0x0080_0000` | `SRAM_IMEM_BASE` | Local core instruction memory (within a cluster, local cores `0..3` map to `0x0080_0000 + (c << 24)`) |
| `0x0081_FFC0` | `SRAM_DONE_DOORBELL` | Local completion doorbell written by the 6-word epilogue so firmware flips `NPU_DONE_TOGGLE` |
| `0x0090_0000` | `SRAM_PARAM_BASE` | `0xFF44` post-MAC parameter SRAM (`64 KiB` / `128` 512 B OC-tiles per chunk; inline LUT at `+0x200`) |
| `0x00A0_0000` | `SRAM_LUT_BASE` | `0xFF48` VEC/SFU coefficient, DWConv weight, and lookup-table SRAM |
| `0x00B0_0000`, `0x00B2_0000` | `SRAM_WEIGHT_B0`, `SRAM_WEIGHT_B1` | Double-buffered Weight SRAM banks (`B0`/`B1` ping-pong, `128 KiB` stride) |
| `0x0880_0000` | `SRAM_GLOBAL_IMEM_BASE` | Cluster Global Core IMEM (host BAR4: Cluster 0 `0x1_0880_0000`, Cluster 1 `0x1_1880_0000`) |
| `0x08C0_0000`, `0x0BC0_0000` | `SRAM_GLOBAL_SCRATCH`, `SRAM_BCAST_SCRATCH` | Cluster Global Core scratch and local-broadcast scratch for warm gang-dispatch |
| `0x0900_0000` | `SRAM_CLUSTER_L2_BASE` | Cluster-shared L2 SRAM (internal to cluster; host DMA rejected) |

## Hardware scoreboard (`0x00`, `0x02`, `0x04`, `0x05`, `0x06`)

Asynchronous units synchronize via immediate dependency words `DEP_FIRST` (`0x04`), `DEP_MID` (`0x05`), `DEP_LAST` (`0x06`), and register-sourced `DYN_DEP` (`0x00`/`0x02`):

```text
Immediate DEP (0x04/0x05/0x06):
  hi = (opcode << 24) | ((ch & 0xF) << 20) | (flags & 0x000F_FFFF)
  lo = ((SIGNAL as u32) << 16) | (WAIT as u32)

Dynamic DEP (0x00/0x02, silicon-confirmed by p2_06_dyn_dep_00_02_cmov 128/128 exact):
  hi = (opcode << 24) | ((ch & 0xF) << 20)
  lo = ((r_sig & 0x3F) << 18) | (r_wait & 0x3F)
```

| Bitmask | Constant | Hardware unit / barrier |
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
| `0x0800` | `none` | Local-core `0x70` cluster barrier channel (`Global4` / `Global8`) |
| `0xC000` | `DEP_SRAM_REGION` | `SRAM_08` region hazard/coherency tracker bits |

On `DEP ch=0x3` (MAC post-processor), bit 18 (`DEP_CH3_COMMIT_FLAG = 0x04_0000`, `hi = 0x0434_0000` / `0x0634_0000`) selects final commit to Activation SRAM on the last K-accumulation pass.

## Opcode table

| Opcode (`hi[31:24]`) | Mnemonic | Status | Decoded encoding and semantics |
| --- | --- | --- | --- |
| `0x00`, `0x02` | `DYN_DEP` | Silicon-confirmed (`p2_06`) | Register-sourced scoreboard: `sig = r[lo[23:18]]`, `wait = r[lo[5:0]]`, `ch = hi[23:20]` |
| `0x04..0x06` | `DEP_FIRST`/`MID`/`LAST` | Silicon-confirmed | Immediate scoreboard `lo = (SIGNAL << 16) \| WAIT`; channel `hi[23:20]`, flags `hi[19:0]` |
| `0x08` | `SRAM_08` | Silicon-confirmed (`0x0, 0x3, 0x4, 0x7, 0x9, 0xa, 0xd, 0xe`) | Region coherency tracker: `hi = 0x0800_0000 \| (ch<<20) \| (r_slot<<14) \| (r_um<<8) \| (r_z<<2) \| (r_addr>>4)`, `lo = ((r_addr&0xF)<<28) \| (r_len<<22) \| 0x0801`. Channels: `0x0/0x3` VEC in/out, `0x4/0x7` SFU in/out, `0x9` `u=0` ActLoad, `0xa/0xb` `u=3` Act->MAC, `0xd` `ch=0x3` MAC out, `0xe` `u=5` Store |
| `0x0C` | `DMA_2D` / `DMA_SYNC` | Silicon-confirmed | 6-reg 2-D strided DMA: `hi = 0x0C00_0000 \| (u<<21) \| (r_src<<15) \| (r_sstr<<9) \| (r_len<<3) \| (r_lines>>3)`, `lo = ((r_lines&7)<<29) \| (r_dst<<23) \| (r_dstr<<17) \| (bank_src<<8) \| bank_dst`. Banks: `8` DDR, `0` local SRAM, `1` cluster SRAM/IMEM. `DMA_SYNC(u)`: `lo = 0x0001_0000` |
| `0x10..0x13` | `MAC_EXEC` | Silicon-confirmed (Linear/1x1 W8/W4/W2, A8/A16/O8/O16, ReLU, PWL LUT, 3x3 s=1/s=2 Conv2D) | 10-register systolic MAC (`bits[63:58] = 0b000100`) |
| `0x14..0x17` | `VEC_EXEC` | Silicon-confirmed (`0x00`, `0x10`, `0x18`, `0x80` bit-exact; `0x30` zero-hang) | 10-register vector/spatial engine (`bits[63:58] = 0b000101`) |
| `0x18..0x1B` | `SFU_EXEC` | Silicon-confirmed (`0x12` bit-exact; `0x08/0x48/0x68/0xe0/0xe8/0xf3` zero-hang) | 10-register special function unit (`bits[63:58] = 0b000110`) |
| `0x20`, `0x24` | `MOVI`, `MOVI_PAIR` | Silicon-confirmed | `0x20`: `r[hi[5:0]] = lo` (relocation `L0`); `0x24`: `r[hi[11:6]] = lo[31:16]; r[hi[5:0]] = lo[15:0]` |
| `0x2C`, `0x2E` | `MOV_PAIR`, `MOV_REG` | Silicon-confirmed | Register move (`0x2E`: `rd = hi[5:0], rs = lo[31:26]`; `0x2C`: dual move) |
| `0x30`, `0x32` | `LOOP_AGEN` | Major op confirmed | Address generation / conditional scoreboard helper family |
| `0x48`, `0x49` | `ALU_IMM` | Silicon-confirmed (`p2_07` 64/64) | `0x48` `hi[23:20]` (`0x0/0x1` add, `0x2` shl, `0x4` shr, `0x8/0x9` mul, `0xa` and), `rs = hi[11:6]`, `rd = hi[5:0]`, `imm = lo`; `0x49`: `rd = r[rs] - lo` |
| `0x4C`, `0x4D`, `0x50` | `ALU_REG` | Silicon-confirmed (`p2_07` 64/64) | `0x4c` `hi[23:18]` (`0x00` add, `0x20` mul), `rs2 = hi[17:12]`, `rs1 = hi[11:6]`, `rd = hi[5:0]`; `0x4d`: `rd = r[rs1] - r[rs2]` |
| `0x54`, `0x56` | `PARAM_CFG` | Major op confirmed | Post-MAC parameter fetch setup |
| `0x68` | `BRANCH` / `NOP_STALL` | Silicon-confirmed | Unconditional jump to byte-PC `lo`; `0x6800_0040_0000_0000` is `NOP_STALL` |
| `0x6A`, `0x6B` | `BEQ`, `BLT` | Silicon-confirmed | Conditional branch (`r[hi[11:6]] == / < r[hi[5:0]]` -> `lo`); drives `BR_6b` GEMM loops |
| `0x6C` | `FENCE` | Silicon-confirmed | Pipeline and DMA completion barrier |
| `0x70` | `GLOBAL_70` | Silicon-confirmed (`p2_17..p2_20`) | Cluster barrier: `hi = 0x7000_0000 \| sub`, `lo = (sig << 16) \| wait` |
| `0x77` | `CTRL_77` | Silicon-confirmed (`p2_07`, Single cold-start) | Scalar control op `hi = 0x7700_0000 \| (reg & 0x3F)`, `lo = mode`; Single emits `r45=0` and `r44=1` right after `single_core_engine_init()` |
| `0x7C` | `HALT` | Silicon-confirmed | Program terminator (7 words local; 9 words global) |

## Unified 3-engine 10-register format (`MAC`, `VEC`, `SFU`)

All three engines share one 64-bit layout: `bits[63:58] = op6` (`0b000100` MAC, `0b000101` VEC, `0b000110` SFU), ten 5-bit register indices `regs[0..9]` at `shift = 53 - i * 5` (`r0..r31`), and an 8-bit mode `flags` byte in `lo[7:0]`.

### `MAC_EXEC` (`0x10..0x13`)

`flags` (`lo[7:0]`): `0x00` linear/Conv2D, `0x01` fused ReLU (`p2_01` 64/64), `0x03` 640 B inline `0xFF44` PWL LUT (`p2_02` 64/64, round-half-up), `0x08` 2x spatial upsample (`p2_05b` zero-hang), `0x20` engine-init dummy cycle.

| Slot | Bits | Register contents |
| --- | --- | --- |
| `regs[0]` | `[57:53]` | `0xFF44` Param SRAM 64 B-line pointer `(layer_base_line << 16) \| cur_oc_tile_line`, OR'd with `0x2000` (`A16`) and/or `0x1000` (`O16`) |
| `regs[1]` | `[52:48]` | `H_out` (`M` for linear; `W_in` on stride-2 Conv2D per `p2_05a`) |
| `regs[2]` | `[47:43]` | `W_out * K_tiles_this_pass` (`K_tiles_this_pass` for linear; `H_in` on stride-2 Conv2D) |
| `regs[3]` | `[42:38]` | K-accumulation progress (`0` on Pass 1; `total_K_tiles - 1` on final pass) |
| `regs[4]` | `[37:33]` | `oc_tile` index (`0 .. N/64 - 1`, or `OC` in single-tile Conv2D) |
| `regs[5]` | `[32:28]` | Total `K` input channels (multiple of 64) |
| `regs[6]` | `[27:23]` | Weight SRAM offset and width (`bits[15:14]`): W8 `(byte_off << 10)`, W4 `(byte_off << 11) \| 0x4000`, W2 `(byte_off << 12) \| 0x8000` (`p2_03b/f/g` bit-exact). Bit 13 (`0x2000`) is ignored on W8/W4; `0xC000` runs zero-hang with distinct 2-bit-range outputs (`p2_03e`) |
| `regs[7]` | `[22:18]` | Conv2D padding `(pad_top << 24) \| (pad_bottom << 16) \| (pad_left << 8) \| pad_right` (`0x0101_0101` per `p2_04`; `r0 = 0` for 1x1 / linear) |
| `regs[8]` | `[17:13]` | Linear: `((K_tiles_this_pass - 1) << 16)`. Conv2D: `((KH-1)<<24) \| ((KW-1)<<16) \| ((SH-1)<<8) \| (SW-1)` (`0x0202_0000` for 3x3 s=1) |
| `regs[9]` | `[12:8]` | Activation config: `0` for `A8`, `0x0000_0080` for single-tile `A16` (`K = 64`), `0x0001_0080` for dual-bank `A16` (`K >= 128`) |

### `VEC_EXEC` (`0x14..0x17`)

Bit-exact across `p2_08a` (1x1 copy), `p2_08b` (3x1 s=2 MaxPool), `p2_09` (3x3 DWConv), `p2_10` (4x1->1x1 AvgPool), and `p2_12` (2-D strided copy active pixels); `p2_11` (`fl=0x30`) is zero-hang.

- Bounds contract: `regs[1] = W_in` and `regs[2] = H_in` must satisfy `W_in >= KW` and `H_in >= KH` (`KW = ((regs[8] >> 24) & 0xFF) + 1`, `KH = ((regs[8] >> 16) & 0xFF) + 1`); passing `H_out < KH` underflows hardware loops and hangs `core_st = 0x001b0000` (guarded statically in `verify_probe_scoreboard`).
- Slots: `regs[0]` = `(mode << 12) | lut_line` (`0x2000` MaxPool, `0x0000` DWConv/copy, `0x3000` `fl=0x30`); `regs[1] = W_in`; `regs[2] = H_in`; `regs[3] = src_sram`; `regs[4] = dst_sram`; `regs[5..6]` = in/out row stride tiles; `regs[7]` = pad/shift (`0x9` AvgPool div-4); `regs[8] = ((KW-1)<<24) | ((KH-1)<<16) | ((SW-1)<<8) | (SH-1)`; `regs[9]` = aux mode/multiplier.
- `flags`: `0x00` 2-D strided copy, `0x10` MaxPool, `0x18` AvgPool, `0x80` 3x3 DWConv (`0xFF48`), `0x30` elementwise/reduction (`17`-line `0xFF48`, `r63 = 0x0001_0001`).

### `SFU_EXEC` (`0x18..0x1B`)

Zero-hang across all 6 modes (`p2_13..p2_16c`): `regs[0]` = `0xFF48` line index (`0xFFFF` for zero-fill), `regs[1]` = width/bytes, `regs[2]` = height (`1` for 1-D), `regs[3]`/`regs[4]` = src/dst ActSRAM, `regs[5]`/`regs[6]` = in/out stride, `regs[7..9]` = aux. `flags`: `0x12` zero-fill (64/64 exact), `0xF3` 17-line `0xFF48` LUT, `0xE0` + `VEC 0x30` + `0xE8` 3-stage Norm/Softmax pipeline, `0x08`/`0x48`/`0x68` Qwen2.5-family elementwise/requant ops.

## Native payload formats

### `0xFF4C` weight packing (`W8`, `W4`, `W2`)

Native tile size is `64` OC x `64` IC (`crates/mxcc-quant/src/pack.rs`):

- `W8` (`regs[6] = byte_off << 10`): `[OC/64, IC/64, KH, KW, 64_ic, 64_oc]` (`4,096 B`/tile). Multi-tile linears (`IC >= 128`) interleave even/odd `ic_blk` (`[0, 2, ..., 1, 3, ...]`) per 32-block (`2,048` IC) super-tile for Bank A/B ping-pong.
- `W4` (`OC_pair_B32`, `regs[6] = (byte_off << 11) | 0x4000`): `2,048 B`/tile (`32 B`/IC lane); byte `ii * 32 + c` packs signed 4-bit two's complement `[-8, 7]` (`mxcc-quant` emits `[-7, 7]`): low nibble = even OC `2*c`, high nibble = odd OC `2*c + 1`.
- `W2` (`regs[6] = (byte_off << 12) | 0x8000`): `1,024 B`/tile (`16 B`/IC lane); byte `ii * 16 + c` packs 4 OCs `4*c..4*c+3` LSB to MSB in 2-bit two's complement (`00=0`, `01=+1`, `10=-2`, `11=-1`; silicon-confirmed bit-exact on `p2_03f/g`).

### `0xFF44` post-MAC parameters (512 B standard, 640 B inline PWL LUT)

Eight channel-planar 64-byte stripes per 64 OCs (10 stripes with inline PWL LUT):

| Byte offset | Stripe | Content |
| --- | --- | --- |
| `+0x000 .. +0x0BF` | `0..2` | 24-bit signed accumulator bias (`i24`, planar `b0[64]`, `b1[64]`, `b2[64]`) |
| `+0x0C0 .. +0x13F` | `3..4` | Unsigned Q0.16 positive multiplier (`[32768..65535]`, planar `lo[64]`, `hi[64]`) |
| `+0x140 .. +0x1BF` | `5..6` | Unsigned Q0.16 negative multiplier (`[32768..65535]`, planar `lo[64]`, `hi[64]`) |
| `+0x1C0 .. +0x1DF` | `7` (`[448..479]`) | Packed 4-bit per-channel relative shift nibbles (`0..15`): `(odd_nib << 4) \| even_nib` |
| `+0x1E0 .. +0x1EF` | `7` (`[480..495]`) | Zeros, or packed 2-bit per-channel PWL LUT selectors (`0..3`) when `byte[496] & 0x80` is set |
| `+0x1F0` (`496`) | `7` (`byte[496]`) | `base_shift_hw = blk_min_sh + 23` (`+8` for `O16`), OR'd with `0x80` to enable inline LUT |
| `+0x200 .. +0x27F` | `8..9` (optional) | 4 x 16 PWL activation LUT (`128 B`, `MAC_EXEC fl=0x03`): LE 16-bit `(y0_q2 << 6) \| (slope & 0x3F)`, indexed by `((x_i8 as u8) >> 4) & 0xF`, Q2 round-half-up `(y_q2 + 2) >> 2` |

Effective post-MAC scaling: `eff_scale = mult_u16 * 2^-(byte[496] + nib - 7)` (`- 15` for `O16`; unity for O8 at `mult_u16 = 32768, nib = 0, byte[496] = 22`). When per-channel exponents in a 64-OC block span more than `15`, `encode_post_mac_params_per_channel()` clamps `nib` to `15` and rescales `mult_u16` downward.

### `0xFF48` VEC/SFU coefficient and depthwise records

- Depthwise Conv2D (`VEC fl=0x80`, `p2_09` 256/256 exact): `512 B` post-MAC stripes (or `640 B` with inline PWL LUT) followed by `KH * KW` tap-major 64-byte signed INT8 weight rows.
- 17-line nonlinear records (`VEC fl=0x30`, `SFU fl=0xF3`): `1,088 B` (`17 x 64 B`) with 64-lane-replicated coefficients in lines `+0..+15` and Stripe-7 in line `+16`.
- 8-line / 9-line SFU records (`SFU fl=0x08`, `fl=0x48`): `512 B` / `576 B` with `regs[0]` indexing Stripe-7 and per-channel multipliers at lines `+4/+6` (`0x08`) or `+5/+7` (`0x48`).

### `0xFF14` IMEM bootstrap, engine init, and `Global4` / `Global8` gang-dispatch

- 128-byte `0xFF14` bootstrap: 9 active words (`BRANCH 0x40`, `MOVI`, `NOP_STALL`, `MOVI_PAIR`, `MOVI`, `DEP`, `DMA_LOAD`, `FENCE`, `BRANCH 0x08`) copy `0xFF40` into IMEM and preserve a re-entry branch. Older `> 128 B` (e.g., `320 B`) bootstraps overwrite themselves and must be reloaded per dispatch.
- 48-word `single_core_engine_init()` primes two dummy MAC cycles (`flags = 0x20`), one `VEC`, and one `SFU` cycle, drains `0x0278`, and primes `ch=0x9`; Single streams follow with `CTRL_77 r45=0`, `CTRL_77 r44=1`, and `MOVI r5, 0`. The 6-word epilogue drains `u=5`, rings `0x0081_FFC0` via `u=1`, and ends with `FENCE` + 7 `HALT`.
- `Global4` (1 doorbell) and `Global8` (2 doorbells) gang-dispatch (`p2_18..p2_20` bit-exact): on cold start (word-8 `DEP(0x0001, 0x0001)`), each Cluster Global Core (`0x0880_0000`) broadcasts 4 KiB-padded `0xFF44` pages to `0x0B90_0000` and loads all 4 Local Core IMEMs (`0x0080_0000..0x0380_0000`) via `dma_2d(u=0, bs=8, bd=1)`. On every run, it syncs 4 KiB `0x08C0_0000 -> 0x0BC0_0000`, kicks local cores via `((0x10 << 24) | (0x30 << 16) | 0x08) + (c << 8)`, exchanges intra-cluster `0x70` barriers (`0x0021/0x0000`, `0x0010/0x03C8`, `0x03D0/0x0011`, `0x0011/0x03D0`), and rings the cluster doorbell. `Global8` adds inter-cluster `0x0410` barriers at start and completion. `mxcc validate` enforces `GLOCAL` `u=1` Weight SRAM `CTRL_70` fencing (`04000000_08400042 -> DMA_2D(u=1) -> 70000000_08400840 -> 04000000_00420840 -> DMA_SYNC(u=1)`) and body Param SRAM `u=4` drain + `u=1 -> u=3` handoff.

### Single-mode MXQv7 compliance after `Global4`/`Global8`

A Single stream dispatched right after `Global4`/`Global8` stalls (`core_st = 0x001B_0000`, `toggle = 0`) if it violates four invariants enforced by `mxcc validate` (`85/85` Phase-1 and `21/21` Layer-0 sweeps pass cold, after `Global4`, and after `Global8`):

1. `@RLC`/`@INB` region kinds map `Weights` to `5`/`6`, `Params`/`Lut`/`Instructions` to `6` (never `3`/`4`), and 4 KiB-align I/O regions (`1`/`2`).
2. `SRAM_08` declares `ch=0x9` before `ch=0xd` (order `9, a, d, e`).
3. Cold `u=1` Param SRAM loads (and post-init single-line Param loads without a prior cold load) set `r54 = 0x0060_0040` and transfer `4096 B` pages (`>= 4096 B`).
4. Streams using `single_core_engine_init()` emit adjacent `CTRL_77 r45=0`, `CTRL_77 r44=1`, and (when present) `MOVI r5, 0` immediately after `engine_init`.

### 16-bit activations (`A16` / `O16`) and batched `M >= 1` GEMM

Hardware `A16` inputs and `O16` outputs match live MLA100 silicon bit-exact across `A8->O8`, `A8->O16`, `A16->O8`, `A16->O16` for `W8` and `W4` (`30/30` Phase-2A probes in `0.35 s`, `0` faults):

- Encoding (`PL_HL_S8S8`): each 64-channel tile is `128 B` as two planar 64-byte signed slices (`hi_s8[64]`, `lo_s8[64]`), decoding as `V = 256 * hi_s8 + lo_s8` over `[-32768, +32639]`. Encoding clamps `V`, sets `hi = ((V + 128) >> 8) as i8`, and `lo = (V - 256 * hi) as i8`.
- Control registers: `regs[0]` ORs `0x2000` (`A16`) and `0x1000` (`O16`); `r63 = ((out_is_16 ? m_rows : 0) << 16) | (in_is_16 ? m_rows : 0)` (giving `0x0001_0001` at `M = 1` and `HI -> LO` stride `m_rows` in 64-byte tiles for batched `M >= 1` GEMM); `regs[9]` is `0` (`A8`), `0x0000_0080` (single-tile `A16`), or `0x0001_0080` (dual-bank `A16`).
- Numerics: `A16` enters the MAC directly (`d_in = 0`); `O16` adds `+8` to `byte[496]` (`exp = byte[496] + nib - 15`, unity at `30`). Accumulators saturate at signed 30-bit bounds `[-2^29, 2^29 - 1]`, sign selection runs after adding `i24` bias, and post-MAC scaling rounds halves toward `+infinity` (`(acc * mult + 2^(exp-1)) >> exp`) on both silicon and `AriesVm`/`CpuSim`.
- `M = 1` decode latency: `256x256` W8/W4 runs in `51 us` (A8) vs `51-52 us` (`A16->O16`); `1024x1024` W4 runs in `71 us` (A8) vs `72 us` (`A16->O16`).

### `0x8003` tensor boundary format

`@IPT`/`@OPT` tensors with `dtype_code = 0x8003` use little-endian IEEE-754 binary16 (`f16`, 2 B/element), flat `[seq_len, channels]` for 1-token/static tensors and 64-channel `tiled64` `[C / 64, seq_len, 64]` (128-byte slices) for multi-token multimodal tensors.

## Relocations (`@RLC` / `@INB`)

Relocation tables patch 64-bit words at `byte_offset = word_index * 8`: `L0` adds `delta_lo` to `MOVI` (`0x20`) `lo`, `L1` adds `bank_delta` to `DMA_LOAD` `bank_src` (`lo[11:8]`), and `L2` adds `bank_delta` to `DMA_STORE` `bank_dst` (`lo[3:0]`).

## What is still open

1. Exact `0xFF48` polynomial coefficient scaling for `VEC fl=0x30` and `SFU fl=0x08/0x48/0x68/0xE0/0xE8/0xF3` (needed for on-NPU `RMSNorm`, `Softmax`, `SiLU`, and `GELU`).
2. `MAC_EXEC fl=0x08` upsample tap mapping (`p2_05b`) and `regs[6] = 0xC000` weight unpacking (`p2_03e`).
3. Full sub-opcode maps for `0x54`/`0x56` `PARAM_CFG` and `0x30`/`0x32` `LOOP_AGEN`.
4. On-chip dynamic KV-cache attention emission reading BAR4 `@RMI` (`seq_len`, `cache_end`) inside compiled MXQv8 streams.
5. Exhaustive 24-bit bias saturation corner sweeps.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
