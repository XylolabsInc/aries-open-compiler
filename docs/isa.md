<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# 64-bit ARIES instruction set architecture (decoded reference)

Decoded reference for the 64-bit Mobilint ARIES (MLA100 / `aries-rb`) ISA. It covers the hardware scoreboard, the native payload formats (`0xFF4C`, `0xFF44`, `0xFF48`, `0xFF14`, `0x8003`), Single-mode MXQv7 compliance, `Global4`/`Global8` cluster gang-dispatch, relocation patching, and open fields.

Sources: `crates/mxcc-isa/src/isa.rs`, `crates/mxcc-isa/src/validate.rs`, `crates/mxcc-quant/src/pack.rs`, and `crates/mxcc-target/src/{gemm,probes,probes_p2}.rs`.

## Scope

This is the instruction set of the NPU cores, local and global. It is Mobilint's own 64-bit format, not RISC-V. The die also has a separate RISC-V CPU block (Mobilint, ISSCC 2026), which this reference does not cover.

Mobilint lists 1, 2, 3, 4 and 8-bit weights and 8 and 16-bit activations for its NPU ([NPU architecture](https://www.mobilint.com/products/npu-architecture)). This reference decodes 8, 4 and 2-bit weights and 8 and 16-bit activations. The `MAC_EXEC` weight-width field has no 1-bit or 3-bit code ([`regs[6]`](#mac_exec-0x100x13)); whether those widths exist in another field is open.

## Word format and register file

Instructions are fixed-width 64-bit little-endian words `(lo: u32, hi: u32)` with the major opcode byte in `hi[31:24]`.

- Scalar register file: 64 32-bit registers `r0..r63`. `r0` is hardwired zero and `r1` is used as constant `1` in single-line 1-D DMA (`dma_load_1d_contig` / `dma_store_1d_contig`). `MAC_EXEC`, `VEC_EXEC`, and `SFU_EXEC` address `r0..r31` via ten 5-bit register fields.
- Hardware-reserved implicit registers (`r48..r63`):
  - `r48..r53`: MAC input release (`r51=1, r48=addr, r52=bytes`) and output commit (`r50=1, r49=addr, r53=bytes`) descriptors.
  - `r54..r57`: DMA/VEC/SFU SRAM base (`r54`/`r55`) and byte-length (`r56`/`r57`) descriptors.
  - `r58..r61`: MAC activation input/output SRAM bases (`r58`/`r59`) and row byte strides (`r60`/`r61`).
  - `r62`: `SRAM_08` / DMA slot selector.
  - `r63`: packed 16-bit tile width counts (`(out_tiles_minus_1 << 16) | in_tiles_minus_1`; `0` = single 64-byte tile, `0x0001_0001` = two 64-byte tiles / 128 B on `VEC`/`SFU`).
  - `r5`: hardware-reserved `SRAM_08 ch=0xd` OC-tile slot index consumed by `MAC_OUT`.
- Program counter: byte-addressed, 8-byte aligned (`BRANCH` / `BEQ` / `BLT` encode `target_byte_pc` directly in `lo`).

## Local and global core SRAM map

Confirmed on MLA100 silicon across the silicon micro-probes (`17/17`, plus `85/85` cold/Global4/Global8 gate passes) and the 30-probe `P2` gate (`20` pass, `10` diagnostic, `0` fail across cold, after-`Global4`, and after-`Global8` passes):

- Ten `P2` diagnostics skip the full-buffer cosine gate. These include P2-03e and P2-05b (resident MAC and horizontal expansion), P2-11 (VEC `0x30`), P2-12 (strided copy with retained gaps), P2-13 (zero fill), P2-14, P2-15 and P2-16a/b/c. See [ordered replay](char-suite/w5-format.md) for byte-level coverage.

| Core address | Constant | Role |
| --- | --- | --- |
| `0x0000_0000`, `0x0010_0000`, `0x0020_0000` | `SRAM_ACT_0A`, `1A`, `2A` | Activation SRAM Bank A slots (inputs, intermediate activations, MAC/VEC/SFU outputs) |
| `0x0030_0000`, `0x0040_0000`, `0x0050_0000` | `SRAM_ACT_0B`, `1B`, `2B` | Activation SRAM Bank B slots (double-buffered ping-pong) |
| `0x0060_0040` | `SRAM_DUMMY_SCRATCH` | Scratch address for idle MAC ports in the start-up and for `r54` in the completion |
| `0x0080_0000` | `SRAM_IMEM_BASE` | Local core instruction memory (within a cluster, local cores 0..3 map to `0x0080_0000 + (c << 24)`) |
| `0x0081_FFC0` | `SRAM_DONE_DOORBELL` | Local completion doorbell written by the completion code, after which the on-chip RISC-V flips the core's bit in `NPU_DONE_TOGGLE` (comment in Mobilint's GPL Linux driver 1.15, `pci.c`) |
| `0x0090_0000` | `SRAM_PARAM_BASE` | `0xFF44` post-MAC parameter SRAM (`64 KiB` / `128` 512 B OC-tiles per chunk; inline LUT at `+0x200`) |
| `0x00A0_0000` | `SRAM_LUT_BASE` | `0xFF48` VEC/SFU coefficient, DWConv weight, and lookup-table SRAM |
| `0x00B0_0000`, `0x00B2_0000` | `SRAM_WEIGHT_B0`, `SRAM_WEIGHT_B1` | Double-buffered Weight SRAM banks (`B0`/`B1` ping-pong, `128 KiB` stride) |
| `0x0880_0000` | `SRAM_GLOBAL_IMEM_BASE` | Cluster Global Core instruction memory (host BAR4: Cluster 0 `0x1_0880_0000`, Cluster 1 `0x1_1880_0000`) |
| `0x08C0_0000`, `0x0BC0_0000` | `SRAM_GLOBAL_SCRATCH`, `SRAM_BCAST_SCRATCH` | Cluster Global Core scratch and its broadcast window to all Local Cores |
| `0x0900_0000` | `SRAM_CLUSTER_L2_BASE` | Cluster memory, a 16 MiB address window per cluster. The open driver refuses host DMA into it; BAR4 mappings still reach it. A `Global4` controller DMA read at offset 0 never completed on the card (500 ms timeout), so `mxcc-sim` refuses every access to this window |

## Hardware scoreboard (`0x00`, `0x02`, `0x04`, `0x05`, `0x06`)

Asynchronous execution units (DMA load/store, MAC engines, VEC, SFU, internal sync units, and `0x70` cluster barrier) synchronize through immediate dependency words `DEP_FIRST` (`0x04`), `DEP_MID` (`0x05`), `DEP_LAST` (`0x06`), and dynamic register-sourced dependency words `DYN_DEP` (`0x00`/`0x02`):

```text
Immediate DEP (0x04/0x05/0x06):
  hi = (opcode << 24) | ((ch & 0xF) << 20) | (flags & 0x000F_FFFF)
  lo = ((SIGNAL as u32) << 16) | (WAIT as u32)

Dynamic DEP (0x00/0x02, silicon-confirmed by p2_06_dyn_dep_00_02_cmov 128/128 exact):
  hi = (opcode << 24) | ((ch & 0xF) << 20)
  lo = ((r_sig & 0x3F) << 18) | (r_wait & 0x3F)
```

| Bitmask | Constant | Hardware Unit / Barrier |
| --- | --- | --- |
| `0x0001` | `DEP_MAC0` | MAC bit 0 |
| `0x0002` | `DEP_MAC1` | MAC bit 1 (`DEP_MAC_ENG = 0x0003`) |
| `0x0004` | `DEP_MAC_OUT` | MAC post-processor output stage |
| `0x0008` | `DEP_VEC` | Vector / pool unit (`0x14`) |
| `0x0010` | `DEP_SFU` | Special function unit (`0x18`) |
| `0x0020` | `DEP_DMA_ACT_LOAD` | DMA unit 0 (DDR -> Activation SRAM) |
| `0x0040` | `DEP_DMA_SYS_LOAD` | DMA unit 1 (DDR -> IMEM / Param / LUT / Weight SRAM) |
| `0x0100` | `DEP_SYNC_ACT_MAC` | Sync unit 3 (Activation SRAM -> MAC barrier) |
| `0x0200` | `DEP_SYNC_MAC_OUT` | Sync unit 4 (MAC -> Activation SRAM / DMA store barrier) |
| `0x0400` | `DEP_DMA_STORE` | DMA unit 5 (Activation SRAM -> DDR) |
| `0x0800` | `none` | Local-core `0x70` cluster barrier channel (`Global4` / `Global8`) |
| `0xC000` | `DEP_SRAM_REGION` | `SRAM_08` region bits |

On `DEP ch=0x3` (MAC post-processor), bit 18 (`DEP_CH3_COMMIT_FLAG = 0x04_0000`, `hi = 0x0434_0000` / `0x0634_0000`) selects final INT8 commit to Activation SRAM on the last K-accumulation pass (probes `02a..02c`, `05..06`).

### MAC feed and weight credits

A MAC runs one step per row and K tile. The activation feed (bit 0, channel 9), the weights (bit 1, channel 5) and the post-MAC stage (bit 2, channel 3) each take the FIRST word of their channel on the first step, MID on the ones between and LAST on the last. A MID word holds for later MACs that do not write it.

The start-up of a stream has to leave these units in step. A card probe on 2026-12-22 (`fw 1.2.8`) used a start-up whose first feed step did not wait for the weights. That left one spare credit, every activation step met the weight tile of the step before it, and the output was wrong without a fault. `mxcc_isa::mac_pairing` counts the credits from the entry of a stream to its first real MAC.

| Start-up | `mxcc validate` | VM |
| --- | --- | --- |
| Feed ahead of the weights, or a MAC step that waits for a credit nobody signals | Error | Refused |
| A `DMA_SYNC` that waits for a credit nobody signals, in a single-core stream | Error | Refused |
| No-op MACs but no no-op of VEC or SFU, in a stream that uses that unit | Error | Refused |
| No weight bank free for the next load. Results stay exact, but one 4096 x 4096 GEMM took 590 µs instead of 340 | Warning | Runs |
| A branch or a register-sourced dependency word before the first real MAC, so the credits cannot be counted | Warning | Runs |

`r54` names the SRAM region of a DMA and keeps its value into the next warm call. A stream that has written `r54` must point it outside activation SRAM (`0x000000` to `0x5fffff`) before it drains the stores with a `u5` sync and before it rings the doorbell. No program ran on the card without that, so the VM refuses it as unproven, and so does the validator in streams with a MAC. Both start each call as if `r54` had not been written.

## Opcode table

| Opcode (`hi[31:24]`) | Mnemonic | Status | Decoded Encoding and Semantics |
| --- | --- | --- | --- |
| `0x00`, `0x02` | `DYN_DEP` | Silicon-confirmed (`p2_06` 128/128) | Register-sourced scoreboard descriptor: `sig = r[lo[23:18]]`, `wait = r[lo[5:0]]`, `ch = hi[23:20]` |
| `0x04`, `0x05`, `0x06` | `DEP_FIRST`, `DEP_MID`, `DEP_LAST` | Silicon-confirmed | Immediate scoreboard dependency descriptor `lo = (SIGNAL << 16) \| WAIT`; channel `hi[23:20]`, flags `hi[19:0]` |
| `0x08` | `SRAM_08` | Silicon-confirmed (channels `0x0, 0x3, 0x4, 0x7, 0x9, 0xa, 0xd, 0xe`) | Activation SRAM region word: `hi = 0x0800_0000 \| (ch<<20) \| (r_slot<<14) \| (r_um<<8) \| (r_z<<2) \| (r_addr>>4)`, `lo = ((r_addr&0xF)<<28) \| (r_len<<22) \| 0x0801`. Channels: `0x0/0x3` VEC in/out (`0x0`/`0x8`), `0x4/0x7` SFU in/out (`0x10`/`0x0`), `0x9` `u=0` ActLoad (`0x20`), `0xa/0xb` `u=3` Act->MAC (`0x0`/`0x100`), `0xd` `ch=0x3` MAC out (`0x4`), `0xe` `u=5` Store (`0x400`) |
| `0x0C` | `DMA_2D` / `DMA_SYNC` | Silicon-confirmed | 6-reg 2-D strided DMA: `hi = 0x0C00_0000 \| (u<<21) \| (r_src<<15) \| (r_sstr<<9) \| (r_len<<3) \| (r_lines>>3)`, `lo = ((r_lines&7)<<29) \| (r_dst<<23) \| (r_dstr<<17) \| (bank_src<<8) \| bank_dst`. Banks: `8` = DDR, `0` = local SRAM, `1` = cluster SRAM/IMEM. `DMA_SYNC(u)`: `hi = 0x0C00_0000 \| (u<<21)`, `lo = 0x0001_0000` |
| `0x10..0x13` | `MAC_EXEC` | Silicon-confirmed (Linear/1x1 W8/W4/W2, ReLU, PWL LUT, 3x3 s=1/s=2 Conv2D) | 10-register MAC (`bits[63:58] = 0b000100`); details below |
| `0x14..0x17` | `VEC_EXEC` | W1 `0x00` and `0x18` exact, `0x10`, `0x12` and `0x38` exact in their measured forms, `0x30` partially decoded | 10-register vector/spatial engine (`bits[63:58] = 0b000101`) |
| `0x18..0x1B` | `SFU_EXEC` | W1 and W5-family replay exact for defined outputs | 10-register special function unit (`bits[63:58] = 0b000110`) |
| `0x20` | `MOVI` | Silicon-confirmed | `r[hi[5:0]] = lo` (relocation `L0` target) |
| `0x24` | `MOVI_PAIR` | Silicon-confirmed | `r[hi[11:6]] = lo[31:16]; r[hi[5:0]] = lo[15:0]` |
| `0x2C`, `0x2E` | `MOV_PAIR`, `MOV_REG` | Silicon-confirmed | Register-to-register move (`0x2E`: `rd = hi[5:0], rs = lo[31:26]`; `0x2C`: dual move) |
| `0x30`, `0x32` | `LOOP_AGEN` | Major op confirmed | Function not established |
| `0x48`, `0x49` | `ALU_IMM` | Silicon-confirmed (`p2_07` 64/64: `+`, `-`, `*`, `&`, `<<`, `>>`) | `0x48` `hi[23:20]` subop (`0x0/0x1` add, `0x2` shl, `0x4` shr, `0x8/0x9` mul, `0xa` and), `rs = hi[11:6]`, `rd = hi[5:0]`, `imm = lo`; `0x49` is `sub_imm` (`rd = r[rs] - lo`) |
| `0x4C`, `0x4D`, `0x50` | `ALU_REG` | Silicon-confirmed (`p2_07` 64/64: `0x4c` add/mul, `0x4d` sub) | `0x4c` `hi[23:18]` (`0x00` add, `0x20` mul), `rs2 = hi[17:12]`, `rs1 = hi[11:6]`, `rd = hi[5:0]`; `0x4d` is `sub_reg` (`rd = r[rs1] - r[rs2]`) |
| `0x54`, `0x56` | `PARAM_CFG` | Major op confirmed | Function not established |
| `0x68` | `BRANCH` / `NOP_STALL` | Silicon-confirmed | Unconditional jump to byte-PC `lo`; `0x6800_0040_0000_0000` is `NOP_STALL` |
| `0x6A`, `0x6B` | `BEQ`, `BLT` | Silicon-confirmed | Conditional branch (`r[hi[11:6]] == / < r[hi[5:0]]` -> `target_byte_pc = lo`); drives `BR_6b` hardware GEMM loops |
| `0x6C` | `FENCE` | Silicon-confirmed | Our programs place it after the program-load DMA in the loader, after the entry branch and after the doorbell write; it hung inside a counted loop |
| `0x70` | `GLOBAL_70` | Silicon-confirmed (`p2_17`, `p2_18` 256/256, `p2_19`, `p2_20`) | Cluster barrier: `hi = 0x7000_0000 \| sub`, `lo = (sig << 16) \| wait`; synchronizes Cluster Global Core with its 4 Local Cores |
| `0x77` | `CTRL_77` | Silicon-confirmed (`p2_07`, Single cold-start) | Function not established. `hi = 0x7700_0000 \| (reg & 0x3F)`, `lo = mode`; Single streams emit `7700002d_00000000` (`r45=0`) and `7700002c_00000001` (`r44=1`) right after the start-up |
| `0x7C` | `HALT` | Silicon-confirmed | Program terminator (7 consecutive `0x7C00_0000_0000_0000` words on local core; 9 on global core) |

## Unified 3-engine 10-register format (`MAC`, `VEC`, `SFU`)

All three compute engines (`MAC_EXEC = 0x10..0x13`, `VEC_EXEC = 0x14..0x17`, `SFU_EXEC = 0x18..0x1B`) share one 64-bit encoding: `bits[63:58] = op6` (`0b000100` MAC, `0b000101` VEC, `0b000110` SFU), ten 5-bit register indices `regs[0..9]` packed at `shift = 53 - i * 5` (`r0..r31`), and an 8-bit mode `flags` byte in `lo[7:0]`.

### `MAC_EXEC` (`0x10..0x13`)

`flags` byte (`lo[7:0]`): `0x00` = linear/Conv2D, `0x01` = fused ReLU (`p2_01` 64/64 exact), `0x03` = fused 640 B inline `0xFF44` PWL activation LUT (`p2_02` 64/64 exact with round-half-up), `0x08` = 2x spatial upsample/transposed conv (`p2_05b` active, `cos=0.886`), `0x20` = engine-init dummy cycle.

| Slot | Bits | Register Contents |
| --- | --- | --- |
| `regs[0]` | `[57:53]` | Bits 11:0 point to the `0xFF44` record in 64 B Param SRAM lines. Bits 12 and 13 select O16 output and A16 input. Bit 14 reads a [shift table](#input-shifts) from the line after the one in bits 31:16; without it those bits do nothing |
| `regs[1]` | `[52:48]` | `H_out` (`M` for 1-D linear; `W_in` on stride-2 Conv2D, confirmed by `p2_05a`) |
| `regs[2]` | `[47:43]` | `W_out * K_tiles_this_pass` (`K_tiles_this_pass` for 1-D linear; `H_in` on stride-2 Conv2D, divided by `stride_h` in hardware) |
| `regs[3]` | `[42:38]` | K-accumulation progress (`0` on Pass 1 / single-pass; `total_K_tiles - 1` on final pass) |
| `regs[4]` | `[37:33]` | `oc_tile` index (`0 .. N/64 - 1`, or `OC` in single-tile Conv2D) |
| `regs[5]` | `[32:28]` | Total `K` input channels (multiple of 64) |
| `regs[6]` | `[27:23]` | Bits 15:14 select precision. W8 = `byte_off << 10`, W4 = `(byte_off << 11) \| 0x4000` and W2 = `(byte_off << 12) \| 0x8000`. Bit 13 has no effect on the W5W pairs. `0xC000` and `0xE000` on the P2-03e geometry use [resident lines 96 to 127](char-suite/w5-format.md#mac-r26). |
| `regs[7]` | `[22:18]` | Conv2D padding config `(pad_top << 24) \| (pad_bottom << 16) \| (pad_left << 8) \| pad_right` (`0x0101_0101` silicon-confirmed by `p2_04` 1024/1024 exact; `r0 = 0` for 1x1 / linear) |
| `regs[8]` | `[17:13]` | Linear: `((K_tiles_this_pass - 1) << 16)`. Conv2D: `((KH-1)<<24) \| ((KW-1)<<16) \| ((SH-1)<<8) \| (SW-1)` (`0x0202_0000` silicon-confirmed for 3x3 s=1 by `p2_04` 1024/1024 exact) |
| `regs[9]` | `[12:8]` | Activation config (`r0 = 0` for INT8; `0x0080` bit-7 alone keeps INT8 behavior per `p2_03d`; full A16 requires dual-bank activation pass). Bits 15:11 are a [shift](#input-shifts) |

#### Input shifts

Card probes on 2026-12-22 (`fw 1.2.8`) measured two shifts that act before the post-MAC record. `AriesVm` reproduces every readback.

- With bit 14 of `regs[0]` set, a pass reads 64 bytes. The low two bits of byte `i` shift input `i` right before the multiply. The high nibble of byte `16q` shifts the dot product of inputs `16q` to `16q + 15` right before it joins the accumulator. Both round down. The four chunk shifts hold for all K tiles and all 64 outputs of the pass, and each pass can read its own table. On A16 input the chunk shift acts on the high and the low plane separately.
- Bits 15:11 of `regs[9]` hold a shift of 1, 2, 4 or 8 in the probes. On A8 input the second pass of a two-pass chain shifts the sum it receives before it adds its own tiles. On A16 input only the first tile to enter a cleared accumulator is shifted, which is slot `floor((n - 1) / 2)` of the first pass. Chains of two, four and ten passes with the same value on every pass agree on that.

The VM accepts only the forms that ran, all with `flags = 0`, and refuses the rest:

| Shift | Forms that ran |
| --- | --- |
| Table, A8 input | W4, O16 output, 8 rows, one K tile in one pass |
| Table, A16 input | W8, O16 output, one row, dual-bank passes of 8 K tiles. An input shift that would drop bits of a nonzero high plane is refused |
| `regs[9]`, A8 input | W2, O8 output, one row, on the second and last pass |
| `regs[9]`, A16 input | W8 or W4, O16 output, 1, 2 or 4 rows, the same shift on every pass of a chain of two or more. A shift that would drop bits of the high plane's dot product is refused |

The two A8 forms also ran on replayed MACs (`r51 = 0`) on a single core, the table at K = 64 and `regs[9]` at K = 256. Rule 5b refuses every other replay with a shift.

Two card probes (`fw 1.2.8`, 2026-12-21) measured what the width field does:

- The width can change inside one K-accumulation chain. With each layer-0 projection of Qwen3-1.7B stored as a W4 plane followed by a W2 plane in a single chain, all four projections matched `CpuSim` exactly at 64 rows, cold and warm. The accumulator is not reset at the width switch, so a 6-bit weight can be built from a W4 and a W2 plane. A second probe ran the same projections at one row (every decode wave) and a W6 `lm_head` through the decode argmax path, again exact cold and warm. `mxcc compile-llm --bits-map` emits these W6 projections and `aries-open-runtime` stages their `[4q ; q]` inputs; see the W6 planes entry under the weight formats below.
- Code `0b11` (`0xC000`, `0xE000`) is not a width. Copies of `p2_03a` and `p2_03e` that load 32 KiB (8 x 4,096 B) of known tag bytes (4 controls, 18 probes with code `0b11`) showed it reads fixed weight-SRAM lines by the W5b2 rule in [w5-format.md](char-suite/w5-format.md#mac-r26), with offset bit 16 or 19 set or clear, and none of the predicted 1-bit or 3-bit decodings matched. A 3-bit tile (1,536 B) is not `4,096 >> code` for any code either, so this field holds only W8, W4 and W2.

### `VEC_EXEC` (`0x14..0x17`)

Silicon-confirmed across `p2_08a` (1x1 copy 64/64), `p2_08b` (3x1 s=2 MaxPool 256/256), `p2_09` (3x3 DWConv 256/256), `p2_10` (4x1->1x1 AvgPool 64/64), `p2_12` (2-D strided copy 256/256 active pixels), and `p2_11` (`fl=0x30`, zero-hang):

- Hardware bounds contract: `regs[1] = W_in` and `regs[2] = H_in` must satisfy `W_in >= KW` and `H_in >= KH` (where `KW = ((regs[8] >> 24) & 0xFF) + 1`, `KH = ((regs[8] >> 16) & 0xFF) + 1`). Passing `H_out < KH` causes an unsigned hardware loop underflow and hangs `core_st=0x001b0000` (statically guarded in `verify_probe_scoreboard`).
- Register slots: `regs[0]` = `0xFF48` line / mode (`(mode << 12) | lut_line`, e.g., `0x2000` MaxPool, `0x0000` DWConv/copy, `0x3000` `fl=0x30`); `regs[1] = W_in`; `regs[2] = H_in`; `regs[3] = src_sram`; `regs[4] = dst_sram`; `regs[5] = in_row_stride_tiles`; `regs[6] = out_row_stride_tiles`; `regs[7]` = padding / shift (`0x0000_0009` for AvgPool div-4); `regs[8] = ((KW-1)<<24) | ((KH-1)<<16) | ((SW-1)<<8) | (SH-1)`; `regs[9]` = aux mode / multiplier (`0x1` AvgPool mult=1; `0x0a00_0001` `fl=0x30`).
- The aries-offload windows of 2026-12-21 measured three more flags, each with W, steps, pad and kernel words fixed as run. `0x10` writes byte `d` of key row `h` (64 B at `src + 64h`) to `dst + 64d + h`, so each row becomes one column of a 64 x 64 byte tile counted from `dst`, and leaves every other byte alone (columns 1 to 63, one or two rows). `0x12` does the same from an aligned `dst` and zeroes the rest of the tile (1, 17 and 64 rows). `0x38` (LUT word `0x3000`, W = 1, pad word `0x2000`, kernel word `(K << 24) | 0x10000`) takes H rows of 16-bit values, a high plane at `src + 64h` and a low plane `r63 & 0xffff` lines later, and writes each row's first K values in descending order followed by zeros, with the same layout at `dst` and plane distance `r63 >> 16` (H = 7, K = 1, 17, 37 and 64). The VM refuses other operand forms of these flags.
- P2-08a/b and P2-12 use `0x00` for copy, MaxPool and strided copy. P2-09 and P2-10 use `0x18` for depthwise Conv2D and AvgPool. P2-11 `0x30` has a measured [two-value response](char-suite/w5-format.md#vec-30) with `r63 = 0x0001_0001`. It loads four LUT lines. Resident lines 5 and 7 also affect the result.

### `SFU_EXEC` (`0x18..0x1B`)

The W1 P2-13 through P2-16c carriers exercise the following modes.

- `regs[0]` selects the first 64-byte `0xFF48` line (or `0x0000_FFFF` for zero-fill). For measured binary descriptors, `regs[1..2]` are width and height, `regs[3..4]` are X and destination, `regs[5..6]` are strides, and `regs[7..8]` select Y and its stride. Y aliases the destination.
- `0x12` clears ActSRAM. `0xF3` applies a piecewise linear table. `0x08/48/68` multiply with different plane counts. The P2-15 sequence adds with `0xE0`, runs VEC `0x30` and finishes with `0xE8`. [W5b2 and W5c](char-suite/w5-format.md#e0-and-e8) constrain the E0 recurrence and final bias. W5d confirms E8 products within its measured gain and shift ranges. General row normalization remains open.

## Native payload formats

### `0xFF4C` weight packing (INT8, W4 adjacent OC pairs, and native W2)

Native weight tile size is `64` output channels x `64` input channels (`crates/mxcc-quant/src/pack.rs`, silicon-confirmed by probes `03..11`, `p2_03b/f/g`); this reference has not established how the physical MAC array behind it is organized:

- INT8 (`W8xA8`, `regs[6] = byte_off << 10`): `[OC / 64, IC / 64, KH, KW, 64_ic, 64_oc]` (`4,096` bytes per `64 x 64` tile; innermost 64 bytes hold 64 output channels for one input channel). Multi-tile linear layers (`IC >= 128`) apply 2-way even/odd `ic_blk` bank interleaving (`[0, 2, 4, ..., 1, 3, 5, ...]`) within each up-to-32-block (`2,048` IC) super-tile so Pass 1 reads Bank A (even K-tiles) and Pass 2 reads Bank B (odd K-tiles).
- INT4 (`W4xA8`, `OC_pair_B32`, `regs[6] = (byte_off << 11) | 0x4000`): `32` bytes per input-channel lane (`2,048` bytes per `64 x 64` tile). Byte `ii * 32 + c` (`c in 0..32`) packs adjacent output-channel pair `(2*c, 2*c + 1)` as signed 4-bit two's complement (`[-8, 7]` wire format; `mxcc-quant` emits `[-7, 7]`, and `[-8, 7]` for `compile-llm --weights gptq` on Llama-family and Qwen models):
  - Low nibble `byte & 0x0F`: even output channel `2 * c`
  - High nibble `(byte >> 4) & 0x0F`: odd output channel `2 * c + 1`
- INT2 (`W2xA8`, `regs[6] = (byte_off << 12) | 0x8000`): Silicon-confirmed bit-exact on single-tile `64 x 64` (`p2_03f` 64/64) and multi-tile `256 x 128` with Bank B0/B1 double-buffering and K-accumulation (`p2_03g` 128/128). Uses `16` bytes per input-channel lane (`1,024` bytes per `64 x 64` tile, 4x smaller than W8). Byte `ii * 16 + c` (`c in 0..16`) packs 4 consecutive output channels `4*c .. 4*c + 3` from LSB to MSB in 2-bit two's complement (`0b00 = 0`, `0b01 = +1`, `0b10 = -2`, `0b11 = -1`).

- W6 planes (compiler construct, no separate width mode): a W4 plane and a W2 plane of one projection run as consecutive K-chunks of one GEMM, each `MAC_EXEC` with its own `regs[6]` width and `regs[3]` accumulation progress over `K' = 2K`, so the accumulator carries across passes of different widths and commits once ([FORMAT_EXT.md](../FORMAT_EXT.md#w6-planes-weight_bits--6)). `AriesVm` decodes each pass's width from its own `MAC_EXEC`. These programs match `CpuSim` exactly on the card at 64 rows and at one row, including a W6 `lm_head` (`fw 1.2.8`, 2026-12-21).

### `0xFF44` post-MAC parameters (512 B standard and 640 B inline PWL LUT)

Stored as `512` bytes per 64 output channels across 8 channel-planar 64-byte stripes (or `640` bytes / 10 lines when inline PWL LUT is enabled; `crates/mxcc-quant/src/pack.rs`, probes `03..11`, `p2_02`):

| Byte offset | Stripe | Content |
| --- | --- | --- |
| `+0x000 .. +0x0BF` | `0..2` | 24-bit signed two's-complement accumulator bias (`i24`, planar `b0[64]`, `b1[64]`, `b2[64]`) |
| `+0x0C0 .. +0x13F` | `3..4` | 16-bit unsigned normalized Q0.16 positive multiplier (`[32768..65535]`, planar `lo[64]`, `hi[64]`) |
| `+0x140 .. +0x1BF` | `5..6` | 16-bit unsigned normalized Q0.16 negative multiplier (`[32768..65535]`, planar `lo[64]`, `hi[64]`) |
| `+0x1C0 .. +0x1DF` | `7` (`[448..479]`) | Packed 4-bit per-channel relative shift nibbles (`0..15`): byte `448 + lane / 2` stores `(odd_nib << 4) \| even_nib` |
| `+0x1E0 .. +0x1EF` | `7` (`[480..495]`) | Zero for standard linear/ReLU; packed 2-bit per-channel LUT selector (`0..3`) for 64 channels when bit 7 of `byte[496]` is set |
| `+0x1F0` (`496`) | `7` (`byte[496]`) | Bits 5:0 carry the hardware base shift used by the native shift calculation. Bit 6 is ignored by that calculation. Bit 7 enables the inline PWL LUT (`bytes[497..511]` are zero) |
| `+0x200 .. +0x27F` | `8..9` (optional) | Inline 4 x 16 piecewise-linear activation LUT (`128 B`, enabled with `MAC_EXEC fl=0x03` and `byte[496] \| 0x80`). Each 16-bit LE entry encodes `(y0_q2 << 6) \| (slope & 0x3F)`, indexed by `idx = ((x_i8 as u8) >> 4) & 0xF` (`0..7` positive, `8..15` negative); hardware interpolates in Q2 and rounds halves toward +infinity (`(y_q2 + 2) >> 2`, confirmed by `p2_02`) |

Select the multiplier by the sign after adding the signed i24 bias. Let `P` be that biased accumulator times the selected unsigned gain. Apply the lane nibble before flooring the shift at zero, then wrap the count to six bits.

```text
d = 7 (O8) or 15 (O16)
exp = max(0, (byte[496] & 63) + nib - d) & 63
```

For `exp = 0` the shifted value equals `P`. For `1 <= exp <= 48` the value is `(P + 2^(exp-1)) >> exp`, with ties toward positive infinity. For shifts 49 to 63 the value is −1 when `P` is negative and bit `exp-17` of `P` is clear, and zero otherwise. Apply the output clamp after shifting.

The cached O8 evaluator (`SimPlan` and `CachedAriesLinear`) still rounds exact negative `.5` ties away from zero for `exp >= 1`, as the simulator did before the G2 probes, so those ties come out one below the silicon result. For `exp <= 0` it applies no scale, like the hardware. The compiler emits no O8 or O16 lane shift above 48.

Identity check (`eff_scale = 1.0`): `mult_u16 = 32768`, `nib = 0`, `byte[496] = 22` (`32768 * 2^-(22 + 0 - 7) = 32768 * 2^-15 = 1.0`). When per-channel shift exponents within a 64-OC tile span more than `15`, `encode_post_mac_params_per_channel()` clamps `nib` to `15` and rescales `mult_u16` downward by `2^(blk_min_sh + nib - raw_shift)` so extreme channels do not saturate shift encoding.

### `0xFF48` VEC/SFU coefficient and depthwise records

Loaded into `SRAM_LUT_BASE` (`0x00A0_0000`):

- P2-09 depthwise Conv2D (`VEC fl=0x18`, 256/256 exact) uses 512 bytes of post-MAC parameters followed by `KH * KW` tap-major 64-byte rows of signed INT8 channel weights. Inline PWL adds 128 bytes before the taps. Two mode bits of `regs[0]` widen the pixels: `0x2000` reads 16-bit input, `256 * high + low` with both planes signed and the low plane `r63 & 0xffff` lines after the high one, and `0x1000` adds O16 output, with its low plane `r63 >> 16` lines on. The forms that ran are one 1 x 8 window with O8 output, and one window down a column of rows 64 lines apart, with 8 taps and O8 or 2, 8, 16 or 32 taps and O16.
- SFU headers start at H (`regs[0]`). Byte 48 gives the base shift. F3 uses H+11…H+16 for 128 packed 24-bit PWL entries. The P2-11 VEC `0x30` load covers four lines. Its general transfer function remains open.
- Binary SFU offsets follow H, followed by bias and two little-endian gains. A one-plane bias is a signed byte; a two-plane bias is the unsigned low byte plus 256 times the signed high byte, so bytes (0xff, 2) give +767 (aries-offload E0 and E8 windows, 2026-12-21). For `0x68` with H=7, line 16 supplies the resident high byte of the Y gain. See the [FF48 plane map](char-suite/w5-format.md#ff48-planes).

### Program loader, start-up, completion, and `Global4` / `Global8` launch

The code lives in `crates/mxcc-isa/src/startup.rs`, with tests that count the scoreboard credits it leaves.

- Program loader (`program_loader`, 128 bytes in `0xFF14`): 9 words copy `0xFF40` from DDR to IMEM in 4 KiB lines and continue at word 8 of the new program. The copy overwrites the loader itself, so its fence sits at word 7 and word 8 holds a branch to itself until the new word 8 arrives. Relocation patches word 1 (the address) and word 6 (the transfer).
- Older public models carry a loader of more than 128 B (320 B, for example). They leave no entry branch behind on `HALT`, so the runtime uploads the loader again before every call.
- Start-up (`start_engines`): after reset no engine holds a credit, and a credit names the engine it comes from, so only a MAC can create the MAC credits. The start-up runs two no-op MACs (`flags = 0x20`, two rows, one step) under one set of rules each, starts the two sync units, and opens a gate that the first load waits for (`DEP(0x0020, 0x0220)`, plus `0x0800` in a cluster). Three properties matter:
  - The weights may run two steps ahead of the activation feed, and the feed holds no spare weight credit. With one spare credit there, every activation step used the weights of the step before, and all outputs were wrong.
  - Both weight banks are free at the end. A start-up with a single no-op MAC frees one, gives the same results, and takes 590 instead of 340 us on a 4096 x 4096 INT8 projection, because no weights load while the MAC works.
  - `VEC` and `SFU` get no credit. A program that uses them starts with `start_all_engines`, which adds a one-line copy and a one-line fill, and `mxcc validate` refuses the shorter form there.
- Single streams follow the start-up with `CTRL_77` (`7700002d_00000000`, `7700002c_00000001`) and `MOVI r5, 0`.
- Completion (`finish_single`): moves `r54` off the output slot, waits for the last store (`u=5`), and writes `SRAM_DONE_DOORBELL` (`0x0081_FFC0`) through `u=1`. `FENCE` and 7 `HALT` words follow; `NPU_DONE_TOGGLE` then flips.
- 1-Doorbell `Global4` / 2-Doorbell `Global8` gang-dispatch (silicon-confirmed by `p2_18_global4_4core_gang` 256/256 exact, `p2_19_global4_4core_gemm_w4` 256/256 exact, and `p2_20_global8_8core_gemm_w2` 512/512 exact):
  - Host rings a single cluster doorbell (`Global4`: `ARIES_IMEM_C0_GLOBAL`; `Global8`: `ARIES_IMEM_C0_GLOBAL` + `ARIES_IMEM_C1_GLOBAL`). `@CRE` lists 5 entries per cluster (local cores `1..4` with `mode_mask = {0x20, 0x40, 0x80, 0x100} | nib`, plus global core `-2` with `mode_mask = nib`), `@BIN` `TargetLoc`s use `cluster_id = 1`, and `@RLC` `blob_slot`s use `0x00/0x14` for Single, `0x03/0x13` for Global4, and `0x04/0x14` for Global8.
  - Entry points: the host starts a later call at word 0 and the program loader enters a new program at word 8. Word 0 gives the units the credit the loader's own syncs leave on a first call (`u=1` on a Single core, `u=0` on the Global Core); a Local Core needs nothing there. After that both calls run the same words.
  - On a first call the Global Core (`0x0880_0000`) loads the four Local Core programs (`0x0080_0000..0x0380_0000`, zero-padded to 4 KiB) in 4 KiB pages (`r4 = 0x1000`, `r5 = n_pages`) with `dma_2d(u=0, bs=8, bd=1)`. Every Local Core loads its own parameters.
  - On every call the Global Core writes 8, 1 and 0 to the start register of each Local Core (`((0x10 << 24) | (0x30 << 16) | 0x08) + (c << 8)`), meets the cores in a `0x70` barrier before and after the work, and rings the cluster completion doorbell (`dma_xfer(0, 0x0101_0801)`).

    In `Global8`, Cluster 0 and Cluster 1 also exchange inter-cluster `0x0410` barriers at start (`C0: 0x0010/0x0410 -> 0x0410/0x0010`, `C1: 0x0410/0x0010 -> 0x0010/0x0410`). They exchange them again at completion (`0x0410/0x03D0 -> 0x0011/0x0410` on both clusters), so neither cluster rings its doorbell before all 8 local cores finish.
  - Each Local Core executes the `0x70` start barrier (`0x1800/0x0000`, `0x0820/0x1800`), waits for the `0x0800` barrier token in the start-up's gate, runs its local compute stream on its OC slice, drains `u=4 -> u=1` (`0x0240/0x0200` + `dma_sync(4)`, `0x0040/0x0240` + `dma_sync(1)`) on MAC streams, and finishes with `finish_local`: one wait collects the last MAC output and the last store, then the core rings `0x0081_FFC0`, meets the global core at the barrier (`0x1840/0x0840`) and rings again. Both Cluster 0 and Cluster 1 use identical cluster-relative local addresses.
  - `GLOCAL` `u=1` (`DMA_SYS_LOAD`) synchronization contracts enforced by `mxcc validate`:
    - Every `GLOCAL` Weight SRAM (`0x00B0_0000` / `0x00B2_0000`) load fences through local `CTRL_70` (`04000000_08400042 -> DMA_2D(u=1) -> 70000000_08400840 -> 04000000_00420840 -> DMA_SYNC(u=1)`) rather than `SINGLE`-only `04000000_00420042`.
    - Every `GLOCAL` body Param SRAM (`0x0090_0000`) load drains `u=4` (`wait & 0x0240 == 0x0240`), sets `r54 = 0x0060_0040`, executes under `DEP(0x0040, wait)`, and hands off `u=1 -> u=3` via `04000000_01400040 -> DMA_SYNC(u=1)` followed by `04000000_01000140 -> DMA_SYNC(u=3)`.

### Single-mode MXQv7 compliance and `Global4`/`Global8` transition

A Single-mode stream dispatched on core 0 right after a `Global4` or `Global8` cluster job stalls in `wait_done` (`core_st = 0x001B_0000`, `toggle = 0`) if it skips standard Single-mode cold-start and container invariants, even though the same stream succeeds from a fresh device reset. The root-cause defects in an earlier probe were `@RLC` kinds `3`/`4` instead of `5`/`6`, sub-4 KiB I/O offsets, `SRAM_08` output `ch=0xd` declared before input `ch=0x9`, a `512 B` cold Param SRAM load, and an omitted post-init `CTRL_77` + early `r5=0`. They were fixed without driver or runtime changes, and the fix is confirmed on MLA100 silicon (`85/85` bit-exact 17-probe sweeps and `21/21` `compile-llm` Layer-0 sweeps cold, after `Global4`, and after `Global8`, with zero timeouts).

`mxcc validate` (`crates/mxcc-isa/src/validate.rs`) enforces four Single-mode checks without altering Single param-reload barriers:

1. Mode-matched `@RLC`/`@INB` region kinds map `Weights` to kind `5`/`6`, `Params`/`Lut`/`Instructions` to kind `6` (never `3`/`4`), and 4 KiB-align I/O regions (kinds `1`/`2`).
2. `SRAM_08` descriptors in Single streams declare input `ch=0x9` before output `ch=0xd` (order `9, a, d, e`).
3. Cold `u=1` Param SRAM (`0x0090_0000`) DMA transfers (and post-init single-line Param SRAM loads in streams without a prior cold Param load) set `r54 = 0x0060_0040` and load `4096 B` pages (`>= 4096 B` total).
4. Streams with a start-up emit adjacent `CTRL_77 r45=0` (`7700002d_00000000`) and `CTRL_77 r44=1` (`7700002c_00000001`) right after it, followed immediately by `r5=0` whenever standalone `MOVI r5, 0` appears before the first `MAC_EXEC`.

### 16-Bit activations (`A16` / `O16`) on `MAC_EXEC`

Hardware 16-bit input activations (`A16`) and 16-bit post-MAC outputs (`O16`) match live MLA100 silicon bit-exact across all four width modes (`A8->O8`, `A8->O16`, `A16->O8`, `A16->O16`) for `W8` and `W4` (`30/30` `A16` probes in `0.35 s`, `0` faults):

- Encoding (`PL_HL_S8S8`): each 64-channel tile occupies `128 B` as two planar 64-byte signed slices (`bytes[0..64] = hi_s8`, `bytes[64..128] = lo_s8`, both two's-complement `i8`). Each channel decodes as `V = 256 * hi_s8 + lo_s8` over `[-32768, +32639]` (`-32768 = (-128, 0)`, `+32639 = (+127, +127)`). Encoding clamps `V` to `[-32768, +32639]`, sets `hi = ((V + 128) >> 8) as i8`, and `lo = (V - 256 * hi) as i8`. Both `A16` inputs and `O16` outputs share this layout.
- Control registers (`M = 1` GEMM): `regs[0]` ORs `0x2000` (`A16` input) and `0x1000` (`O16` output) with the 64-byte parameter line offset; `r63 = (out_is_16 ? 0x0001_0000 : 0) | (in_is_16 ? 1 : 0)`; `regs[9] = 0` for `A8`, `0x0000_0080` for single-tile `A16` (`K = 64`, `SRAM_ACT_1A`), and `0x0001_0080` for dual-bank `A16` (`K >= 128`, `SRAM_ACT_2A` / `SRAM_ACT_2B`, `regs[2] = 2 * bank_tiles - 1`).
- Post-MAC scaling and accumulator limits. A16 enters the MAC directly. O16 uses `d = 15` in the FF44 shift above, with unity at `byte[496] = 30` and gain 32768. The accumulator saturates at signed 30-bit bounds `[-2^29, 2^29 - 1]`, and gain selection follows the signed 24-bit bias addition. `mxcc validate` warns about active O16 lanes whose exponent is below 0; those lanes get no scale. Silicon probes cover O8 exponents `-7..30` and O16 exponents `-8..30`; O16 exponents `-9..-15` follow the same floor by extrapolation.
- `M = 1` decode latency: `256x256` W8/W4 runs in `51 us` (A8) vs `51-52 us` (`A16->O16`), and `1024x1024` W4 runs in `71 us` (A8) vs `72 us` (`A16->O16`).

### `0x8003` tensor boundary format

Boundary tensors marked `dtype_code = 0x8003` in `@IPT`/`@OPT` encode IEEE-754 binary16 (`f16`, 2 bytes/element, little-endian) rather than scaled INT16, using contiguous `[seq_len, channels]` layout for 1-token/static tensors and 64-channel `tiled64` `[C / 64, seq_len, 64]` (128-byte slices) for multi-token dynamic multimodal tensors.

## Relocations (`@RLC` / `@INB`)

Relocation tables patch 64-bit instruction words at `byte_offset = word_index * 8` (`mxcc-isa/src/validate.rs`):

- `L0`: adds `delta_lo` to `MOVI` (`0x20`) `lo` 32-bit DDR offset.
- `L1`: adds `bank_delta` to `DMA_LOAD` (`0x0C`) 4-bit `bank_src` (`lo[11:8]`).
- `L2`: adds `bank_delta` to `DMA_STORE` (`0x0C`) 4-bit `bank_dst` (`lo[3:0]`).

## What is still open

Parts of the ARIES ISA not yet reduced to bit-exact compiler formulas:

1. The general VEC `0x30` transfer, E8 outside the measured ranges, and their relationship to normalization. [W5d](char-suite/w5-format.md#data-only-follow-up-on-clean-streams) tests E8 arithmetic and single-lane bias changes on the W5b2 pipeline with both gains inside the LUT load.
2. Upsample and resident MAC descriptors beyond the W1 geometries. W5b2 locates all C000/E000 rows for P2-03e. P2-05b uses horizontal taps 1 then 0 and two retained input rows.
3. Multi-row (`M > 1`) batched `A16`/`O16` prefill scheduling on `MAC_EXEC`: `M = 1` single-tile and dual-bank `A16`/`O16` decode paths are proven bit-exact and supported in `mxcc`, while multi-row `M > 1` `A16` stride schedules are not yet probed.
4. `0x54` / `0x56` `PARAM_CFG` and `0x30` / `0x32` `LOOP_AGEN`: full sub-opcode and register maps are not yet established.
5. On-chip dynamic KV-cache attention emission: how MXQv8 streams read BAR4 `@RMI` (`seq_len`, `cache_end`) to index causal masks, RoPE tables, and `@CAD` KV appends inside NPU instructions has not been decoded for `mxcc` emission.
6. Hardware accumulator rounding corner cases: standard post-MAC scaling, `A16`/`O16` `PL_HL_S8S8` rounding, `i30` accumulator saturation, post-bias `pm`/`nm` sign selection, and inline PWL LUT round-half-up (`p2_02`) match live silicon, while exhaustive 24-bit bias saturation corner sweeps remain open.
7. Whether the 1-bit and 3-bit weights Mobilint lists exist outside the `regs[6]` width field (for example in the `MAC_EXEC` flags byte, spare `regs[0]`/`regs[9]` bits or `PARAM_CFG`), and the `MAC_EXEC` rate at 4 and 2 bits relative to INT8 (the [MLA100 guide](https://docs.mobilint.com/manuals/mla100-pcie-card/Mobilint_MLA100_User_Guide_v3.1_EN.pdf) labels 80 TOPS as INT8, the [MLA10 M.2 guide](https://docs.mobilint.com/manuals/mla10-m2/Mobilint_MLA10_M.2_User_Guide_v2_EN.pdf) labels the same 80 TOPS at the same clock as INT4, and the [architecture page](https://www.mobilint.com/products/npu-architecture) gives 160 TOPS without a precision).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
