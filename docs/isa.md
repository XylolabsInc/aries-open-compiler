<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Instructions that `mxcc` writes

`mxcc` compiles matrix multiplications into 64-bit instructions for the NPU cores. `mxcc inspect model.mxq --isa` prints them, and `mxcc validate model.mxq` checks them. The code is in `crates/mxcc-isa` and `crates/mxcc-target/src/gemm.rs`. [FORMAT.md](../FORMAT.md) describes weights, output parameters, 16-bit values and relocations.

An instruction is two little-endian 32-bit words, `lo` and `hi`. The opcode is `hi[31:24]`. There are 64 registers of 32 bits, `r0` to `r63`; `r0` is always 0. Branch targets are byte addresses.

## Instructions

| Opcode | Name | Fields |
| --- | --- | --- |
| `0x04`, `0x05`, `0x06` | `DEP_FIRST`, `DEP_MID`, `DEP_LAST` | Channel `hi[23:20]`, flags `hi[19:0]`, signal `lo[31:16]`, wait `lo[15:0]` |
| `0x08` | `SRAM_08` | Channel `hi[23:20]`, slot register `hi[19:14]`, unit-mask register `hi[13:8]`, zero register `hi[7:2]`, address register `hi[1:0]` and `lo[31:28]`, length register `lo[27:22]`, `lo[21:0] = 0x0801` |
| `0x0C` | `DMA_2D` | Unit `hi[23:21]`; registers for source `hi[20:15]`, source stride `hi[14:9]`, line length `hi[8:3]`, line count `hi[2:0]` and `lo[31:29]`, destination `lo[28:23]`, destination stride `lo[22:17]`; bank of the source `lo[11:8]` and of the destination `lo[3:0]` |
| `0x0C` | `DMA_SYNC` | Unit `hi[23:21]`, `lo = 0x0001_0000` |
| `0x10`-`0x13` | `MAC_EXEC` | Ten register numbers and flags, see [below](#mac_exec) |
| `0x20` | `MOVI` | `r[hi[5:0]] = lo` |
| `0x24` | `MOVI_PAIR` | `r[hi[11:6]] = lo[31:16]`, `r[hi[5:0]] = lo[15:0]` |
| `0x2E` | `MOV_REG` | `r[hi[5:0]] = r[lo[31:26]]` |
| `0x48` | `ALU_IMM` | `r[hi[5:0]] = r[hi[11:6]] + lo` |
| `0x68` | `BRANCH` | Jump to `lo`. `0x6800_0040_0000_0000` is a no-op |
| `0x6B` | `BLT` | Jump to `lo` if `r[hi[11:6]] < r[hi[5:0]]` |
| `0x6C` | `FENCE` | None |
| `0x70` | `GLOBAL_70` | Barrier between the cores of a cluster: signal `lo[31:16]`, wait `lo[15:0]` |
| `0x77` | `CTRL_77` | Register `hi[5:0]`, value `lo`. Written after the start-up of a single-core program |
| `0x7C` | `HALT` | End of the program |

Memory banks in `DMA_2D`: 8 and up are card DRAM, 0 is the core's own memory, 1 is the memory of other cores in the cluster.

## Units

`DEP` instructions order the units. Each unit has a bit in the signal and wait fields:

| Bit | Unit |
| --- | --- |
| `0x0001`, `0x0002` | MAC |
| `0x0004` | MAC output |
| `0x0020` | DMA unit 0: loads inputs |
| `0x0040` | DMA unit 1: loads programs, parameters and weights |
| `0x0100` | Sync unit 3: inputs ready for the MAC |
| `0x0200` | Sync unit 4: MAC output ready to store |
| `0x0400` | DMA unit 5: stores outputs |
| `0x0800` | Barrier with the other cores |

## Core memory

| Address | Use |
| --- | --- |
| `0x0000_0000`, `0x0010_0000`, `0x0020_0000` | Inputs and outputs, bank A |
| `0x0030_0000`, `0x0040_0000`, `0x0050_0000` | Inputs and outputs, bank B |
| `0x0060_0040` | Scratch address |
| `0x0080_0000` | Program of a local core |
| `0x0081_FFC0` | Written at the end of a run |
| `0x0090_0000` | Output parameters, 64 KiB |
| `0x00B0_0000`, `0x00B2_0000` | Weights, two banks of 128 KiB |
| `0x0880_0000` | Program of the global core |

## `MAC_EXEC`

Bits 63 to 58 are `0b000100`. Ten register numbers of 5 bits follow, the first in bits 57 to 53, the last in bits 12 to 8. Bits 7 to 0 are flags: 0 for a matrix multiplication, `0x20` for a no-op in the start-up. The registers hold:

| Register | Content |
| ---: | --- |
| 0 | Bits 11:0: address of the output parameters in units of 64 bytes. Bit 12: 16-bit outputs. Bit 13: 16-bit inputs |
| 1 | Number of rows |
| 2 | Input tiles in this pass, `n`. With 16-bit inputs and more than one tile in total, `2n - 1` |
| 3 | Progress through the input tiles: 0 in the first pass, all tiles minus 1 in the last |
| 4 | Output tile |
| 5 | Number of inputs, a multiple of 64 |
| 6 | Weight address and width: 8 bits `offset << 10`, 4 bits `(offset << 11) \| 0x4000`, 2 bits `(offset << 12) \| 0x8000` |
| 7 | 0 |
| 8 | `(n - 1) << 16` |
| 9 | 0 with 8-bit inputs. With 16-bit inputs `0x0080` for one input tile and `0x0001_0080` for more |

With 16-bit values, `r63` holds the distance between the high and the low bytes in units of 64 bytes: outputs in the upper half, inputs in the lower half. The distance is the number of rows.

6-bit weights use the 4-bit and the 2-bit width in consecutive passes of one multiplication.

## Program structure

1. The loader (128 bytes, `0xFF14`) copies the program from card DRAM into the core.
2. The start-up brings the units into step. `crates/mxcc-isa/src/startup.rs` writes it.
3. The body loops over output tiles and input tiles.
4. The end waits for the last store, writes to `0x0081_FFC0` and halts.

In global4 and global8 programs the global core loads the programs of the local cores, starts them and reports the end of the run. Each local core computes its own share of the outputs.

A wrong program can give wrong results without an error or hang the card until it is powered off and on. If you change the code generator, run both `mxcc validate` and `mxcc sim` on its output before it goes on a card. The validator refuses programs whose units wait for a signal that never comes, whose start-up leaves the inputs and weights out of step, or whose addresses are not covered by a relocation.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
