# 64-Bit ARIES Instruction Set Architecture (Decoded Reference)

Current state of the decoded 64-bit Mobilint ARIES (MLA100 / `aries-rb`) ISA, hardware scoreboard, native payload formats (`0xFF4C`, `0xFF44`, `0xFF14`, `0x8003`), relocation patching, and an explicit list of fields that remain unknown (`crates/mxcc-isa/src/isa.rs`, `crates/mxcc-quant/src/pack.rs`, `crates/mxcc-target/src/{gemm,probes}.rs` on `feat/compile-llm-ax31`).

## Word Format and Register File

Instructions are fixed-width 64-bit little-endian words `(lo: u32, hi: u32)` with the major opcode byte in `hi[31:24]` (`source: public HF .mxq inspection; black-box silicon probing via mxcc micro-probes`).

- Scalar register file: 64 32-bit registers `r0..r63`. `r0` is hardwired zero and `r1` is used as constant `1` in single-line 1-D DMA (`dma_load_1d_contig` / `dma_store_1d_contig`). `MAC_EXEC` addresses `r0..r31` via 5-bit register fields.
- Program counter: byte-addressed, 8-byte aligned (`BRANCH` / `BEQ` / `BLT` encode `target_byte_pc` directly in `lo`).

## Local Core SRAM Map

Confirmed on MLA100 silicon across all 17 micro-probes (`source: public HF .mxq inspection; black-box silicon probing via mxcc micro-probes`):

| Local core address | Constant | Role |
| --- | --- | --- |
| `0x0000_0000`, `0x0010_0000`, `0x0020_0000` | `SRAM_ACT_0A`, `1A`, `2A` | Activation SRAM Bank A slots (inputs, intermediate activations, MAC outputs) |
| `0x0030_0000`, `0x0040_0000`, `0x0050_0000` | `SRAM_ACT_0B`, `1B`, `2B` | Activation SRAM Bank B slots (double-buffered ping-pong) |
| `0x0060_0040` | `SRAM_DUMMY_SCRATCH` | Scratch address used during cold-start drain, engine init, and completion epilogue |
| `0x0080_0000` | `SRAM_IMEM_BASE` | Local core instruction memory (global coordinator uses `0x0880_0000`) |
| `0x0081_FFC0` | `SRAM_DONE_DOORBELL` | Completion doorbell written by the 6-word epilogue so firmware flips `NPU_DONE_TOGGLE` |
| `0x0090_0000` | `SRAM_PARAM_BASE` | `0xFF44` post-MAC parameter SRAM (`64 KiB` / `128` OC-tiles per chunk) |
| `0x00A0_0000` | `SRAM_LUT_BASE` | `0xFF48` activation lookup-table SRAM |
| `0x00B0_0000`, `0x00B2_0000` | `SRAM_WEIGHT_B0`, `SRAM_WEIGHT_B1` | Double-buffered Weight SRAM banks (`B0`/`B1` ping-pong, `128 KiB` stride) |

## Hardware Scoreboard (`0x04`, `0x05`, `0x06`)

Asynchronous execution units (DMA load/store, MAC engines, VEC, SFU, internal sync units) synchronize through dependency descriptor words `DEP_FIRST` (`0x04`), `DEP_MID` (`0x05`), and `DEP_LAST` (`0x06`) (`source: public HF .mxq inspection; black-box silicon probing via mxcc micro-probes`):

```text
hi = (opcode << 24) | ((ch & 0xF) << 20) | (flags & 0x000F_FFFF)
lo = ((SIGNAL as u32) << 16) | (WAIT as u32)
```

| Bitmask | Constant | Hardware Unit / Barrier |
| --- | --- | --- |
| `0x0001` | `DEP_MAC0` | Systolic MAC engine 0 |
| `0x0002` | `DEP_MAC1` | Systolic MAC engine 1 (`DEP_MAC_ENG = 0x0003`) |
| `0x0004` | `DEP_MAC_OUT` | MAC post-processor output stage |
| `0x0008` | `DEP_VEC` | Vector / pool unit (`0x14`) |
| `0x0010` | `DEP_SFU` | Special function unit (`0x18`) |
| `0x0020` | `DEP_DMA_ACT_LOAD` | DMA unit 0 (DDR -> Activation SRAM) |
| `0x0040` | `DEP_DMA_SYS_LOAD` | DMA unit 1 (DDR -> IMEM / Param / LUT / Weight SRAM) |
| `0x0100` | `DEP_SYNC_ACT_MAC` | Sync unit 3 (Activation SRAM -> MAC barrier) |
| `0x0200` | `DEP_SYNC_MAC_OUT` | Sync unit 4 (MAC -> Activation SRAM / DMA store barrier) |
| `0x0400` | `DEP_DMA_STORE` | DMA unit 5 (Activation SRAM -> DDR) |
| `0xC000` | `DEP_SRAM_REGION` | `SRAM_08` region hazard/coherency tracker bits |

On `DEP ch=0x3` (MAC post-processor), bit 18 (`DEP_CH3_COMMIT_FLAG = 0x04_0000`, `hi = 0x0434_0000` / `0x0634_0000`) selects final INT8 commit to Activation SRAM on the last K-accumulation pass (`source: black-box silicon probing probes 02a..02c, 05..06`).

## Opcode Table

| Opcode (`hi[31:24]`) | Mnemonic | Status | Decoded Encoding and Semantics |
| --- | --- | --- | --- |
| `0x04`, `0x05`, `0x06` | `DEP_FIRST`, `DEP_MID`, `DEP_LAST` | Silicon-confirmed | Scoreboard dependency descriptor `lo = (SIGNAL << 16) | WAIT`; channel `hi[23:20]`, flags `hi[19:0]` |
| `0x08` | `SRAM_08` | Silicon-confirmed (channels `0x9..0xe`) | Region coherency tracker: `hi = 0x0800_0000 | (ch<<20) | (r_slot<<14) | (r_um<<8) | (r_z<<2) | (r_addr>>4)`, `lo = ((r_addr&0xF)<<28) | (r_len<<22) | 0x0801`. Channels: `0x9` `u=0` ActLoad (`umask=0x20`), `0xa/0xb` `u=3` Act->MAC (`0x0`/`0x100`), `0xd` `ch=0x3` MAC out (`0x4`), `0xe` `u=5` Store (`0x400`) |
| `0x0C` | `DMA_2D` / `DMA_SYNC` | Silicon-confirmed | 6-reg 2-D strided DMA: `hi = 0x0C00_0000 | (u<<21) | (r_src<<15) | (r_sstr<<9) | (r_len<<3) | (r_lines>>3)`, `lo = ((r_lines&7)<<29) | (r_dst<<23) | (r_dstr<<17) | (bank_src<<8) | bank_dst`. Banks: `8` = DDR, `0` = SRAM. `DMA_SYNC(u)`: `hi = 0x0C00_0000 | (u<<21)`, `lo = 0x0001_0000` |
| `0x10..0x13` | `MAC_EXEC` | Silicon-confirmed (Linear/1x1 INT8 & W4) | 10-register systolic MAC (`bits[63:58] = 0b000100`); details below |
| `0x14` | `VEC_EXEC` | Major op confirmed | Vector / pooling execution (sub-bitfields partially open; init word observed in public streams) |
| `0x18` | `SFU` | Major op confirmed | Special function unit execution (init word `0x1801_080E_009C_2010` observed in public streams) |
| `0x20` | `MOVI` | Silicon-confirmed | `r[hi[5:0]] = lo` (relocation `L0` target) |
| `0x24` | `MOVI_PAIR` | Silicon-confirmed | `r[hi[11:6]] = lo[31:16]; r[hi[5:0]] = lo[15:0]` |
| `0x2C`, `0x2E` | `MOV_PAIR`, `MOV_REG` | Silicon-confirmed | Register-to-register move (`0x2E`: `rd = hi[5:0], rs = lo[31:26]`; `0x2C`: dual move) |
| `0x30`, `0x32` | `LOOP_AGEN` | Major op confirmed | Address generation / loop update family |
| `0x48` | `ALU_IMM` | Silicon-confirmed (`+`, `<<`, `>>`) | `hi[23:16]` subop (`0x00` add, `0x20` shl, `0x40` shr), `rs = hi[11:6]`, `rd = hi[5:0]`, `imm = lo` |
| `0x4C`, `0x4D`, `0x50` | `ALU_REG` | Major op confirmed | Register-register scalar arithmetic |
| `0x54`, `0x56` | `PARAM_CFG` | Major op confirmed | Post-MAC parameter fetch configuration |
| `0x68` | `BRANCH` / `NOP_STALL` | Silicon-confirmed | Unconditional jump to byte-PC `lo`; `0x6800_0040_0000_0000` is `NOP_STALL` |
| `0x6A`, `0x6B` | `BEQ`, `BLT` | Silicon-confirmed | Conditional branch (`r[hi[11:6]] == / < r[hi[5:0]]` -> `target_byte_pc = lo`); drives `BR_6b` hardware GEMM loops |
| `0x6C` | `FENCE` | Silicon-confirmed | Pipeline and DMA completion barrier |
| `0x70` | `CTRL` | Major op confirmed | Control / status register op |
| `0x7C` | `HALT` | Silicon-confirmed | Program terminator (7 consecutive `0x7C00_0000_0000_0000` words at end of stream) |

## `MAC_EXEC` 10-Register Format (`0x10..0x13`)

`MAC_EXEC` packs 10 5-bit register indices (`r0..r31`) into bits `57:8` (`shift = 53 - i * 5` for `i = 0..9`), major opcode `0b000100` in bits `63:58`, and an 8-bit `flags` byte in `lo[7:0]` (`0x00` = linear, `0x01` = ReLU, `0x20` = engine-init dummy cycle) (`source: public HF .mxq inspection; black-box silicon probing probes 02a..11`):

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

Native systolic tile size is `64` output channels x `64` input channels (`source: public HF .mxq inspection; black-box silicon probing probes 03..11; crates/mxcc-quant/src/pack.rs`):

- INT8 (`W8xA8`): `[OC / 64, IC / 64, KH, KW, 64_ic, 64_oc]` (`4,096` bytes per `64 x 64` tile; innermost 64 bytes hold 64 output channels for one input channel). Multi-tile linear layers (`IC >= 128`, e.g., FC layers) apply 2-way even/odd `ic_blk` bank interleaving (`[0, 2, 4, ..., 1, 3, 5, ...]`) within each up-to-32-block (`2,048` IC) super-tile so Pass 1 reads Bank A (even K-tiles) and Pass 2 reads Bank B (odd K-tiles).
- INT4 (`W4xA8`, `OC_pair_B32`): `32` bytes per input-channel lane (`2,048` bytes per `64 x 64` tile). Byte `ii * 32 + c` (`c in 0..32`) packs adjacent output-channel pair `(2*c, 2*c + 1)` as two's-complement signed 4-bit integers in `[-8, 7]`:
  - Low nibble `byte & 0x0F`: even output channel `2 * c`
  - High nibble `(byte >> 4) & 0x0F`: odd output channel `2 * c + 1`

### `0xFF44` Post-MAC Parameters (Stripe-7 `byte[496] = blk_min_sh + 23`)

Stored as `512` bytes per 64 output channels across 8 channel-planar 64-byte stripes (`source: public HF .mxq inspection; black-box silicon probing probes 03..11; crates/mxcc-quant/src/pack.rs`):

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

Exact identity check (`eff_scale = 1.0`): `mult_u16 = 32768`, `nib = 0`, `byte[496] = 22` (`32768 * 2^-(22 + 0 - 7) = 32768 * 2^-15 = 1.0`). When per-channel shift exponents within a 64-OC tile span more than `15`, `encode_post_mac_params_per_channel()` clamps `nib` to `15` and rescales `mult_u16` downward by `2^(blk_min_sh + nib - raw_shift)` so extreme channels do not saturate shift encoding (`source: commit 23bd88e on feat/compile-llm-ax31`).

### `0xFF14` IMEM Bootstrap, Engine Priming, and Completion Doorbell

- Modern 128-byte `0xFF14` bootstrap (`emit_imem_bootstrap`): 9 active words (`BRANCH 0x40`, `MOVI r8 = ddr_prog`, `NOP_STALL`, `MOVI_PAIR r6=0x1000, r7=chunks`, `MOVI r9 = 0x0080_0000 / 0x0880_0000`, `DEP u=1`, `DMA_LOAD u=1 DDR[r8]->IMEM[r9]`, `FENCE`, `BRANCH 0x08`) load `0xFF40` into IMEM and jump to word 1 while preserving a re-entry branch for subsequent runs (`source: public HF .mxq inspection; mxcc-isa tests`).
- Legacy self-overwriting `0xFF14` bootstrap (`> 128 B`, e.g., `320 B`): older public models overwrite `0x0880_0000` with the main program without restoring an entry trampoline on `HALT`, requiring the runtime to re-upload the bootstrap before every invocation (`source: black-box silicon probing; aries-open-runtime commit a02fa81`).
- 48-word `single_core_engine_init()`: runs two dummy MAC cycles (`flags = 0x20`) plus one `VEC` (`0x14`) and one `SFU` (`0x18`) init cycle, then drains scoreboard tokens (`0x0278`) and primes `ch=0x9` for deterministic first-run execution (`source: public HF .mxq inspection; mxcc-isa/src/isa.rs`).
- 6-word `single_core_done_epilogue()`: drains pending DMA stores (`u=5`) and writes `SRAM_DONE_DOORBELL` (`0x0081_FFC0`) via `u=1` before `FENCE` + 7 `HALT` words so on-card firmware toggles `NPU_DONE_TOGGLE` (`source: public HF .mxq inspection; black-box silicon probing`).

### `0x8003` Tensor Boundary Format

Boundary tensors marked `dtype_code = 0x8003` in `@IPT`/`@OPT` encode IEEE-754 binary16 (`f16`, 2 bytes/element, little-endian) rather than scaled INT16, using contiguous `[seq_len, channels]` layout for 1-token/static tensors and 64-channel `tiled64` `[C / 64, seq_len, 64]` (128-byte slices) for multi-token dynamic multimodal tensors (`source: black-box silicon probing; aries-open-runtime commit 4f3a23d`).

## Relocations (`@RLC` / `@INB`)

Relocation tables patch 64-bit instruction words at `byte_offset = word_index * 8` (`source: public HF .mxq inspection; mxcc-isa/src/validate.rs`):

- `L0`: updates `MOVI` (`0x20`) `lo` 32-bit DDR offset by `delta_lo`.
- `L1`: updates `DMA_LOAD` (`0x0C`) `bank_src` 4-bit bank selector (`lo[11:8]`) by `bank_delta`.
- `L2`: updates `DMA_STORE` (`0x0C`) `bank_dst` 4-bit bank selector (`lo[3:0]`) by `bank_delta`.

## What Is Still Unknown

Parts of the ARIES ISA that have **not** been decoded to bit-exact compiler emission yet (`source: this repository's source code; mxcc-vision STATUS.md; feat/compile-llm-ax31`):

1. **`0x14` `VEC_EXEC` and `0x18` `SFU` sub-bitfields**: Elementwise `Add`, broadcast multiply (Squeeze-and-Excitation), `MaxPool`/`AveragePool`, `ReLU6`/`SiLU`/`GELU` LUT (`0xFF48`) dispatch, `Softmax`, `RMSNorm`, and `RoPE` instruction encodings are not yet decoded. On `skt/A.X-3.1-Light`, non-linear layers therefore run on the host while all linear GEMMs run on the NPU.
2. **Non-1x1 `MAC_EXEC` convolution and depthwise fields**: `regs[7]` kernel/stride/padding/dilation bitfields, depthwise `0xFF48` kernel launch (including 128 unresolved bytes preceding SiLU depthwise weights in `EfficientNet-B0`), and `regs[9]` 16-bit activation mode remain undecoded.
3. **`0x54` / `0x56` `PARAM_CFG` and `0x70` `CTRL`**: Full sub-opcode and register maps are not yet established.
4. **Multi-core `Global4` / `Global8` coordinator sync emission**: While `aries-open-runtime` executes precompiled `Global4`/`Global8` graphs bit-exact, compiler emission of global-core (`0x0880_0000` / `0x1880_0000`) cross-core and cross-cluster barrier protocols (`0x08` / coordinator streams) is still open.
5. **On-chip dynamic KV-cache attention emission**: How precompiled MXQv8 `decoder.mxq` streams read BAR4 `@RMI` (`seq_len`, `cache_end`) to index causal masks, RoPE tables, and `@CAD` KV appends inside NPU instructions has not been decoded for clean-room `mxcc` emission.
6. **Hardware accumulator rounding edge cases**: Saturation and halfway-tie rounding inside the post-MAC pipeline match simulation bit-exact across all 17 GEMM micro-probes and 14 Layer-0 projections, but exhaustive corner-case sweeps across negative multipliers and extreme 24-bit accumulator overflows have not been run.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
