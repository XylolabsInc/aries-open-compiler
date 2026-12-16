# Mobilint ARIES `.MXQ` Container and ISA Format

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Binary format spec for `.MXQ` v7/v8 containers, native weight and quantization parameter layouts, and 64-bit instruction streams on Mobilint ARIES (MLA100 / `aries-rb`) NPUs.

## 1. Encryption, compression, and integrity

Across all six inspected public `.mxq` files (`MobileNet_V2`, `AlexNet`, `ConvNeXt_Tiny`, `DeiT_Tiny_Patch16_224`, `bert-base-uncased`, `Qwen2.5-0.5B-Instruct-aries-rb/decoder.mxq`):

- Header `flags` (`0x10..0x14`) is `0x0000_0000`.
- Payload blocks are unencrypted and uncompressed (observed Shannon entropy 4.7 to 7.3 bits/byte).
- `cryptopp-cmake` appears in the compiler component table, but public `.mxq` files carry no encryption and no cryptographic MAC.
- Every integrity field is a wrapping 32-bit unsigned byte sum (`sum(bytes) & 0xFFFF_FFFF`).
- Records and sections end with sentinel `0x7856_3412` (wire bytes `12 34 56 78`). All container integers are little-endian except the big-endian MsgPack payload in `@MMA`.

## 2. File header and top-level layout

```text
Offset  Size  Type     Field
0x00    4     [u8; 4]  magic = ".MXQ" (2e 4d 58 51)
0x04    2     u16      reserved0 (0)
0x06    2     u16      format_version (7 = MXQv7, 8 = MXQv8)
0x08    4     u32      target_arch (3 = aries-rb / MLA100)
0x0C    2     u16      compiler_patch
0x0E    1     u8       compiler_minor
0x0F    1     u8       compiler_major
0x10    4     u32      flags (0 = plain/unencrypted)
0x14    4     u32      file_checksum = (sum(file[0x00..0x14]) + sum(file[0x18..EOF])) & 0xFFFF_FFFF
0x18    4     u32      component_count
```

`component_count` entries follow immediately, each storing `name_len: u32`, `name: [u8; name_len]`, and an 8-byte ASCII git short revision.

Top-level sections follow in fixed order:

1. `@MMA` (Model Metadata Archive)
2. `@GCX` (Graph Context Extension, 20 bytes + sentinel, MXQv8 only)
3. `@BDY` (Compiled Subgraph Body)

## 3. Section grammar

### 3.1 `@MMA`

```text
tag:          "@MMA"
entry_count:  u32 (0 in legacy v7 such as bert-base-uncased, 1 in current v7/v8)
entries[entry_count]:
  schema_flags: u32 (0x1fe0)
  payload_len:  u32
  payload:      [u8; payload_len]   // MsgPack map: info, provenance, sg1, ...
  checksum:     u32                 // wrapping byte sum of payload
  sentinel:     u32                 // 0x78563412
section_sent: u32                   // 0x78563412
```

### 3.2 `@BDY` bundle sections

`@BDY` starts with `"@BDY"` + `bundle_count: u32`. Each bundle contains:

1. `@MTA`: `"@MTA"` + `u32` + `u32` + `sentinel`.
2. `@CRE`: `"@CRE"` + `count: u32`, then `count` core-slot records `(core_id: i16, cluster_id: u16, mode_mask: u32, sentinel)`, followed by `sentinel`.
   - `core_id`: `1..=4` for local compute cores, `-2` (`0xFFFE`) for the cluster global coordinator.
   - `cluster_id`: `1` (cluster 0) or `2` (cluster 1).
   - `mode_mask` low nibble: `0 = Single`, `1 = Multi`, `3 = Global4`, `4 = Global8`; bits `0x20 / 0x40 / 0x80 / 0x100` select local cores `0..3`.
3. `@IPT` and `@OPT`: `"@IPT"` / `"@OPT"` + `count: u32`. Each tensor stores:
   - `name_len: u32`, `name: [u8; name_len]`
   - `loc_count: u32`, `locs: [TargetLoc; loc_count]` (24 bytes each: `core_id: i16, cluster_id: u16, mode_mask: u32, mem_flags: u32, reserved: u32, npu_addr: u64`)
   - 68-byte tensor geometry block: `u0: u32, u1: u32, tensor_flags: u32, dtype_code: u16, layout_ver: u16, orig_shape: [u32; 3], logical_shape: [u32; 3], padded_shape: [u32; 3], dynamic_axes: [i32; 3], quant_mode: u32`
   - `scales: [f32; n_scales]` (`n_scales = logical_shape[2]` when `(tensor_flags & 0x0001) != 0`, else `1`) + `scales_checksum: u32`
   - `zero_points: [i8; n_zp]` (`n_zp = 1` when `(tensor_flags & 0x2000) != 0`, else `0`) + `zp_checksum: u32`
   - Optional scatter-gather host copy map when `(tensor_flags & 0x0002) != 0`: `map_count: u32`, `seg_count: u32`, `src_offsets: [u32; seg_count]`, `lengths: [u32; seg_count]`, `dst_offsets: [u32; seg_count]`, `checksum: u32`, `sentinel`
   - `entry_sentinel`, followed by `section_sentinel` after the last tensor.
4. `@SQL`: `"@SQL"` + `count: u32`. When `count > 0`, each entry holds 6 `u32` fields `(id, prefill_chunk, max_seq_len, max_cache_len, reserved0, reserved1)`, an input dynamic-dim list, an output dynamic-dim list, trailing flag `u32`s up to `entry_sentinel`, and `section_sentinel`.
5. `@BIN`: `"@BIN"` + `count: u32`. Each blob holds `blob_id: u32`, `loc_count: u32`, `locs: [TargetLoc; loc_count]`, `byte_len: u64`, `data: [u8; byte_len]`, `checksum: u32`, `sentinel`, followed by `section_sentinel`.
   - `0xFF4C`: Quantized weights (DDR)
   - `0xFF44`: Per-channel post-MAC parameters (DDR)
   - `0xFF48`: activation / SFU lookup tables, depthwise conv records, and VEC/SFU coefficient records (DDR)
   - `0xFF40`: 64-bit ARIES instruction stream (DDR in MXQv7; moved to `@INB` in MXQv8)
   - `0xFF14`: 128-byte IMEM bootstrap loader (older public models emit `> 128 B`, e.g., `320 B`, self-overwriting bootstraps)
6. `@RMI`: `"@RMI"` + `count: u32`, entries `(id: u32, index: u32, scale: f32, zero_point: u32, sentinel)`, `section_sentinel`.
7. `@CAD`: `"@CAD"` + `count: u32` (KV cache buffer descriptors on LLMs), entries `(kind: u32, name, byte_size: u64, slots: u32, locs, reserved: u64, sentinel)`, `section_sentinel`.
8. Tail section:
   - MXQv7 (`@RLC`): `"@RLC"` + `group_count: u32`. Each group holds `regions` (`npu_addr: u64, size: u64, kind: u32, sentinel`), `patches` (`base_addr: u64`, 3 `u32` lists `L0`/`L1`/`L2`, `sentinel`), and `target_blobs` (`blob_addr: u64, blob_slot: u32`). Ends with `section_sentinel` + `bundle_sentinel`.
   - MXQv8 (`@INB` + `@IVG`): `"@INB"` + `count: u32`, each entry containing a `@BIN`-shaped blob followed immediately by inline `regions`, `patches`, and `variant_id: u32`. `"@IVG"` maps core modes (`0x80=Single`, `0x83=Global4`, `0x84=Global8`) to named prefill/decode/cache variants and predicate conditions. Ends with `section_sentinel` + `bundle_sentinel`.

## 4. NPU physical address map

`TargetLoc.npu_addr` and `@RLC` region addresses encode NPU physical addresses (all observed ranges fit in 36 bits, `<= 0xF_FFFF_FFFF`; DMA bank nibbles carry bits `35:32`):

| Range | Purpose |
| --- | --- |
| `0x8_0000_0000 .. 0xF_FFFF_FFFF` | On-card DDR (address space and driver allow up to 8 x 4 GiB banks = 32 GiB; 16 GiB MLA100 has 4 banks and `aries-open-runtime` caps at 4 banks) |
| `0x1_0080_0000 + core * 0x0100_0000` | Cluster 0 local core `0..3` IMEM |
| `0x1_0880_0000` | Cluster 0 global core IMEM |
| `0x1_1080_0000 + core * 0x0100_0000` | Cluster 1 local core `0..3` IMEM |
| `0x1_1880_0000` | Cluster 1 global core IMEM |
| `0x1_0900_0000 .. 0x1_0A00_0000`, `0x1_1900_0000 .. 0x1_1A00_0000` | Cluster L2 SRAM (rejected for host DMA) |

## 5. Native payload formats

### 5.1 Weight tiling (`0xFF4C`)

- Native MAC tile geometry: `64` output channels x `64` input channels.
- Standard INT8 conv/linear layout: `[OC / 64, IC / 64, KH, KW, 64_ic, 64_oc]` (innermost 64 bytes hold 64 OCs for one IC; confirmed on `mobilint/AlexNet` Conv4 and bit-exact on MLA100 silicon `03_gemm_64x64_i8_known`, `05_gemm_256x256_tiled`, `08_gemm_4096x4096_i8_ax31`).
- Native W4 (`0xFF4C`) layout (`2048` bytes per `64 x 64` tile, bit-exact on MLA100 silicon `04`, `06`, `07`, `09`..`11`): within each `ic` row (`0..64`), adjacent OC pairs pack into `byte[ic * 32 + c]` (`c = 0..32`) with `oc = 2*c` in `[3:0]` and `oc = 2*c + 1` in `[7:4]` (signed 4-bit two's complement `-8..=7`).
- Multi-tile linear layers (`IC >= 128`) apply 2-way even/odd `ic_blk` bank interleaving per 32-block (2048-IC) super-tile (confirmed on `mobilint/AlexNet` FC1, `MobileNetV2` FC, and MLA100 silicon).

### 5.2 Per-channel post-MAC parameters (`0xFF44`)

512 bytes per 64 output channels in 8 channel-planar 64-byte stripes (Single-mode `0xFF44` blobs are zero-padded to 4 KiB page multiples so cold and single-tile `u=1` Param SRAM DMA loads transfer `4096 B` lines):

- Stripes `0..2` (`+0x000..+0x0BF`): 24-bit signed two's-complement accumulator bias (`i24`, planar `b0[64], b1[64], b2[64]`)
- Stripes `3..4` (`+0x0C0..+0x13F`): 16-bit unsigned normalized Q0.16 positive multiplier (`[32768..65535]`)
- Stripes `5..6` (`+0x140..+0x1BF`): 16-bit unsigned normalized Q0.16 negative multiplier
- Stripe `7` (`+0x1C0..+0x1FF`): packed paired 4-bit relative shift nibbles at `bytes[448 + lane/2]` (even `2k` in `[3:0]`, odd `2k+1` in `[7:4]`, range `0..=15`), zeros at `480..496` and `497..512`, and per-tile `base_shift_hw = blk_min_sh + 23` at `byte[496]` (`eff_scale = mult_u16 * 2^-(byte[496] + nib - 7)`; bit-exact on MLA100 silicon for uniform and per-channel `@OPT` output scales).

### 5.3 Activation lookup tables, depthwise, and coefficient records (`0xFF48`)

Stores 256-entry INT8/INT16 tables for piecewise non-linear ops (Clip/ReLU6, GELU, SiLU, Softmax; absent on ReLU-only CNNs) as well as depthwise conv records (`1,088` / `1,216` / `2,240` B, detailed below). Unmerged development branch `feat/isa-truth-global4-mixed-v2` also documents 17-line (`1,088 B`) VEC/SFU coefficient records and 8/9-line (`512 B` / `576 B`) SFU records.

| Vision field | Observations and compiler convention |
| --- | --- |
| Image I/O | NCHW at import; logical HWC at `@IPT`/`@OPT`. Width-padded input rows scatter to 64-pixel multiples. Classifier logits gather 1000 of 1024 bytes. |
| YOLOv8n `@OPT` | In `mobilint/YOLOv8n`, `[80,160,64]` physical yields `[80,80,80]` logical classes (stride 128, copy len 80). Flag bit 0 counts scales by **logical** channels. Each resolution stores 64-ch box logits then 80-ch class logits. |
| Classifier `0xFF4C` | `mobilint/MobileNet_V2.tv2_in1k` and `mobilint/EfficientNet_B0` use 2-way even/odd IC-block order (`0,2,...,18` then `1,3,...,19`) for `1000x1280`; `mobilint/ResNet50.tv2_in1k` uses the same order over 32 blocks (`IC >= 128` linear interleaving; Conv tiling stays sequential). |
| Linear `0xFF44` stripe 7 | Even/odd shift nibbles pack into `byte[448 + lane/2]`. `byte[496]` stores per-64-OC-tile `blk_min_sh + 23` (`eff_scale = mult * 2^-(byte[496] + nib - 7)`), matching `ResNet50` and `MobileNetV2` to sub-LSB precision. New plans set `paired_shifts=true`. |
| Depthwise `0xFF48` | Each 64-ch group stores 512 parameter bytes then `[KH,KW,64]` weight bytes (`1088` B stride for 3x3 ReLU6). EfficientNet-B0 SiLU adds 128 reserved bytes before weights (`1216` B 3x3, `2240` B 5x5); `mxcc` zero-fills those 128 bytes and emits a separate 256-byte host LUT. |
| Weight and activation scales | Symmetric per-OC INT8 (or W4 `OC_pair_B32`) weights via MinMax, MSE clip, SmoothQuant, or GPTQ. Activations use scalar symmetric INT8 (`zp=0`, `[-128,127]`, `max(threshold/127, 1e-6)`) from MinMax or sampled percentile/MSE. Unfused terminal convs in multi-output graphs use per-channel MinMax. |
| Host arithmetic | Wide MAC accumulator with `i24` bias and sign-selected Q0.16 multipliers. Pool, residual, and SE products use fixed 32-fractional-bit scale ratios. Host sim executes `@MMA.mxcc_sim` from packed DDR blobs and tracks live DDR slot lifetimes. |
| Programs and modes | `--mode all` emits Single, Multi, Global4, and Global8 with shared DDR payload addresses and per-mode locations (`@RLC` in v7; `@INB` + `@IVG` IDs `0x80/0x81/0x83/0x84` in v8). |
| Execution status | General ONNX vision streams set `@MMA.provenance.programStatus=host-reference-only` and `sg1.isUnsupported=true` until vector/pool/depthwise lowering lands; run under `--mock`. Native single-core DMA and dense GEMM streams (`mxcc probe-suite`, `mxcc compile-llm`) emit runnable programs (`isUnsupported=false`). |

## 6. 64-bit ARIES instruction set (`0xFF40` / `0xFF14`)

Fixed-width 64-bit little-endian words `(lo: u32, hi: u32)`, major opcode in `hi[31:24]`. `@RLC` patch sites index 64-bit words (`byte_offset = index * 8`).

| Opcode (`hi[31:24]`) | Mnemonic | Status | Semantics |
| --- | --- | --- | --- |
| `0x20` | `MOVI` | Silicon-confirmed | `r[hi[5:0]] = lo` (relocation `L0` target; 371K+ exact matches) |
| `0x24` | `MOVI_PAIR` | Silicon-confirmed | `r[hi[11:6]] = lo[31:16]; r[hi[5:0]] = lo[15:0]` (DMA 4 KiB chunk count/size) |
| `0x04`, `0x05`, `0x06` | `DEP_FIRST`, `DEP_MID`, `DEP_LAST` | Silicon-confirmed | Hardware scoreboard dependency descriptor (`lo = (SIGNAL << 16) | WAIT`; channel `hi[23:20]`, flags `hi[19:0]`) |
| `0x0C` | `DMA_2D` / `DMA_SYNC` | Silicon-confirmed | 6-reg 2-D strided DDR <-> SRAM DMA load (`L1`, units `0`/`1`) and store (`L2`, unit `5`), plus `DMA_SYNC` (`lo = 0x0001_0000`) |
| `0x08` | `SRAM_08` | Silicon-confirmed (channels `0x9..0xe`) | Activation SRAM region hazard/coherency tracker (channels `0x9` ActLoad, `0xa/0xb` Act->MAC, `0xd` MAC out, `0xe` Store) |
| `0x10..0x13`, `0x14`, `0x18` | `MAC_EXEC`, `VEC_EXEC`, `SFU` | `0x10..0x13` silicon-confirmed on `main` | 10-register `MAC_EXEC` (`INT8` / `W4xA8`, `SRAM_WEIGHT_B0`/`B1` ping-pong); `VEC_EXEC` and `SFU` major op confirmed on `main` (sub-modes probed on unmerged `feat/isa-truth-global4-mixed-v2`) |
| `0x2C`, `0x2E` | `MOV_PAIR`, `MOV_REG` | Silicon-confirmed | Register-to-register move (`0x2E`: single; `0x2C`: dual move) |
| `0x30`, `0x32` | `LOOP_AGEN` | Major op confirmed | Address generation / loop update family |
| `0x48`, `0x4C`, `0x4D`, `0x50` | `ALU_IMM`, `ALU_REG` | `0x48` (`+`, `<<`, `>>`) silicon-confirmed | Scalar register arithmetic (`r0..r63`) |
| `0x54`, `0x56` | `PARAM_CFG` | Major op confirmed | Post-MAC parameter fetch setup (`0x0090_0000` region; sub-opcode maps not established) |
| `0x68`, `0x6A`, `0x6B` | `BRANCH` / `NOP_STALL`, `BEQ`, `BLT` | Silicon-confirmed | Byte-PC jump `lo` (8-byte aligned); `0x6800_0040_0000_0000` is stall/NOP; `0x6A`/`0x6B` drive `BR_6b` hardware loops |
| `0x6C` | `FENCE` | Silicon-confirmed | Pipeline and DMA completion barrier |
| `0x70` | `CTRL` / `GLOBAL_70` | Major op confirmed on `main` | Sub-fields not established on `main`; unmerged branch `feat/isa-truth-global4-mixed-v2` confirms `0x70` = `GLOBAL_70` cluster barrier (`lo = (sig << 16) | wait`) |
| `0x77` | `CTRL_77` | Silicon-confirmed | Scalar control register op `hi = 0x7700_0000 | (reg & 0x3F)`, `lo = mode`; Single streams emit `7700002d_00000000` (`r45=0`) and `7700002c_00000001` (`r44=1`) immediately after `single_core_engine_init()` |
| `0x7C` | `HALT` | Silicon-confirmed | Program terminator (7 consecutive words at end of stream) |

The 128-byte `0xFF14` IMEM bootstrap uses 9 active instructions (`BRANCH`, `MOVI`, `NOP_STALL`, `MOVI_PAIR`, `MOVI`, `DEP u=1`, `DMA_LOAD`, `FENCE`, `BRANCH`) to DMA-load `0xFF40` from DDR into local IMEM (`0x0080_0000` or `0x0880_0000`) and jump to word 1.

## 7. MLA100 silicon bringup status

Completed milestones on physical MLA100 silicon (`fw 1.2.8`, via `aries-open-driver` + `aries-open-runtime`):

1. Container and bootstrap smoke: `00_pure_halt` completes cleanly with hardware completion IRQ.
2. DDR <-> ActSRAM <-> DDR DMA loopback: `01a..01d` pass bit-exact (`max_err = 0`, cosine `1.000000`) across units `0`, `1`, `3`, and `5`.
3. MAC (`INT8` and `W4xA8`): `02a..11` pass bit-exact (`max_err = 0`, cosine `1.000000`) from `64 x 64` through `4096 x 4096`, `10880 x 4096`, and `4096 x 10880` with hardware loop tiling, Param SRAM reload barriers, and Weight SRAM `B0`/`B1` ping-pong.
4. Real LLM projections and 32-layer execution: 14/14 real `skt/A.X-3.1-Light` Layer-0 W4/W8 projections run bit-exact against host sim (`262..635 us` W4, `372..977 us` W8 per-projection NPU compute), and full 32-layer `skt/A.X-3.1-Light` runs end-to-end across 4 LPDDR4X banks.

Open milestones (not yet lowered on `main`):

5. Multi-core (`Global4` / `Global8`) coordinator sync emission (`0x70` `GLOBAL_70` cluster barriers): open on `main` (gang-dispatch probes confirmed on unmerged branch `feat/isa-truth-global4-mixed-v2`).
6. MXQv8 LLM `@CAD` + `@IVG` multi-variant KV-cache lowering: open in `mxcc` (precompiled `mobilint/*` MXQv8 bundles already run through `aries-open-runtime`).
