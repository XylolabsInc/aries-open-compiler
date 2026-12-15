# Mobilint ARIES `.MXQ` Container and ISA Format

Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)

This specification documents the `.MXQ` v7 and v8 binary container format, native weight and quantization parameter layouts, and 64-bit instruction stream structure for Mobilint ARIES (MLA100 / `aries-rb`) NPUs. Every byte-confirmed fact comes from inspecting public Hugging Face `.mxq` and `.onnx` model pairs and public open-source repositories listed in [ORIGINS.md](ORIGINS.md).

## 1. Encryption, compression, and integrity

Across all six public Hugging Face `.mxq` files inspected (`MobileNet_V2`, `AlexNet`, `ConvNeXt_Tiny`, `DeiT_Tiny_Patch16_224`, `bert-base-uncased`, and `Qwen2.5-0.5B-Instruct-aries-rb/decoder.mxq`):

- Header `flags` (`0x10..0x14`) is `0x0000_0000`.
- Payload blocks are unencrypted and uncompressed (observed Shannon entropy 4.7 to 7.3 bits per byte).
- Although `cryptopp-cmake` appears in the compiler component revision table, public `.mxq` files carry no encryption and no cryptographic MAC.
- Every integrity field uses a wrapping 32-bit unsigned byte sum (`sum(bytes) & 0xFFFF_FFFF`).
- Records and sections end with the 32-bit sentinel `0x7856_3412` (wire bytes `12 34 56 78`). All container integers are little-endian except the big-endian MsgPack payload inside `@MMA`.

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

After the component table, top-level sections appear in fixed order:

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

1. **`@MTA`**: `"@MTA"` + `u32` + `u32` + `sentinel`.
2. **`@CRE`**: `"@CRE"` + `count: u32`, then `count` core-slot records `(core_id: i16, cluster_id: u16, mode_mask: u32, sentinel)`, followed by `sentinel`.
   - `core_id`: `1..=4` for local compute cores, `-2` (`0xFFFE`) for the cluster global coordinator.
   - `cluster_id`: `1` (cluster 0) or `2` (cluster 1).
   - `mode_mask` low nibble: `0 = Single`, `1 = Multi`, `3 = Global4`, `4 = Global8`; bits `0x20 / 0x40 / 0x80 / 0x100` select local cores `0..3`.
3. **`@IPT` and `@OPT`**: `"@IPT"` / `"@OPT"` + `count: u32`. Each tensor stores:
   - `name_len: u32`, `name: [u8; name_len]`
   - `loc_count: u32`, `locs: [TargetLoc; loc_count]` (24 bytes each: `core_id: i16, cluster_id: u16, mode_mask: u32, mem_flags: u32, reserved: u32, npu_addr: u64`)
   - 68-byte tensor geometry block: `u0: u32, u1: u32, tensor_flags: u32, dtype_code: u16, layout_ver: u16, orig_shape: [u32; 3], logical_shape: [u32; 3], padded_shape: [u32; 3], dynamic_axes: [i32; 3], quant_mode: u32`
   - `scales: [f32; n_scales]` (`n_scales = orig_shape[2]` when `(tensor_flags & 0x0001) != 0`, else `1`) + `scales_checksum: u32`
   - `zero_points: [i8; n_zp]` (`n_zp = 1` when `(tensor_flags & 0x2000) != 0`, else `0`) + `zp_checksum: u32`
   - Optional scatter-gather host copy map when `(tensor_flags & 0x0002) != 0`: `map_count: u32`, `seg_count: u32`, `src_offsets: [u32; seg_count]`, `lengths: [u32; seg_count]`, `dst_offsets: [u32; seg_count]`, `checksum: u32`, `sentinel`
   - `entry_sentinel`, followed by `section_sentinel` after the last tensor.
4. **`@SQL`**: `"@SQL"` + `count: u32`. When `count > 0`, each entry holds 6 `u32` fields `(id, prefill_chunk, max_seq_len, max_cache_len, reserved0, reserved1)`, an input dynamic-dim list, an output dynamic-dim list, trailing flag `u32`s up to `entry_sentinel`, and `section_sentinel`.
5. **`@BIN`**: `"@BIN"` + `count: u32`. Each blob holds `blob_id: u32`, `loc_count: u32`, `locs: [TargetLoc; loc_count]`, `byte_len: u64`, `data: [u8; byte_len]`, `checksum: u32`, `sentinel`, followed by `section_sentinel`.
   - `0xFF4C`: Quantized weights (DDR)
   - `0xFF44`: Per-channel post-MAC parameters (DDR)
   - `0xFF48`: 256-entry activation / SFU lookup tables (DDR)
   - `0xFF40`: 64-bit ARIES instruction stream (DDR in MXQv7; moved to `@INB` in MXQv8)
   - `0xFF14`: 128-byte (or 4 KiB) IMEM bootstrap loader
6. **`@RMI`**: `"@RMI"` + `count: u32`, entries `(id: u32, index: u32, scale: f32, zero_point: u32, sentinel)`, `section_sentinel`.
7. **`@CAD`**: `"@CAD"` + `count: u32` (KV cache buffer descriptors on LLMs), entries `(kind: u32, name, byte_size: u64, slots: u32, locs, reserved: u64, sentinel)`, `section_sentinel`.
8. **Tail section**:
   - MXQv7 (`@RLC`): `"@RLC"` + `group_count: u32`. Each group holds `regions` (`npu_addr: u64, size: u64, kind: u32, sentinel`), `patches` (`base_addr: u64`, 3 `u32` lists `L0`/`L1`/`L2`, `sentinel`), and `target_blobs` (`blob_addr: u64, blob_slot: u32`). Ends with `section_sentinel` + `bundle_sentinel`.
   - MXQv8 (`@INB` + `@IVG`): `"@INB"` + `count: u32`, each entry containing a `@BIN`-shaped blob followed immediately by inline `regions`, `patches`, and `variant_id: u32`. `"@IVG"` maps core modes (`0x80=Single`, `0x83=Global4`, `0x84=Global8`) to named prefill/decode/cache variants and predicate conditions. Ends with `section_sentinel` + `bundle_sentinel`.

## 4. NPU 40-bit physical address map

`TargetLoc.npu_addr` and `@RLC` region addresses encode full 40-bit NPU physical addresses:

| Range | Purpose |
| --- | --- |
| `0x8_0000_0000 .. 0xF_FFFF_FFFF` | On-card DDR (up to 8 x 4 GiB banks = 32 GiB) |
| `0x1_0080_0000 + core * 0x0100_0000` | Cluster 0 local core `0..3` IMEM |
| `0x1_0880_0000` | Cluster 0 global core IMEM |
| `0x1_1080_0000 + core * 0x0100_0000` | Cluster 1 local core `0..3` IMEM |
| `0x1_1880_0000` | Cluster 1 global core IMEM |
| `0x1_0900_0000 .. 0x1_0A00_0000`, `0x1_1900_0000 .. 0x1_1A00_0000` | Cluster L2 SRAM (rejected for host DMA) |

## 5. Native payload formats

### 5.1 Weight tiling (`0xFF4C`)

- Native MAC tile geometry: `64` output channels x `64` input channels.
- Standard INT8 convolution and linear layout: `[OC / 64, IC / 64, KH, KW, 64_ic, 64_oc]` (innermost 64 bytes hold 64 output channels for one input channel; confirmed on `mobilint/AlexNet` Conv4 and bit-exact on MLA100 silicon).
- INT4 (W4xA8) linear layout: 32 bytes per input-channel lane (2048 bytes per `64 x 64` tile), packing adjacent output-channel pairs `(2*c, 2*c+1)` into each byte (`low nibble = even OC`, `high nibble = odd OC`, two's-complement signed `i4` in `[-8, 7]`; bit-exact on MLA100 silicon).
- Large fully-connected layers (`IC >= 2048`) apply 2-way even/odd `ic_blk` bank interleaving within each 32-block (2048-IC) super-tile on public CNNs such as `mobilint/AlexNet` FC1 (`4096 x 4096`).

### 5.2 Per-channel post-MAC parameters (`0xFF44`)

Stored as 512 bytes per 64 output channels in 8 channel-planar 64-byte stripes:

- Stripes `0..2` (`+0x000..+0x0BF`): 24-bit signed two's-complement accumulator bias (`i24`, byte-planar `b0[64], b1[64], b2[64]`)
- Stripes `3..4` (`+0x0C0..+0x13F`): 16-bit unsigned normalized Q0.16 positive multiplier (`[32768..65535]`)
- Stripes `5..6` (`+0x140..+0x1BF`): 16-bit unsigned normalized Q0.16 negative multiplier
- Stripe `7` (`+0x1C0..+0x1FF`): packed 4-bit per-channel relative shift nibbles at `bytes[448 + lane/2]` (`0..=15`) and per-tile `base_shift_hw = min_q16_shift + 23` at `bytes[496]`, giving `eff_scale = mult_u16 * 2^-(base_shift_hw + nib - 7)` (bit-exact on MLA100 silicon for both uniform and per-channel `@OPT` output scales)

### 5.3 Activation lookup tables (`0xFF48`)

256-entry INT8/INT16 tables for piecewise non-linear ops (Clip/ReLU6, GELU, SiLU, Softmax). Absent on ReLU-only CNNs.

## 6. 64-bit ARIES instruction set (`0xFF40` / `0xFF14`)

Instructions are fixed-width 64-bit little-endian words `(lo: u32, hi: u32)` with major opcode in `hi[31:24]`. `@RLC` patch sites index 64-bit words (`byte_offset = index * 8`).

| Opcode (`hi[31:24]`) | Mnemonic | Status | Semantics |
| --- | --- | --- | --- |
| `0x20` | `MOVI` | Silicon-confirmed | `r[hi[5:0]] = lo` (relocation `L0` target; 371K+ exact matches) |
| `0x24` | `MOVI_PAIR` | Silicon-confirmed | `r[hi[11:6]] = lo[31:16]; r[hi[5:0]] = lo[15:0]` (DMA 4 KiB chunk count/size) |
| `0x04`, `0x06` | `DMA_CFG` / `CONV_CFG` | Silicon-confirmed | DMA transfer width and MAC/convolution geometry config |
| `0x0C` | `DMA_XFER` | Silicon-confirmed | DDR <-> SRAM DMA load (`L1`, units `0`/`1`) and store (`L2`, unit `5`) with scoreboard sig/wait |
| `0x08` | `CORE_SYNC` | Silicon-confirmed | Inter-unit hardware scoreboard sync (`DMA_SYNC` / `ch=0x3` handoff) |
| `0x10`, `0x14` | `MAC_EXEC`, `VEC_EXEC` | `0x10` silicon-confirmed | 10-register systolic MAC (`INT8` / `W4xA8`, `SRAM_WEIGHT_B0`/`B1` ping-pong) and vector/pool execute |
| `0x2C`, `0x2E`, `0x30`, `0x32` | `LOOP_AGEN` | Silicon-confirmed | Hardware tile loop counter and address increment (`OC` and `K` super-chunk tiling) |
| `0x48`, `0x4C`, `0x4D` | `ALU_IMM`, `ALU_REG` | Major op confirmed | Scalar register arithmetic (`r0..r63`) |
| `0x54`, `0x56` | `PARAM_CFG` | Silicon-confirmed | Post-MAC parameter SRAM fetch setup (`0x0090_0000` region) |
| `0x68` | `BRANCH` / `NOP_STALL` | Silicon-confirmed | Byte-PC jump `lo` (8-byte aligned); `0x68000040_00000000` is stall/NOP |
| `0x6C` | `FENCE` | Silicon-confirmed | Pipeline and DMA completion barrier |
| `0x70` | `CTRL` | Silicon-confirmed | Control / engine init register op |
| `0x7C` | `HALT` | Silicon-confirmed | Program terminator (7 consecutive words at end of stream) |

The 128-byte `0xFF14` IMEM bootstrap uses 9 active instructions (`BRANCH`, `MOVI`, `NOP_STALL`, `MOVI_PAIR`, `MOVI`, `DMA_CFG`, `DMA_XFER`, `FENCE`, `BRANCH`) to DMA-load the `0xFF40` program from DDR into local IMEM (`0x0080_0000` or `0x0880_0000`) and jump to word 1.

## 7. MLA100 silicon bringup status

Hardware bringup milestones completed on physical Mobilint MLA100 silicon (`fw 1.2.8`, via `aries-open-driver` + `aries-open-runtime`):

1. Container and bootstrap smoke: `00_pure_halt` completes cleanly with hardware completion interrupt.
2. DDR <-> ActSRAM <-> DDR DMA loopback: `01a..01d` pass bit-exact (`max_err = 0`, cosine `1.000000`) across units `0`, `1`, `3`, and `5`.
3. Systolic MAC (`INT8` and `W4xA8`): `02a..11` pass bit-exact (`max_err = 0`, cosine `1.000000`) from `64 x 64` through `4096 x 4096`, `10880 x 4096`, and `4096 x 10880` with hardware loop tiling, Param SRAM reload barriers, and Weight SRAM `B0`/`B1` ping-pong.
4. Real LLM projections and 32-layer execution: 14/14 real `skt/A.X-3.1-Light` Layer-0 W4/W8 projections execute bit-exact against host simulation (`262..635 us` W4, `372..977 us` W8), and full 32-layer `skt/A.X-3.1-Light` runs end-to-end across 4 LPDDR4X banks.
5. **Multi-core (`Global4` / `Global8`) sync (`0x08`)**: Confirm cluster barrier tokens across clusters 0 and 1.
6. **MXQv8 LLM `@CAD` + `@IVG` dispatch**: Run `mobilint/Qwen2.5-0.5B-Instruct-aries-rb/decoder.mxq` through the open runtime and extend `mxcc` MXQv8 lowering for multi-variant KV-cache prefill/decode graphs.
