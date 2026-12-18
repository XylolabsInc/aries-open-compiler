<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Mobilint ARIES `.MXQ` container and ISA format

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Wire-level specification for `.MXQ` v7/v8 containers, native weight and quantization parameter layouts, and 64-bit instruction streams on Mobilint ARIES (MLA100 / `aries-rb`) NPUs. For full register bitfields and silicon probe logs, see [docs/isa.md](docs/isa.md).

## 1. Encryption, compression, and integrity

Across all six inspected public `.mxq` files (`MobileNet_V2`, `AlexNet`, `ConvNeXt_Tiny`, `DeiT_Tiny_Patch16_224`, `bert-base-uncased`, `Qwen2.5-0.5B-Instruct-aries-rb/decoder.mxq`):

- Header `flags` (`0x10..0x14`) is `0x0000_0000`, and payloads are unencrypted and uncompressed (Shannon entropy 4.7 to 7.3 bits/byte). `cryptopp-cmake` appears in the compiler component table, but public `.mxq` files carry no encryption or cryptographic MAC.
- Every integrity field is a wrapping 32-bit unsigned byte sum (`sum(bytes) & 0xFFFF_FFFF`).
- Records and sections end with sentinel `0x7856_3412` (wire bytes `12 34 56 78`). Container integers are little-endian except the big-endian MsgPack payload in `@MMA`.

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

`component_count` entries follow immediately (`name_len: u32`, `name: [u8; name_len]`, 8-byte ASCII git short revision), followed by `@MMA`, `@GCX` (20 bytes + sentinel, MXQv8 only), and `@BDY`.

## 3. Section grammar

### 3.1 `@MMA`

```text
tag:          "@MMA"
entry_count:  u32 (0 in legacy v7 such as bert-base-uncased, 1 in current v7/v8)
entries[entry_count]:
  schema_flags: u32 (0x1fe0)
  payload_len:  u32
  payload:      [u8; payload_len]   // MsgPack map: info, provenance, sg1, optional xylo_ext
  checksum:     u32                 // wrapping byte sum of payload
  sentinel:     u32                 // 0x78563412
section_sent: u32                   // 0x78563412
```

### 3.2 `@BDY` bundle sections

`@BDY` starts with `"@BDY"` + `bundle_count: u32`. Each bundle contains:

1. `@MTA`: `"@MTA"` + `u32` + `u32` + `sentinel`.
2. `@CRE`: `"@CRE"` + `count: u32`, then `(core_id: i16, cluster_id: u16, mode_mask: u32, sentinel)` entries + `sentinel`. `core_id` is `1..=4` (local) or `-2` (`0xFFFE`, global); `cluster_id` is `1` (cl0) or `2` (cl1); `mode_mask & 0xF` is `0=Single, 1=Multi, 3=Global4, 4=Global8` (`0x20/0x40/0x80/0x100` select local cores `0..3`).
3. `@IPT` and `@OPT`: `"@IPT"` / `"@OPT"` + `count: u32`. Each tensor stores `name`, `locs: [TargetLoc]` (24 B each: `core_id: i16, cluster_id: u16, mode_mask: u32, mem_flags: u32, reserved: u32, npu_addr: u64`), 68-byte geometry (`u0, u1, tensor_flags, dtype_code: u16, layout_ver: u16, orig_shape[3], logical_shape[3], padded_shape[3], dynamic_axes[3], quant_mode`), `scales: [f32]` + checksum, `zero_points: [i8]` + checksum, optional scatter-gather map when `(tensor_flags & 0x0002) != 0` (`map_count, seg_count, src_offsets, lengths, dst_offsets, checksum, sentinel`), `entry_sentinel`, and `section_sentinel`.
4. `@SQL`: `"@SQL"` + `count: u32`; entries hold `(id, prefill_chunk, max_seq_len, max_cache_len, reserved0, reserved1)`, input/output dynamic-dim lists, trailing flags, `entry_sentinel`, and `section_sentinel`.
5. `@BIN`: `"@BIN"` + `count: u32`; entries hold `(blob_id, locs, byte_len: u64, data, checksum, sentinel)`, `section_sentinel`. Blob IDs: `0xFF4C` weights, `0xFF44` post-MAC params, `0xFF48` activation LUTs / depthwise / VEC-SFU coeffs, `0xFF40` instructions (v7; moved to `@INB` in v8), `0xFF14` 128 B IMEM bootstrap (older public models emit `> 128 B`, e.g., `320 B`).
6. `@RMI`: `"@RMI"` + `count: u32`, entries `(id, index, scale: f32, zero_point, sentinel)`, `section_sentinel`.
7. `@CAD`: `"@CAD"` + `count: u32` (LLM KV cache descriptors), entries `(kind, name, byte_size: u64, slots, locs, reserved: u64, sentinel)`, `section_sentinel`.
8. Tail section:
   - MXQv7 (`@RLC`): `"@RLC"` + `group_count: u32`; each group holds `regions` (`npu_addr, size, kind, sentinel`), `patches` (`base_addr`, `L0`/`L1`/`L2` word-index lists, `sentinel`), `target_blobs` (`blob_addr, blob_slot`), `section_sentinel`, `bundle_sentinel`.
   - MXQv8 (`@INB` + `@IVG`): `"@INB"` + `count: u32` (`@BIN`-shaped blob + inline `regions`, `patches`, `variant_id`), then `"@IVG"` mapping mode keys (`0x80=Single`, `0x83=Global4`, `0x84=Global8`) to `(variant_id, name, conditions)` predicates, `section_sentinel`, `bundle_sentinel`.

## 4. NPU physical address map

Observed `TargetLoc.npu_addr` and `@RLC` region addresses fit in 36 bits (`<= 0xF_FFFF_FFFF`; DMA bank nibbles carry bits `35:32`):

| Range | Purpose |
| --- | --- |
| `0x8_0000_0000 .. 0xF_FFFF_FFFF` | On-card DDR (up to `8 x 4 GiB` in driver; 16 GiB MLA100 exposes 4 banks and `aries-open-runtime` caps at 4 banks) |
| `0x1_0080_0000 + core * 0x0100_0000` | Cluster 0 local core `0..3` IMEM |
| `0x1_0880_0000` | Cluster 0 global core IMEM |
| `0x1_1080_0000 + core * 0x0100_0000` | Cluster 1 local core `0..3` IMEM |
| `0x1_1880_0000` | Cluster 1 global core IMEM |
| `0x1_0900_0000 .. 0x1_0A00_0000`, `0x1_1900_0000 .. 0x1_1A00_0000` | Cluster L2 SRAM (rejected for host DMA) |

## 5. Native payload formats

### 5.1 Weight tiling (`0xFF4C`)

- Native MAC tile geometry: `64` OC x `64` IC.
- `W8` (`4,096 B`/tile): `[OC/64, IC/64, KH, KW, 64_ic, 64_oc]`; multi-tile linears (`IC >= 128`) interleave even/odd `ic_blk` per 32-block (`2,048` IC) super-tile.
- `W4` (`OC_pair_B32`, `2,048 B`/tile): `byte[ic * 32 + c]` packs OC `2*c` in `[3:0]` and `2*c + 1` in `[7:4]` (signed 4-bit `-8..=7`).
- `W2` (`1,024 B`/tile): `byte[ic * 16 + c]` packs 4 OCs `4*c..4*c+3` LSB to MSB in 2-bit two's complement.

### 5.2 Per-channel post-MAC parameters (`0xFF44`)

512 bytes per 64 OCs across 8 planar 64-byte stripes (640 bytes with 128 B inline 4x16 PWL activation LUT; Single-mode blobs zero-pad to 4 KiB pages):

- Stripes `0..2` (`+0x000..+0x0BF`): 24-bit signed accumulator bias (`i24`, planar `b0[64], b1[64], b2[64]`).
- Stripes `3..4` / `5..6` (`+0x0C0..+0x1BF`): unsigned Q0.16 positive and negative multipliers (`[32768..65535]`).
- Stripe `7` (`+0x1C0..+0x1FF`): packed 4-bit relative shift nibbles at `bytes[448 + lane/2]`, zeros (or 2-bit LUT selectors when `byte[496] & 0x80` is set) at `480..495`, and `base_shift_hw = blk_min_sh + 23` (`+8` for `O16`) at `byte[496]`.
- Stripes `8..9` (`+0x200..+0x27F`, optional): 4 x 16 PWL LUT (`MAC_EXEC fl=0x03`, Q2 round-half-up).

### 5.3 Lookup tables, depthwise, and VEC/SFU records (`0xFF48`)

Stores 256-entry activation tables, depthwise conv records (`512 B` params + `[KH, KW, 64]` weights, `1,088 B` for 3x3 ReLU6; `1,216 B` 3x3 / `2,240 B` 5x5 with 128 B LUT slot for EfficientNet SiLU), 17-line (`1,088 B`) VEC/SFU nonlinear records, and 8/9-line (`512 B`/`576 B`) SFU records.

| Vision field | Convention |
| --- | --- |
| Image I/O | NCHW at import; logical HWC at `@IPT`/`@OPT`. Width-padded input rows scatter to 64-pixel multiples; classifier logits gather 1,000 of 1,024 bytes. |
| YOLOv8n `@OPT` | `[80,160,64]` physical yields `[80,80,80]` logical classes (stride 128, copy len 80); each resolution stores 64-ch box logits then 80-ch class logits. |
| Classifier `0xFF4C` | `IC >= 128` linear layers use 2-way even/odd IC-block order; conv tiling stays sequential. |
| Modes and status | `--mode all` emits Single, Multi, Global4, Global8 (`@RLC` in v7; `@INB`+`@IVG` `0x80/0x81/0x83/0x84` in v8). General ONNX vision streams set `programStatus = host-reference-only`; `mxcc probe-suite` and `mxcc compile-llm` emit runnable NPU streams (`isUnsupported = false`). |

## 6. 64-bit ARIES instruction set summary (`0xFF40` / `0xFF14`)

Fixed-width 64-bit little-endian words `(lo, hi)`, major opcode in `hi[31:24]`; `@RLC`/`@INB` patch sites index 64-bit words (`byte_offset = index * 8`).

| Opcode (`hi[31:24]`) | Mnemonic | Silicon status | Summary |
| --- | --- | --- | --- |
| `0x00`, `0x02` | `DYN_DEP` | Confirmed | Register-sourced scoreboard descriptor |
| `0x04..0x06` | `DEP_FIRST`/`MID`/`LAST` | Confirmed | Immediate scoreboard `lo = (SIGNAL << 16) \| WAIT` |
| `0x08` | `SRAM_08` | Confirmed | Activation SRAM region hazard tracker (`0x0, 0x3, 0x4, 0x7, 0x9, 0xa, 0xd, 0xe`) |
| `0x0C` | `DMA_2D` / `DMA_SYNC` | Confirmed | 6-reg 2-D strided DMA (`L1` load, `L2` store) and `DMA_SYNC` |
| `0x10..0x13` | `MAC_EXEC` | Confirmed | 10-reg systolic MAC (`W8`/`W4`/`W2`, `A8`/`A16`/`O8`/`O16`, ReLU, PWL LUT, `3x3` s=1/s=2 Conv2D) |
| `0x14..0x17` | `VEC_EXEC` | Confirmed (`0x00`/`0x10`/`0x18`/`0x80` bit-exact) | 10-reg vector/pool/DWConv engine (`0x30` zero-hang) |
| `0x18..0x1B` | `SFU_EXEC` | Confirmed (`0x12` bit-exact) | 10-reg special function unit (`0x08/0x48/0x68/0xE0/0xE8/0xF3` zero-hang) |
| `0x20`, `0x24`, `0x2C`, `0x2E` | `MOVI`, `MOVI_PAIR`, `MOV_PAIR`, `MOV_REG` | Confirmed | Immediate (`L0` target) and register moves |
| `0x30`, `0x32` | `LOOP_AGEN` | Major op confirmed | Address generation / loop helper family |
| `0x48`, `0x49`, `0x4C`, `0x4D`, `0x50` | `ALU_IMM`, `ALU_REG` | Confirmed (`+`, `-`, `*`, `&`, `<<`, `>>`) | Scalar register ALU (`r0..r63`) |
| `0x54`, `0x56` | `PARAM_CFG` | Major op confirmed | Post-MAC parameter fetch setup |
| `0x68`, `0x6A`, `0x6B`, `0x6C` | `BRANCH`/`NOP_STALL`, `BEQ`, `BLT`, `FENCE` | Confirmed | Byte-PC control flow (`BR_6b` loops) and barrier |
| `0x70` | `GLOBAL_70` | Confirmed | `Global4` intra-cluster and `Global8` inter-cluster (`0x0410`) barrier |
| `0x77` | `CTRL_77` | Confirmed | Scalar control register op (`r45=0`, `r44=1` after `single_core_engine_init()`) |
| `0x7C` | `HALT` | Confirmed | Program terminator (7 words local, 9 words global) |

## 7. MLA100 silicon bringup status

Completed on physical MLA100 (`fw 1.2.8`, via `aries-open-driver` + `aries-open-runtime`):

1. Phase-1 17-probe micro-suite (`00_pure_halt`, DMA loopback `01a..01d`, INT8/W4 GEMM `02a..11` up to `10880 x 4096` and `4096 x 10880`): `17/17` bit-exact (`max_err = 0`, `cos = 1.000000`).
2. Phase-2 ISA & multi-cluster gang-dispatch (`W2`, PWL LUT, `3x3` Conv2D, `VEC`/`SFU`, `0x70` `Global4`/`Global8` barriers): `20/20` gated probes bit-exact (`10` diagnostic probes zero-hang).
3. Phase-2A `A16`/`O16` (`PL_HL_S8S8`) across `W8`/`W4`: `30/30` probes bit-exact (`i30` saturation, round-half-up).
4. Full 32-layer `skt/A.X-3.1-Light` (7.26B): 14/14 Layer-0 projections bit-exact (`262..635 us` W4, `372..977 us` W8 NPU compute) and end-to-end 1/2/4/8-core decode across 4 LPDDR4X banks.

Open work: fused on-chip MXQv8 LLM lowering (`@CAD` + `@IVG` dynamic KV-cache attention and `0xFF48` `RMSNorm`/`Softmax`/`SiLU` polynomial emission).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
