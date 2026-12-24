# The `.mxq` file format

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Versions 7 and 8 of the `.mxq` container for the Mobilint ARIES NPU (MLA100, `aries-rb`), as `mxcc` writes and reads them. [FORMAT_EXT.md](FORMAT_EXT.md) covers the `xylo_ext` metadata and `.mxqpack`, and [docs/isa.md](docs/isa.md) the instructions.

Integers are little-endian, except in the MessagePack data of `@MMA`, which is big-endian. Every checksum is the sum of all bytes modulo 2^32. Records and sections end with the sentinel `0x7856_3412` (bytes `12 34 56 78`).

## File header

```text
Offset  Size  Type     Field
0x00    4     [u8; 4]  magic = ".MXQ" (2e 4d 58 51), or ".MXS" for a file without programs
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

`component_count` entries follow, each with `name_len: u32`, the name and an 8-byte git revision in ASCII. Then come `@MMA` (metadata), `@GCX` (version 8 only: 20 bytes and a sentinel) and `@BDY` (the programs and data).

`mxcc compile` writes `.MXS` files. They hold no card program, and only the simulator runs them.

## `@MMA`: metadata

```text
tag:          "@MMA"
entry_count:  u32 (0 in legacy v7, 1 in current v7/v8)
entries[entry_count]:
  schema_flags: u32 (0x1fe0)
  payload_len:  u32
  payload:      [u8; payload_len]   // MsgPack map: info, provenance, sg1, ...
  checksum:     u32                 // wrapping byte sum of payload
  sentinel:     u32                 // 0x78563412
section_sent: u32                   // 0x78563412
```

## `@BDY`: programs and data

`@BDY` starts with its tag and `bundle_count: u32`. Every section in a bundle starts with a 4-byte tag, and all but `@MTA` continue with `count: u32`. The sections of a bundle, in this order:

| Tag | Each entry holds |
| --- | --- |
| `@MTA` | Two `u32` and a sentinel, no count |
| `@CRE` | A core: `core_id: i16`, `cluster_id: u16`, `mode_mask: u32`, sentinel |
| `@IPT`, `@OPT` | An input or output tensor, see [below](#tensors) |
| `@SQL` | Sequence limits: `id`, `prefill_chunk`, `max_seq_len`, `max_cache_len` and two reserved `u32`, then the dynamic dimensions of the inputs and outputs |
| `@BIN` | A data block, see [below](#data-blocks) |
| `@RMI` | A run-time value: `id: u32`, `index: u32`, `scale: f32`, `zero_point: u32`, sentinel |
| `@CAD` | A cache buffer: `kind: u32`, name, `byte_size: u64`, `slots: u32`, locations, `reserved: u64`, sentinel |
| `@RLC` (version 7) | [Relocations](#relocations) |
| `@INB`, `@IVG` (version 8) | Programs with their relocations, and the table that picks one of them |

- `core_id` is 1 to 4 for a local core and `-2` for the global core of a cluster. `cluster_id` is 1 or 2.
- The low four bits of `mode_mask` are the core mode: 0 single, 1 multi, 3 global4, 4 global8. Bits `0x20`, `0x40`, `0x80` and `0x100` stand for local cores 1 to 4.
- An `@INB` entry is a data block followed by its regions, its patches and `variant_id: u32`. `@IVG` lists, for each core mode (`0x80` single, `0x83` global4, `0x84` global8), the named variants and the conditions for choosing them.

### Locations

A location (`TargetLoc`) says where a block goes. It has 24 bytes: `core_id: i16`, `cluster_id: u16`, `mode_mask: u32`, `mem_flags: u32`, `reserved: u32`, `npu_addr: u64`.

| Address | Memory |
| --- | --- |
| From `0x8_0000_0000` | Card DRAM, in banks of 4 GiB. The MLA100 has four |
| `0x1_0080_0000 + core * 0x0100_0000` | Program memory of local core 0 to 3, cluster 0 |
| `0x1_0880_0000` | Program memory of the global core, cluster 0 |
| `0x1_1080_0000 + core * 0x0100_0000` | Program memory of local core 0 to 3, cluster 1 |
| `0x1_1880_0000` | Program memory of the global core, cluster 1 |

### Tensors

An `@IPT` or `@OPT` entry holds, in this order:

1. `name_len: u32`, the name, `loc_count: u32` and the locations.
2. 68 bytes: `u0: u32`, `u1: u32`, `tensor_flags: u32`, `dtype_code: u16`, `layout_ver: u16`, `orig_shape: [u32; 3]`, `logical_shape: [u32; 3]`, `padded_shape: [u32; 3]`, `dynamic_axes: [i32; 3]`, `quant_mode: u32`.
3. The scales (`f32`) and their checksum.
4. The zero points (`i8`) and their checksum.
5. With flag `0x0002`, a copy map: `map_count: u32`, `seg_count: u32`, then `src_offsets`, `lengths` and `dst_offsets` with `seg_count` `u32` each, a checksum and a sentinel.
6. A sentinel.

| Field | Value | Meaning |
| --- | --- | --- |
| `dtype_code` | `0x0007` | Signed INT8 |
| `dtype_code` | `0x8003` | FP16 (IEEE-754) |
| `tensor_flags` | `0x0001` | One scale per channel (`logical_shape[2]` values), otherwise one |
| `tensor_flags` | `0x0002` | A copy map follows |
| `tensor_flags` | `0x0008` | Outputs with several tokens are stored in blocks of 64 channels |
| `tensor_flags` | `0x2000` | One zero point follows, otherwise it is 0 |

### Data blocks

An entry of `@BIN` holds `blob_id: u32`, `loc_count: u32`, the locations, `byte_len: u64`, the data, a checksum and a sentinel.

| `blob_id` | Content |
| --- | --- |
| `0xFF4C` | [Weights](#weights) |
| `0xFF44` | [Output parameters](#output-parameters) |
| `0xFF48` | Lookup tables and depthwise weights. `mxcc` writes them only to `.MXS` files |
| `0xFF40` | A program. In `@INB` in version 8 |
| `0xFF14` | The 128-byte loader that copies the program into the core. In `@INB` in version 8 |

## Relocations

The card's memory is assigned at load time, so the loader adds an offset to every DRAM address in a program. An `@RLC` group holds:

- `regions`: `npu_addr: u64`, `size: u64`, `kind: u32`, sentinel. Kinds 1 and 2 are inputs and outputs, 5 and 6 are weights, and 6 is also used for parameters and programs.
- `patches`: `base_addr: u64` and three lists of word numbers. A word has 64 bits, so its byte offset is the number times 8.
- `target_blobs`: `blob_addr: u64`, `blob_slot: u32`.

| List | Instruction | What the loader changes |
| --- | --- | --- |
| `L0` | `MOVI` | Adds the offset to the low 32 bits of the address |
| `L1` | `DMA_2D`, load | The memory bank of the source (`lo[11:8]`) |
| `L2` | `DMA_2D`, store | The memory bank of the destination (`lo[3:0]`) |

## Weights

A weight tile covers 64 inputs and 64 outputs. All weights are signed, and each output channel has one scale.

| Bits | Bytes per tile | Order in the bytes of one input |
| ---: | ---: | --- |
| 8 | 4,096 | One output per byte |
| 4 | 2,048 | Byte `c`: output `2c` in the low half, `2c + 1` in the high half |
| 2 | 1,024 | Byte `c`: outputs `4c` to `4c + 3`, from the lowest bits up |
| 6 | 3,072 | A 4-bit and a 2-bit tile, see [FORMAT_EXT.md](FORMAT_EXT.md#w6-planes-weight_bits--6) |

The tiles are ordered `[outputs / 64, inputs / 64, 64 inputs, 64 outputs]`. With 128 or more inputs, the input tiles of each group of up to 32 are reordered: first the even ones (0, 2, 4, ...), then the odd ones.

## Output parameters

Each group of 64 outputs has 512 bytes. They turn the sum of a matrix multiplication into the 8- or 16-bit output.

| Bytes | Content |
| --- | --- |
| 0-191 | Bias, 24-bit signed: 64 low bytes, 64 middle bytes, 64 high bytes |
| 192-319 | Multiplier for positive sums, 16-bit unsigned: 64 low bytes, 64 high bytes |
| 320-447 | Multiplier for negative sums, in the same layout |
| 448-479 | Shift per output, 4 bits. The even output is in the low half |
| 496 | Base shift of the group, 6 bits |
| Others | 0 |

```text
p   = (sum + bias) * multiplier            chosen by the sign of sum + bias
e   = max(0, base + shift - d)             d = 7 for 8-bit, 15 for 16-bit outputs
out = clamp((p + 2^(e-1)) >> e)            out = clamp(p) if e = 0
```

`mxcc` writes only blocks with `e <= 48`. In single-core files the block is padded to a multiple of 4 KiB.

## 16-bit inputs and outputs

A 16-bit tile of 64 channels takes 128 bytes: 64 signed high bytes, then 64 signed low bytes. The value is `256 * high + low`, from -32,768 to 32,639. To encode a value `v`: `high = (v + 128) >> 8`, `low = v - 256 * high`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
