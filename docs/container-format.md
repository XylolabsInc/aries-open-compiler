<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# `.mxq` v7/v8 container and `.mxqpack` bundle format

Reference for `.mxq` v7/v8 containers, `@MMA xylo_ext` metadata, and `.mxqpack` (`MXQP` v1) unified bundles (`crates/mxcc-container/`, `crates/mxcc-ext/`, `FORMAT.md`, `FORMAT_EXT.md`).

## `.mxq` header, endianness, and checksums

Every inspected public `.mxq` file (`MobileNet_V2`, `AlexNet`, `ConvNeXt_Tiny`, `DeiT_Tiny_Patch16_224`, `bert-base-uncased`, `Qwen2.5-0.5B-Instruct-aries-rb/decoder.mxq`) is unencrypted and uncompressed (`flags == 0`), little-endian except big-endian MessagePack in `@MMA`, and delimited by sentinel `0x7856_3412` (`12 34 56 78` on disk).

| Offset | Size | Type | Field |
| --- | ---: | --- | --- |
| `0x00` | 4 | `[u8; 4]` | `magic` = `".MXQ"` (`2e 4d 58 51`) |
| `0x04` | 2 | `u16` | `reserved0` (`0`) |
| `0x06` | 2 | `u16` | `format_version` (`7` = MXQv7, `8` = MXQv8) |
| `0x08` | 4 | `u32` | `target_arch` (`3` = `aries-rb` / MLA100) |
| `0x0C` | 2 | `u16` | `compiler_patch` |
| `0x0E` | 1 | `u8` | `compiler_minor` |
| `0x0F` | 1 | `u8` | `compiler_major` |
| `0x10` | 4 | `u32` | `flags` (`0` = plain) |
| `0x14` | 4 | `u32` | `file_checksum` = `(sum(file[0x00..0x14]) + sum(file[0x18..EOF])) & 0xFFFF_FFFF` |
| `0x18` | 4 | `u32` | `component_count`, followed by `(name_len: u32, name, git_rev[8])` entries |

All internal `.mxq` checksums (header `file_checksum`, `@MMA` payload, `@IPT`/`@OPT` scale/zero-point/scatter-gather, `@BIN` blobs) use wrapping 32-bit unsigned byte sums (`sum(bytes) & 0xFFFF_FFFF`). `mxcc roundtrip` confirms byte-identical parse/serialize across all 6 reference public `.mxq` files (`525.9 MB` total).

## Top-level and `@BDY` sections

Top-level order: `@MMA` -> `@GCX` (MXQv8 only, 20 bytes + sentinel) -> `@BDY` (`bundle_count` subgraph bundles).

| Tag | Version | Structure and Role |
| --- | --- | --- |
| `@MMA` | v7, v8 | Model Metadata Archive: `entry_count` (`0` on legacy v7 like `bert-base-uncased`, `1` on current v7/v8), `schema_flags` (`0x1fe0`), big-endian MsgPack (`info`, `provenance`, `sg1`, optional `xylo_ext`), checksum, sentinels |
| `@GCX` | v8 | Graph Context Extension: 20-byte header + sentinel before `@BDY` |
| `@MTA` | v7, v8 | Bundle metadata: two `u32` tags + sentinel |
| `@CRE` | v7, v8 | Core-slot list: `(core_id: i16, cluster_id: u16, mode_mask: u32)`. `core_id` is `1..=4` (local) or `-2` (`0xFFFE`, global); `cluster_id` is `1` (cl0) or `2` (cl1); `mode_mask & 0xF` is `0=Single, 1=Multi, 3=Global4, 4=Global8` |
| `@IPT`, `@OPT` | v7, v8 | Input/output tensor descriptors: name, `TargetLoc` array (24 B each, 36-bit `npu_addr` `<= 0xF_FFFF_FFFF`), 68-byte geometry (`tensor_flags`, `dtype_code`, `layout_ver`, `orig_shape`, `logical_shape`, `padded_shape`, `dynamic_axes`, `quant_mode`), `scales: [f32]`, `zero_points: [i8]`, optional scatter-gather map (`tensor_flags & 0x0002`) |
| `@SQL` | v7, v8 | Dynamic sequence layout (`id`, `prefill_chunk`, `max_seq_len`, `max_cache_len`, input/output dynamic dim lists) |
| `@BIN` | v7, v8 | Static/program blobs (`blob_id`, `TargetLoc`s, `byte_len: u64`, bytes, checksum): `0xFF4C` weights, `0xFF44` post-MAC params, `0xFF48` LUTs/depthwise, `0xFF40` instructions (v7), `0xFF14` IMEM bootstrap (v7) |
| `@RMI` | v7, v8 | Runtime memory/param regs: `(id: u32, index: u32, scale: f32, zero_point: u32)` mapped to BAR4 RMI SRAM (`0x1_00C0_0000` / `0x1_08C0_0000` / `0x1_18C0_0000`) |
| `@CAD` | v7, v8 | Cache descriptors (LLM KV caches): `(kind: u32, name, byte_size: u64, slots: u32, locs, reserved: u64)`. Two buffers per layer on inspected LLMs |
| `@RLC` | v7 | Relocation groups: `regions` (`npu_addr`, `size`, `kind`), `patches` (`base_addr`, word-index lists `L0`/`L1`/`L2`), `target_blobs` (`blob_addr`, `blob_slot`) |
| `@INB` | v8 | Variant instruction blobs: `@BIN`-shaped `0xFF40`/`0xFF14` blob + inline `regions`, `patches`, `variant_id: u32` |
| `@IVG` | v8 | Instruction Variant Graph: maps mode keys (`0x80 = Single`, `0x83 = Global4`, `0x84 = Global8`) to ordered `(variant_id, name, conditions)` predicates over `(S, P)` |

### `@IPT` / `@OPT` tensor flags and data types

| Field / Bit | Value | Meaning |
| --- | --- | --- |
| `dtype_code` | `0x0007` | Signed 8-bit integer (`i8`, 1 byte/element) |
| `dtype_code` | `0x8003` | IEEE-754 binary16 (`f16`, 2 bytes/element, flat or 64-channel `tiled64`) |
| `tensor_flags & 0x0001` | Set | Per-channel `scales` (`orig_shape[2]` floats); clear = 1 scalar |
| `tensor_flags & 0x0002` | Set | Scatter-gather host copy map present (`src_offsets`, `lengths`, `dst_offsets`) |
| `tensor_flags & 0x0008` | Set | 64-channel tiled output layout (`tiled64`) for multi-token dynamic outputs |
| `tensor_flags & 0x2000` | Set | 1 signed `i8` zero-point byte present; clear = symmetric (`zp = 0`) |

- `tensor_flags` combinations observed in `.mxq` containers: `0x0002` (`ConvNeXt_Tiny` output, scatter-gather only), `0x0003` (`MobileNet_V2` input, per-channel + scatter-gather), `0x2002` (`MobileNet_V2` output, scatter-gather + `i8` zero-point), and `0x0089` / `0x0088` (`bert-base-uncased` dynamic sequence I/O).
- Reference `.mxq` scale examples: `MobileNet_V2` uses 26 `@RLC` groups; `DeiT_Tiny_Patch16_224` contains 506K 64-bit ISA words; `Qwen2.5-0.5B-Instruct-aries-rb/decoder.mxq` carries 48 `@CAD` KV descriptors, 180 `@INB` inline-relocated variant blobs, and a 3-mode x 8-variant `@IVG`.

## Backward-compatible `@MMA xylo_ext` namespace

`mxcc ext-attach` adds `"xylo_ext"` inside `@MMA` entry 0 (`schema_version = 1`), updates the `@MMA` entry checksum and header `file_checksum`, and leaves `@GCX` and `@BDY` byte-identical so standard runtimes that ignore unknown keys still load the file.

| Subsection | Role |
| --- | --- |
| `xylo_dyn_params` | BAR4 32-bit dynamic regs (`0x1_08C0_0000` / `0x1_18C0_0000`: `in_delta`, `out_delta`, `seq_len`, `cache_end`, custom named/const slots, `cluster_mask`) |
| `xylo_arch` | Self-contained model dims (`hidden_size`, `intermediate_size`, `vocab_size`, `num_hidden_layers`, attention/KV heads, `rope_theta`, `rms_norm_eps`, EOS IDs, chat template) replacing `proxy_*.py` |
| `xylo_io_hints` | Host layout (`Nhwc`/`Nchw`/`SeqHidden`/`AudioMel`/`Raw`), tile alignment, RGB normalization, YOLO decode, classification, and audio mel params |
| `xylo_quant` | Global scheme (`W8A8`, `W4A8`, `W4A16`, `Int8`, `MixedBit`) and per-layer quant metadata |
| `xylo_mesh` | Multi-card (`1..8` MLA100s) TP/PP grid, collectives, per-card DDR budgets |
| `xylo_hybrid` | Hybrid DAG linking NPU `.mxq` subgraphs with Rust host ops (`RmsNorm`, `RoPE`, `SwiGLU`, `Softmax`, `YoloNms`, `RouterTopK`, etc.) |

## `.mxqpack` (`MXQP` v1) unified bundle format

Packages multi-subgraph models (e.g., 225 compiled LLM projections or VLM vision+text components), host tensors, tokenizers, `xylo_ext`, `<= 64 MiB` streaming chunks, and optional MoE expert tables in one 4 KiB-aligned binary file.

```text
0x0000  Fixed 64-byte Header  (magic="MXQP", version=1, flags, manifest/toc/payload offsets, header_crc32)
0x0040  UTF-8 JSON Manifest   (manifest_size bytes, verified by manifest_crc32)
8B aln  Binary TOC Array      (toc_count x 72 bytes: entry_id, kind, compression, 4KiB file_offset,
                               stored_len, raw_len, stored_crc32, raw_crc32, raw_sha256[32])
4KiB    Payload Regions 0..N  (4 KiB aligned, zero-padded tails; None / LZ4 block / Zstd frame)
```

- Integrity: IEEE CRC-32 covers the header (`0x00..0x3C`), manifest, and every stored and uncompressed TOC payload; SHA-256 covers every uncompressed payload (`mxcc inspect-bundle --verify`).
- `StreamChunkTable` (`flags & 0x0001`): splits large blobs at `<= 64 MiB` boundaries (`MAX_STREAM_CHUNK_BYTES`) so runtimes overlap CPU decompression with bounded `<= 64 MiB` PCIe DMA uploads.
- `ExpertTable` (`flags & 0x0002`): indexes `(layer_idx, expert_idx)` entries with `hot_ddr_budget_bytes` and `slot_stride_bytes` for LRU MoE caching in MLA100 DDR.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
