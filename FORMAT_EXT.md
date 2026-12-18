<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Mobilint ARIES open format extensions (`@MMA xylo_ext` and `.mxqpack`)

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Two open extensions on top of the Mobilint ARIES (MLA100 / `aries-rb`) `.MXQ` v7/v8 format ([FORMAT.md](FORMAT.md)):

1. `@MMA` `"xylo_ext"` MessagePack namespace for backward-compatible metadata inside standard `.mxq` files.
2. `.mxqpack` (`MXQP` v1 and v2) single-file bundle format for multi-component models, 64 MiB streaming chunks, MoE offload tables, and version-gated runtime extensions.

## 1. Backward-compatible `@MMA` `"xylo_ext"` namespace

A standard `.MXQ` v7/v8 `@MMA` section stores a MessagePack map (`info`, `provenance`, `sg1`, ...). Readers that ignore unknown top-level keys still load files carrying `"xylo_ext"`, keeping compatibility with both `qbruntime` and `aries-rt`.

### 1.1 Preservation and checksum rules

When `mxcc ext-attach` adds `"xylo_ext"` to an `.mxq` file:

1. Header, `@GCX` (MXQv8), and `@BDY` stay byte-for-byte identical.
2. If `@MMA` has zero entries (legacy MXQv7), entry 0 (`schema_flags = 0x1fe0`) is created with `{"xylo_ext": ...}`; otherwise entry 0 is decoded, updated with `"xylo_ext"`, and re-encoded as canonical MessagePack.
3. `@MMA` entry checksum is recomputed as the 32-bit wrapping byte sum of the payload, and header `file_checksum` (`0x14..0x18`) is recomputed over `file[0x00..0x14]` + `file[0x18..EOF]`.

### 1.2 Top-level `xylo_ext` map

```json
{
  "schema_version": 1,
  "xylo_dyn_params": { ... },
  "xylo_arch": { ... },
  "xylo_io_hints": { ... },
  "xylo_quant": { ... },
  "xylo_mesh": { ... },
  "xylo_hybrid": { ... }
}
```

All six subsections are optional and composable.

### 1.3 `xylo_dyn_params`

Declares BAR4 32-bit dynamic runtime parameter registers written before dispatch (Cluster 0 base `0x1_08c0_0000`, Cluster 1 base `0x1_18c0_0000`):

| Offset | Slot name | Binding |
| --- | --- | --- |
| `+0x00` | `in_delta` | Input DDR relocation delta |
| `+0x04` | `out_delta` | Output DDR relocation delta |
| `+0x08` | `seq_len` | Current token sequence length |
| `+0x0c` | `cache_end` | `cache_size + seq_len` |

Extra dynamic inputs (VLM image token counts, ASR frame lengths, MoE active expert IDs, KV page pointers) append `{"named": "<key>"}` or `{"const": <u32>}` slots with per-slot `cluster_mask` (`bit 0` = cluster 0, `bit 1` = cluster 1).

### 1.4 `xylo_arch`

Self-contained architecture metadata replacing external Python glue. Supported `family` tags: `Qwen2_5`, `Qwen3`, `Qwen3_5`, `Qwen4MoE`, `Llama3`, `Gemma4`, `Mistral`, `Whisper`, `SenseVoice`, `Vlm`, `Yolo`, `DepthAnything`, `DinoV2`, `Classifier`.

Fields: `model_name`, `hidden_size`, `intermediate_size`, `vocab_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `max_position_embeddings`, `rope_theta`, `rms_norm_eps`, `bos_token_id`, `eos_token_ids`, `tie_word_embeddings`, `prefill_chunk_size`, `num_experts`, `num_experts_per_tok`, `chat_template`, `components`, `extra`.

### 1.5 `xylo_io_hints`

Host pre/post-processing and tiling hints: `input_layout`/`output_layout` (`Nhwc`, `Nchw`, `SeqHidden`, `AudioMel`, `Raw`), `tile_alignment` + `simd_stride_bytes` (`16`/`32`/`64`), `rgb_normalize`, `yolo_decode`, `classification`, and `audio_mel`.

### 1.6 `xylo_quant`

Global `scheme` (`W8A8`, `W4A8`, `W4A16`, `Int8`, `MixedBit`), `default_weight_bits`, `default_act_bits`, `default_group_size`, plus per-layer `LayerQuantMeta` (`name`, `weight_bits`, `act_bits`, `group_size`, `method`, `scales`, `zero_points`, `smooth_scales`, `outlier_channels`).

### 1.7 `xylo_mesh`

Multi-card execution across 1 to 8 MLA100 devices (`/dev/aries0`..`/dev/aries7`): `cards`, `tp`, `pp`, `device_paths`, `collectives` (`AllReduceSum`, `AllReduceAvg`, `AllGather`, `SendRecv`), and `per_card_budgets` (`card_index`, `ddr_total_bytes`, `weights_bytes`, `kv_cache_bytes`, `scratch_bytes`, `assigned_layers`).

### 1.8 `xylo_hybrid`

DAG linking `NpuSubgraph` nodes (named `.mxq` component, entry point, preferred core mode) with built-in Rust `HostOp` nodes (`RmsNorm`, `LayerNorm`, `RoPE`, `SwiGLU`, `GeGLU`, `Softmax`, `TopK`, `YoloNms`, `RgbNormalize`, `MelSpectrogram`, `RouterTopK`).

## 2. `.mxqpack` (`MXQP` v1 and v2) unified bundle format

Packages `.mxq` subgraphs, host tensors (FP32/FP16/BF16/Q8/Q4), `tokenizer.json`, chat templates, `xylo_ext`, a 64 MiB streaming chunk index, and an optional MoE expert table in one binary file. Fixed fields are little-endian; payload regions align to 4 KiB (`0x1000`) for zero-copy `mmap`.

### 2.1 File layout

```text
+---------------------------------------------------------------+ 0x0000
| Fixed 64-byte Header (magic = "MXQP", version = 1 or 2)       |
+---------------------------------------------------------------+ 0x0040 (manifest_offset)
| UTF-8 JSON Manifest (manifest_size bytes)                     |
+---------------------------------------------------------------+ 8-byte aligned (toc_offset)
| Binary TOC Array (toc_count x 72 bytes)                       |
+---------------------------------------------------------------+ 4 KiB aligned (payload_offset)
| Payload Region 0 (4 KiB aligned, zero-padded tail)            |
| Payload Region 1 (4 KiB aligned, zero-padded tail)            |
| ...                                                           |
+---------------------------------------------------------------+ EOF (total_size)
```

### 2.2 Fixed 64-byte header

```text
Offset  Size  Type     Field
0x00    4     [u8; 4]  magic = "MXQP" (4d 58 51 50)
0x04    2     u16      version (1 = base, 2 = extended required_features)
0x06    2     u16      flags
0x08    8     u64      manifest_offset
0x10    8     u64      manifest_size
0x18    4     u32      manifest_crc32 (IEEE CRC-32 of manifest bytes)
0x1C    4     u32      toc_count
0x20    8     u64      toc_offset
0x28    8     u64      payload_offset (4 KiB aligned)
0x30    8     u64      total_size (exact file length in bytes)
0x38    4     u32      reserved (0)
0x3C    4     u32      header_crc32 (IEEE CRC-32 of bytes 0x00..0x3C)
```

Header `flags` bits:

- `bit 0 (0x0001)`: `StreamChunkTable` present.
- `bit 1 (0x0002)`: MoE `ExpertTable` present.
- `bit 2 (0x0004)`: `xylo_ext` metadata populated.
- `bit 3 (0x0008)`: one or more payloads use `lz4` or `zstd`.
- `bit 4 (0x0010)` (`MXQP v2`): `FLAG_HAS_HADAMARD_ROTATION` (paired with manifest `required_features` token `"hadamard_block_v1"`).
- `bit 5 (0x0020)` (`MXQP v2`): `FLAG_HAS_A16_ACTIVATIONS` (paired with `"a16_s8s8_v1"`).
- `bit 6 (0x0040)` (`MXQP v2`): `FLAG_HAS_BATCHED_PREFILL` (paired with `"batched_gemm_v1"`).

Whenever any of bits `4..6` is set, `version` must be `2` and the matching token must appear in manifest `required_features`, so `MXQP v1`-only readers reject extended bundles with `UnsupportedVersion(2)`.

### 2.3 Binary TOC entry (72 bytes)

```text
Offset  Size  Type      Field
0x00    4     u32       entry_id (0..toc_count-1)
0x04    2     u16       kind_code
0x06    2     u16       compression_code (0=None, 1=Lz4, 2=Zstd)
0x08    8     u64       file_offset (4 KiB aligned, >= payload_offset)
0x10    8     u64       stored_len (bytes on disk)
0x18    8     u64       raw_len (uncompressed bytes)
0x20    4     u32       stored_crc32 (IEEE CRC-32 of stored bytes)
0x24    4     u32       raw_crc32 (IEEE CRC-32 of uncompressed bytes)
0x28    32    [u8; 32]  raw_sha256 (SHA-256 digest of uncompressed bytes)
```

`kind_code`: `0 = MxqSubgraph`, `1 = HostTensor`, `2 = Tokenizer`, `3 = ChatTemplate`, `4 = Config`, `5 = MoEExpert`, `6 = StreamChunk`, `7 = Custom`. Compression: `0` raw (`stored_len == raw_len`), `1` raw LZ4 block (`lz4_flex::block`), `2` Zstandard frame bounded by `raw_len`.

### 2.4 Streaming chunk index (`StreamChunkTable`) and MoE offload (`ExpertTable`)

- `StreamChunkTable` splits large blobs at `<= max_chunk_bytes` (default and hard cap `64 MiB`, matching `aries_open` staging) with per-chunk 4 KiB-aligned `file_offset`, `comp_len`, `raw_len`, `compression`, `crc32`, and `sha256` to overlap CPU decompression with PCIe DMA.
- `ExpertTable` maps `(layer_idx, expert_idx)` to `(file_offset, comp_len, raw_len, npu_ddr_size, compression, crc32, sha256)` with `hot_ddr_budget_bytes` and 4 KiB-aligned `slot_stride_bytes` for LRU expert caching inside 16 GiB MLA100 DDR.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
