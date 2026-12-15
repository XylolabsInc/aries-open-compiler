# Mobilint ARIES Open Format Extensions (`@MMA xylo_ext` and `.mxqpack`)

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

This specification defines two open extensions on top of the Mobilint ARIES (MLA100 / `aries-rb`) `.MXQ` v7 and v8 format documented in [FORMAT.md](FORMAT.md):

1. The `@MMA` `"xylo_ext"` MessagePack namespace for backward-compatible metadata inside standard `.mxq` files.
2. The `.mxqpack` (`MXQP` v1) single-file bundle format for multi-component models, 64 MiB streaming chunks, and Mixture-of-Experts (MoE) offload tables.

## 1. Backward-compatible `@MMA` `"xylo_ext"` namespace

A standard `.MXQ` v7/v8 file stores a MessagePack map inside its `@MMA` section (`info`, `provenance`, `sg1`, ...). Readers that do not understand `"xylo_ext"` ignore unknown top-level keys, so attaching `"xylo_ext"` keeps the file loadable by both `qbruntime` and `aries-rt`.

### 1.1 Preservation and checksum rules

When `mxcc ext-attach` writes `"xylo_ext"` into an existing `.mxq` file:

1. The container header, `@GCX` section (MXQv8), and `@BDY` section are preserved byte-for-byte.
2. If `@MMA` has zero entries (legacy MXQv7), a single `@MMA` entry (`schema_flags = 0x1fe0`) is created with `{"xylo_ext": ...}`. Otherwise entry 0 is decoded, updated with key `"xylo_ext"`, and re-encoded as canonical MessagePack.
3. The `@MMA` entry checksum is recomputed as the 32-bit wrapping byte sum of the new MessagePack payload.
4. The whole-file checksum at header offset `0x14..0x18` is recomputed as `(sum(file[0x00..0x14]) + sum(file[0x18..EOF])) & 0xFFFF_FFFF`.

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

All six subsections are optional and may be combined in any subset.

### 1.3 `xylo_dyn_params`

Declares BAR4 32-bit dynamic runtime parameter registers written before inference dispatch. Default MLA100 bindings:

| Cluster | BAR4 base address |
| --- | --- |
| Cluster 0 | `0x1_08c0_0000` |
| Cluster 1 | `0x1_18c0_0000` |

Default slot table per cluster:

| Offset | Slot name | Binding |
| --- | --- | --- |
| `+0x00` | `in_delta` | Input DDR relocation delta |
| `+0x04` | `out_delta` | Output DDR relocation delta |
| `+0x08` | `seq_len` | Current token sequence length |
| `+0x0c` | `cache_end` | `cache_size + seq_len` |

Models with extra dynamic inputs (VLM image token counts, ASR audio frame lengths, MoE active expert IDs, or KV page pointers) append named slots (`binding = {"named": "<key>"}`) or constant registers (`binding = {"const": <u32>}`) with a per-slot `cluster_mask` bitmask (`bit 0` = cluster 0, `bit 1` = cluster 1).

### 1.4 `xylo_arch`

Declares self-contained model architecture metadata so runtimes can drive generation or inference without per-model `proxy_*.py` glue scripts.

Supported `family` tags: `Qwen2_5`, `Qwen3`, `Qwen3_5`, `Qwen4MoE`, `Llama3`, `Gemma4`, `Mistral`, `Whisper`, `SenseVoice`, `Vlm`, `Yolo`, `DepthAnything`, `DinoV2`, and `Classifier`.

Fields include `model_name`, `hidden_size`, `intermediate_size`, `vocab_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `max_position_embeddings`, `rope_theta`, `rms_norm_eps`, `bos_token_id`, `eos_token_ids`, `tie_word_embeddings`, `prefill_chunk_size`, `num_experts`, `num_experts_per_tok`, `chat_template`, `components`, and `extra`.

### 1.5 `xylo_io_hints`

Describes host pre- and post-processing and memory tiling hints:

- `input_layout`, `output_layout`: `Nhwc`, `Nchw`, `SeqHidden`, `AudioMel`, or `Raw`.
- `tile_alignment`: 3D tile dimensions (for example `[1, 1, 64]`) and `simd_stride_bytes` (`16`, `32`, or `64`) for AVX2/NEON quantization loops.
- `rgb_normalize`: `mean`, `std`, `scale`, `bgr_order`, `letterbox`, and `target_hw`.
- `yolo_decode`: `num_classes`, `conf_threshold`, `iou_threshold`, `max_detections`, `strides`, `reg_max`, and `anchor_free`.
- `classification`: `apply_softmax`, `top_k`, and optional class `labels`.
- `audio_mel`: `sample_rate`, `n_fft`, `hop_length`, `n_mels`, `f_min`, `f_max`, and `log_mel`.

### 1.6 `xylo_quant`

Records quantization metadata across layers and groups:

- Global `scheme` (`W8A8`, `W4A8`, `W4A16`, `Int8`, `MixedBit`), `default_weight_bits`, `default_act_bits`, and `default_group_size`.
- Per-layer entries (`LayerQuantMeta`) storing `name`, `weight_bits`, `act_bits`, `group_size`, `method` (`MinMax`, `Mse`, `SmoothQuant`, `Gptq`, `Awq`, `Mixed`), `scales`, `zero_points`, `smooth_scales`, and `outlier_channels`.

### 1.7 `xylo_mesh`

Describes multi-card execution across 1 to 8 MLA100 devices (`/dev/aries0`..`/dev/aries7`):

- Parallelism grid: `cards`, `tp` (tensor parallel), `pp` (pipeline parallel), and `device_paths`.
- Collective schedule (`collectives`): `AllReduceSum`, `AllReduceAvg`, `AllGather`, and `SendRecv` across participating cards.
- Per-card DDR budgets (`per_card_budgets`): `card_index`, `ddr_total_bytes`, `weights_bytes`, `kv_cache_bytes`, `scratch_bytes`, and `assigned_layers` (`[start, end)`).

### 1.8 `xylo_hybrid`

Describes a directed acyclic graph connecting NPU `.mxq` subgraphs with built-in Rust host operators:

- `NpuSubgraph`: references a named `.mxq` component, optional entry point, and preferred core mode.
- `HostOp`: selects one of `RmsNorm`, `LayerNorm`, `RoPE`, `SwiGLU`, `GeGLU`, `Softmax`, `TopK`, `YoloNms`, `RgbNormalize`, `MelSpectrogram`, or `RouterTopK` with an attribute map.

## 2. `.mxqpack` (`MXQP` v1) unified bundle format

A `.mxqpack` file packages one or more `.mxq` subgraphs (`decoder.mxq`, `vision_encoder.mxq`, `audio_encoder.mxq`), host tensors (embeddings, LM head, norms in FP32/FP16/BF16/Q8/Q4), `tokenizer.json`, chat templates, `xylo_ext` metadata, a 64 MiB streaming chunk index, and an optional MoE expert offload table into one self-contained binary file.

All fixed binary fields are little-endian. All payload regions start at 4 KiB (`0x1000`) aligned file offsets so uncompressed entries can be memory-mapped without copying.

### 2.1 File layout

```text
+---------------------------------------------------------------+ 0x0000
| Fixed 64-byte Header (magic = "MXQP", version = 1)            |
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
0x04    2     u16      version = 1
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
- `bit 3 (0x0008)`: One or more payload regions use `lz4` or `zstd` compression.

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

`kind_code` values: `0 = MxqSubgraph`, `1 = HostTensor`, `2 = Tokenizer`, `3 = ChatTemplate`, `4 = Config`, `5 = MoEExpert`, `6 = StreamChunk`, `7 = Custom`.

Compression encodings:

- `0 (None)`: raw bytes stored verbatim (`stored_len == raw_len`).
- `1 (Lz4)`: raw LZ4 block (`lz4_flex::block`), decompressed into an exact `raw_len` buffer.
- `2 (Zstd)`: standard Zstandard frame, decompressed with `raw_len` upper bound.

### 2.4 Streaming chunk index (`StreamChunkTable`)

Large blobs are split on boundaries no larger than `max_chunk_bytes` (default and hard ceiling `64 MiB`, matching `aries_open`'s `max_dma_bytes`). Each chunk carries its own 4 KiB-aligned `file_offset`, `comp_len`, `raw_len`, `compression`, `crc32`, and `sha256`. Runtimes decompress chunk `i + 1` on CPU threads while streaming chunk `i` over PCIe DMA.

### 2.5 MoE expert offload table (`ExpertTable`)

Maps `(layer_idx, expert_idx)` to `(file_offset, comp_len, raw_len, npu_ddr_size, compression, crc32, sha256)` alongside `hot_ddr_budget_bytes` and 4 KiB-aligned `slot_stride_bytes`. Runtimes manage an LRU pool of resident expert slots inside 16 GiB MLA100 DDR and stream inactive experts on demand over PCIe.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
