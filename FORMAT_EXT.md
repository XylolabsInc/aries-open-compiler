# Mobilint ARIES Open format extensions (`@MMA xylo_ext` and `.mxqpack`)

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Two open extensions on top of the Mobilint ARIES (MLA100 / `aries-rb`) `.MXQ` v7/v8 format ([FORMAT.md](FORMAT.md)):

1. `@MMA` `"xylo_ext"` MessagePack namespace for backward-compatible metadata inside standard `.mxq` files.
2. `.mxqpack` (`MXQP` v1) single-file bundle format for multi-component models, 64 MiB streaming chunks, and MoE offload tables.

## 1. Backward-compatible `@MMA` `"xylo_ext"` namespace

A standard `.MXQ` v7/v8 `@MMA` section stores a MessagePack map (`info`, `provenance`, `sg1`, ...). Readers that ignore unknown top-level keys still load files carrying `"xylo_ext"`, keeping compatibility with both `qbruntime` and `aries-rt`.

### 1.1 Preservation and checksum rules

When `mxcc ext-attach` adds `"xylo_ext"` to an `.mxq` file:

1. Header, `@GCX` (MXQv8), and `@BDY` stay byte-for-byte identical.
2. If `@MMA` has zero entries (legacy MXQv7), entry 0 (`schema_flags = 0x1fe0`) is created with `{"xylo_ext": ...}`; otherwise entry 0 is decoded, updated with `"xylo_ext"`, and re-encoded as canonical MessagePack.
3. `@MMA` entry checksum is recomputed as the 32-bit wrapping byte sum of the new MessagePack payload.
4. Header `file_checksum` at `0x14..0x18` is recomputed as `(sum(file[0x00..0x14]) + sum(file[0x18..EOF])) & 0xFFFF_FFFF`.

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

Declares BAR4 32-bit dynamic runtime parameter registers written before dispatch. Default MLA100 bindings:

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

Models with extra dynamic inputs (VLM image token counts, ASR frame lengths, MoE active expert IDs, KV page pointers) append `{"named": "<key>"}` or `{"const": <u32>}` slots with per-slot `cluster_mask` (`bit 0` = cluster 0, `bit 1` = cluster 1).

### 1.4 `xylo_arch`

Self-contained model architecture metadata so runtimes do not need per-model `proxy_*.py` glue.

Supported `family` tags: `Qwen2_5`, `Qwen3`, `Qwen3_5`, `Qwen4MoE`, `Llama3`, `Gemma4`, `Mistral`, `Whisper`, `SenseVoice`, `Vlm`, `Yolo`, `DepthAnything`, `DinoV2`, and `Classifier`.

Fields: `model_name`, `hidden_size`, `intermediate_size`, `vocab_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `max_position_embeddings`, `rope_theta`, `rms_norm_eps`, `bos_token_id`, `eos_token_ids`, `tie_word_embeddings`, `prefill_chunk_size`, `num_experts`, `num_experts_per_tok`, `chat_template`, `components`, `extra`.

### 1.5 `xylo_io_hints`

Host pre/post-processing and tiling hints:

- `input_layout`, `output_layout`: `Nhwc`, `Nchw`, `SeqHidden`, `AudioMel`, or `Raw`.
- `tile_alignment`: 3D tile dims (e.g., `[1, 1, 64]`) and `simd_stride_bytes` (`16`, `32`, or `64`) for AVX2/NEON loops.
- `rgb_normalize`: `mean`, `std`, `scale`, `bgr_order`, `letterbox`, `target_hw`.
- `yolo_decode`: `num_classes`, `conf_threshold`, `iou_threshold`, `max_detections`, `strides`, `reg_max`, `anchor_free`.
- `classification`: `apply_softmax`, `top_k`, optional `labels`.
- `audio_mel`: `sample_rate`, `n_fft`, `hop_length`, `n_mels`, `f_min`, `f_max`, `log_mel`.

### 1.6 `xylo_quant`

Quantization metadata across layers and groups:

- Global `scheme` (`W8A8`, `W4A8`, `W4A16`, `Int8`, `MixedBit`), `default_weight_bits`, `default_act_bits`, `default_group_size`.
- Per-layer `LayerQuantMeta`: `name`, `weight_bits`, `act_bits`, `group_size`, `method` (`MinMax`, `Mse`, `SmoothQuant`, `Gptq`, `Awq`, `Mixed`), `scales`, `zero_points`, `smooth_scales`, `outlier_channels`, and `w6_planes` on W6-plane projections.
- Optional build records `imatrix`, `bits_map` and `gptq_prior` ([below](#importance-matrix-and-width-map-imatrix-bits_map)).

#### W6 planes (`weight_bits = 6`)

A W6 projection stores codes `c` in `[-34, 29]` (one symmetric scale per output channel) as a W4 plane `h = floor((c + 2) / 4)` in `[-8, 7]` and a W2 plane `l = c - 4h` in `{-2, -1, 0, +1}`. Each of its subgraphs is a GEMM over `K' = 2K`: the weights are `[H | L]` and the host writes the A16 input `[4q ; q]` with `|q| <= 8159`, so one accumulator sums `sum_k c_k q_k` and the `0xFF44` record requantizes once with the per-channel scale of `c`. The host never adds plane outputs.

- `LayerQuantMeta.w6_planes`: `{"k": K, "factor": 4, "a16_code_max": 8159}` (absent on every other projection).
- Each subgraph's `@MMA.mxcc_sim` carries the same record as `w6_planes_v1`; its `@IPT` has `2K` channels and `@MMA.mxcc_sim.ops[0].kind.Linear.bits = 6`. A runtime identifies W6 subgraphs by this record, never by blob sizes.
- `@WEG`, per 64-output block: the W4 plane of the K-wide block, packed and bank-interleaved exactly as a W4 projection packs it (`K/64 * 2048` B), immediately followed by the W2 plane packed as a W2 projection packs it (`K/64 * 1024` B).
- The instruction stream chunks each plane on its own into `<= 32`-tile chunks (W4 chunks, then W2 chunks, `K/64` even), and every `MAC_EXEC` selects its chunk's width in its own `regs[6]`.
- The bundle declares `required_features: ["w6_planes_v1"]` (`MXQP` v2) whenever it contains a W6 projection.

#### Importance matrix and width map (`imatrix`, `bits_map`)

Three optional records describe how `mxcc compile-llm` chose the weights:

- `xylo_quant.imatrix`, present only when `--imatrix FILE` built the pack: `{"sha256": "<hex>", "format": "gguf", "datasets": ["calib.txt"], "chunk_count": 100, "chunk_size": 512, "weight": 1.0, "lambda": 1.0, "entries_used": 197}`. `sha256` is the SHA-256 of the imatrix file and `format` is `"gguf"` or `"dat"`. `datasets`, `chunk_count` and `chunk_size` are copied from the file (`chunk_size` is `0` in a legacy `.dat` file). `weight` and `lambda` are `--imatrix-weight` and `--imatrix-lambda`, and `entries_used` counts the file's entries that describe an input of the build.
- `xylo_quant.bits_map`, present only when `--bits-map FILE` built the pack: `{"sha256": "<hex>", "rules": [{"layers": "*", "role": "gate_up_proj", "bits": 6}, ...]}`. `sha256` is the SHA-256 of the map file, and `rules` are its rules in file order with `layers` as written and canonical role names, so `{"rules": ...}` is again a valid `--bits-map` file. The width of each projection stays in `LayerQuantMeta.weight_bits`.
- `xylo_quant.gptq_prior`, present when GPTQ added the Hessian prior built from the calibration alone (a calibrated Llama or Qwen build with `--weights gptq` and without `--imatrix`, unless `--imatrix-lambda 0`): `{"lambda": 1.0}`, the strength of that prior. With `--imatrix`, the strength is `xylo_quant.imatrix.lambda` and this record is absent. Gemma 4 and Raon-1-nano packs never carry it.

Builds without `--imatrix` and `--bits-map` carry none of these fields, and keep their bytes, unless GPTQ added the calibration prior; `--imatrix-lambda 0` leaves it out. `aries-ext` (`aries-open-runtime`) deserializes `xylo_quant` without `deny_unknown_fields` and checks the manifest CRC over its raw bytes, so runtimes that predate the fields load these packs and ignore them.

### 1.7 `xylo_mesh`

Multi-card execution across 1 to 8 MLA100 devices (`/dev/aries0`..`/dev/aries7`):

- Parallelism grid: `cards`, `tp` (tensor parallel), `pp` (pipeline parallel), `device_paths`.
- Collectives (`collectives`): `AllReduceSum`, `AllReduceAvg`, `AllGather`, `SendRecv`.
- Per-card DDR budgets (`per_card_budgets`): `card_index`, `ddr_total_bytes`, `weights_bytes`, `kv_cache_bytes`, `scratch_bytes`, `assigned_layers` (`[start, end)`).

### 1.8 `xylo_hybrid`

DAG linking NPU `.mxq` subgraphs with built-in Rust host ops:

- `NpuSubgraph`: named `.mxq` component, optional entry point, preferred core mode.
- `HostOp`: `RmsNorm`, `LayerNorm`, `RoPE`, `SwiGLU`, `GeGLU`, `Softmax`, `TopK`, `YoloNms`, `RgbNormalize`, `MelSpectrogram`, or `RouterTopK` with an attribute map.

## 2. `.mxqpack` (`MXQP` v1) unified bundle format

Packages `.mxq` subgraphs (`decoder.mxq`, `vision_encoder.mxq`, `audio_encoder.mxq`), host tensors (FP32/FP16/BF16/Q8/Q4), `tokenizer.json`, chat templates, `xylo_ext`, a 64 MiB streaming chunk index, and an optional MoE expert offload table in one binary file. Fixed fields are little-endian; payload regions align on 4 KiB (`0x1000`) for zero-copy `mmap`.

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
- `bit 3 (0x0008)`: one or more payloads use `lz4` or `zstd`.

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

`kind_code`: `0 = MxqSubgraph`, `1 = HostTensor`, `2 = Tokenizer`, `3 = ChatTemplate`, `4 = Config`, `5 = MoEExpert`, `6 = StreamChunk`, `7 = Custom`.

Compression: `0 (None)` raw verbatim (`stored_len == raw_len`); `1 (Lz4)` raw LZ4 block (`lz4_flex::block`) to exact `raw_len`; `2 (Zstd)` standard Zstandard frame bounded by `raw_len`.

### 2.4 Streaming chunk index (`StreamChunkTable`)

Splits large blobs on boundaries `<= max_chunk_bytes` (default and hard cap `64 MiB`, matching `aries_open` `max_dma_bytes`). Each chunk carries 4 KiB-aligned `file_offset`, `comp_len`, `raw_len`, `compression`, `crc32`, and `sha256` so runtimes decompress chunk `i + 1` on CPU while streaming chunk `i` over PCIe DMA.

### 2.5 MoE expert offload table (`ExpertTable`)

Maps `(layer_idx, expert_idx)` to `(file_offset, comp_len, raw_len, npu_ddr_size, compression, crc32, sha256)` with `hot_ddr_budget_bytes` and 4 KiB-aligned `slot_stride_bytes` for LRU expert caching inside 16 GiB MLA100 DDR.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
