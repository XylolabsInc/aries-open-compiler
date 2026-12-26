# `xylo_ext` metadata and `.mxqpack` bundles

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Two open extensions of the [`.mxq` format](FORMAT.md): metadata inside an `.mxq` file, and a bundle that holds a whole model in one file.

## 1. `xylo_ext` metadata

`xylo_ext` is one more key in the MessagePack map of `@MMA`. Readers that ignore unknown keys still load the file. `mxcc ext-attach` adds it, creates the `@MMA` entry if there is none, and updates the entry checksum and the file checksum. `@GCX` and `@BDY` stay as they are.

### 1.1 Top-level map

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

All six parts are optional.

### 1.2 `xylo_dyn_params`

32-bit values that the runtime writes to the card before a run, at `0x1_08c0_0000` for cluster 0 and `0x1_18c0_0000` for cluster 1:

| Offset | Slot | Value |
| --- | --- | --- |
| `+0x00` | `in_delta` | Offset of the input in card memory |
| `+0x04` | `out_delta` | Offset of the output in card memory |
| `+0x08` | `seq_len` | Number of new tokens |
| `+0x0c` | `cache_end` | Cached tokens plus `seq_len` |

More slots can follow as `{"named": "<key>"}` or `{"const": <u32>}`. `cluster_mask` picks the clusters (bit 0 = cluster 0, bit 1 = cluster 1).

### 1.3 `xylo_arch`

The model's dimensions.

`family` is one of `Qwen2_5`, `Qwen3`, `Qwen3_5`, `Qwen4MoE`, `Llama3`, `Gemma4`, `Mistral`, `Whisper`, `SenseVoice`, `Vlm`, `Yolo`, `DepthAnything`, `DinoV2`, and `Classifier`.

Fields: `model_name`, `hidden_size`, `intermediate_size`, `vocab_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `max_position_embeddings`, `rope_theta`, `rms_norm_eps`, `bos_token_id`, `eos_token_ids`, `tie_word_embeddings`, `prefill_chunk_size`, `num_experts`, `num_experts_per_tok`, `chat_template`, `components`, `extra`.

### 1.4 `xylo_io_hints`

How the host prepares inputs and reads outputs:

- `input_layout`, `output_layout`: `Nhwc`, `Nchw`, `SeqHidden`, `AudioMel`, or `Raw`.
- `tile_alignment`: tile size, for example `[1, 1, 64]`, with `simd_stride_bytes` (16, 32 or 64).
- `rgb_normalize`: `mean`, `std`, `scale`, `bgr_order`, `letterbox`, `target_hw`.
- `yolo_decode`: `num_classes`, `conf_threshold`, `iou_threshold`, `max_detections`, `strides`, `reg_max`, `anchor_free`.
- `classification`: `apply_softmax`, `top_k`, optional `labels`.
- `audio_mel`: `sample_rate`, `n_fft`, `hop_length`, `n_mels`, `f_min`, `f_max`, `log_mel`.

### 1.5 `xylo_quant`

How the weights and activations were quantized:

- For the whole model: `scheme` (`W8A8`, `W4A8`, `W4A16`, `Int8`, `MixedBit`), `default_weight_bits`, `default_act_bits`, `default_group_size`.
- For each layer (`LayerQuantMeta`): `name`, `weight_bits`, `act_bits`, `group_size`, `method` (`MinMax`, `Mse`, `SmoothQuant`, `Gptq`, `Awq`, `Mixed`), `scales`, `zero_points`, `smooth_scales`, `outlier_channels` and, with 6-bit weights, `w6_planes`.
- Optional: `imatrix`, `bits_map` and `gptq_prior` ([below](#importance-matrix-and-width-map-imatrix-bits_map)).

#### W6 planes (`weight_bits = 6`)

A 6-bit weight `c` from -34 to 29 is stored as a 4-bit part `h = floor((c + 2) / 4)` and a 2-bit part `l = c - 4h`. The program multiplies `2K` inputs instead of `K`: the host sends `[4q ; q]`, with 16-bit inputs `|q| <= 8159`, and the weights are `[H | L]`.

- `LayerQuantMeta.w6_planes` is `{"k": K, "factor": 4, "a16_code_max": 8159}`. Each `.mxq` of the projection has the same record as `@MMA.mxcc_sim.w6_planes_v1`; a runtime recognizes 6-bit programs by it.
- For each 64 outputs, the weight data holds all 4-bit tiles and then all 2-bit tiles, each packed as in [FORMAT.md](FORMAT.md#weights).
- The bundle lists `w6_planes_v1` in `required_features`.

#### Importance matrix and width map (`imatrix`, `bits_map`)

| Record | Present with | Content |
| --- | --- | --- |
| `xylo_quant.imatrix` | `--imatrix FILE` | `sha256` and `format` (`gguf` or `dat`) of the file; `datasets`, `chunk_count` and `chunk_size` as given in it; `weight` and `lambda` (the options); `entries_used` |
| `xylo_quant.bits_map` | `--bits-map FILE` | `sha256` of the file and its `rules`, which are again a valid `--bits-map` file |
| `xylo_quant.gptq_prior` | GPTQ with calibration and without `--imatrix`, unless `--imatrix-lambda 0` | `lambda`, the strength of the prior |

Runtimes that don't know these records ignore them.

### 1.6 `xylo_mesh`

A model split over 1 to 8 cards:

- `cards`, `tp` (tensor parallel), `pp` (pipeline parallel), `device_paths`.
- Collectives (`collectives`): `AllReduceSum`, `AllReduceAvg`, `AllGather`, `SendRecv`.
- `per_card_budgets`: `card_index`, `ddr_total_bytes`, `weights_bytes`, `kv_cache_bytes`, `scratch_bytes`, `assigned_layers` (`[start, end)`).

### 1.7 `xylo_hybrid`

A graph of NPU programs and host operations:

- `NpuSubgraph`: named `.mxq` component, optional entry point, preferred core mode.
- `HostOp`: `RmsNorm`, `LayerNorm`, `RoPE`, `SwiGLU`, `GeGLU`, `Softmax`, `TopK`, `YoloNms`, `RgbNormalize`, `MelSpectrogram`, or `RouterTopK` with an attribute map.

## 2. `.mxqpack` bundles

A bundle holds `.mxq` programs, host tensors, the tokenizer, the chat template and `xylo_ext`. Numbers are little-endian. Each payload starts at a multiple of 4 KiB, so that a reader can map it into memory.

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
0x04    2     u16      version (1 or 2)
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
- `bit 4 (0x0010)`: rotated weights (`hadamard_block_v1`).
- `bit 5 (0x0020)`: 16-bit inputs or outputs (`a16_s8s8_v1`).
- `bit 6 (0x0040)`: programs for several rows (`batched_gemm_v1`).

Bundles that use one of the last three, `w6_planes_v1`, `onnx_plan_v2` or `onnx_plan_v3` have version 2 and name them in `required_features` of the manifest. A reader refuses a bundle with a feature it does not know.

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

Lz4 payloads are raw LZ4 blocks, Zstd payloads standard frames.

### 2.4 Streaming chunk index (`StreamChunkTable`)

Splits large payloads into chunks of at most 64 MiB. Each chunk has `file_offset`, `comp_len`, `raw_len`, `compression`, `crc32` and `sha256`.

### 2.5 Expert table (`ExpertTable`)

For mixture-of-experts models: maps `(layer_idx, expert_idx)` to `file_offset`, `comp_len`, `raw_len`, `npu_ddr_size`, `compression`, `crc32` and `sha256`. `hot_ddr_budget_bytes` and `slot_stride_bytes` set how many experts stay in card memory.

### 2.6 ONNX graph plan (`onnx_pack_plan.json`)

`mxcc compile-onnx-pack` stores the host and NPU ops of a model in this entry. Its `version` is the lowest one that has all the ops of the plan:

- Version 1 runs on every release of `aries-open-runtime`.
- Version 2 adds the op `host_unary` with `func.type` `gelu_erf` (ONNX `Gelu` with `approximate = "none"`, the default), `trunc` (casts to an integer type and integer division), `wrap` (casts to a narrower integer type) or `non_zero` (casts to BOOL). It needs `aries-open-runtime` v0.4.1 or later (`onnx_plan_v2`).
- Version 3 adds more `host_unary` functions (`exp`, `log`, `erf`, `sin`, `cos`, `tan`, `abs`, `reciprocal`, `softplus`, `mish`, `hard_swish`, `hard_sigmoid`, `leaky_relu`, `celu`, `quick_gelu`) and the ops `host_binary` (`max`, `min`, `p_relu` and comparisons), `host_reduce_min`, `host_group_norm`, `host_conv_transpose2d`, `host_resample` (linear and cubic `Resize`, one axis at a time) and `host_recurrent` (`RNN`, `GRU`, `LSTM`). It needs v0.5.0 or later (`onnx_plan_v3`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
