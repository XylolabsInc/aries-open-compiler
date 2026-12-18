<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Gemma 4 compilation (`mxcc`)

Compiling Hugging Face Gemma 4 text decoders and multimodal encoders (`E2B`, `E4B`, `12B`) into native Mobilint ARIES (MLA100 / `aries-rb`) `.mxqpack` bundles (`crates/mxcc-emit/src/gemma4.rs`, `crates/mxcc-emit/src/gemma4_mm.rs`, `crates/mxcc/src/main.rs`).

## Supported variants

| Variant | Text decoder structure | Multimodal path |
| --- | --- | --- |
| Gemma 4 E2B | Per-layer embeddings (`PLE`), KV-shared upper layers with double-wide MLP, hybrid sliding/full proportional RoPE, Q8 tied embeddings | Separate `vision` (SigLIP ViT) and `audio` (USM Conformer) `.mxqpack` sidecars |
| Gemma 4 E4B | Per-layer embeddings (`PLE`), KV-shared upper layers, hybrid sliding/full proportional RoPE, Q8 tied embeddings | Separate `vision` (SigLIP ViT) and `audio` (USM Conformer) `.mxqpack` sidecars |
| Gemma 4 12B | No PLE (`hidden_size_per_layer_input = 0`), full-attention layers with `attention_k_eq_v = true` (fused `qk_proj`), no KV sharing | Encoder-free `unified` sidecar (`patch_dense` + `embed_audio`) with unified multimodal decoder calibration |

## Text decoder `.mxqpack` layout

`mxcc compile-llm` detects Gemma 4 from `config.json` (`model_type == "gemma4"` or nested `text_config.model_type == "gemma4_text"`):

- Host tables: `embed_tokens` and (when `has_ple()`) `embed_tokens_per_layer` store per-row symmetric `Q8` host tensors (`HostTensorDtype::Q8`) with `Fp32` row scales (`embed_tokens_scales`, `embed_tokens_per_layer_scales`). Norm weights and layer scalars stay `Fp32`.
- NPU subgraphs: linear projections (`qkv_proj` / `qk_proj` / `q_proj`, `o_proj`, `gate_up_proj`, `down_proj`, optional PLE projections `per_layer_model_projection` / `per_layer_projection`, and `lm_head`) lower to native ARIES GEMM `.mxq` subgraphs (`W8`/`W4`, `A8`/`A16`, `Single`/`Global4`/`Global8`, `--oc-shards`, `--fuse-qkv-mlp`, optional `--prefill-rows`). KV-shared layers omit `k_proj`/`v_proj`/`k_norm` and reuse the source layer's KV state.
- 12B unified calibration: when `model.vision_embedder.patch_dense.weight` is present, `calibrate_gemma4_fp32_chunks_rot` appends synthetic vision (bidirectional span) and audio chunks from `build_unified_mm_calib_chunks` so early decoder layers calibrate for multimodal dynamic range alongside text.
- `MXQP` version guard: plain builds emit `MXQP v1`. Enabling `--hadamard` (`--hadamard-block <pow2>`), 16-bit activations (`--act-bits 16` / `--out-bits 16` / `--a16-projs` / `--o16-projs`), or batched prefill (`--prefill-rows`) sets the corresponding `FLAG_HAS_*` header bit, populates manifest `required_features`, and bumps the header to `MXQP v2` so `v1`-only runtimes reject them with `UnsupportedVersion(2)`.

## Multimodal sidecars (`compile-gemma4-mm`)

`mxcc compile-gemma4-mm` builds standalone W8A8 `.mxqpack` sidecars with `gemma4_mm_config.json`:

- `--modality vision` (E2B/E4B): SigLIP ViT patch embedder, 2-D rotary attention layers (`q/k/v/o`, `gate/up/down`), optional clipped linear bounds, spatial pooling, and `embed_vision` projection.
- `--modality audio` (E2B/E4B): 2-stage Conv2D subsampling on host (`aud_sub_c0_w`, `aud_sub_c1_w`), NPU `aud_sub_input_proj`, USM Conformer blocks (FFN1, relative-position self-attention, LConv1D, FFN2), `output_proj`, and `embed_audio` projection.
- `--modality unified` (12B): `vision_embedder` (`patch_ln1`, `patch_dense`, `patch_ln2`, `pos_embedding`, `pos_norm`), `embed_vision`, and `embed_audio` linear projections.

## CLI reference

```sh
# Compile Gemma 4 text decoder (MXQP v1 default; add --hadamard / --act-bits 16 / --prefill-rows 64 for MXQP v2)
mxcc compile-llm --model-dir /path/to/gemma-4-E2B-it \
  --bits 4 --lm-head-bits 8 --weights gptq --oc-shards 4 --fuse-qkv-mlp \
  --calib-tokens-file calib.txt --calib-seq-len 256 \
  -o gemma4_e2b.mxqpack

# Host-simulated held-out KL divergence and perplexity vs FP32 safetensors
mxcc eval-llm-kl --model-dir /path/to/gemma-4-E2B-it \
  --pack gemma4_e2b.mxqpack --tokens-file heldout.txt --seq-len 512 --max-chunks 4

# Compile multimodal sidecar (vision | audio | unified)
mxcc compile-gemma4-mm --model-dir /path/to/gemma-4-E2B-it \
  --modality vision --oc-shards 4 --mode single -o gemma4_e2b_vision.mxqpack

# Compare host FP32 reference against a PyTorch golden JSON
mxcc check-gemma4-golden --model-dir /path/to/gemma-4-E2B-it --golden golden.json
mxcc check-gemma4-mm-golden --model-dir /path/to/gemma-4-E2B-it \
  --modality vision --golden vision_golden.json
```

## Validation scope

- Unit tests cover synthetic `E2B` and `12B` text decoders and `vision`, `audio`, and `unified` sidecars: `Config` parsing, `PLE`/KV-sharing/RoPE invariants, `mxcc validate` (`0 errors, 0 warnings`) on emitted `.mxq` subgraphs, `MXQP v1`/`v2` feature guards, `12B` unified multimodal calibration, and host-simulated cosine/KL parity against FP32.
- `mxcc eval-llm-kl` and `compile-gemma4-mm` cosine checks run on the host simulator (`CachedAriesLinear`). Live MLA100 execution runs through `aries-open-runtime` (`aries-rt pack-llm`, which supports Gemma 4 and `MXQP v2`).

## License

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
