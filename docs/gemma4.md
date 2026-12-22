# Gemma 4 compilation (`mxcc`)

How `aries-open-compiler` (`mxcc`) compiles Hugging Face Gemma 4 text decoders and multimodal encoders (`E2B`, `E4B`, and `12B`) into native Mobilint ARIES (MLA100 / `aries-rb`) `.mxqpack` bundles (`crates/mxcc-emit/src/gemma4.rs`, `crates/mxcc-emit/src/gemma4_mm.rs`, `crates/mxcc/src/main.rs`).

## Supported variants

| Variant | Text decoder structure | Multimodal path |
| --- | --- | --- |
| Gemma 4 E2B | Per-layer embeddings (`PLE`), KV-shared upper layers with double-wide MLP, hybrid sliding/full proportional RoPE, Q8 tied embeddings | Separate `vision` (SigLIP ViT) and `audio` (USM Conformer) `.mxqpack` sidecars |
| Gemma 4 E4B | Per-layer embeddings (`PLE`), KV-shared upper layers, hybrid sliding/full proportional RoPE, Q8 tied embeddings | Separate `vision` (SigLIP ViT) and `audio` (USM Conformer) `.mxqpack` sidecars |
| Gemma 4 12B | No PLE (`hidden_size_per_layer_input = 0`), full-attention layers with `attention_k_eq_v = true` (fused `qk_proj`), no KV sharing | Encoder-free `unified` sidecar (`patch_dense` + `embed_audio`) with unified multimodal decoder calibration |

## Text decoder `.mxqpack` layout

`mxcc compile-llm` detects Gemma 4 automatically from `config.json` (`model_type == "gemma4"` or nested `text_config.model_type == "gemma4_text"`):

- Host tables: `embed_tokens` and (when `has_ple()`) `embed_tokens_per_layer` are stored as per-row symmetric `Q8` host tensors (`HostTensorDtype::Q8`) with accompanying `Fp32` row scales (`embed_tokens_scales`, `embed_tokens_per_layer_scales`). Norm weights (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`, `q_norm`, `k_norm`, `final_norm`, layer scalars) stay `Fp32`.
- NPU subgraphs: Each linear projection (`qkv_proj` / `qk_proj` / `q_proj`, `o_proj`, `gate_up_proj`, `down_proj`, optional PLE projections `per_layer_model_projection` / `per_layer_projection`, and `lm_head`) lowers to native ARIES GEMM `.mxq` subgraphs (`W8xA8` or `W4xA8`, `Single`, `Global4`, or `Global8`, with `--oc-shards` and `--fuse-qkv-mlp`). KV-shared layers omit `k_proj`/`v_proj`/`k_norm` and reuse the source layer's cached KV state.
- 12B unified calibration: On encoder-free `12B` checkpoints containing `model.vision_embedder.patch_dense.weight`, `calibrate_gemma4_fp32_chunks_rot` appends synthetic vision (bidirectional span) and audio chunks from `build_unified_mm_calib_chunks` so early decoder layers calibrate for multimodal dynamic range alongside text tokens.
- Container version guard (`MXQP` v1 vs v2): Bundles compiled without `--hadamard` emit `MXQP v1`. Enabling `--hadamard` (`--hadamard-block <pow2>`) stores `hadamard_max_block`, sets `FLAG_HAS_HADAMARD_ROTATION`, declares `required_features: ["hadamard_block_v1"]`, and bumps the `.mxqpack` header to `MXQP v2` so `MXQP v1`-only runtimes reject rotated bundles with `UnsupportedVersion(2)` instead of executing with unrotated activations.

## Multimodal sidecars (`compile-gemma4-mm`)

`mxcc compile-gemma4-mm` builds standalone W8A8 `.mxqpack` sidecars with `gemma4_mm_config.json`:

- `--modality vision` (E2B/E4B): SigLIP ViT patch embedder, 2-D rotary attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), optional clipped linear bounds, spatial pooling, and `embed_vision` projection.
- `--modality audio` (E2B/E4B): 2-stage Conv2D subsampling on host (`aud_sub_c0_w`, `aud_sub_c1_w`), NPU `aud_sub_input_proj`, USM Conformer blocks (FFN1, relative-position self-attention, LConv1D, FFN2), `output_proj`, and `embed_audio` projection.
- `--modality unified` (12B): `vision_embedder` (`patch_ln1`, `patch_dense`, `patch_ln2`, `pos_embedding`, `pos_norm`), `embed_vision`, and `embed_audio` linear projections.

## CLI reference

```bash
# Compile Gemma 4 text decoder (MXQP v1 default; add --hadamard for MXQP v2)
mxcc compile-llm --model-dir /path/to/gemma-4-E2B-it \
  --bits 4 --lm-head-bits 8 --weights gptq --oc-shards 4 --fuse-qkv-mlp \
  --calib-tokens-file calib.txt --calib-seq-len 256 \
  -o gemma4_e2b.mxqpack

# W8A16 with 4x O16 output headroom (see below)
mxcc compile-llm --model-dir /path/to/gemma-4-E2B-it \
  --bits 8 --lm-head-bits 8 --weights mse --act-bits 16 --out-bits 16 --o16-out-headroom 4 \
  --core-mode global8 --oc-shards 1 --prefill-batch 64 --fuse-qkv-mlp --mxq-version 8 \
  --calib-tokens-file calib.txt --calib-seq-len 256 \
  -o gemma4_e2b_w8a16.mxqpack

# W4A16 with W8 edge layers and projections, 4x O16 output headroom
mxcc compile-llm --model-dir /path/to/gemma-4-E2B-it \
  --bits 4 --lm-head-bits 8 --mixed-w8-layers edges \
  --mixed-w8-projs v_proj,qk_proj,o_proj,down_proj,lm_head --weights gptq --hadamard \
  --act-bits 16 --out-bits 16 --o16-out-headroom 4 \
  --core-mode global8 --oc-shards 1 --prefill-batch 128 --fuse-qkv-mlp --mxq-version 8 \
  --calib-tokens-file calib.txt --calib-seq-len 256 \
  -o gemma4_e2b_w4a16.mxqpack

# Host-simulated held-out KL divergence and perplexity vs FP32 safetensors
mxcc eval-llm-kl --model-dir /path/to/gemma-4-E2B-it \
  --pack gemma4_e2b.mxqpack --tokens-file heldout.txt --seq-len 512 --max-chunks 4

# Compile multimodal sidecar (vision | audio | unified)
mxcc compile-gemma4-mm --model-dir /path/to/gemma-4-E2B-it \
  --modality vision --oc-shards 4 --core-mode single -o gemma4_e2b_vision.mxqpack

# Verify host FP32 reference against a PyTorch golden JSON
mxcc check-gemma4-golden --model-dir /path/to/gemma-4-E2B-it --golden-json golden.json
mxcc check-gemma4-mm-golden --model-dir /path/to/gemma-4-E2B-it \
  --modality vision --golden-json vision_golden.json
```

## O16 output headroom

`--o16-out-headroom H` (`1`, `2` or `4`; default `1`) widens the output step of every O16-output projection by `H`, so the 16-bit output holds `H` times the calibrated range before it clips. With the default, packs whose O16 tiles are within the hardware limits are byte-identical to builds without the option; a tile outside them is now a compile error. In `W8A16`/`W4A16` Gemma 4 `E2B` packs, outputs beyond the calibrated range clip at the O16 limit, mostly in the double-wide MLP layers. `H = 4` gives up 2 bits of output resolution and removes almost all of that clipping. The option works the same way for Llama/Qwen packs ([quantization.md](quantization.md#16-bit-activations-and-outputs-a16--o16)).

The instruction streams stay byte-identical. The post-MAC parameters are encoded at the calibrated scales. Each O16 tile then raises its `byte[496]` base by as much of `log2(H)` as the limits allow after the raise: base at most `63`, and every lane shift `base + nibble - 15` at most `48`. Both multiplier planes take the rest, divided by the remaining power of 2 with half-up rounding, so every lane keeps its scale to within that rounding. A lane whose divided multiplier would round to zero, or would be more than 1/64 off, is a compile error that names the lane; build that pack with a lower `H`. The `@OPT` output scales, the `@MMA` simulator plan scales and the `xylo_ext` quant scales grow by exactly `H`; the plan's `base_shift` is nominal (O16 requantization does not read it) and follows the widened scales. `compile-llm` prints how many tiles took the multiplier path; for the three `H = 4` packs below it was `0` of `18,944`.

KL divergence to FP32 over 8 chat sequences and 8 x 511 WikiText-2 rows, from logits of the `aries-open-runtime` CPU simulator (`aries-rt pack-llm --cpu-sim --eval-logits-out`) on packs compiled with the two commands above (`gemma-4-E2B` for the base rows):

| Pack | `H` | Chat KL | WikiText KL |
|---|---|---|---|
| `E2B-it` W8A16, M64 | 1 | 0.0936 | 0.0171 |
| `E2B-it` W8A16, M64 | 4 | 0.0069 | 0.0088 |
| `E2B` W8A16, M64 | 1 | 0.0131 | 0.0085 |
| `E2B` W8A16, M64 | 4 | 0.0040 | 0.0025 |
| `E2B-it` W4A16 mixed, M128 | 1 | 0.289 | 0.141 |
| `E2B-it` W4A16 mixed, M128 | 4 | 0.156 | 0.131 |

Build: packs from an `aries-open-compiler` build before v0.1.1 (2026-12-19) with the two commands above, on `google/gemma-4-E2B-it` `4adf1574` and `google/gemma-4-E2B` `433813a6`. Calibration uses 1,024 `<bos>`-prefixed token IDs (`gemma4_calib_bos_1024.txt`) with `--calib-seq-len 256`. The three `H = 4` packs (`2c88f855`, `51865a37`, `e21694c3`) are byte-identical to the earlier builds of this option. Logits come from an `aries-open-runtime` build before v0.1.1 (2026-12-19), teacher-forced with `aries-rt pack-llm PACK --cpu-sim --prompt-ids IDS --max-tokens 0 --eval-logits-out FILE`. The KL at each position is taken over the FP32 reference's top-K log-probabilities plus one tail bucket, averaged separately over the chat and the WikiText-2 positions.

On MLA100 silicon, both `H = 4` W8A16 M64 packs gave the CPU simulator's logits byte for byte on one chat and one WikiText-2 sequence. On a pinned 1,000-question zero-shot MMLU subset they scored 57.70 % (`E2B-it`, `2c88f855`; 57.50 % at `H = 1`) and 54.90 % (`E2B`, `51865a37`; 52.60 % at `H = 1`).

## Validation scope

- Synthetic `E2B` and `12B` text decoders and synthetic `vision`, `audio`, and `unified` sidecars are covered by unit tests verifying `Config` parsing, `PLE`/KV-sharing/RoPE invariants, `mxcc validate` (`0 errors, 0 warnings`) on every emitted `.mxq` subgraph, `MXQP v1`/`v2` Hadamard guards, `12B` unified multimodal calibration, and host-simulated cosine/KL parity against FP32.
- `mxcc eval-llm-kl` and `compile-gemma4-mm` cosine checks run on the host simulator (`CachedAriesLinear`), not on physical MLA100 silicon. End-to-end live silicon execution of Gemma 4 `E2B`/`E4B`/`12B` decoders and multimodal sidecars requires a runtime with Gemma 4 and (for `--hadamard` packs) `MXQP v2` support and runs separately during runtime release qualification.

## License and trademarks

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
