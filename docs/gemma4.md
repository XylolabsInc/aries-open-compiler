# Gemma 4

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

`mxcc compile-llm` compiles the text decoders of Gemma 4 E2B, E4B and 12B. It recognizes them by their `config.json`. `mxcc compile-gemma4-mm` compiles the vision and audio encoders into separate bundles:

| Model | `--modality` |
| --- | --- |
| E2B, E4B | `vision`, `audio` |
| 12B | `unified`, for pictures and sound |

## Commands

```bash
# Text decoder with 4-bit weights
mxcc compile-llm --model-dir /path/to/gemma-4-E2B-it \
  --bits 4 --lm-head-bits 8 --weights gptq --oc-shards 4 --fuse-qkv-mlp \
  --calib-tokens-file calib.txt --calib-seq-len 256 \
  -o gemma4_e2b.mxqpack

# 8-bit weights, 16-bit activations, 4x output headroom
mxcc compile-llm --model-dir /path/to/gemma-4-E2B-it \
  --bits 8 --lm-head-bits 8 --weights mse --act-bits 16 --out-bits 16 --o16-out-headroom 4 \
  --core-mode global8 --oc-shards 1 --prefill-batch 64 --fuse-qkv-mlp --mxq-version 8 \
  --calib-tokens-file calib.txt --calib-seq-len 256 \
  -o gemma4_e2b_w8a16.mxqpack

# 4-bit weights with some 8-bit layers, 16-bit activations, 4x output headroom
mxcc compile-llm --model-dir /path/to/gemma-4-E2B-it \
  --bits 4 --lm-head-bits 8 --mixed-w8-layers edges \
  --mixed-w8-projs v_proj,qk_proj,o_proj,down_proj,lm_head --weights gptq --hadamard \
  --act-bits 16 --out-bits 16 --o16-out-headroom 4 \
  --core-mode global8 --oc-shards 1 --prefill-batch 128 --fuse-qkv-mlp --mxq-version 8 \
  --calib-tokens-file calib.txt --calib-seq-len 256 \
  -o gemma4_e2b_w4a16.mxqpack

# KL divergence and perplexity against the original model, on the simulator
mxcc eval-llm-kl --model-dir /path/to/gemma-4-E2B-it \
  --pack gemma4_e2b.mxqpack --tokens-file heldout.txt --seq-len 512 --max-chunks 4

# Vision encoder
mxcc compile-gemma4-mm --model-dir /path/to/gemma-4-E2B-it \
  --modality vision --core-mode global8 -o gemma4_e2b_vision.mxqpack

# Compare the FP32 reference in mxcc with outputs from PyTorch
mxcc check-gemma4-golden --model-dir /path/to/gemma-4-E2B-it --golden-json golden.json
mxcc check-gemma4-mm-golden --model-dir /path/to/gemma-4-E2B-it \
  --modality vision --golden-json vision_golden.json
```

The token embeddings are stored with 8 bits and the norms as FP32; both stay on the host. For the 12B model, the calibration also uses synthetic picture and sound inputs.

A pack built with `--hadamard` needs a runtime that supports rotation; older ones refuse it.

## Output headroom

With 16-bit outputs, some values in the MLP layers go beyond the calibrated range and are cut off. `--o16-out-headroom 4` widens the range and removes almost all of this. KL divergence from the FP32 model, lower is better:

| Pack | `H` | Chat KL | WikiText KL |
|---|---|---|---|
| `E2B-it` W8A16, M64 | 1 | 0.0936 | 0.0171 |
| `E2B-it` W8A16, M64 | 4 | 0.0069 | 0.0088 |
| `E2B` W8A16, M64 | 1 | 0.0131 | 0.0085 |
| `E2B` W8A16, M64 | 4 | 0.0040 | 0.0025 |
| `E2B-it` W4A16 mixed, M128 | 1 | 0.289 | 0.141 |
| `E2B-it` W4A16 mixed, M128 | 4 | 0.156 | 0.131 |

`H` is the headroom, M the prefill batch. The packs were built with the second and third command above and measured on the CPU simulator over 8 chat sequences and 8 x 511 WikiText-2 tokens.

On an MLA100, the two W8A16 packs with `H = 4` gave the same logits as the simulator, byte for byte, on two test sequences. On a fixed set of 1,000 zero-shot MMLU questions they scored 57.70 % (E2B-it; 57.50 % with `H = 1`) and 54.90 % (E2B; 52.60 % with `H = 1`).

## License and trademarks

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
