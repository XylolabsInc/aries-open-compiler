<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Compiling an LLM (`mxcc compile-llm`)

`mxcc compile-llm` turns a Hugging Face checkpoint into a `.mxqpack` for `aries-rt pack-llm`. The NPU runs the linear projections and `lm_head`. The host runs norms, RoPE, activations and attention.

```sh
mxcc compile-llm --model-dir ./Qwen3-1.7B -o qwen3-1.7b-w8a16.mxqpack \
  --bits 8 --lm-head-bits 8 --act-bits 16 --out-bits 16 \
  --core-mode global8 --prefill-batch 64 --fuse-qkv-mlp --mxq-version 8 \
  --calib-tokens-file calib.txt
```

| Option | Effect |
| --- | --- |
| `--model-dir DIR`, `--hf REPO` | Checkpoint folder, or a repository in the local Hugging Face cache |
| `--core-mode single\|global4\|global8` | Cores per projection (default `single`) |
| `--prefill-batch N` | Also build programs that process `N` prompt tokens at once, for example 64 |
| `--fuse-qkv-mlp` | Compute Q, K and V in one step, and the gate and up projections in another |
| `--oc-shards 1\|2\|4\|8` | Split each projection over this many single-core programs |
| `--decode-global4` | Use 4 cores for single tokens and 8 for prompts |
| `--mxq-version 7\|8` | Version of the `.mxq` files (default 7) |
| `--compress none\|lz4\|zstd` | Compression of the bundle |
| `--max-layers N` | Compile only the first `N` layers |
| `--verify` | Compare the logits with the original model on the CPU. For small models |

Widths and calibration are in [quantization.md](quantization.md), Gemma 4 in [gemma4.md](gemma4.md). Speeds on an MLA100 are in the [runtime docs](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md#compiled-llms-pack-llm).

## Checking a pack

```sh
mxcc eval-llm-kl --model-dir ./Qwen3-1.7B --pack qwen3-1.7b-w8a16.mxqpack --tokens-file heldout.txt
mxcc inspect-bundle qwen3-1.7b-w8a16.mxqpack --verify
```

`eval-llm-kl` runs the pack on the simulator and prints its KL divergence from the original model and the perplexity. `--seq-len` (default 512) and `--max-chunks` (default 4) set how much text it reads.

`mxcc` refuses matrix sizes that have not yet run correctly on a card in the same core mode and with the same widths. Global8 covers the most sizes. The check covers calls whose inputs fit into the cores' memory at once. Larger ones, for example more than 2,048 16-bit values per row with 64 rows or more than 1,024 with 128 rows, load their inputs in parts, and `mxcc` builds them without this check. Compare the first card run of such a size with the simulator. `MXCC_ALLOW_NEW_RULE5B=1` turns the check off for common sizes. Such a pack can give wrong results or hang the card until it is powered off and on, so use the variable only for tests with `--cpu-sim`, or on a card you can power off.

## Testing a card

`mxcc probe-suite -o DIR` writes small `.mxq` test programs with inputs and expected outputs. `--ax31` adds full-size projections of `skt/A.X-3.1-Light`. All 17 programs gave the expected outputs on an MLA100 with firmware 1.2.8.

## ONNX models

`mxcc compile-onnx-pack` builds a bundle for the card. Dense `Conv2d`, `Linear` and `Gemm` layers run on the NPU, everything else on the host. `mxcc compile` writes a file for the simulator only. The [README](../README.md#compile-an-onnx-model-for-the-card) has the commands.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
