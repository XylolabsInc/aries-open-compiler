# Origins

Every format fact, algorithm, and line of code in `aries-open-compiler` originates from analysis of the public artifacts and public technical literature listed below.

## Provenance rules

- All Rust source code and documentation in this repository were written for this project.
- Facts were derived from the public files listed below; no vendor code, SDK binaries, or headers were copied, quoted, or redistributed.
- Every `.MXQ` container rule and payload layout in [FORMAT.md](FORMAT.md) is backed by byte-level inspection of public Hugging Face `.mxq` / `.onnx` pairs and public open-source repositories.

## Public Hugging Face model artifacts inspected

All files were downloaded anonymously from `https://huggingface.co/mobilint`:

| Repository | Files inspected | Facts derived |
| --- | --- | --- |
| `mobilint/MobileNet_V2.tv2_in1k` | `aries-rb/mobilenet_v2_IMAGENET1K_V2.mxq`, `aries-rb/metadata.json`, `mobilenet_v2_IMAGENET1K_V2.onnx` | MXQv7 header, whole-file byte-sum checksum at `0x14`, `@IPT`/`@OPT` `tensor_flags` (`0x0003`, `0x2002`) and `i8` zero-point byte, scatter-gather copy map, `0xFF48` ReLU6 256-entry LUT, `@RLC` 26-group structure |
| `mobilint/AlexNet` | `aries-rb/alexnet_IMAGENET1K_V1.mxq`, `aries-rb/metadata.json`, `alexnet_IMAGENET1K_V1.onnx` | `0xFF4C` `[OC/64, IC/64, KH, KW, 64_ic, 64_oc]` weight tiling, 2-way `ic_blk` bank interleaving on FC1, `0xFF44` 64-byte channel-planar `i24`/Q0.16 post-MAC stripes, 64-bit ISA word layout, 128-byte `0xFF14` single/global IMEM bootstraps, `@RLC` `L0`/`L1`/`L2` word indices |
| `mobilint/ConvNeXt_Tiny` | `aries-rb/convnext_tiny_IMAGENET1K_V1.mxq`, `aries-rb/metadata.json` | MXQv7 multi-mode core schedule, `@OPT` `tensor_flags = 0x0002` (no zero-point) |
| `mobilint/DeiT_Tiny_Patch16_224` | `aries-rb/deit_tiny_patch16_224.mxq`, `aries-rb/metadata.json` | Vision transformer MXQv7 structure, 506K-word ISA validation |
| `mobilint/bert-base-uncased` | `bert-base-uncased.mxq`, `config.json`, `proxy_bert.py` | Legacy MXQv7 `@MMA` `entry_count = 0`, `@SQL` non-empty dynamic sequence layout with both input and output dynamic dims, `@IPT`/`@OPT` `tensor_flags = 0x0089`/`0x0088` |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `decoder.mxq`, `HF_RUNTIME_MANIFEST.json`, `config.json`, `proxy_qwen2.py` | MXQv8 header, `@GCX` 20-byte header, `@SQL` output-dim-empty layout, 48-entry `@CAD` KV-cache descriptors, 180-entry `@INB` inline-relocated variant instruction blobs, `@IVG` 3-mode x 8-variant dispatch graph |
| `mobilint/Llama-3.2-1B-Instruct-aries-rb` | `HF_RUNTIME_MANIFEST.json`, `config.json` | Runtime bundle manifest schema |
| `skt/A.X-3.1-Light` | `config.json`, `tokenizer.json`, `model-*.safetensors` (Apache-2.0) | End-to-end `mxcc compile-llm` compilation and MLA100 silicon execution target |

## Public GitHub repositories consulted for facts

Read for architectural and CLI/config facts only; no code was copied:

- `github.com/mobilint/mblt-sdk-tutorial`: public compilation pipeline guides (`00_about_compilation_pipeline.md`, `01_about_quantization_config.md`, `03_about_multi_component.md`) for quantization option semantics and target naming (`aries-rb`).
- `github.com/mobilint/mblt-npu-python`: public core allocation mode vocabulary (`single`, `multi`, `global4`, `global8`).
- `github.com/mobilint/transformers-mblt` and `github.com/mobilint/mobilint-device-plugin`: public runtime bundle and cluster/core topology terminology.

## Other public references

- ONNX schema `onnx/onnx.proto` (ONNX project, Apache-2.0): protobuf wire field numbers used in `crates/mxcc-onnx`.
- E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", arXiv:2210.17323 (2022): algorithm implemented from scratch in `crates/mxcc-quant`.
- G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, S. Han, "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models", arXiv:2211.10438 (2022): algorithm implemented from scratch in `crates/mxcc-quant`.
