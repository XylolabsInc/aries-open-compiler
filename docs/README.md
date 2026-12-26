<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# aries-open-compiler documentation

Reference pages for `mxcc`. Installation and a first run are in the
[README](../README.md).

| Page | Contents |
| --- | --- |
| [onnx-operators.md](onnx-operators.md) | ONNX operators that `compile-onnx-pack` accepts, their limits, and where each one runs |
| [llm-and-validation.md](llm-and-validation.md) | Options of `compile-llm`, checking a pack, testing a card |
| [quantization.md](quantization.md) | Weight and activation widths, importance matrices, mixed precision |
| [gemma4.md](gemma4.md) | Gemma 4 decoders and encoders |
| [simulator.md](simulator.md) | `mxcc sim`: options, coverage and accuracy |
| [container-format.md](container-format.md) | File types and the commands that read them |
| [../FORMAT.md](../FORMAT.md) | `.mxq` byte by byte |
| [../FORMAT_EXT.md](../FORMAT_EXT.md) | `xylo_ext` and `.mxqpack` |
| [isa.md](isa.md) | Instructions that `mxcc` writes |

The driver and runtime have their own docs:
[aries-open-driver](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/README.md),
[aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md).
Measured results are in
[aries-open-suite](https://github.com/XylolabsInc/aries-open-suite/blob/main/docs/README.md).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
