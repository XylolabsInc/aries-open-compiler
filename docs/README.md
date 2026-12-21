<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# aries-open-compiler documentation

Reference pages for `mxcc`. Installation and a first run are in the
[README](../README.md).

| Page | Contents |
| --- | --- |
| [quantization.md](quantization.md) | Per-channel weight quantizers (MinMax, MSE, SmoothQuant, GPTQ), 8-, 4-, 6- and 2-bit weights, dynamic INT8 and 16-bit activations, importance matrices, per-projection width maps and what is not supported |
| [gemma4.md](gemma4.md) | Gemma 4 E2B, E4B and 12B decoders, vision, audio and unified sidecars, CLI examples and accuracy |
| [llm-and-validation.md](llm-and-validation.md) | How `compile-llm` lowers projections to looped GEMM streams, the NPU and host split, and the 17-probe silicon micro-suite |
| [simulator.md](simulator.md) | The functional simulator (`crates/mxcc-sim`): memory model, opcode coverage, silicon rules, timing model and `mxcc sim` options |
| [isa.md](isa.md) | ARIES 64-bit instruction encoding, SRAM map, scoreboard, opcodes, weight and parameter layouts, and open fields |
| [container-format.md](container-format.md) | `.mxq` v7/v8 sections, checksums, `xylo_ext` and `.mxqpack` |
| [../FORMAT.md](../FORMAT.md) | Wire-level `.mxq` specification |
| [../FORMAT_EXT.md](../FORMAT_EXT.md) | Wire-level `xylo_ext` and `.mxqpack` specification |
| [char-suite/w5-format.md](char-suite/w5-format.md) | Silicon characterization of the W5 vector, SFU and MAC weight-mode fields |

The driver and runtime have their own docs:
[aries-open-driver](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/README.md),
[aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md).
Hardware notes and measured results are in
[aries-open-suite](https://github.com/XylolabsInc/aries-open-suite/blob/main/docs/README.md).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
