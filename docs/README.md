<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# aries-open-compiler documentation

Reference for `aries-open-compiler` (`mxcc`), the pure-Rust (`Apache-2.0`) `.mxq` v7/v8 compiler, 64-bit ARIES ISA codec, quantizer, host simulator, and `.mxqpack` (`MXQP` v1/v2) bundler for Mobilint ARIES (MLA100 / `aries-rb`) NPUs.

## Documents

| Document | Scope |
| --- | --- |
| [container-format.md](container-format.md) | `.mxq` v7/v8 header and section grammar (`@MMA`, `@GCX`, `@BDY`, `@CRE`, `@IPT`/`@OPT`, `@SQL`, `@BIN`, `@RMI`, `@CAD`, `@RLC`/`@INB`/`@IVG`), `xylo_ext`, `.mxqpack` (`MXQP` v1/v2), and checksums |
| [isa.md](isa.md) | 64-bit ISA word encoding, local/global SRAM map, scoreboard, opcodes, 10-reg `MAC`/`VEC`/`SFU`, `A16`/`O16` `PL_HL_S8S8`, `0xFF44`/`0xFF4C`/`0xFF48`/`0xFF14`, `Global4`/`Global8` barriers, and open fields |
| [simulator.md](simulator.md) | Standalone bit-exact ARIES functional simulator (`crates/mxcc-sim`), sparse multi-bank DDR/SRAM/DMA model, opcode coverage, approximate latency model, and `mxcc sim` CLI |
| [quantization.md](quantization.md) | INT8/INT4 per-channel quantization, MinMax/MSE/SmoothQuant/GPTQ, block Hadamard rotation, `A16`/`O16` activations, homogeneous dynamic A8 scaling, and unsupported list |
| [llm-and-validation.md](llm-and-validation.md) | `mxcc compile-llm` (Llama, Qwen3, Qwen3.5, Gemma 4), `BR_6b` loop emission, 17-probe micro-suite, `skt/A.X-3.1-Light` silicon results, and vision lowering status |
| [gemma4.md](gemma4.md) | Gemma 4 (`E2B`, `E4B`, `12B`) decoder `.mxqpack` layout (`PLE`, KV sharing, Q8 embeddings, `MXQP v2`), vision/audio/unified sidecars, CLI, and validation scope |
| [../FORMAT.md](../FORMAT.md) | Wire-level `.MXQ` v7/v8 and ISA specification |
| [../FORMAT_EXT.md](../FORMAT_EXT.md) | Wire-level `@MMA xylo_ext` and `.mxqpack` (`MXQP` v1/v2) specification |

## Related repositories

| Repository | Role | Docs |
| --- | --- | --- |
| [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) | Umbrella workspace, hardware architecture, validation, and results | [Suite docs](https://github.com/XylolabsInc/aries-open-suite/blob/main/docs/README.md) |
| [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) | Linux PCIe kernel module (`aries_open.ko`), BAR/DDR/DMA safety, ioctl ABI (`GPL-2.0-only`) | [Driver docs](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/README.md) |
| [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) | Pure-Rust `.mxq` v7/v8 and `.mxqpack` (`MXQP` v1/v2) runtime, profiler, and LLM/VLM/ASR | [Runtime docs](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md) |

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
