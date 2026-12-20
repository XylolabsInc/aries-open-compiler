<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# aries-open-compiler documentation

Reference for `aries-open-compiler` (`mxcc`), the pure-Rust (`Apache-2.0`) `.mxq` v7/v8 compiler, 64-bit ARIES ISA encoder/disassembler, quantizer, and `.mxqpack` bundler for Mobilint ARIES (MLA100 / `aries-rb`) NPUs.

## Documents

| Document | Scope |
| --- | --- |
| [container-format.md](container-format.md) | `.mxq` v7/v8 header and section grammar (`@MMA`, `@GCX`, `@BDY`, `@CRE`, `@IPT`/`@OPT`, `@SQL`, `@BIN`, `@RMI`, `@CAD`, `@RLC`/`@INB`/`@IVG`), `xylo_ext`, `.mxqpack` (`MXQP` v1), and checksums |
| [isa.md](isa.md) | 64-bit ISA word encoding, local SRAM map, scoreboard `(SIGNAL << 16) \| WAIT`, opcodes, 10-reg `MAC_EXEC` + W4 bit 14, `0xFF44` Stripe-7 `byte[496] = blk_min_sh + 23`, `0xFF4C` W4 `(2*c, 2*c+1)`, `0xFF14` bootstraps, `0x8003` FP16, relocations, and open unknowns |
| [simulator.md](simulator.md) | Standalone bit-exact ARIES functional simulator (`crates/mxcc-sim`), sparse multi-bank DDR/SRAM/DMA model, opcode coverage table, approximate calibrated latency model, and `mxcc sim` CLI reference |
| [quantization.md](quantization.md) | INT8/INT4 per-channel quantization, MinMax/MSE/SmoothQuant/GPTQ, W4A8/W8A8, homogeneous dynamic A8 scaling, 16-bit activations and outputs (`A16`/`O16`, O16 headroom), and unsupported list (W4V8 mixes, weightGrid, rotations) |
| [llm-and-validation.md](llm-and-validation.md) | `mxcc compile-llm` (`skt/A.X-3.1-Light`, `225` 1-core or `258`/`516`/`1,032` fused subgraphs across 4 DDR banks), `BR_6b` loop emission, 17-probe micro-suite, and vision lowering status |
| [gemma4.md](gemma4.md) | Gemma 4 (`E2B`, `E4B`, `12B`) decoder `.mxqpack` layout (`PLE`, KV sharing, Q8 embeddings, `MXQP v2` `--hadamard` guard), vision/audio/unified sidecars, CLI, and validation scope |
| [../FORMAT.md](../FORMAT.md) | Wire-level `.MXQ` specification |
| [../FORMAT_EXT.md](../FORMAT_EXT.md) | Wire-level `@MMA xylo_ext` and `.mxqpack` (`MXQP` v1) specification |

## Related repositories

| Repository | Role | Docs |
| --- | --- | --- |
| [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) | Umbrella workspace, hardware architecture, validation, and results | [Suite docs index](https://github.com/XylolabsInc/aries-open-suite/blob/main/docs/README.md) |
| [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) | Linux PCIe kernel module (`aries_open.ko`), BAR/DDR/DMA safety, ioctl ABI (`GPL-2.0-only`) | [Driver docs index](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/README.md) |
| [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime) | Pure-Rust `.mxq` v7/v8 runtime, core scheduler, `ImemTracker`, and LLM/VLM/ASR | [Runtime docs index](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md) |

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
