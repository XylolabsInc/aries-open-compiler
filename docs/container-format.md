<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Model files

| File | Written by | Runs in |
| --- | --- | --- |
| `.mxqpack` | `mxcc compile-llm`, `compile-onnx-pack`, `compile-gemma4-mm` | `aries-rt`, and the check commands of `mxcc` |
| `.mxq` with the magic `.MXQ` | `mxcc` inside a `.mxqpack`, `mxcc probe-suite`, Mobilint's compiler | `aries-rt` and `mxcc sim` |
| `.mxq` with the magic `.MXS` | `mxcc compile` | `mxcc sim` and `mxcc check` only; it holds no card program |

[FORMAT.md](../FORMAT.md) describes `.mxq` byte by byte, [FORMAT_EXT.md](../FORMAT_EXT.md) `.mxqpack` and the `xylo_ext` metadata.

## Commands

```sh
mxcc inspect model.mxq --mma --isa --relocs     # header, metadata, disassembly, relocations
mxcc validate model.mxq                         # container, addresses, relocations, instructions
mxcc roundtrip model.mxq                        # parse, write again, compare the bytes
mxcc diff a.mxq b.mxq --isa                     # compare two files, programs included
mxcc inspect-bundle pack.mxqpack --verify       # contents, CRC-32 and SHA-256 of a bundle
mxcc ext-inspect model.mxq                      # xylo_ext metadata
```

`mxcc ext-attach` adds `xylo_ext` metadata to an `.mxq` file, and `mxcc bundle` packs files into a `.mxqpack`; `--help` lists their options.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
