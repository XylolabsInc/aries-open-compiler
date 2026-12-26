<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Simulator (`mxcc sim`)

`mxcc sim` runs an `.mxq` file on the host and writes the outputs the card would give.

```sh
mxcc sim model.mxq --inputs x.npy --outputs out/
mxcc sim model.mxq --inputs x.bin --raw-i8 --latency --warm --json
cat input.i8 | mxcc sim model.mxq --inputs - --raw-i8 --raw-output out.i8
```

| Option | Effect |
| --- | --- |
| `--inputs FILE[,FILE...]` | Inputs: `.npy`, raw `.bin`, `.i8`, `.i16` or `.f32`, or `-` for stdin. `--input` takes a single file |
| `--raw-i8` | Raw inputs are already quantized |
| `--outputs DIR` | Write each output as f32 `.npy`, quantized `.npy` and raw `.bin` |
| `-o FILE.npy` | Write one output in ONNX order |
| `--raw-output FILE` | Write the quantized outputs, one after the other |
| `--runtime-input FILE` | Write the input as f32 in the order `aries-rt` uses |
| `--mode auto\|single\|global4\|global8` | Core mode |
| `--engine auto\|vm\|plan` | `vm` runs the instructions. `plan` computes the layers from the file's metadata; `.MXS` files need it. `auto` picks one |
| `--warm` | Run a second time without loading the program again |
| `--json` | Print a summary as JSON |
| `--latency` | Print an estimate of the run time |
| `--trace FILE.json` | Write the estimated timeline for Perfetto or Chrome Trace |
| `--cycle default` | Estimate the run time with the built-in calibration. `mla100_fw128_fit` selects the earlier one, and a file name one of your own |
| `--cycle-trace FILE.json`, `--cycle-clock-mhz MHZ`, `--cycle-platform FILE.json` | Timeline, clock and platform for `--cycle` |
| `--experimental-e8` | Allow vector products that have no comparison with a card. The output marks the results |

## What it covers

The `vm` engine runs all programs that `mxcc` writes for the card: matrix multiplications with 8-, 4-, 2- and 6-bit weights, with 8- and 16-bit inputs and outputs, in single, global4 and global8 mode, for `.mxq` versions 7 and 8. It also runs the test programs of `mxcc probe-suite`.

It stops with an error at an instruction or a combination of fields it does not support, at accesses outside a program's memory, and when cores wait for each other forever. Many files from Mobilint's own compiler use such instructions.

The simulator runs matrix multiplications without waiting for the signals between the units. A program with a wrong signal can therefore pass here and still fail on a card; `mxcc validate` checks the signals.

## Accuracy

The outputs of matrix multiplications are identical to those recorded on an MLA100 (firmware 1.2.8), bit for bit. The `plan` engine can differ by 1 in an 8-bit output that lies exactly between two negative values.

Run times are estimates, and single programs can be far off. With the earlier calibration `mla100_fw128_fit` and a fixed host time per call, the median error over the programs of three LLMs was 2 to 17 %. Single programs were off by more than 60 %.

```sh
mxcc sim model.mxq --inputs x.npy --cycle default
```

If `default` can't prove the order of two memory accesses, it takes the program's order and reports them. `--cycle mla100_fw128_fit` ends with an error there. A calibration file of your own needs its platform: `--cycle FILE.json --cycle-platform PLATFORM.json`.

## Tests

`cargo test -p mxcc-sim --release` compares the simulator with recorded card outputs in the repository. The ignored tests `archived_silicon` and `rule5_packs` need recordings and packs that are not public.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
