<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# MLA100 characterization suite exclusions

The sweep uses a sparse grid. The manifest records each emitted width, shape, stride, alignment, dependency style, and loop count. Timing sweeps include a reference pass where needed to define the output at count zero.

| Family | Excluded points or measurement limits |
| --- | --- |
| C3 | K uses whole 64-channel tiles. K=64/128/192 and M=31/32/33 are included. The resident sweep uses one Weight SRAM bank, one output tile per core, and at most 32 total K tiles. The G2 interleave splits them into passes of at most 16 tiles, so there is no 32-tile single pass. Large shapes that need activation reloads are outside the resident sweep. Each timed commit includes the proven u=4 drain and u=5 output store. The scoreboard-only variant retains the MAC self-waits. |
| C4 | Skip 8192-, 16384-, and 65536-byte lines because the existing DMA probes limit a line to 4096 bytes. Larger transfers use multiple lines. The Param sweep uses aligned 4096-byte pages through the documented 64 KiB window. DDR source offsets apply to DDR loads. The cluster scratch broadcast uses the proven Global4 4096-byte bank-1-to-bank-1 transfer geometry. |
| C5 | Skip input geometries smaller than the kernel. The copy and pool/conv carriers repeat their documented load, compute, and store handoff. The SFU uses the p2_13 one-dimensional byte count with the requested area. |
| C6 | The MAC and VEC members retain the same output handoffs as C3 and C5. VEC and MAC use disjoint SRAM ranges. The paired time includes the associated handoffs. |
| C7 | Global4 uses the standard relocatable cluster-0 carrier. The runner and VM provide no contract-checked way to require physical cluster 1. The full start/finish and Global8 peer exchange appear once per dispatch. Repeating them inside a dispatch would reuse the local completion doorbells and the VM's one-shot barrier state. |
| C8 | Activation SRAM covers slots 0A–2B through 128 KiB, with a separate write-all/read-all pass for cross-slot aliases. Weight and Param SRAM have proven load forms but no proven direct u=5 readback form in the allowed probes. |
| N1 | The unsigned FF44 base and nibble fields limit O8's minimum exponent to -7. O16 includes -8. |
| N2 | The random corpus crosses W8 and W4 with the four activation/output widths. W2 coverage is in C3 and the exhaustive N5 decode corpus. |
