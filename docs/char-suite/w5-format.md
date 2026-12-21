<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# W5 arithmetic and resident state

W5, W5b, W5b2, W5c and W5d exercise the 1 × 1, unit-stride W1 P2 carriers. Line
numbers are absolute within their LUT load, in units of 64 bytes. Lane
`j` is byte `j` in each plane. The replay results below are conditional on
initial SRAM. No card data is compiled into the VM.

**Scope.** The captures establish the resident MAC rows, the SFU 68
record pointer and the two observed standalone VEC 30 outputs. W5c
omitted the loaders for the proposed E8 gains. W5d confirms E8
arithmetic with active gains at H=0. General row normalization remains open. Four digits denote W5b2 main orders
(`w5b_NNNN_*`) unless specified. W5c uses the **ID numbers** in
`w5c_NNNN_*`, which have gaps. C denotes canaries and A denotes main.

## SFU operands

| Field | Interpretation | Evidence |
| --- | --- | --- |
| Operand 0 | First record line H | P2-14 H=0, P2-15 H=0, 3 and 27, P2-16 H=7 and 5 |
| Operands 1, 2, 5, 6 | Width, height, input and output strides, all 1 | All W5 SFU carriers |
| Operands 3, 4, 7, 8 | X, destination, Y, Y stride. Binary Y aliases the destination. F3 omits Y. | P2-14, P2-15, P2-16a/b/c |
| Flag bits 6, 5, 7 | Two X, Y, output planes respectively when set | Compare 08, 48, 68, E0, E8 and F3 |
| Flag bit 3 | Multiply scaled inputs. E0 sums. F3 uses X and a PWL table. | P2-15 versus P2-16a/b/c and P2-14 |
| r63 bits 15–0, 31–16 | Input and output high-to-low distances in lines | `w5b_sfu_f3_row{128,256,512,1024,1536,2048}_domain0` |
| r56, r57 | Observed byte extents. The unit processes 64 lanes regardless of the DMA extent. | Same Tier B sweep |

Both activation bytes are signed. Split inputs use `256*high + low` before
any output clamp. Snapshot X and Y before storing. Write the high plane
first for split output. With zero distance both reads alias and the low
store survives. Thus E0 uses `257*byte` and exposes its low byte in ACT1.
Tier B uses distances 1, 3, 7, 15, 23, 31. F3 changes only the first and
last lines. The intervening bytes are prior SRAM. Matching input and output
distances in Tier B leave their independent variation untested.

## FF48 planes

Let nx, ny and no be the plane counts above. F3 reserves the Y slots.
X and Y offsets follow H in high-first order. Output bias B follows them
at `H+1+nx+ny`, low first. Two signed 16-bit gains follow B, low byte
first. These are the effective fields of the model.

| Flag | H | X offset | Y offset | B | Mx | My | Example ID |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| 08 | 7 | 8 | 9 | 10 | 11–12 | 13–14 | `w5a_sfu_08_r00_ramp_domain0` |
| 48 | 7 | 8–9 | 10 | 11 | 12–13 | 14–15 | `w5a_sfu_48_r00_zero_domain0` |
| 68 | 7 | 8–9 | 10–11 | 12 | 13–14 | 15–16 | `w5a_sfu_68_r00_swap_domain0` |
| 68 | 5 | 6–7 | 8–9 | 10 | 11–12 | 13–14 | `w5b_0259_multiply_16c_r31_5` |
| E0 | 0 | 1–2 | 3–4 | 5–6 | 7–8 | 9–10 | `w5a_sfu_e0_r03_ramp_domain2` |
| F3 | 0 | 1–2 | reserved 3–4 | 5–6 | 7–8 | unused 9–10 | `w5a_sfu_f3_r00_domain0` |
| E8 | 0 | 1–2 | 3–4 | 5–6 | 7–8 | 9–10 | `w5b_0100_pipeline_15_r25_0` |
| E8 | 3 | 4–5 | 6–7 | 8–9 | 10–11 | 12–13 | `w5b_0103_pipeline_15_r25_3` |
| E8 | 27 | 28–29 | 30–31 | 32–33 | 34–35 | 36–37 | `w5a_sfu_e8_r00_ramp_domain0` |

* H byte 48 bits 6–0 give the base shift. Add the 4-bit nibble in H
  byte `j/2`, low for even lanes. Use `s=max(0,base+nibble-8*no)`.
  No captured SFU header sets bit 7. The VM rejects that case. The FF44
  inline-LUT interpretation is unproven here.
* For each input plane form `(signed_byte + signed_offset) * M`.
  On multiply clamp **each** result to [−65536, 65535] before combining
  split halves with weights 256 and 1. E0 uses wide intermediates.
  Combine the two operands by addition or multiplication as above.
* Shift the combined integer right by s, rounding to nearest with ties
  toward positive infinity. For positive s this is
  `(p + 2^(s-1)) >> s` with arithmetic shift. Add B: a one-plane B is a
  signed byte, a split B is its unsigned low byte plus 256 times its signed
  high byte (aries-offload E0 and E8 windows). Clamp to
  [−128, 127] or [−32768, 32639]. Encode split values with
  `high=(v+128)>>8` and `low=v-256*high`.

The line 14 and 15 zero, ramp and swap experiments affect different
fields by width. The named `mult_0000/4000/8000/ffff` changes to lines
4 or 6 precede H=7. The same arithmetic with the preceding destination
explains their apparent effects. For 68, line 16 is beyond the 16-line
load and can change after a pipeline or F3 program. Clamping the combined
split operand instead fails, for example on `w5a_sfu_68_r11_domain1`,
warm call 3. W1 P2-16c constrains the negative output bias. Unvaried
zero offsets, high-byte signs, the exact order of bias and rounding,
and ties absent from a given width inherit the simplest common rule.

### 08, 48 and 68 feedback

Each P2-16 invocation reloads X into ACT2 and reads the old ACT1 as Y.
The next Y is the previous result. 68 reads ACT1+64 as the low byte
but writes **only ACT1**. No independent running accumulator is needed.
The W5 main run has 280/416 varying 08, 15/28 varying 48 and 177/208 varying
68 records. Including canaries gives 494/675. For example, canary orders
15 and 16 have 16 and 2 distinct results. The latter alternates.

W5b2 clears both ACT1 planes with P2-11, then seeds just the high plane
with P2-08a. All ten 08 and all ten 48 records vary across calls.
`w5b_0151_multiply_16b_line7` gives 16 outputs with header shift 31.
13/22 seeded 68 records vary. The canary sequence has no such resets.
Canaries 0068–0078 preserve the −4 low byte from 0047 throughout.

* With **r31=7**, line 12 is signed bias. My is the little-endian pair
  15–16. The ordinary P2-14 preload leaves line 16 zero except for 22
  at lane 48. Thus 0179 returns −128 except for +127 at lane 48.
  Replacing just that preload line by `j%5−2` changes 26 cold lanes
  and creates a two-cycle in 0183. The preload changes every H=7 pair
  (ten pairs). 0227/0231 isolate bias and 0251/0255 change My low.
* With **r31=5**, line 5 is the zero shift header. The whole record
  moves, including bias to 10 and My to 13–14. 0259/0263 give the
  same alternating sequence across both preloads. Line 16 no longer
  contributes. Line 6 was never used as a header
  because byte 48 there is `0x80`.

W5c A 2496–2527 seeds both ACT1 bytes to 127 with P2-11 and then
overwrites the high byte with zero. All eight 68 records retain low 127
for all 31 calls. At H=7 and s=25, changing line 16 between 2499 and
2507 changes 26 cold lanes. In 2507 lane 0, X low +1 and My=−512 give
`(−32768)*(−65024)/2^25 = 63.5`, rounded to 64 before adding −128.
The output IDs follow 0, 1, 2, 1, 2, … in 2507 and 2511.
At H=5, 2515/2519/2523/2527 alternate whole rows of −128 and 127
for both X signs and both preloads.

### E0 and E8

P2-15 writes E0 to ACT1, VEC 30 to ACT2, then E8 to ACT0. Only ACT0 is
dumped directly. The following program can read ACT1. In W5 `run_a` orders
2768→2769, 3281→3282 and 3474→3475 the E0 ramps at lines 6, 3 and 1
constrain the high output bias, Y offset and X offset respectively.
Orders 3847→3849 include an intervening pipeline. W1 orders 560→561
also expose the recurrence. These are indirect observations.

W5b canary 0003 successfully copies ACT2+64 after P2-14. That reads
the **input low plane** of P2-14. The moved intermediate never produced
a dump. The P2-08a ACT1 readback works in both windows. In W5b2 orders
0000–0104 there are 35 triples of seed, 31 pipeline calls, then readback.
For `x=j−32`, the base 0002 readback is 127 for `x<0` and zero otherwise.
Only two edits change it. Setting line 0 byte 48 to 31 gives `−2*x`
in 0005 (63 changed lanes). Tagging line 8 gives 19 changed lanes in
0029. This tests the final E0 state. Saturation and recurrence can hide
earlier changes.

At **H=27** all 1,992 W5 pipeline records and the 33 base/line cases
in each W5b and W5b2 sequence give a constant resident bias per lane.
The load ends at 31. B at 32–33 and gains at 34–37 are extrapolated.
Neither the zero factor nor the sign of either gain can be recovered
from these outputs.

**H=0 and H=3** put both candidate gains inside the load. Each result
holds for all 31 calls in W5b canaries 0037/0038, W5b2 canaries
0036/0037 and W5b2 main 0100/0103.

| r25 | Mx | My | s | B | ACT0 in all 64 lanes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −32768 | −32768 | 6 | 0 | 0 |
| 3 | 128 | 4224 | 0 | −128 | −128 |

The E8 model multiplies the two scaled split operands lane by lane,
rounds, adds B, clamps and stores the low byte at zero distance. At H=3
any two nonzero bytes would saturate to a low byte of 0 or 127. The
observed −128 therefore implies a zero VEC byte wherever ACT0 input Y
is nonzero **under this model**. Lane 32 has Y=0 and is unconstrained.
These six records distinguish the two biases. Their gain values fall
outside the W5d measurements. The replay enables `--experimental-e8`
only for these records and requires all six to report extrapolation.

**W5c E0.** With ACT0=−127 and ACT1 seeded with 0 or 127, all 390
readbacks for the three single-lane sweeps equal `127−seed` after 31
calls. This includes six constant rows and 384 flips (A 0166–0553,
0721–1108 and 1147–1534). For example 0166 and 0169 differ only at
lane 0. Of the 144 prefix-mask readbacks, 24 differ from that rule.
Only edits to lines 5, 7, 8, 9 and 10 do so (0595, 0631, 0655, 0667,
0685). All 534 readbacks fit the lane recurrence.

**W5c E8.** The five `w5c_10_r23_*` programs accounted for five canaries
and 13 main preloads. All were removed before capture. P2-10 base writes
lines 0–11 and P2-15 writes 0–31. Neither sets B or the H=27 gains.
All 661 P2-15 records (27 C, 634 A, 20,491 calls) give the same ACT0
row as W5, including all 75 controls. With Y=0, A 0139 and 0149 still
have 56 nonzero lanes. The planned unit-gain control required B=0.
The shifted observation 0165 and tags 0720/1146 give that same resident
row. None exposes ACT2. The replay fits no W5c bytes.

**E8 arithmetic for the 1 × 1 carrier.** Apply the FF48 multiply rule
above, with signed high and low bytes, signed offsets, and signed
little-endian gains. For each operand form `256*clip17((hi+oh)*M) +
clip17((lo+ol)*M)`. Multiply the two results, round right by
`max(0,base+nibble−16)` with half ties toward +∞, add split bias and
clamp to [−32768, 32639]. At r63=0 the high and low reads alias, so
with no offsets or partial clipping the product is `257²*z*y*Mx*My`
for signed bytes z=ACT2 and y=ACT0. Only the low output byte survives.

**W5d E8.** All 262 pipeline outputs matched the model on silicon.
W5d confirms nonzero-gain arithmetic, tie rounding, saturation and
partial clipping for the shared H=0, r63=0 carrier. Active lanes used
only these (shift, Mx, My) tuples: (6, 1, 1), (6, −1, 1), (6, 1, −1),
(23, 1, 1) and (23, 16384, 1). The shift-6 record also masked X or Y
with a zero gain. Any other active tuple is extrapolated, and the VM
requires `--experimental-e8` for it. A masked product still returns
the bias.

### VEC 30

**Standalone P2-11** uses mode `0x3000`, r63=`0x10001` and four lines
filled with 0, 128, 16 and 16. All 725 W5c P2-11 records give either (0, 0) or
(127, 127) per lane, encoding 0 or +32639. With the base P2-15 tail,
each of the 15 table/aux variants has the same output for nine inputs
including both rails. The full single-line sweeps refine the apparent
sign test of W5b2 0107–0109.

| W5c A IDs | Edit | Lanes giving +32639, all others zero |
| --- | --- | --- |
| 1845–1871 | Base, aux `0x0a600001` or header byte 48 set to 31 | None (also zero for shift 16 in W5b2 0106) |
| 1872–1907 | Line 1 byte b | `(b & 127) >= 125` |
| 1908–1943 | Line 2 byte b | None |
| 1944–1979 | Line 3 byte b | `(b & 127) >= 124` |

**Resident lines.** A 1772–1843 alternates a P2-15 preload, base P2-11
and P2-11 with line 1 filled with 255. Of 24 preloads, only tags
`j%5−2` on lines 5 and 7 change the base result (1778→1779, 1784→1785).
Both select +32639 on the 26 negative tags. The 255 control gives
+32639 everywhere after all 24 preloads. The VM reads through line 7
and limits resident tags to the measured range. Their thresholds and
joint effects remain unknown.

**Input dependence.** A 1980, 2109, 2238 and 2367 are references for
base, alternate aux, line 1 and line 3 tags. Flipping bit 7 of each of
128 input bytes separately changes no output in 512 comparisons. The
VM still reads both input planes. Constant or saturated responses
cannot distinguish lane arithmetic from a masked reduction.

P2-15 uses mode `0x300b`, aux `0x0a600001` and zero plane distance.
For the W1 lines 11–26 and E0 bytes in {0,127} the VM uses the inferred
zero response, including the unobserved lane. Other tables or inputs
leave ACT2 unresolved. A masked E8 can proceed. Any consumer requiring
those bytes fails until they are overwritten. **No captured pair
demonstrates a row reduction followed by a row scale.** E0 fits a lane
sum. ACT2 was never read back directly. The P2-11 thresholds cannot be
assumed for this different mode and plane distance.

### F3 piecewise linear table

In W5 the effective input x is the clamped signed split value. Both
gains are unity, offsets are zero and s is zero. P2-14 supplies the
zero-gain case. Using only X fits both. Lines 11–16 hold 128 consecutive
little-endian 24-bit words. Select `i=(x & 65535)>>9`, `dx=x & 511`.
Bits 23–10 are signed 14-bit intercept b and 9–0 signed 10-bit slope m.
The split result encodes `clamp16(4*b + ((m*dx+16)>>5))`. Entries can
cross lines. The W5 inputs visit 64 indices and 192 distinct (i,dx)
pairs, including negative half ties. The other indices use the same
packing by inference. `w5a_sfu_f3_r00_mult_8000_domain0` changes line 15,
which overlaps bins 85–106. The line 13 ramp changes other bins. Neither
is a scalar gain adjustment. This is separate from the FF44 inline PWL.

In W5b2, 0111–0114 (base and edits at 16, 7 or 8) all give zero.
Zero outputs alone do not identify those gains. `w5b_0115_pwl_14_line11`
gives (1, −4) in every lane. At x=0 the first word `0x00fffe` has
intercept 63, giving 252. This also explains the retained 68 low plane.

W5c A 2528–2537 sets line 7 to 1. With high offset −128 the 640 lanes
visit bins 64–127 at 638 distinct (i, dx) pairs after clamping, with
230 nonzero results. For example lane 44 gives −32640, −32636 and
−32132 at low 0, 1 and 127 (2528–2530). Together with W5 this covers
96 of 128 indices. Bins 32–63 remain inferred.

## MAC r26

For the W5W single-tile geometry, bits 15–14 select the row below.
Paired modes give identical outputs for bit 13 clear and set. For width
b, input i and output j use byte `i*(64*b/8)+floor(j*b/8)`, shift
`(j*b)%8` and sign extend b bits. The input one-hot value 4 cancels the
W1 quarter scale. Each dump therefore reports a weight row.

| Modes | Stimulus fields | Observed rule | Example ID |
| --- | --- | --- | --- |
| 0000, 2000 | 8 | W8 | `w5w_r6_2000_fields8_lane07` |
| 4000, 6000 | 4 | W4 | `w5w_r6_4000_fields4_lane31` |
| 8000, a000 | 2 | W2 | `w5w_r6_a000_fields2_lane63` |
| c000, e000 | 1, 2, 4, 8 each | Same resident matrix across all eight combinations | `w5w_r6_c000_fields1_lane32`, `w5w_r6_e000_fields8_lane00` |

W5b2 main 0264–4520 locates **every** row of the last pair. P2-05b
loads a baseline or tags one weight line L with `(13*j+1) mod 256`.
Each load is followed by 64 one-hot C000 and 64 E000 measurements.
All 2,112 mode pairs agree.

| Input i | Weight line from B0 | Field | Example orders |
| --- | --- | --- | --- |
| 32…63 | `64+i` | signed byte | 0393 → 0426/0490 for line 96, 4392 → 4456/4520 for line 127 |
| 0…31, i mod 4 = 1 | 125 | signed low two bits | 4134 → 4136 |
| 0…31, i mod 4 = 2 | 126 | signed low two bits | 4263 → 4266 |
| 0…31, i mod 4 = 0 or 3 | 127 | signed low two bits | 4392 → 4393 |

Lines 96–124 change only their upper input row. Lines 125, 126 and
127 additionally change 8, 8 and 16 lower rows. This fixes the W5
permutation ambiguity. P2-03e itself loads only the start of B0.
There is no evidence of one-bit unpacking here.

W1 `p2_05b_mac_upsample_fl08` independently needs a horizontal expansion
for its W4 geometry. Each output row takes two inputs at stride 128
bytes and applies taps 1 then 0 per input. Rows 2 and 3 read retained
activations. The VM limits this rule and the resident matrix to the
measured descriptors.

## Replay and initial conditions

Use the unpacked stages and original results with the
[archived replay gate](../simulator.md#archived-replay-gate).
Use one VM per capture. W5, W5b2, W5c and W5d run C then A in file
order. W5d follows W5c in the gate. The gate checks
consecutive capture orders against the ascending filtered manifest IDs
in each phase. W5c generates 58 canaries and 2,538 measurements. The
five P2-10 carriers with shifted `r23` are unverified. The capture omits
their five canary and 13 measurement entries, leaving 53 and 2,525.
W5c A order 156 has ID `w5c_0165_observe_15_line27`.
W5b runs only C orders 0–38. Order 39 (`w5b_0039_canary_15_r28_200040`)
timed out at the first call with no output. There is no A phase.
The VM and probe validator reject SRAM_08 at ACT2+64. W1 also executes
intervening P1/G2 programs once. Each scored record boots once and
re-enters warm in `out_ids` order. IDs index distinct results. The
runner kept the first four dumps and FNV-1a-64 hashes for the rest.

The archive omits initial SRAM. The gate fits 35 W5 records
once before replay. These are included in the comparison count and
excluded from independent validation.

* Canary 0 gives compatible initial ACT1 bytes by per-lane inversion.
  Canary 15 exposes the untouched low plane. Its first three warm
  transitions determine 55/64 high-gain bytes of line 16 uniquely.
  Prefer zero or continuation of the neighboring ramp for ties. The
  same line at 32 predicts all W1 and W5 pipeline dumps. The equality
  of these initial lines is a hypothesis. The W1 replay uses the line
  inferred from W5.
* Canary 70 exposes the untouched ACT1 range [128,1984). Its two
  computed planes are still compared. Round 0 C000 fields1 lanes
  32–63 provide the 32 resident rows. Nothing is reseeded thereafter.
  New production VMs start with zeroed SRAM.

Each follow-up uses a fresh copy of the **initial** W5 calibration.
Include W5 when replaying any follow-up. No additional records are
fitted. This predicts even the initial line-127 aliases (W5b2 canaries
0079/0080) and P2-05b retained rows from ACT1[256..512] (0081).
The final W5 state would be wrong because a later F3 store changed
ACT1[448..512].

| Defined records | Exact | Fitted | Calls checked by bytes | By hash only |
| --- | ---: | ---: | ---: | ---: |
| W3 | 2,870 | 0 | 90,610 | 0 |
| W1 P2 | 216 | 0 | 43,416 | 0 |
| W4 | 210 | 0 | 6,510 | 0 |
| W4b | 90 | 0 | 2,790 | 0 |
| W5 | 4,705 | 35 | 137,939 | 7,916 |
| W5b | 39 | 0 | 1,209 | 0 |
| W5b2 canaries | 114 | 0 | 3,507 | 27 |
| W5b2 main | 4,521 | 0 | 140,096 | 55 |
| Through W5b2 | 12,765 | 35 | 426,077 | 7,998 |
| W5c canaries | 53 | 0 | 1,643 | 0 |
| W5c main | 2,525 | 0 | 78,275 | 0 |
| W5d canaries | 134 | 0 | 4,154 | 0 |
| W5d main | 786 | 0 | 24,366 | 0 |
| Defined total | 16,263 | 35 | 534,515 | 7,998 |
| W4c (separate gate) | 29 | 0 | 899 | 0 |

W1 P2-17 (8 records) and 779 W3 probes have no defined DDR output.
W3 C2_fence_n1 faulted before a dump. W3 power soaks retain cold-only
coverage because the runner truncated long ID lists. All defined W1 P2
and W5-family calls have IDs. Hash matches provide weaker evidence than dumps.

## Data-only follow-up on clean streams

`mxcc probe-suite-w5d --out DIR` writes 134 canaries in `manifest_c.json`
and 786 measurements in `manifest_a.json` to an empty directory. Run C
then A with `--rounds 1 --first-round-ascending` for each phase. Equal
timing estimates and ascending IDs preserve capture order. Each of the
262 settings uses W5b2 A 0099 → `w5b_0100_pipeline_15_r25_0` → 0101 to
zero ACT1, run the pipeline and read ACT1. Each entry runs once cold
and 30 times warm. Only A pipeline entries carry `.exp.bin` predictions.
All 262 matched silicon. The complete W5d replay matched all 28,520
calls by bytes, with no additional fitting.

The generator checks the three W1-derived carriers against the SHA-256
digests of the W5b2 stage files. It compares each complete MXQ with its
carrier byte for byte, allowing changes only to FF48 lines 0–2, 5 and
7–10 and the corresponding checksums. This covers FF40 and FF14 in
`@BIN` and `@INB`, including MOVIs and DMA sizes. Inputs are separate
64-byte files. The existing r25=0 makes E0 and E8 share lines 0–10
of the 32-line load. A base-address load of this size cannot set the
H=27 gains directly.

**E8 controls.** Set lines 7–10 to 1, 0, 1, 0 for unit gains.
Use the original header for s=6. Keep offsets and bias zero except as
listed. These controls hold E0 at zero. Check the readback and compare
signed ACT0 bytes against the model with zero VEC.

| s | ACT0 input | X offsets (high, low) | Gains (Mx, My) | Observed low byte |
| ---: | ---: | --- | --- | --- |
| 6 | 1 | −1, −1 | 1, 1 | −8 |
| 6 | 1 | −1, −32 | 1, 1 or either sign inverted | 124 or −123 (−1156.5 or +1156.5 before rounding) |
| 6 | 1 | −1, −32 | 0, 1 or 1, 0 | 0 |
| 6 | 6 | −6, −6 | 1, 1 or −1, 1 | 0 or 127 (opposite rails) |
| 23 | 6 | −6, −6 | 16384, 1 | −24 with partial clipping |

W5d A 0001 repeats eight s=6 lanes. The measured signed bytes are
`[124, −123, −123, 0, 127, 0, 0, −8]` for the negative tie, two
positive ties (negate Mx or My), opposite rails, two masks and the
unit-gain product. At s=23, A 0004 gave −24, distinguishing partial
clipping from combined clipping (−12) and no clipping (−36).

**VEC observations.** For s=23 set line 0 bytes 0–31
to `0x88` and byte 48 to 31. Restore unit gains and zero offsets.
Choose B on line 5 as 0 or 127 and flip one lane. The E0 sum rounds
to zero, leaving B. For ACT0 input −127 the model gives
`z = (B−out) mod 256` for every signed VEC byte z. With alternating
±127, reverse the subtraction in positive lanes. Compare z at untouched
lanes and check whether a common row factor predicts both outputs.
A change away from the flipped lane demonstrates cross-lane dependence
but does not by itself identify a reduction.

A 0006–0395 starts with B=0 and A 0396–0785 with B=127. Each group
flips lanes 0 through 63 individually, then uses the unflipped row.
For each row the first triple uses −127 everywhere and the second
alternates −127 and +127 starting at lane 0. Both ACT0 and the ACT1
readback matched B throughout the sweep, consistent with zero VEC
output for this table.

If the base table is flat, a separate experiment could repeat the
sweep with one `j%5−2` tag on line 12, 14, 16 or 18. These tags match
W5c C 0020, 0022, 0024 and 0026 respectively. W5d leaves the VEC
table unchanged because the VM cannot resolve those intermediates.

Two independent coverage gaps can use W5c A streams unchanged.

* For the resident thresholds reuse 1772 → 1773. Copy the four byte
  ramps from 1872/1881/1890/1899 into line 5 or 7 of the 1772 LUT,
  one at a time. Read the split result with unmodified P2-11.
* For F3 bins 32–63 reuse 2533–2535. Clear line 1 and set each of
  those 24-bit entries to `(i<<10) | 32`. The VM gives `4*i+dx`
  for all 192 lanes with the original inputs.
