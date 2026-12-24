// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! GEMMs over a grid of core modes, widths, row counts and K, for rule 5b.
//!
//! Rule 5b accepts a replayed MAC only with the core mode, widths and geometry of a clean card run.
//! Three output tiles per local core give a program the first, middle and last replay of its shape,
//! which are the replays of that shape at any larger output width. A W6 program runs a W4 and a W2
//! plane over twice its K, so it covers both widths there.

use mxcc_quant::{ARIES_W6_A16_CODE_MAX, decode_post_mac_params, encode_a16_s8s8_lane};
use mxcc_sim::{requant_post_mac, requant_post_mac_o16};
use serde_json::json;

use super::mac::{Widths, encode_input};
use super::{CharCase, CharFamily, CharMode};
use crate::gemm::{
    AriesGemmIsaKnobs, AriesGemmSpec, BatchedGemmKnobs, batched_super_chunk_lim,
    compile_aries_gemm, compile_aries_gemm_batched, pack_batched_activations_planar_tile_major,
};

/// One phase of the replay grid, in card order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayGrid {
    /// Global8 decode rows at W8 and W6, MAC K up to 16,384.
    Decode,
    /// Global8 M = 64 and 128 at W8 and W6, over the K range that replays its input.
    Batched,
    /// Shapes of packs already served from the card in other modes or at A8.
    Served,
    /// Global8 decode rows with a MAC K above 16,384, whose K progress passes 255.
    Long,
    /// Shapes of older packs whose card runs were never compared exactly.
    Unchecked,
    /// Global8 decode rows at input widths of further models, W8, W4 and W6.
    Widths,
    /// Global8 M = 64 and 128 at further model widths.
    Rows,
    /// Like `Widths`, with a MAC K above 16,384.
    Wide,
    /// `Single` decode rows in proven shapes over 3 to 24 output tiles, for the fixed time of small
    /// programs.
    Ladder,
}

struct Shape {
    mode: CharMode,
    /// Weight bits, then activation bits (input and output alike).
    bits: (u8, u8),
    rows: usize,
    k: usize,
    /// Output tiles per local core.
    tiles: usize,
}

impl ReplayGrid {
    pub const ALL: [Self; 9] = [
        Self::Decode,
        Self::Batched,
        Self::Served,
        Self::Long,
        Self::Unchecked,
        Self::Widths,
        Self::Rows,
        Self::Wide,
        Self::Ladder,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Batched => "batched",
            Self::Served => "served",
            Self::Long => "long",
            Self::Unchecked => "unchecked",
            Self::Widths => "widths",
            Self::Rows => "rows",
            Self::Wide => "wide",
            Self::Ladder => "ladder",
        }
    }

    fn shapes(self) -> Vec<Shape> {
        use CharMode::{Global4, Global8, Single};
        if self == Self::Ladder {
            let ks = [(8, 256), (8, 2048), (8, 4096), (4, 256), (4, 2048)];
            return ks
                .into_iter()
                .flat_map(|(bits, k)| {
                    [3, 4, 6, 12, 24].map(|tiles| Shape {
                        mode: Single,
                        bits: (bits, 16),
                        rows: 1,
                        k,
                        tiles,
                    })
                })
                .collect();
        }
        let mut shapes = Vec::new();
        let mut add = |mode, bits, rows, ks: &[usize]| {
            shapes.extend(ks.iter().map(|&k| Shape {
                mode,
                bits,
                rows,
                k,
                tiles: 3,
            }));
        };
        match self {
            Self::Decode => {
                add(
                    Global8,
                    (8, 16),
                    1,
                    &[
                        384, 512, 640, 896, 1152, 1280, 1792, 2304, 3584, 4608, 5120, 5376, 6912,
                        7168, 8960, 10_752, 11_008, 11_264, 12_800, 13_440, 13_824, 16_384,
                    ],
                );
                add(
                    Global8,
                    (6, 16),
                    1,
                    &[
                        384, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 2304, 3584, 3840, 4096,
                        4608, 5376, 6912, 7168,
                    ],
                );
            }
            Self::Batched => {
                add(
                    Global8,
                    (8, 16),
                    64,
                    &[384, 512, 640, 896, 1024, 1152, 1280, 1792],
                );
                add(Global8, (6, 16), 64, &[256, 384, 512, 640, 768, 896]);
                add(Global8, (8, 16), 128, &[256, 384, 512, 640, 896]);
                add(Global8, (6, 16), 128, &[256, 384, 512]);
            }
            Self::Served => {
                add(Single, (4, 16), 1, &[2048, 2560]);
                add(Single, (8, 16), 1, &[2560, 8192, 9728]);
                add(Single, (8, 16), 32, &[1536]);
                add(Single, (8, 16), 64, &[256, 1536]);
                add(Single, (8, 8), 1, &[2048, 6144]);
                add(Global4, (8, 16), 1, &[256, 1536, 4096]);
                add(Global4, (8, 16), 32, &[256, 1536, 4096]);
                add(Global4, (8, 16), 64, &[256, 1536]);
                add(Global8, (8, 8), 64, &[768, 3072]);
            }
            Self::Long => {
                add(
                    Global8,
                    (6, 16),
                    1,
                    &[8960, 9728, 11_008, 12_288, 14_336, 16_384],
                );
                add(
                    Global8,
                    (8, 16),
                    1,
                    &[18_944, 21_504, 24_576, 28_672, 32_768],
                );
            }
            Self::Unchecked => {
                add(Single, (8, 8), 1, &[1536, 3840, 10_240, 15_360]);
                add(Single, (4, 8), 1, &[1536, 2048, 2560]);
                add(Single, (8, 16), 1, &[10_240]);
                add(Global8, (8, 8), 1, &[640, 1024, 1536, 3840, 4096, 6912]);
                add(Global8, (8, 8), 64, &[640, 1024, 1536, 3840, 4096]);
            }
            Self::Widths => {
                add(
                    Global8,
                    (8, 16),
                    1,
                    &[
                        704, 2112, 2816, 2880, 3136, 4352, 4480, 4864, 5632, 12_544, 13_696, 15_680,
                    ],
                );
                add(
                    Global8,
                    (4, 16),
                    1,
                    &[
                        704, 1152, 2112, 2304, 2816, 2880, 3072, 3136, 4480, 4864, 5632, 6656,
                        12_288, 12_544, 13_696, 14_336, 15_680,
                    ],
                );
                add(Global8, (6, 16), 1, &[2816, 3072, 4480, 4864, 5632, 6656]);
            }
            Self::Rows => {
                add(Global8, (8, 16), 64, &[576, 704, 960, 1856, 1920]);
                add(Global8, (6, 16), 64, &[1024]);
                add(Global8, (8, 16), 128, &[576, 704, 960]);
            }
            Self::Wide => {
                add(Global8, (8, 16), 1, &[17_408, 17_920, 25_600]);
                add(Global8, (4, 16), 1, &[17_408, 17_920, 19_968]);
                add(Global8, (6, 16), 1, &[9216, 12_544, 13_696, 17_920, 19_968]);
            }
            Self::Ladder => unreachable!("returned above"),
        }
        shapes
    }
}

fn lcg(seed: &mut u64) -> i32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) as i32
}

fn case(shape: Shape) -> CharCase {
    let Shape {
        mode,
        bits: (w_bits, act),
        rows,
        k,
        tiles,
    } = shape;
    let outputs = 64 * tiles * mode.cores();
    let widths = Widths {
        w: w_bits,
        a: act,
        o: act,
    };
    let mut name = format!("grid_{}_{}_m{rows}_k{k}", mode.label(), widths.label());
    if tiles != 3 {
        name += &format!("_t{tiles}");
    }
    let params = json!({
        "suite": "replay-grid",
        "operation": "gemm",
        "weight_bits": w_bits,
        "in_act_bits": act,
        "out_act_bits": act,
        "m": rows,
        "k": k,
        "output_channels": outputs,
    });
    CharCase::with_predictions(CharFamily::C3, name, mode, &[1], params, move |id, _| {
        let mut seed = (k * 4096 + rows * 16 + mode.cores()) as u64 * 32 + u64::from(w_bits);
        // Every code of the width, the lowest W4 and W6 plane codes included.
        let (low, high) = match w_bits {
            4 => (-8, 7),
            6 => (-34, 29),
            _ => (-127, 127),
        };
        let weights: Vec<i8> = (0..outputs * k)
            .map(|_| (low + lcg(&mut seed) % (high - low + 1)) as i8)
            .collect();
        let peak = match (w_bits, act) {
            (6, _) => ARIES_W6_A16_CODE_MAX,
            (_, 16) => 16_000,
            _ => 127,
        };
        let values: Vec<i32> = (0..rows * k)
            .map(|_| lcg(&mut seed) % (2 * peak + 1) - peak)
            .collect();
        // Four sigma of the accumulator lands near the output rails.
        let sigma = |span: i32| span as f32 / 12f32.sqrt();
        let rms = (k as f32).sqrt() * sigma(high - low + 1) * sigma(2 * peak + 1);
        let rail = if act == 16 { 32_000.0 } else { 127.0 };
        let out_scales: Vec<f32> = (0..outputs)
            .map(|o| 4.0 * rms / rail * (1.0 + (o % 7) as f32 / 16.0))
            .collect();
        let knobs = AriesGemmIsaKnobs::default().with_act_bits(act, act);
        let spec = AriesGemmSpec {
            name: id,
            m: rows,
            k,
            n: outputs,
            bits: w_bits,
            w_q: &weights,
            w_scales: &vec![1.0; outputs],
            bias: None,
            in_scale: 1.0,
            out_scale: out_scales[0],
            out_scales: Some(&out_scales),
            core_mode: mode.core_mode(),
            mxq_version: 7,
            knobs,
        };
        // The W4 plane reads 4q and the W2 plane q, one after the other along K.
        let mac_k = if w_bits == 6 { 2 * k } else { k };
        let raw = encode_input(rows, mac_k, act, |r, i| {
            values[r * k + i % k] * if mac_k > k && i < k { 4 } else { 1 }
        });
        let (mxq, input) = if rows == 1 {
            (compile_aries_gemm(&spec).map_err(|e| e.to_string())?, raw)
        } else {
            let limit = batched_super_chunk_lim(
                rows as u32,
                knobs.in_tile_bytes(),
                knobs.max_k_tiles_per_super_chunk,
            );
            let mxq = compile_aries_gemm_batched(&spec, &BatchedGemmKnobs::default())
                .map_err(|e| e.to_string())?;
            let input = pack_batched_activations_planar_tile_major(
                &raw,
                rows,
                mac_k / 64,
                act == 16,
                limit as usize,
            );
            (mxq, input)
        };
        let records = mxq.bundles[0]
            .blobs
            .iter()
            .find(|b| b.kind == mxcc_container::BlobKind::Params)
            .ok_or("missing FF44")?;
        let post = decode_post_mac_params(&records.data, outputs);
        // One [rows x 64] plane per output tile, or two for O16.
        let mut expected = Vec::with_capacity(rows * outputs * usize::from(act / 8));
        for tile in 0..outputs / 64 {
            let mut low_plane = Vec::new();
            for row in values.chunks_exact(k) {
                for o in tile * 64..(tile + 1) * 64 {
                    let dot: i64 = weights[o * k..(o + 1) * k]
                        .iter()
                        .zip(row)
                        .map(|(&w, &x)| i64::from(w) * i64::from(x))
                        .sum();
                    let acc = dot + i64::from(post[o].bias_i24);
                    if act == 16 {
                        let (h, l) = encode_a16_s8s8_lane(requant_post_mac_o16(acc, post[o]));
                        expected.push(h as u8);
                        low_plane.push(l as u8);
                    } else {
                        expected.push(requant_post_mac(acc, post[o]) as u8);
                    }
                }
            }
            expected.extend(low_plane);
        }
        Ok((mxq, input, vec![expected]))
    })
}

/// The programs of one grid phase.
pub fn generate_replay_grid_probe_suite(grid: ReplayGrid) -> Vec<CharCase> {
    grid.shapes().into_iter().map(case).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every program compiles, names its missing precedent and fails nothing but rule 5b.
    #[test]
    fn grid_programs_fail_no_rule_but_5b() {
        for (grid, programs) in ReplayGrid::ALL
            .into_iter()
            .zip([39, 22, 20, 11, 19, 35, 9, 11, 25])
        {
            let cases = generate_replay_grid_probe_suite(grid);
            assert_eq!(cases.len(), programs, "{grid:?}");
            // Compiling the widest programs takes long, so take the first of each phase.
            let probe = cases[0].build(1).unwrap();
            let report = mxcc_sim::validate_container(&probe.mxq);
            assert!(
                report
                    .errors()
                    .all(|e| e.message.contains("rule 5b replay geometry")),
                "{}: {:?}",
                probe.id,
                report.findings
            );
        }
    }
}
