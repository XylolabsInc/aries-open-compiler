// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Cycle replay of the arch-mac, arch-dma and arch-gap characterization programs against their MLA100
//! timings (firmware 1.2.8, stock open driver). The programs come from the deterministic
//! generators in `mxcc-target`, so no capture archive is needed.

use mxcc_sim::timing::{self, Calibration, Dispatch, HazardMode, Platform};
use mxcc_sim::{AriesVm, VmConfig, VmMode};
use mxcc_target::{
    AriesGemmIsaKnobs, AriesGemmSpec, CharCase, CharMode, ReplayGrid, compile_aries_gemm,
};

const FIT: &[u8] = include_bytes!("../src/timing/calibration/mla100_fw128_fit.json");
const ARCH: &[u8] = include_bytes!("../src/timing/calibration/mla100_fw128_arch.json");

/// Median warm driver window in µs at 16 and 64 loop iterations, for the arch-mac programs whose
/// two points both lie above the driver's 21 µs completion level. Each median pools the 60 warm
/// calls of the arch-mac run with the 60 of its byte-identical re-run in aries-arch-mac2, except
/// the 64-row shapes, which were not re-run.
const MAC_WARM_US: [(&str, f64, f64); 9] = [
    ("C3_arch_w8a8o16_m2_kt16", 35.0, 87.0),
    ("C3_arch_w4a8o16_m2_kt16", 28.0, 63.0),
    ("C3_arch_w2a8o16_m2_kt16", 25.0, 52.0),
    ("C3_arch_w8a8o16_m16_kt16", 36.0, 93.0),
    ("C3_arch_w4a8o16_m16_kt16", 30.0, 69.0),
    ("C3_arch_w2a8o16_m16_kt16", 29.0, 68.0),
    ("C3_arch_w8a8o16_m64_kt2", 26.0, 57.0),
    ("C3_arch_w4a8o16_m64_kt2", 26.0, 57.0),
    ("C3_arch_w2a8o16_m64_kt2", 26.0, 57.0),
];

/// Median warm driver window in µs at 64 iterations for the A16 arch-mac programs, whose shorter
/// runs end on the completion lattice. They are compared through the arch calibration's
/// completion terms.
const MAC_A16_WARM_US: [(&str, f64); 9] = [
    ("C3_arch_w8a16o16_m16_kt4", 46.0),
    ("C3_arch_w4a16o16_m16_kt4", 44.0),
    ("C3_arch_w2a16o16_m16_kt4", 44.0),
    ("C3_arch_w8a16o16_m4_kt2", 32.0),
    ("C3_arch_w4a16o16_m4_kt2", 32.0),
    ("C3_arch_w2a16o16_m4_kt2", 32.0),
    ("C3_arch_w8a16o16_m31_kt1", 40.0),
    ("C3_arch_w4a16o16_m31_kt1", 40.0),
    ("C3_arch_w2a16o16_m31_kt1", 40.0),
];

/// Median warm driver window in µs at 16 and 64 loop iterations for the arch-gap resident MAC loops
/// (aries-arch-mac2, -o8k and -mac2n, 60 warm calls per point) whose two points both lie above the
/// driver's completion levels and whose replay is bound by the MAC passes.
const GAP_MAC_WARM_US: [(&str, f64, f64); 21] = [
    ("C3_archgap_w8a8o16_m32_kt24_r52z", 48.0, 131.0),
    ("C3_archgap_w4a8o16_m32_kt24_r52z", 41.5, 111.0),
    ("C3_archgap_w2a8o16_m32_kt24_r52z", 41.0, 111.0),
    ("C3_archgap_w8a8o16_m32_kt32_r52z", 56.0, 163.0),
    ("C3_archgap_w4a8o16_m32_kt32_r52z", 48.0, 136.0),
    ("C3_archgap_w2a8o16_m32_kt32_r52z", 48.0, 135.0),
    ("C3_archgap_w8a8o16_m64_kt24_r52z", 57.0, 163.0),
    ("C3_archgap_w4a8o16_m64_kt24_r52z", 56.0, 162.0),
    ("C3_archgap_w2a8o16_m64_kt24_r52z", 56.0, 162.0),
    ("C3_archgap_w8a8o16_m64_kt32_r52z", 68.0, 202.0),
    ("C3_archgap_w4a8o16_m64_kt32_r52z", 67.0, 200.0),
    ("C3_archgap_w2a8o16_m64_kt32_r52z", 66.0, 200.0),
    ("C3_archgap_w8a8o8_m64_kt32_r52z", 65.0, 190.0),
    ("C3_archgap_w4a8o8_m64_kt32_r52z", 64.0, 188.0),
    ("C3_archgap_w2a8o8_m64_kt32_r52z", 63.0, 188.0),
    ("C3_archgap_w8a8o16_m8_kt16_r52z", 35.0, 89.0),
    ("C3_archgap_w4a8o16_m8_kt16_r52z", 29.0, 65.0),
    ("C3_archgap_w2a8o16_m8_kt16_r52z", 27.0, 59.0),
    ("C3_archgap_w8a8o16_m4_kt16_r52z", 35.0, 87.5),
    ("C3_archgap_w4a8o16_m4_kt16_r52z", 28.0, 63.0),
    ("C3_archgap_w2a8o16_m4_kt16_r52z", 25.0, 54.0),
];

/// The same for two K tiles per pass at 32 and 64 rows, where the replay's loop sits close to
/// the bound set by the output store of the previous iteration.
const GAP_MAC_STORE_BOUND_US: [(&str, f64, f64); 4] = [
    ("C3_archgap_w8a8o16_m32_kt4_r52z", 25.0, 52.0),
    ("C3_archgap_w8a8o16_m64_kt4_r52z", 29.0, 67.0),
    ("C3_archgap_w4a8o16_m64_kt4_r52z", 29.0, 67.0),
    ("C3_archgap_w2a8o16_m64_kt4_r52z", 29.0, 67.0),
];

/// Median warm driver window in µs at 64 and 256 iterations of the u0 load plus u5 store loop
/// (load into slot 2A) by line size (aries-arch-dma2, 60 warm calls per point).
const DMA_PAIR_US: [(u32, f64, f64); 4] = [
    (384, 38.0, 109.0),
    (512, 40.0, 115.0),
    (640, 39.0, 114.0),
    (768, 40.5, 119.0),
];

/// Driver window in µs for a warm HALT, from the arch calibration's stock-driver completion terms.
fn window_us(cycles: u64, cal: &Calibration) -> f64 {
    let model = cal
        .completion
        .expect("the arch calibration quantizes completion");
    model.predict_ns(cycles as f64 / 1.25) / 1000.0
}

/// Median warm driver window in µs at 64 iterations for the u0 load plus u5 store loop, by line
/// size and by where the load lands: another window, the window 3 MiB from the
/// store's, or the store's own window.
const DMA_PLACEMENT_US: [(u32, [f64; 3]); 4] = [
    (64, [26.0, 26.0, 26.0]),
    (256, [28.0, 28.0, 28.0]),
    (1024, [40.0, 41.0, 41.0]),
    (2048, [44.0, 44.0, 43.75]),
];

fn calibration(json: &[u8]) -> Calibration {
    #[derive(serde::Deserialize)]
    struct Identity {
        platform: Platform,
    }
    let platform = serde_json::from_slice::<Identity>(json).unwrap().platform;
    let mut cal = timing::load(json, &platform).unwrap();
    // The loop programs reuse one activation slot across iterations without an ordering proof
    // the strict checker accepts; the exploratory mode orders them and reports the added cycles.
    cal.hazard = HazardMode::Exploratory;
    cal
}

/// Warm HALT in cycles at `count` loop iterations.
fn warm_halt(case: &CharCase, count: usize, cal: &Calibration) -> u64 {
    let probe = case.build(count).unwrap();
    let mode = match case.mode {
        CharMode::Single => VmMode::Single,
        CharMode::Global4 => VmMode::Global4,
        CharMode::Global8 => VmMode::Global8,
    };
    let mut vm = AriesVm::new(VmConfig {
        mode,
        ..VmConfig::default()
    })
    .unwrap();
    let mut program = vm.load_mxq(&probe.mxq).unwrap();
    let input: Vec<_> = probe.raw_input.iter().map(|&b| b as i8).collect();
    timing::capture(&mut vm, &mut program, &[&input], &Dispatch { id: 0 }).unwrap();
    let (_, trace) =
        timing::capture(&mut vm, &mut program, &[&input], &Dispatch { id: 1 }).unwrap();
    let report = timing::replay(&trace, cal).unwrap();
    assert!(!trace.cold);
    report.cycles
}

fn case<'a>(cases: &'a [CharCase], id: &str) -> &'a CharCase {
    cases
        .iter()
        .find(|c| c.build(1).unwrap().id == format!("{id}_n1"))
        .unwrap_or_else(|| panic!("missing {id}"))
}

/// Per-iteration device time in µs: the slope between 16 and 64 iterations.
fn slope_us(case: &CharCase, cal: &Calibration) -> f64 {
    let cycles = warm_halt(case, 64, cal) - warm_halt(case, 16, cal);
    cycles as f64 / 48.0 / 1250.0
}

#[test]
fn arch_calibration_matches_measured_mac_loop_slopes() {
    let cases = mxcc_target::generate_arch_mac_probe_suite();
    let (fit, arch) = (calibration(FIT), calibration(ARCH));
    let mut worst: f64 = 0.0;
    for (id, n16, n64) in MAC_WARM_US {
        let measured = (n64 - n16) / 48.0;
        let c = case(&cases, id);
        let (old, new) = (slope_us(c, &fit), slope_us(c, &arch));
        let error = (new - measured) / measured;
        println!(
            "{id}: measured {measured:.4} us/iteration, fit {old:.4} ({:+.1} %), arch {new:.4} ({:+.1} %)",
            100.0 * (old - measured) / measured,
            100.0 * error
        );
        // W2 at 16 rows runs as slowly as W4 on the card; the activation-side tile floor
        // (`mac.L.floor*.A8`) carries that limit.
        worst = worst.max(error.abs());
    }
    assert!(worst < 0.08, "largest arch-mac slope error {worst}");
    for (id, n64) in MAC_A16_WARM_US {
        let c = case(&cases, id);
        let predicted = window_us(warm_halt(c, 64, &arch), &arch);
        let error = (predicted - n64) / n64;
        println!(
            "{id}: measured {n64:.1} us at 64 iterations, arch {predicted:.1} ({:+.1} %)",
            100.0 * error
        );
        assert!(error.abs() < 0.08, "{id}: {error}");
    }
}

#[test]
fn arch_calibration_matches_the_arch_gap_mac_loops() {
    let mut cases = mxcc_target::generate_arch_gap_probe_suite(mxcc_target::ArchGap::Mac);
    cases.extend(mxcc_target::generate_arch_gap_probe_suite(
        mxcc_target::ArchGap::O8,
    ));
    cases.extend(mxcc_target::generate_arch_gap_probe_suite(
        mxcc_target::ArchGap::MacNew,
    ));
    let (fit, arch) = (calibration(FIT), calibration(ARCH));
    let mut worst: f64 = 0.0;
    for (id, n16, n64) in GAP_MAC_WARM_US {
        let measured = (n64 - n16) / 48.0;
        let c = case(&cases, id);
        let (old, new) = (slope_us(c, &fit), slope_us(c, &arch));
        let error = (new - measured) / measured;
        println!(
            "{id}: measured {measured:.4} us/iteration, fit {old:.4} ({:+.1} %), arch {new:.4} ({:+.1} %)",
            100.0 * (old - measured) / measured,
            100.0 * error
        );
        worst = worst.max(error.abs());
    }
    assert!(worst < 0.06, "largest arch-gap slope error {worst}");
    for (id, n16, n64) in GAP_MAC_STORE_BOUND_US {
        let measured = (n64 - n16) / 48.0;
        let error = (slope_us(case(&cases, id), &arch) - measured) / measured;
        println!(
            "{id}: measured {measured:.4} us/iteration, arch {:+.1} %",
            100.0 * error
        );
        assert!(error.abs() < 0.08, "{id}: {error}");
    }
}

#[test]
fn wide_u0_u5_lines_serialize_with_the_arch_calibration() {
    let mut cases = mxcc_target::generate_arch_gap_probe_suite(mxcc_target::ArchGap::Dma);
    cases.extend(mxcc_target::generate_arch_dma_probe_suite());
    let (fit, arch) = (calibration(FIT), calibration(ARCH));
    for (line, n64, n256) in DMA_PAIR_US {
        let c = case(&cases, &format!("C6_arch_u0_u5_b{line}_slot2a"));
        let measured = (n256 - n64) / 192.0;
        let slope = |cal: &Calibration| {
            (warm_halt(c, 256, cal) - warm_halt(c, 64, cal)) as f64 / 192.0 / 1250.0
        };
        let (old, new) = (slope(&fit), slope(&arch));
        let error = (new - measured) / measured;
        println!(
            "{line} B: measured {measured:.4} us/iteration, fit {old:.4} ({:+.1} %), arch {new:.4} ({:+.1} %)",
            100.0 * (old - measured) / measured,
            100.0 * error
        );
        // The default calibration overlaps the two transfers at every line size.
        assert!(
            (-0.47..-0.38).contains(&((old - measured) / measured)),
            "{line} B fit"
        );
        assert!(error.abs() < 0.12, "{line} B: {error}");
    }
    // 256 B lines overlapped on the card and still overlap; 1 KiB lines did not.
    let pair = |line: u32| case(&cases, &format!("C6_arch_u0_u5_b{line}_slot2a"));
    let short = window_us(warm_halt(pair(256), 64, &arch), &arch);
    println!("256 B: measured 28 us at 64 iterations, arch {short:.1}");
    assert!((26.0..31.0).contains(&short), "256 B: {short}");
    let kib = window_us(warm_halt(pair(1024), 64, &arch), &arch);
    println!("1024 B: measured 40-41 us at 64 iterations, arch {kib:.1}");
    assert!((38.0..44.0).contains(&kib), "1024 B: {kib}");
}

#[test]
fn load_placement_does_not_change_the_dma_loop() {
    let cases = mxcc_target::generate_arch_dma_probe_suite();
    let fit = calibration(FIT);
    for (line, measured) in DMA_PLACEMENT_US {
        let spread = measured.iter().fold(f64::MIN, |a, &b| a.max(b))
            - measured.iter().fold(f64::MAX, |a, &b| a.min(b));
        assert!(spread <= 1.0, "{line} B: measured spread {spread} us");
        let halts = ["slot2a", "slot1b", "same1a"].map(|tag| {
            warm_halt(
                case(&cases, &format!("C6_arch_u0_u5_b{line}_{tag}")),
                64,
                &fit,
            )
        });
        assert!(halts.iter().all(|&h| h == halts[0]), "{line} B: {halts:?}");
    }
}

/// Stock-driver windows of short arch programs: one at the first completion level, one at the
/// second, one past it on the tail (aries-arch-dma2 and -mac2, medians of 60 warm calls).
const LEVEL_US: [(&str, usize, f64); 3] = [
    ("C6_arch_u0_u5_b384_slot2a", 1, 11.0),
    ("C4_arch_act_load_b384_l1", 16, 22.0),
    ("C6_arch_u0_u5_b384_slot2a", 256, 109.0),
];

#[test]
fn arch_completion_terms_follow_the_stock_driver_levels() {
    let mut cases = mxcc_target::generate_arch_gap_probe_suite(mxcc_target::ArchGap::Dma);
    cases.extend(mxcc_target::generate_arch_dma_probe_suite());
    let (fit, arch) = (calibration(FIT), calibration(ARCH));
    for (id, count, measured) in LEVEL_US {
        let halt = warm_halt(case(&cases, id), count, &arch);
        let (old, new) = (window_us(halt, &fit), window_us(halt, &arch));
        println!(
            "{id} x{count}: HALT {:.2} us, measured {measured:.1}, fit lattice {old:.1}, arch {new:.1}",
            halt as f64 / 1250.0
        );
        assert!(
            (new - measured).abs() / measured < 0.1,
            "{id} x{count}: {new}"
        );
    }
}

/// The W1 bandwidth program moves 64 MiB over four banks with all eight cores. The card took
/// 1,063 us under the earlier open driver and 1,064 us under the stock one, and 262.83 us for each
/// further 16 MiB (aries-perf-p1stream).
#[test]
fn global8_stream_matches_the_measured_ceiling() {
    let probe = mxcc_target::generate_g2_probe_suite()
        .into_iter()
        .find(|p| p.id == "g2_18b_bw_g8_dma_4bank_64m")
        .expect("stream program");
    let mut vm = AriesVm::new(VmConfig {
        mode: VmMode::Global8,
        ..VmConfig::default()
    })
    .unwrap();
    let mut program = vm.load_mxq(&probe.mxq).unwrap();
    let input: Vec<_> = probe.raw_input.iter().map(|&b| b as i8).collect();
    let (_, trace) =
        timing::capture(&mut vm, &mut program, &[&input], &Dispatch { id: 0 }).unwrap();
    // The earlier fit is far off here, and small changes of the launch move it by 4 %.
    for (json, range) in [(ARCH, 1055.0..1075.0), (FIT, 860.0..930.0)] {
        let cal = calibration(json);
        let window = window_us(
            timing::replay(&trace, &cal).unwrap().cycles,
            &calibration(ARCH),
        );
        println!("measured 1064 us, replay {window:.1}");
        assert!(range.contains(&window), "{window}");
    }
}

/// Device time in µs for each further 64 input channels of the Global8 grid programs, from the
/// medians of their warm driver windows on the card. Each program has three output tiles per core.
/// The two K lie at or near the ends of the range that ran.
const GRID_US_PER_K_TILE: [(&str, usize, usize, usize, f64); 6] = [
    ("w8", 1, 384, 16384, 1.569),
    ("w6", 1, 384, 7168, 1.231),
    ("w8", 64, 384, 1792, 2.497),
    ("w6", 64, 256, 896, 3.343),
    ("w8", 128, 256, 896, 3.527),
    ("w6", 128, 256, 512, 5.500),
];

/// Local SRAM belongs to one core, so eight cores have eight times its bandwidth. With one budget
/// for all of them the batched programs replayed 15 to 32 % slow.
#[test]
fn batched_programs_cost_what_the_card_took_per_k_tile() {
    let mut cases = mxcc_target::generate_replay_grid_probe_suite(ReplayGrid::Decode);
    cases.extend(mxcc_target::generate_replay_grid_probe_suite(
        ReplayGrid::Batched,
    ));
    let cal = calibration(ARCH);
    for (weights, rows, short, long, measured) in GRID_US_PER_K_TILE {
        let halt = |k| {
            let id = format!("C3_grid_global8_{weights}a16o16_m{rows}_k{k}");
            warm_halt(case(&cases, &id), 1, &cal) as f64 / 1250.0
        };
        let replay = (halt(long) - halt(short)) / ((long - short) / 64) as f64;
        let error = 100.0 * (replay / measured - 1.0);
        println!(
            "{weights} M={rows}: measured {measured:.3} us, replay {replay:.3} ({error:+.1} %)"
        );
        assert!(error.abs() < 10.0, "{weights} M={rows}: {error:+.1} %");
    }
}

/// A start-up can leave correct results and still cost time: with one free weight bank instead of
/// two, no weights load while the MAC works. On the card this projection took 340 µs with both
/// banks free and 590 µs with one (1,000 warm calls each), and the replay gives 303 and 583.
#[test]
fn a_large_projection_loads_weights_while_the_mac_works() {
    let probe = mxcc_target::build_compile_gemm_probe("p", "1 x 4096 x 4096", 4096, 4096, 8);
    let cal = calibration(ARCH);
    let mut vm = AriesVm::new(VmConfig {
        mode: VmMode::Single,
        ..VmConfig::default()
    })
    .unwrap();
    let mut program = vm.load_mxq(&probe.mxq).unwrap();
    let mut us = 0.0;
    for id in 0..2 {
        let (_, trace) =
            timing::capture(&mut vm, &mut program, &[&probe.input_i8], &Dispatch { id }).unwrap();
        us = timing::replay(&trace, &cal).unwrap().cycles as f64 / 1250.0;
    }
    assert!((280.0..=360.0).contains(&us), "{us} µs");
}

/// Median warm driver window in µs of one-row W8 and W4 GEMMs on one core with A16 input and O16
/// output, by weight bits, K and output count. The card ran them as projections of Qwen3-1.7B and
/// Qwen3-4B, 500 warm calls each.
const SINGLE_A16_WARM_US: [(u8, usize, usize, f64); 4] = [
    (8, 2048, 1536, 80.0),
    (4, 2048, 1536, 61.0),
    (8, 2560, 2432, 196.0),
    (4, 2560, 2432, 131.0),
];

/// A K tile costs about 20 cycles more on A16 input than on A8. With the A8 cost these programs
/// replay 7 to 26 % fast.
#[test]
fn single_core_a16_programs_take_their_measured_time() {
    let cal = calibration(ARCH);
    for (bits, k, n, measured) in SINGLE_A16_WARM_US {
        let high = if bits == 4 { 7 } else { 127 };
        let weights: Vec<i8> = (0..n * k)
            .map(|i| (i * 37 % (2 * high + 1)) as i8 - high as i8)
            .collect();
        let mxq = compile_aries_gemm(&AriesGemmSpec {
            name: "single",
            m: 1,
            k,
            n,
            bits,
            w_q: &weights,
            w_scales: &vec![1.0; n],
            bias: None,
            in_scale: 1.0,
            out_scale: 1e4,
            out_scales: None,
            core_mode: mxcc_target::CoreMode::Single,
            mxq_version: 7,
            knobs: AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        })
        .unwrap();
        let mut vm = AriesVm::new(VmConfig {
            mode: VmMode::Single,
            ..VmConfig::default()
        })
        .unwrap();
        let mut program = vm.load_mxq(&mxq).unwrap();
        let input = vec![0i8; 2 * k];
        let mut cycles = 0;
        for id in 0..2 {
            let (_, trace) =
                timing::capture(&mut vm, &mut program, &[&input], &Dispatch { id }).unwrap();
            cycles = timing::replay(&trace, &cal).unwrap().cycles;
        }
        let replay = window_us(cycles, &cal);
        let error = 100.0 * (replay / measured - 1.0);
        println!("W{bits} K={k} N={n}: measured {measured} us, replay {replay:.1} ({error:+.1} %)");
        assert!(error.abs() < 8.0, "W{bits} K={k} N={n}: {error:+.1} %");
    }
}
