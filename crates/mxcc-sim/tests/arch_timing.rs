// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Cycle replay of the arch-mac and arch-dma characterization programs against their MLA100
//! timings (firmware 1.2.8, stock open driver). The programs come from the deterministic
//! generators in `mxcc-target`, so no capture archive is needed.

use mxcc_sim::timing::{self, Calibration, Dispatch, HazardMode, Platform};
use mxcc_sim::{AriesVm, VmConfig, VmMode};
use mxcc_target::{CharCase, CharMode};

const FIT: &[u8] = include_bytes!("../src/timing/calibration/mla100_fw128_fit.json");
const ARCH: &[u8] = include_bytes!("../src/timing/calibration/mla100_fw128_arch.json");

/// Median warm driver window in µs at 16 and 64 loop iterations, for the arch-mac programs whose
/// two points both lie above the driver's 21 µs completion level. Each median covers 60 warm
/// calls from two rounds.
const MAC_WARM_US: [(&str, f64, f64); 9] = [
    ("C3_arch_w8a8o16_m2_kt16", 35.0, 87.0),
    ("C3_arch_w4a8o16_m2_kt16", 28.0, 63.0),
    ("C3_arch_w2a8o16_m2_kt16", 25.0, 51.0),
    ("C3_arch_w8a8o16_m16_kt16", 36.0, 93.0),
    ("C3_arch_w4a8o16_m16_kt16", 29.5, 69.0),
    ("C3_arch_w2a8o16_m16_kt16", 29.0, 68.0),
    ("C3_arch_w8a8o16_m64_kt2", 26.0, 57.0),
    ("C3_arch_w4a8o16_m64_kt2", 26.0, 57.0),
    ("C3_arch_w2a8o16_m64_kt2", 26.0, 57.0),
];

/// Median warm driver window in µs at 64 iterations for the A16 arch-mac programs, whose shorter
/// runs end on the completion lattice. They are compared through the completion offset fitted
/// with the arch calibration.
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

/// Driver window beyond the replayed HALT for these single-core loops, fitted with the arch
/// calibration (95 % interval 12.17 to 13.96 µs).
const COMPLETION_OFFSET_US: f64 = 13.06;

/// Median warm driver window in µs at 64 iterations for the u0 load plus u5 store loop, by line
/// size and by where the load lands: another bank, the paired half of the store's bank, or the
/// store's own slot.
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
        // W2 at 16 rows runs as slowly as W4 on the card; the affine MAC cost cannot express
        // that floor, so this one shape keeps a larger, pinned error.
        if id == "C3_arch_w2a8o16_m16_kt16" {
            assert!((-0.30..-0.20).contains(&error), "{id}: {error}");
        } else {
            worst = worst.max(error.abs());
        }
    }
    assert!(worst < 0.06, "largest arch-mac slope error {worst}");
    for (id, n64) in MAC_A16_WARM_US {
        let c = case(&cases, id);
        let predicted = warm_halt(c, 64, &arch) as f64 / 1250.0 + COMPLETION_OFFSET_US;
        let error = (predicted - n64) / n64;
        println!(
            "{id}: measured {n64:.1} us at 64 iterations, arch {predicted:.1} ({:+.1} %)",
            100.0 * error
        );
        assert!(error.abs() < 0.08, "{id}: {error}");
    }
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
