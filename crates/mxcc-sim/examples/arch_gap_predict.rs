// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Timing predictions for the arch-gap characterization suites (`mxcc probe-suite-char
//! --arch-gap dma|mac|o8`), one tab-separated row per program.
//!
//! For every program the warm dispatch is captured in the VM and replayed with the default
//! calibration (`mla100_fw128_fit.json`) and the opt-in arch calibration
//! (`mla100_fw128_arch.json`). The driver window is predicted from the replayed HALT: 11.0 µs at
//! or below the first completion threshold, otherwise the larger of the second completion level
//! (21.4 µs) and HALT plus the 13.06 µs tail measured on the stock driver. Slopes are per loop
//! iteration between the two largest loop counts and do not depend on the completion model.
//!
//! `cargo run --release -p mxcc-sim --example arch_gap_predict -- dma|mac|o8`

use mxcc_sim::timing::{self, Calibration, Dispatch, HazardMode, Platform};
use mxcc_sim::{AriesVm, VmConfig, VmMode};
use mxcc_target::{ArchGap, CharCase, CharMode, generate_arch_gap_probe_suite};

const FIT: &[u8] = include_bytes!("../src/timing/calibration/mla100_fw128_fit.json");
const ARCH: &[u8] = include_bytes!("../src/timing/calibration/mla100_fw128_arch.json");
const MHZ: f64 = 1250.0;
const TAIL_US: f64 = 13.06;
const FIRST_LEVEL_US: f64 = 11.0;
const SECOND_LEVEL_US: f64 = 21.4;
const THRESHOLD_US: f64 = 1.93125;

fn calibration(json: &[u8]) -> Calibration {
    #[derive(serde::Deserialize)]
    struct Identity {
        platform: Platform,
    }
    let platform = serde_json::from_slice::<Identity>(json)
        .expect("calibration identity")
        .platform;
    let mut cal = timing::load(json, &platform).expect("calibration");
    // The loop programs reuse one activation slot across iterations without an ordering proof the
    // strict checker accepts; the exploratory mode orders them, as in the arch_timing test.
    cal.hazard = HazardMode::Exploratory;
    cal
}

fn warm_halt(case: &CharCase, count: usize, cals: &[&Calibration]) -> Vec<u64> {
    let probe = case.build(count).expect("probe");
    let mode = match case.mode {
        CharMode::Single => VmMode::Single,
        CharMode::Global4 => VmMode::Global4,
        CharMode::Global8 => VmMode::Global8,
    };
    let mut vm = AriesVm::new(VmConfig {
        mode,
        ..VmConfig::default()
    })
    .expect("vm");
    let mut program = vm.load_mxq(&probe.mxq).expect("load");
    let input: Vec<_> = probe.raw_input.iter().map(|&b| b as i8).collect();
    timing::capture(&mut vm, &mut program, &[&input], &Dispatch { id: 0 }).expect("cold");
    let (_, trace) =
        timing::capture(&mut vm, &mut program, &[&input], &Dispatch { id: 1 }).expect("warm");
    assert!(!trace.cold);
    cals.iter()
        .map(|cal| timing::replay(&trace, cal).expect("replay").cycles)
        .collect()
}

fn window_us(halt_cycles: u64) -> f64 {
    let halt = halt_cycles as f64 / MHZ;
    if halt <= THRESHOLD_US {
        FIRST_LEVEL_US
    } else {
        (halt + TAIL_US).max(SECOND_LEVEL_US)
    }
}

fn main() {
    let gap = match std::env::args().nth(1).as_deref() {
        Some("dma") => ArchGap::Dma,
        Some("mac") => ArchGap::Mac,
        Some("o8") => ArchGap::O8,
        _ => {
            eprintln!("usage: arch_gap_predict dma|mac|o8");
            std::process::exit(2);
        }
    };
    let (fit, arch) = (calibration(FIT), calibration(ARCH));
    println!(
        "id\tn\thalt_fit_cyc\thalt_arch_cyc\twin_fit_us\twin_arch_us\tslope_fit_us\tslope_arch_us"
    );
    for case in generate_arch_gap_probe_suite(gap) {
        let counts = case.loop_counts;
        let halts: Vec<_> = counts
            .iter()
            .map(|&n| warm_halt(&case, n, &[&fit, &arch]))
            .collect();
        let (hi, lo) = (counts.len() - 1, counts.len() - 2);
        let span = (counts[hi] - counts[lo]) as f64;
        let slope = |c: usize| (halts[hi][c] as f64 - halts[lo][c] as f64) / span / MHZ;
        for (i, &n) in counts.iter().enumerate() {
            let id = case.build(n).expect("probe").id;
            println!(
                "{id}\t{n}\t{}\t{}\t{:.2}\t{:.2}\t{:.4}\t{:.4}",
                halts[i][0],
                halts[i][1],
                window_us(halts[i][0]),
                window_us(halts[i][1]),
                slope(0),
                slope(1)
            );
        }
    }
}
