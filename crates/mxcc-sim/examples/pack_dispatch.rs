// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Score one W8A16O16 pack variant with zero inputs and the checked-in cold replay.

use mxcc_container::MxqFile;
use mxcc_sim::timing::{self, Dispatch, PackDispatchProfile, Platform};
use mxcc_sim::{APPROXIMATE_LATENCY_NOTICE, AriesVm, VmConfig, checked_tensor_len};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [file, rows, host, reread, rest @ ..] = args.as_slice() else {
        return Err("usage: pack_dispatch MODEL.mxq ROWS H8_US R_US [MEASURED_US]".into());
    };
    let measured_us = match rest {
        [] => None,
        [value] => Some(value.parse::<f64>()?),
        _ => return Err("expected at most one measured submit-to-done time".into()),
    };
    if measured_us.is_some_and(|t| !t.is_finite() || t <= 0.0) {
        return Err("MEASURED_US must be positive and finite".into());
    }
    let profile = PackDispatchProfile::mla100_fw128(host.parse()?, reread.parse()?);
    let fit = include_bytes!("../src/timing/calibration/mla100_fw128_fit.json");
    #[derive(serde::Deserialize)]
    struct Identity {
        platform: Platform,
    }
    let cal = timing::load(fit, &serde_json::from_slice::<Identity>(fit)?.platform)?;
    let mxq = MxqFile::parse(&std::fs::read(file)?)?;
    timing::check_container_mode(&mxq)?;
    let mut vm = AriesVm::new(VmConfig::default())?;
    let mut program = vm.load_mxq_variant(&mxq, rows.parse()?)?;
    let inputs = program
        .inputs
        .iter()
        .map(|(desc, _)| checked_tensor_len(desc.padded_shape, "input").map(|n| vec![0i8; n]))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
    let (_, trace) = timing::capture(&mut vm, &mut program, &refs, &Dispatch::default())?;
    let report = timing::replay(&trace, &cal)?;
    let estimate = profile
        .estimate(&trace, &report)
        .ok_or("expected a Global4 or Global8 W8A16O16 pack trace and valid residuals")?;
    println!(
        "{}",
        json!({
            "approximate": true,
            "disclaimer": APPROXIMATE_LATENCY_NOTICE,
            "mode": trace.mode,
            "cold": trace.cold,
            "cycles": report.cycles,
            "driver_completion_ns": report.driver_completion_ns,
            "estimate": estimate,
            "signed_error_pct": measured_us.map(|t| 100.0 * (estimate.total_us - t) / t),
        })
    );
    Ok(())
}
