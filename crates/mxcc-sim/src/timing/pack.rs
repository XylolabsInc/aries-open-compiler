// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Optional submit-to-done estimates for W8A16O16 pack dispatches after replay.

use super::{Access, DeviceReport, NativeTrace, Op, Space, Work};
use crate::{LatencyExecMode, MacWeightFormat, checked_tensor_len, dma::DmaDecoded};

/// Empirical pack timing parameters, kept separate from the cycle calibration.
#[derive(Clone, Copy, Debug)]
pub struct PackDispatchProfile {
    pub ddr_bytes_per_us: f64,
    pub global8_host_us: f64,
    pub global4_host_us: f64,
    /// One residual per dispatch that rereads inputs. Set to zero to omit it.
    pub reread_us: f64,
}

/// Approximate time from submit to completion, excluding host input and output DMA.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PackDispatchEstimate {
    pub halt_us: f64,
    pub ddr_bytes: u64,
    pub ddr_us: f64,
    pub host_us: f64,
    pub rereads_input: bool,
    /// Residual actually charged for this dispatch.
    pub reread_us: f64,
    pub total_us: f64,
}

impl PackDispatchProfile {
    /// Use the W1 g2_18b warm window and the two 1 µs delays saved by starting
    /// one fewer global core. Supply fitted residuals in µs (see docs/simulator.md).
    pub const fn mla100_fw128(global8_host_us: f64, reread_us: f64) -> Self {
        Self {
            ddr_bytes_per_us: 67_108_864.0 / 1063.0,
            global8_host_us,
            global4_host_us: global8_host_us - 2.0,
            reread_us,
        }
    }

    /// Use the raw HALT from the same cold or warm trace. Only cold replay has
    /// been scored on silicon. Returns `None` for unsupported traces, a missing
    /// clock, inconsistent report metadata, invalid parameters or overflow.
    pub fn estimate(
        &self,
        trace: &NativeTrace,
        report: &DeviceReport,
    ) -> Option<PackDispatchEstimate> {
        let halt_us = report.ns? / 1000.0;
        let host_us = match trace.mode {
            LatencyExecMode::Global8 => self.global8_host_us,
            LatencyExecMode::Global4 => self.global4_host_us,
            LatencyExecMode::Single => return None,
        };
        if report.dispatch != trace.dispatch.id
            || report.cold != trace.cold
            || report.mode != format!("{:?}", trace.mode)
            || !self.ddr_bytes_per_us.is_finite()
            || self.ddr_bytes_per_us <= 0.0
            || [halt_us, host_us, self.reread_us]
                .iter()
                .any(|&t| !t.is_finite() || t < 0.0)
        {
            return None;
        }
        let (ddr_bytes, rereads_input) = pack_traffic(trace)?;
        let ddr_us = ddr_bytes as f64 / self.ddr_bytes_per_us;
        let reread_us = if rereads_input { self.reread_us } else { 0.0 };
        // HALT already includes the scheduler's DDR service.
        let total_us = halt_us.max(ddr_us) + host_us + reread_us;
        total_us.is_finite().then_some(PackDispatchEstimate {
            halt_us,
            ddr_bytes,
            ddr_us,
            host_us,
            rereads_input,
            reread_us,
            total_us,
        })
    }
}

fn pack_traffic(trace: &NativeTrace) -> Option<(u64, bool)> {
    let input_bytes = trace.inputs.iter().try_fold(0u64, |sum, (desc, _)| {
        let len = checked_tensor_len(desc.padded_shape, "pack input").ok()?;
        sum.checked_add(len as u64)
    })?;
    let mut ddr_bytes = 0u64;
    let mut activation_bytes = 0u64;
    let mut readers = 0u64;
    let mut has_mac = false;
    for core in &trace.cores {
        let mut reads_input = false;
        for step in &core.steps {
            match step.work {
                Work::Mac {
                    format: MacWeightFormat::W8,
                    a16: true,
                    o16: true,
                    ..
                } => has_mac = true,
                Work::Mac { .. } => return None,
                _ => {}
            }
            // Count each DDR endpoint once, including controller code loads
            // and repeated transfers. The SRAM end also appears in traffic.
            for (&(access, space, _), &bytes) in &step.traffic {
                if space != Space::Ddr || !matches!(access, Access::Read | Access::Write) {
                    continue;
                }
                ddr_bytes = ddr_bytes.checked_add(bytes)?;
                if access == Access::Read
                    && !core.id.controller()
                    && matches!(step.op, Op::Dma(DmaDecoded::Transfer2d { unit: 0, .. }))
                {
                    reads_input |= bytes > 0;
                    activation_bytes = activation_bytes.checked_add(bytes)?;
                }
            }
        }
        readers += u64::from(reads_input);
    }
    if !has_mac || input_bytes == 0 || readers == 0 {
        return None;
    }
    // A single pass replicates the full padded input on each reading core.
    Some((
        ddr_bytes,
        activation_bytes > readers.checked_mul(input_bytes)?,
    ))
}
