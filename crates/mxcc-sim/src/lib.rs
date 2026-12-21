// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Open, bit-exact functional simulator for the Mobilint ARIES (MLA100 / `aries-rb`) NPU.
//!
//! Provides:
//! - Exact device arithmetic ([`numerics`]): wide `i64` MAC accumulator, `i24` bias, Q0.16
//!   multipliers/shifts, native `W8`/`W4`/`W2` `0xFF4C` tile layouts, 640 B inline `0xFF44`
//!   4x16 PWL activation LUTs (round-half-up), and `VEC_EXEC` / `SFU_EXEC` spatial ops.
//! - Program-level 64-bit ARIES ISA VM ([`vm`], [`ddr`], [`sram`], [`dma`]): parses `.mxq` v7/v8
//!   containers, models 4-bank / 16 GiB sparse paged DDR, per-core local SRAM banks, DMA transfers,
//!   and `Single` / `Global4` / `Global8` multi-cluster execution with `0x70` barriers. Unknown
//!   opcodes, unimplemented sub-opcodes, and malformed descriptors always fail loudly.
//! - Approximate calibrated latency model ([`latency`]) and optional Chrome Trace / Perfetto JSON
//!   timeline export (`--trace`).
//! - Graph-level `@MMA.mxcc_sim` host reference simulator ([`plan`]) backing `mxcc-emit::sim`.

pub mod ddr;
pub mod dma;
pub mod io;
pub mod latency;
pub mod numerics;
pub mod plan;
pub mod sram;
pub mod timing;
pub mod vm;

use thiserror::Error;

pub use ddr::{DDR_BANK_BYTES, DEFAULT_DDR_BANKS, DdrBankStats, DdrMemory, apply_relocations};
pub use io::{LoadedTensor, load_input_for_desc, parse_npy_bytes, write_npy_i8, write_npy_i16};
pub use latency::{
    APPROXIMATE_LATENCY_NOTICE, ApproximateLatencyEstimate, CoreTimeline, LatencyCalibration,
    LatencyExecMode, TraceEvent, write_chrome_trace,
};
pub use numerics::{
    DecodedParamTile64, MacWeightFormat, decode_param_tile_64, encode_param_tile_64_with_lut,
    eval_inline_pwl_lut, mac_accumulate_tile_64x64, mac_accumulate_tile_a16_64x64, mac_finalize_64,
    mac_finalize_o16_64, pack_weights_aries_int2, pack_weights_aries_int2_with_interleave,
    requant_post_mac, requant_post_mac_o16, requant_post_mac_with_legacy, rounded_div_i8,
    rounded_div_o16, unpack_weights_aries_int2_with_interleave,
};
pub use plan::{
    SimOutput, SimTensor, load_sim_plan, runtime_order, simulate_mxq, simulate_outputs,
    simulate_outputs_multi,
};
pub use vm::{
    AriesVm, LoadedProgram, VmConfig, VmMode, VmOutputTensor, VmRunResult, checked_tensor_len,
};

/// Validate a container structurally and apply MLA100 rules 1–5 to runnable ISA streams.
/// Host-reference containers retain structural validation because the VM cannot dispatch them.
pub fn validate_container(mxq: &mxcc_container::MxqFile) -> mxcc_isa::ValidationReport {
    use mxcc_isa::{Finding, Severity};

    let mut report = mxcc_isa::validate_container(mxq);
    if !AriesVm::is_host_reference_only(mxq) {
        for (bi, bundle) in mxq.bundles.iter().enumerate() {
            vm::rule5::inspect_bundle(bundle, None, |location, message| {
                report.findings.push(Finding {
                    severity: Severity::Error,
                    location: format!("bundle[{bi}].{location}"),
                    message,
                });
            });
        }
    }
    report
}

/// Structured errors returned by `mxcc-sim` (unknown opcodes and malformed descriptors fail loudly).
#[derive(Debug, Error)]
pub enum SimError {
    #[error(
        "unknown opcode 0x{opcode:02x} on {core} at pc=0x{pc:08x} (lo=0x{:08x}, hi=0x{:08x})",
        raw_words[0],
        raw_words[1]
    )]
    UnknownOpcode {
        core: String,
        pc: u32,
        opcode: u8,
        /// Little-endian 32-bit instruction words `[lo, hi]`.
        raw_words: [u32; 2],
    },
    #[error(
        "unsupported {unit} sub-operation ({detail}) on {core} at pc=0x{pc:08x} (hi=0x{raw_hi:08x}, lo=0x{raw_lo:08x})"
    )]
    UnsupportedSubOp {
        core: String,
        pc: u32,
        unit: &'static str,
        detail: String,
        raw_hi: u32,
        raw_lo: u32,
    },
    #[error("malformed descriptor on {core} at pc=0x{pc:08x}: {message}")]
    MalformedDescriptor {
        core: String,
        pc: u32,
        message: String,
    },
    #[error("DDR out-of-bounds access at 0x{addr:010x} (len={len}, configured_banks={banks})")]
    DdrOutOfBounds { addr: u64, len: usize, banks: usize },
    #[error("invalid SRAM access on {core} at 0x{addr:08x} (len={len})")]
    InvalidSramAddress { core: String, addr: u32, len: usize },
    /// The MLA100 did not complete the one cluster L2 access it was given: a 4 KiB Global4
    /// controller copy from L2 offset 0 timed out after 500 ms. No L2 access has completed on
    /// the card, so the VM refuses every one instead of modeling the window as memory.
    #[error(
        "cluster L2 access on {core} at 0x{addr:08x} (len={len}): the MLA100 never completed an L2 access (its first read timed out)"
    )]
    ClusterL2Unresponsive { core: String, addr: u32, len: usize },
    #[error("read of unresolved VEC 0x30 result on {core} at 0x{addr:08x}")]
    UnresolvedVecResult { core: String, addr: u32 },
    #[error("unaligned or out-of-range PC 0x{pc:08x} on {core}")]
    InvalidPc { core: String, pc: u32 },
    #[error("executed zero-padding word (0x00000000_00000000) on {core} at pc=0x{pc:08x}")]
    ZeroPadExecuted { core: String, pc: u32 },
    #[error("execution deadlock: {detail}")]
    Deadlock { detail: String },
    #[error("step limit exceeded ({limit} instructions) on {core} at pc=0x{pc:08x}")]
    StepLimitExceeded { core: String, pc: u32, limit: u64 },
    #[error(
        "MXQ container is marked programStatus=host-reference-only (not executable on ARIES ISA VM; use --engine plan or simulate_mxq)"
    )]
    HostReferenceOnly,
    #[error("container error: {0}")]
    Container(String),
    #[error("I/O error: {0}")]
    Io(String),
}
