// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Program-level 64-bit ARIES ISA virtual machine.
//!
//! Parses `.MXQ` v7 (`@RLC`) and v8 (`@INB`/`@IVG`) containers, loads payload blobs into the
//! sparse multi-bank DDR model (applying `@RLC`/`@INB` relocations when placed at non-default
//! DDR offsets/banks), runs `0xFF14` IMEM bootstrap + `0xFF40` program streams across single-core,
//! `Global4` (4 local + 1 global core), and `Global8` (8 local + 2 global cores) topologies,
//! synchronizes `0x70` intra-cluster and `0x0410` inter-cluster barriers, and fails loudly on
//! any unknown opcode, unimplemented sub-opcode, or malformed descriptor.

use std::collections::HashMap;

use mxcc_container::{
    ARIES_DRAM_BASE_ADDR, ARIES_IMEM_C0_GLOBAL, ARIES_IMEM_C0_LOCAL0, ARIES_IMEM_C1_GLOBAL,
    BinBlob, BlobKind, Bundle, MxqFile, RlcPatch, TailSection, TensorDesc,
};
use mxcc_isa::{Instruction, SRAM_LUT_BASE, SRAM_PARAM_BASE, SRAM_WEIGHT_B0};
use mxcc_quant::decode_a16_s8s8_lane;
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::ddr::{DEFAULT_DDR_BANKS, DdrMemory, apply_relocations};
use crate::dma::{DmaDecoded, decode_dma_op, execute_global_dma_2d, execute_local_dma_2d};
use crate::latency::{
    ApproximateLatencyEstimate, CoreTimeline, LatencyCalibration, LatencyExecMode, TraceEvent,
    finalize_latency_estimate,
};
use crate::numerics::{
    ChunkShifts, MacWeightFormat, accumulate_resident_weights, accumulate_tile_a16,
    decode_param_tile_64, mac_accumulate_shifted_64x64, mac_accumulate_tile_64x64, mac_finalize_64,
    mac_finalize_o16_64,
};
use crate::sram::{ClusterSram, LOCAL_PARAM_END, LocalSram};
use crate::timing::decode::{Control, branch_taken, decode_10_regs};
use crate::timing::trace::{Access, ComputeMemory, CoreId, Sink, Work};
use mxcc_isa::mac_pairing::StartupIssue;
use mxcc_isa::scalar::{ScalarRegisters, alu_result};

pub mod rule5;
mod sfu;
#[cfg(test)]
mod silicon_tests;

const MAX_VM_TENSOR_BYTES: usize = 256 * 1024 * 1024;

/// Compute the number of bytes in a tensor descriptor's three-dimensional byte shape.
pub fn checked_tensor_len(shape: [u32; 3], context: &str) -> Result<usize, SimError> {
    shape
        .into_iter()
        .try_fold(1usize, |len, dim| len.checked_mul(dim as usize))
        .filter(|&len| len <= MAX_VM_TENSOR_BYTES)
        .ok_or_else(|| {
            SimError::Io(format!(
                "{context} {shape:?} exceeds the {MAX_VM_TENSOR_BYTES}-byte tensor limit"
            ))
        })
}

pub(crate) fn checked_s8s8_len(logical_len: usize) -> Result<usize, SimError> {
    logical_len
        .div_ceil(64)
        .checked_mul(128)
        .filter(|&len| len <= MAX_VM_TENSOR_BYTES)
        .ok_or_else(|| {
            SimError::Io(format!(
                "PL_HL_S8S8 tensor with {logical_len} elements exceeds the {MAX_VM_TENSOR_BYTES}-byte tensor limit"
            ))
        })
}

fn checked_s8s8_shape_len(logical_shape: [u32; 3], label: &str) -> Result<usize, SimError> {
    let [m, w, c] = logical_shape;
    if m == 0 || w != 1 || c == 0 {
        return Err(SimError::Io(format!(
            "{label} requires logical shape [M, 1, C] with M >= 1 and C >= 1, got {logical_shape:?}"
        )));
    }
    let row_bytes = checked_s8s8_len(c as usize)?;
    (m as usize)
        .checked_mul(row_bytes)
        .filter(|&len| len <= MAX_VM_TENSOR_BYTES)
        .ok_or_else(|| {
            SimError::Io(format!(
                "PL_HL_S8S8 {label} shape {logical_shape:?} exceeds the {MAX_VM_TENSOR_BYTES}-byte tensor limit"
            ))
        })
}

fn activation_widths(mxq: &MxqFile) -> Result<(u8, u8), SimError> {
    let Some(mma) = mxq.mma.first() else {
        return Ok((8, 8));
    };
    let json = mma
        .decode_json()
        .map_err(|err| SimError::Io(format!("invalid @MMA metadata: {err}")))?;
    let Some(plan) = json.get("mxcc_sim") else {
        return Ok((8, 8));
    };
    let width = |field| match plan.get(field) {
        None => Ok(8),
        Some(value) => match value.as_u64() {
            Some(bits @ (8 | 16)) => Ok(bits as u8),
            _ => Err(SimError::Io(format!(
                "invalid @MMA.mxcc_sim.{field} {value}: expected 8 or 16"
            ))),
        },
    };
    Ok((width("in_act_bits")?, width("out_act_bits")?))
}

/// Core execution mode preference for running an `.mxq` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum VmMode {
    /// Automatically choose the native mode present in the `.mxq` (`Global8`, `Global4`, or `Single`).
    #[default]
    Auto,
    Single,
    Global4,
    Global8,
}

/// Configuration for `AriesVm`.
#[derive(Debug, Clone)]
pub struct VmConfig {
    /// Number of 4 GiB DDR banks (`4` = 16 GiB MLA100 default, up to `8` = 32 GiB).
    pub ddr_banks: usize,
    /// Optional base DDR address to relocate the container into (exercises `@RLC`/`@INB` patching).
    pub relocate_ddr_base: Option<u64>,
    /// Preferred execution mode when a container carries multiple core modes.
    pub mode: VmMode,
    /// Maximum instructions retired per core before failing loudly with `StepLimitExceeded`.
    pub max_steps_per_core: u64,
    /// Collect per-engine approximate timeline events (for `--trace`).
    pub record_trace: bool,
    /// Opt in to extrapolated E8 products outside the silicon-confirmed range.
    pub allow_experimental_e8: bool,
    /// Calibrated approximate latency parameters.
    pub latency_calibration: LatencyCalibration,
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            ddr_banks: DEFAULT_DDR_BANKS,
            relocate_ddr_base: None,
            mode: VmMode::Auto,
            max_steps_per_core: 50_000_000,
            record_trace: false,
            allow_experimental_e8: false,
            latency_calibration: LatencyCalibration::default(),
        }
    }
}

/// Quantized output gathered from DDR according to `@OPT`.
#[derive(Debug, Clone)]
pub struct VmOutputTensor {
    pub name: String,
    pub logical_shape: [u32; 3],
    pub padded_shape: [u32; 3],
    pub scales: Vec<f32>,
    pub out_act_bits: u8,
    /// Logical INT8 values or packed O16 `PL_HL_S8S8` bytes.
    pub data_i8: Vec<i8>,
}

impl VmOutputTensor {
    /// Decode an O16 tensor to its logical signed INT16 values.
    pub fn to_i16(&self) -> Option<Vec<i16>> {
        self.o16_values().map(Iterator::collect)
    }

    fn o16_values(&self) -> Option<impl Iterator<Item = i16> + '_> {
        if self.out_act_bits != 16 || !matches!(self.logical_shape, [1, 1, _]) {
            return None;
        }
        let logical_len =
            checked_tensor_len(self.logical_shape, "O16 output logical shape").ok()?;
        if self.data_i8.len() != checked_s8s8_len(logical_len).ok()? {
            return None;
        }
        Some((0..logical_len).map(move |i| {
            let tile = (i / 64) * 128;
            let lane = i % 64;
            decode_a16_s8s8_lane(self.data_i8[tile + lane], self.data_i8[tile + 64 + lane]) as i16
        }))
    }

    /// Dequantize logical INT8 or O16 `PL_HL_S8S8` output bytes to FP32 using scalar or
    /// per-channel `@OPT` scales.
    pub fn to_f32(&self) -> Vec<f32> {
        let c = self.logical_shape[2].max(1) as usize;
        let scalar_scale = self.scales.first().copied().unwrap_or(1.0);
        let per_channel = self.scales.len() > 1 && self.scales.len() == c;
        let scale_at = |i: usize| {
            if per_channel {
                self.scales[i % c]
            } else {
                scalar_scale
            }
        };
        if self.out_act_bits == 16 {
            return self
                .o16_values()
                .map(|values| {
                    values
                        .enumerate()
                        .map(|(i, q)| f32::from(q) * scale_at(i))
                        .collect()
                })
                .unwrap_or_default();
        }
        self.data_i8
            .iter()
            .enumerate()
            .map(|(i, &q)| f32::from(q) * scale_at(i))
            .collect()
    }
}

/// Complete result of executing one `.mxq` bundle through `AriesVm`.
#[derive(Debug, Clone)]
pub struct VmRunResult {
    pub mode: LatencyExecMode,
    pub outputs: Vec<VmOutputTensor>,
    pub latency: ApproximateLatencyEstimate,
    pub timelines: Vec<CoreTimeline>,
    pub trace_events: Vec<TraceEvent>,
    pub ddr_allocated_pages: usize,
    pub ddr_resident_bytes: usize,
    /// This dispatch used the experimental E8 product model.
    pub extrapolated_e8: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoreRunState {
    Idle,
    Running,
    BlockedOnBarrier(BarrierWait),
    Halted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BarrierWait {
    /// Local core waiting for its cluster Global Core to release the start barrier.
    LocalWaitGlobalStart,
    /// Global core waiting for its 4 local cores to arrive at start barrier (`wait=0x03c8`).
    GlobalWaitLocalsStart,
    /// Global core waiting for its peer cluster's inter-cluster start signal (`wait=0x0410`).
    GlobalWaitPeerStart { peer_cluster: usize },
    /// Global core waiting for its 4 local cores to arrive at completion barrier (`wait=0x03d0`).
    GlobalWaitLocalsDone { signal_peer_after: bool },
    /// Global core waiting for its peer cluster's inter-cluster completion signal (`wait=0x0410`).
    GlobalWaitPeerDone { peer_cluster: usize },
}

/// Per-core execution state (used for both local compute cores and cluster global cores).
#[derive(Debug, Clone)]
struct CoreExecState {
    name: String,
    regs: [u32; 64],
    pc: u32,
    state: CoreRunState,
    steps: u64,
    doorbell_rung: bool,
    extrapolated_e8: bool,
    /// Wide `i64` MAC accumulator across multi-pass K-accumulation (`[pixel][64_oc]`).
    mac_acc: Vec<[i64; 64]>,
    /// `regs[9]` shift of the current A16 chain's first pass.
    mac_slot_shift: u32,
    /// Index of the current pass in its K chain.
    mac_pass: u32,
    rule5: rule5::State,
    rule5_contexts: rule5::ImemContexts,
    timeline: CoreTimeline,
}

impl CoreExecState {
    fn new(name: String, pid: u32) -> Self {
        let mut regs = [0u32; 64];
        regs[1] = 1;
        Self {
            timeline: CoreTimeline::new(pid, name.clone()),
            name,
            regs,
            pc: 0,
            state: CoreRunState::Idle,
            steps: 0,
            doorbell_rung: false,
            extrapolated_e8: false,
            mac_acc: Vec::new(),
            mac_slot_shift: 0,
            mac_pass: 0,
            rule5: rule5::State::default(),
            rule5_contexts: rule5::ImemContexts::default(),
        }
    }

    fn reset_for_run(&mut self) {
        self.regs = [0u32; 64];
        self.regs[1] = 1;
        self.pc = 0;
        self.state = CoreRunState::Idle;
        self.steps = 0;
        self.doorbell_rung = false;
        self.extrapolated_e8 = false;
        self.mac_acc.clear();
        self.mac_slot_shift = 0;
        self.mac_pass = 0;
        self.rule5 = rule5::State::default();
        self.timeline = CoreTimeline::new(self.timeline.pid, self.name.clone());
    }
}

#[derive(Debug, Clone, Default)]
struct ClusterBarrierState {
    local_kicked_mask: u8,
    local_start_arrived: u8,
    global_start_released: bool,
    local_done_arrived: u8,
    start_barrier_max_us: f64,
    done_barrier_max_us: f64,
}

/// One cluster (1 Global Core + 4 Local Cores + Cluster SRAM + 4 Local SRAMs).
#[derive(Debug, Clone)]
struct ClusterState {
    global_core: CoreExecState,
    global_sram: ClusterSram,
    local_cores: [CoreExecState; 4],
    local_srams: [LocalSram; 4],
    barrier: ClusterBarrierState,
}

impl ClusterState {
    fn new(cluster_idx: usize) -> Self {
        let base_pid = (cluster_idx as u32) * 10 + 1;
        let global_core = CoreExecState::new(format!("cl{cluster_idx}_global"), base_pid);
        let local_cores = std::array::from_fn(|c| {
            CoreExecState::new(format!("cl{cluster_idx}_hc{c}"), base_pid + 1 + (c as u32))
        });
        Self {
            global_core,
            global_sram: ClusterSram::default(),
            local_cores,
            local_srams: std::array::from_fn(|_| LocalSram::default()),
            barrier: ClusterBarrierState::default(),
        }
    }

    fn reset_for_run(&mut self) {
        self.global_core.reset_for_run();
        for c in &mut self.local_cores {
            c.reset_for_run();
        }
        self.barrier = ClusterBarrierState::default();
    }
}

/// A compiled `.mxq` bundle loaded and relocated inside an `AriesVm`'s DDR memory,
/// ready for cold boot and repeated warm re-entry invocations.
#[derive(Debug, Clone)]
pub struct LoadedProgram {
    pub mode: LatencyExecMode,
    pub inputs: Vec<(TensorDesc, u64)>,
    pub outputs: Vec<(TensorDesc, u64)>,
    pub in_act_bits: u8,
    pub out_act_bits: u8,
    /// When `true`, inputs use explicit padded planar byte buffers rather than 1-row `@IPT` copy
    /// maps.
    pub batched_planar_io: bool,
    /// When `true`, outputs use explicit padded per-OC-tile planar byte buffers (independent of
    /// input layout, e.g. `RowMajor` input with `PlanarPerOcTile` output).
    pub batched_planar_out: bool,
    pub has_booted_cold: bool,
    /// Selected @IVG/@INB variant for this execution, if present.
    pub selected_variant: Option<u32>,
}

/// Stateful Mobilint ARIES (MLA100) program-level functional simulator.
///
/// Models 2 clusters (8 local compute cores + 2 cluster global cores), per-core local SRAM banks,
/// cluster L2/scratch SRAM, sparse paged multi-bank DDR (default 4 banks / 16 GiB), DMA engines,
/// and `0x70` / `0x0410` cluster barriers.
pub struct AriesVm {
    pub config: VmConfig,
    pub ddr: DdrMemory,
    enforce_mac_precedent: bool,
    /// Core mode of the running dispatch, for rule 5b.
    replay_mode: rule5::ReplayMode,
    clusters: [ClusterState; 2],
    inter_cluster_start_sig: [bool; 2],
    inter_cluster_done_sig: [bool; 2],
    inter_cluster_start_us: [f64; 2],
    inter_cluster_done_us: [f64; 2],
}

struct StepSinks<'a> {
    legacy: Option<&'a mut Vec<TraceEvent>>,
    native: Option<&'a mut Sink>,
}

impl AriesVm {
    /// Access resident local memory, e.g. to restore state from before a capture.
    /// Loading another program does not clear these banks.
    pub fn local_sram_mut(&mut self, cluster: usize, core: usize) -> Option<&mut LocalSram> {
        self.clusters.get_mut(cluster)?.local_srams.get_mut(core)
    }

    /// Construct a fresh ARIES MLA100 virtual machine with zeroed sparse DDR and SRAM.
    pub fn new(config: VmConfig) -> Result<Self, SimError> {
        let ddr = DdrMemory::new(config.ddr_banks)?;
        Ok(Self {
            config,
            ddr,
            enforce_mac_precedent: true,
            replay_mode: rule5::ReplayMode::Single,
            clusters: [ClusterState::new(0), ClusterState::new(1)],
            inter_cluster_start_sig: [false; 2],
            inter_cluster_done_sig: [false; 2],
            inter_cluster_start_us: [0.0; 2],
            inter_cluster_done_us: [0.0; 2],
        })
    }

    /// Exercise numerical and trace fixtures outside the rule 5 archive.
    #[cfg(any(test, feature = "test-numerics"))]
    #[doc(hidden)]
    pub fn new_for_numerics_test(config: VmConfig) -> Result<Self, SimError> {
        let mut vm = Self::new(config)?;
        vm.enforce_mac_precedent = false;
        Ok(vm)
    }

    /// Inspect whether an `.mxq` container is marked `host-reference-only` / `isUnsupported: true`
    /// in `@MMA` (e.g., vision models whose vector/depthwise ISA lowering is still in progress).
    pub fn is_host_reference_only(mxq: &MxqFile) -> bool {
        let Some(mma) = mxq.mma.first() else {
            return false;
        };
        let Ok(json) = mma.decode_json() else {
            return false;
        };
        let status_ref = json.as_object().is_some_and(|map| {
            map.values().any(|entry| {
                entry.get("programStatus").and_then(|v| v.as_str()) == Some("host-reference-only")
            })
        });
        let sg_unsup = json
            .get("sg1")
            .and_then(|s| s.get("isUnsupported"))
            .and_then(|v| v.as_bool())
            == Some(true);
        status_ref || sg_unsup
    }

    /// Load an `.mxq` container's first bundle into DDR (applying `@RLC`/`@INB` relocations if
    /// `config.relocate_ddr_base` is set) and populate the entry core IMEM(s) with `0xFF14`
    /// bootstrap code.
    pub fn load_mxq(&mut self, mxq: &MxqFile) -> Result<LoadedProgram, SimError> {
        self.load_mxq_with_variant(mxq, None)
    }

    /// Load an explicit batched row-count variant from a multi-variant MXQv8 container (`@IVG`
    /// `cond_type=3, axis=8193, op=5, value=rows`) and scale the loaded input/output row shapes
    /// to `rows`.
    pub fn load_mxq_variant(
        &mut self,
        mxq: &MxqFile,
        rows: usize,
    ) -> Result<LoadedProgram, SimError> {
        self.load_mxq_with_variant(mxq, Some(rows))
    }

    fn load_mxq_with_variant(
        &mut self,
        mxq: &MxqFile,
        requested_rows: Option<usize>,
    ) -> Result<LoadedProgram, SimError> {
        if Self::is_host_reference_only(mxq) {
            return Err(SimError::HostReferenceOnly);
        }
        let bundle = mxq
            .bundles
            .first()
            .ok_or_else(|| SimError::Container("MXQ file has no @BDY bundles".to_string()))?;
        let (in_act_bits, out_act_bits) = activation_widths(mxq)?;
        let selected_variant = match (&bundle.tail, requested_rows) {
            (TailSection::V8InbIvg { ivg, .. }, Some(rows)) => {
                let mut found = None;
                for mode in ivg {
                    for v in &mode.variants {
                        let matches_rows = v.conds.iter().any(|c| {
                            c.cond_type == 3
                                && c.axis == 8193
                                && c.op == 5
                                && c.value == rows as u64
                        });
                        if matches_rows || (rows == 1 && v.variant_idx == 0 && v.conds.is_empty()) {
                            found = Some(v.variant_idx);
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                let vid = found.ok_or_else(|| {
                    SimError::Container(format!(
                        "MXQv8 @IVG has no GEMM variant matching rows={rows}"
                    ))
                })?;
                Some(vid)
            }
            (TailSection::V8InbIvg { inb, .. }, None) => inb.first().map(|_| 0u32),
            (_, Some(rows)) if rows != 1 => {
                return Err(SimError::Container(format!(
                    "MXQv7 container cannot select multi-row variant rows={rows}"
                )));
            }
            _ => None,
        };
        let variant_mode_override = selected_variant.and_then(|vid| {
            mxq.mma
                .first()
                .and_then(|m| m.decode_json().ok())
                .and_then(|j| {
                    j.get("mxcc_sim")?
                        .get("gemm_variants_v1")?
                        .get("variants")?
                        .as_array()?
                        .iter()
                        .find(|v| v.get("id").and_then(|x| x.as_u64()) == Some(u64::from(vid)))
                        .and_then(|v| v.get("core_mode")?.as_str())
                        .and_then(|cm| match cm {
                            "global4" => Some(LatencyExecMode::Global4),
                            "global8" => Some(LatencyExecMode::Global8),
                            "single" => Some(LatencyExecMode::Single),
                            _ => None,
                        })
                })
        });
        let mut prog = self.load_bundle_variant_mode(
            bundle,
            self.config.relocate_ddr_base,
            selected_variant,
            variant_mode_override,
        )?;
        prog.in_act_bits = in_act_bits;
        prog.out_act_bits = out_act_bits;
        let (standalone_planar_in, standalone_planar_out) = if requested_rows.is_none() {
            mxq.mma
                .first()
                .and_then(|m| m.decode_json().ok())
                .and_then(|j| j.get("provenance").cloned())
                .map_or((false, false), |p| {
                    let m_rows = p.get("batched_m").and_then(|v| v.as_u64()).unwrap_or(0);
                    let in_layout = p.get("act_layout").and_then(|v| v.as_str()).unwrap_or("");
                    let out_layout = p.get("out_layout").and_then(|v| v.as_str());
                    let planar_in = m_rows > 1 && !in_layout.is_empty() && in_layout != "RowMajor";
                    // Standalone batched GEMM always stores outputs per OC tile when M > 1,
                    // regardless of input layout (`RowMajor` or `PlanarTileMajor`).
                    let planar_out = m_rows > 1 && out_layout != Some("RowMajor");
                    (planar_in, planar_out)
                })
        } else {
            (false, false)
        };
        if let Some(rows) = requested_rows
            && rows > 1
        {
            prog.batched_planar_io = true;
            prog.batched_planar_out = true;
            for (desc, _) in &mut prog.inputs {
                desc.logical_shape[0] = rows as u32;
                desc.padded_shape[0] = rows as u32;
                desc.copy_map = None;
            }
            for (desc, _) in &mut prog.outputs {
                desc.logical_shape[0] = rows as u32;
                desc.padded_shape[0] = rows as u32;
                desc.copy_map = None;
            }
        } else {
            if standalone_planar_in {
                prog.batched_planar_io = true;
                for (desc, _) in &mut prog.inputs {
                    desc.copy_map = None;
                }
            }
            if standalone_planar_out {
                prog.batched_planar_out = true;
                for (desc, _) in &mut prog.outputs {
                    desc.copy_map = None;
                }
            }
        }
        Ok(prog)
    }

    /// Load a specific `.mxq` bundle at an explicit optional DDR base address.
    /// Activation widths default to 8 when loading a standalone bundle.
    ///
    /// Multiple subgraphs can be loaded simultaneously into distinct DDR regions/banks on the
    /// same `AriesVm` instance to simulate multi-subgraph LLM chains.
    pub fn load_bundle(
        &mut self,
        bundle: &Bundle,
        relocate_base: Option<u64>,
    ) -> Result<LoadedProgram, SimError> {
        self.load_bundle_variant(bundle, relocate_base, None)
    }

    fn load_bundle_variant(
        &mut self,
        bundle: &Bundle,
        relocate_base: Option<u64>,
        variant_filter: Option<u32>,
    ) -> Result<LoadedProgram, SimError> {
        self.load_bundle_variant_mode(bundle, relocate_base, variant_filter, None)
    }

    fn load_bundle_variant_mode(
        &mut self,
        bundle: &Bundle,
        relocate_base: Option<u64>,
        variant_filter: Option<u32>,
        exec_mode_override: Option<LatencyExecMode>,
    ) -> Result<LoadedProgram, SimError> {
        // Gather all blobs + optional patches from MXQv7 (@BIN + @RLC) or MXQv8 (@BIN + @INB)
        let (all_blobs, patches_by_blob) = collect_bundle_blobs_and_patches(bundle, variant_filter);

        // The VM runs MAC, VEC and SFU words without counting dependency credits, so it refuses a
        // start-up that would pair them wrongly on the card.
        for blob in all_blobs
            .iter()
            .filter(|b| b.kind == BlobKind::Instructions)
        {
            let words = mxcc_isa::decode_stream(&blob.data)
                .map_err(|e| SimError::Container(format!("instruction stream: {e}")))?;
            if mxcc_isa::silicon::is_controller(&words) {
                continue;
            }
            for (_, entry) in mxcc_isa::mac_pairing::entries(&words) {
                for issue in mxcc_isa::mac_pairing::check_startup(&words, entry) {
                    if let StartupIssue::Fault { word, message } = issue {
                        return Err(SimError::Container(format!(
                            "start-up from word {entry}, word {word}: {message}"
                        )));
                    }
                }
            }
        }

        let blob_mode = select_exec_mode(bundle, &all_blobs, self.config.mode)?;
        let target_nib: u32 = match blob_mode {
            LatencyExecMode::Single => 0x0,
            LatencyExecMode::Global4 => 0x3,
            LatencyExecMode::Global8 => 0x4,
        };
        let mode = exec_mode_override.unwrap_or(blob_mode);

        // Compute optional relocation shift across all DDR regions referenced by this bundle
        let ddr_delta: i128 = if let Some(new_base) = relocate_base {
            let min_ddr = find_min_ddr_addr(bundle, &all_blobs).unwrap_or(ARIES_DRAM_BASE_ADDR);
            (new_base as i128) - (min_ddr as i128)
        } else {
            0
        };
        let num_banks = self.ddr.num_banks();
        let remap_ddr = |addr: u64| -> Result<u64, SimError> {
            if addr < ARIES_DRAM_BASE_ADDR {
                return Ok(addr);
            }
            let shifted = (addr as i128) + ddr_delta;
            if shifted < (ARIES_DRAM_BASE_ADDR as i128) {
                return Err(SimError::DdrOutOfBounds {
                    addr,
                    len: 0,
                    banks: num_banks,
                });
            }
            Ok(shifted as u64)
        };

        // Collect all DDR data and instruction blobs matching this mode and place them in DDR
        let mut boot_loaded_c0_local = false;
        let mut boot_loaded_c0_global = false;
        let mut boot_loaded_c1_global = false;

        for (idx, blob) in all_blobs.iter().enumerate() {
            let loc = match pick_loc_for_mode(&blob.locs, target_nib) {
                Some(l) => l,
                None => continue,
            };

            let mut bytes = blob.data.clone();
            if let Some(patches) = patches_by_blob.get(&idx)
                && ddr_delta != 0
            {
                apply_relocations(&mut bytes, patches, |orig| {
                    if orig >= ARIES_DRAM_BASE_ADDR {
                        remap_ddr(orig).ok()
                    } else {
                        None
                    }
                })?;
            }

            match blob.kind {
                BlobKind::Weights | BlobKind::Params | BlobKind::Lut | BlobKind::Instructions => {
                    if loc.npu_addr >= ARIES_DRAM_BASE_ADDR {
                        let dst = remap_ddr(loc.npu_addr)?;
                        self.ddr.write_host(dst, &bytes)?;
                    }
                }
                BlobKind::Bootstrap => match (mode, loc.npu_addr) {
                    (LatencyExecMode::Single, ARIES_IMEM_C0_LOCAL0) => {
                        self.clusters[0].local_srams[0].load_imem("cl0_hc0", &bytes)?;
                        boot_loaded_c0_local = true;
                    }
                    (LatencyExecMode::Global4 | LatencyExecMode::Global8, ARIES_IMEM_C0_GLOBAL) => {
                        self.clusters[0]
                            .global_sram
                            .load_imem("cl0_global", &bytes)?;
                        boot_loaded_c0_global = true;
                    }
                    (LatencyExecMode::Global8, ARIES_IMEM_C1_GLOBAL) => {
                        self.clusters[1]
                            .global_sram
                            .load_imem("cl1_global", &bytes)?;
                        boot_loaded_c1_global = true;
                    }
                    _ => {}
                },
                BlobKind::Unknown(code) => {
                    return Err(SimError::Container(format!(
                        "unsupported @BIN blob kind 0x{code:04x}"
                    )));
                }
            }
        }

        match mode {
            LatencyExecMode::Single if !boot_loaded_c0_local => {
                return Err(SimError::Container(
                    "Single mode bundle missing 0xFF14 bootstrap at ARIES_IMEM_C0_LOCAL0"
                        .to_string(),
                ));
            }
            LatencyExecMode::Global4 if !boot_loaded_c0_global => {
                return Err(SimError::Container(
                    "Global4 mode bundle missing 0xFF14 bootstrap at ARIES_IMEM_C0_GLOBAL"
                        .to_string(),
                ));
            }
            LatencyExecMode::Global8 if !(boot_loaded_c0_global && boot_loaded_c1_global) => {
                return Err(SimError::Container(
                    "Global8 mode bundle missing 0xFF14 bootstrap(s) at C0/C1 GLOBAL IMEM"
                        .to_string(),
                ));
            }
            _ => {}
        }

        let mut inputs = Vec::with_capacity(bundle.inputs.len());
        for ipt in &bundle.inputs {
            let loc = pick_loc_for_mode(&ipt.locs, target_nib).ok_or_else(|| {
                SimError::Container(format!(
                    "input {:?} has no TargetLoc for mode {mode:?}",
                    ipt.name
                ))
            })?;
            inputs.push((ipt.clone(), remap_ddr(loc.npu_addr)?));
        }

        let mut outputs = Vec::with_capacity(bundle.outputs.len());
        for opt in &bundle.outputs {
            let loc = pick_loc_for_mode(&opt.locs, target_nib).ok_or_else(|| {
                SimError::Container(format!(
                    "output {:?} has no TargetLoc for mode {mode:?}",
                    opt.name
                ))
            })?;
            outputs.push((opt.clone(), remap_ddr(loc.npu_addr)?));
        }

        Ok(LoadedProgram {
            mode,
            inputs,
            outputs,
            in_act_bits: 8,
            out_act_bits: 8,
            batched_planar_io: false,
            batched_planar_out: false,
            has_booted_cold: false,
            selected_variant: variant_filter,
        })
    }

    /// Execute an already-loaded program with quantized input bytes (one slice per `@IPT` in order).
    ///
    /// A16 input slices must contain the full padded `PL_HL_S8S8` byte layout.
    ///
    /// The first invocation runs cold boot (`0xFF14` -> `0xFF40` cold path); subsequent calls on
    /// the same `LoadedProgram` run warm re-entry (`0xFF40` warm path directly from IMEM!).
    pub fn execute_loaded(
        &mut self,
        prog: &mut LoadedProgram,
        inputs_i8: &[&[i8]],
    ) -> Result<VmRunResult, SimError> {
        self.execute_with_sink(prog, inputs_i8, None)
    }

    pub(crate) fn execute_with_sink(
        &mut self,
        prog: &mut LoadedProgram,
        inputs_i8: &[&[i8]],
        sink: Option<&mut Sink>,
    ) -> Result<VmRunResult, SimError> {
        if inputs_i8.len() != prog.inputs.len() {
            return Err(SimError::Io(format!(
                "expected {} input tensor(s), got {}",
                prog.inputs.len(),
                inputs_i8.len()
            )));
        }

        let is_a16_planar = prog.in_act_bits == 16;
        let is_o16_planar = prog.out_act_bits == 16;
        let is_batched_planar = prog.batched_planar_io;
        let is_batched_planar_out = prog.batched_planar_io || prog.batched_planar_out;
        let output_lengths = prog
            .outputs
            .iter()
            .map(|(desc, _)| {
                let logical_len = checked_tensor_len(desc.logical_shape, "output logical shape")?;
                let padded_len = checked_tensor_len(desc.padded_shape, "output padded shape")?;
                if is_o16_planar {
                    let expected_padded =
                        checked_s8s8_shape_len(desc.logical_shape, "O16 output")?;
                    if padded_len != expected_padded {
                        return Err(SimError::Io(format!(
                            "O16 output {:?} requires logical shape [M, 1, N] and {expected_padded} padded bytes, got {:?} and {padded_len} bytes",
                            desc.name, desc.logical_shape
                        )));
                    }
                }
                Ok((logical_len, padded_len))
            })
            .collect::<Result<Vec<_>, SimError>>()?;

        // 1. Write packed planar (A16 or batched M>1) or scatter logical INT8 inputs into DDR
        for ((desc, addr), raw_i8) in prog.inputs.iter().zip(inputs_i8.iter()) {
            let logical_len = checked_tensor_len(desc.logical_shape, "input logical shape")?;
            let padded_len = checked_tensor_len(desc.padded_shape, "input padded shape")?;
            if is_a16_planar {
                let expected_padded = checked_s8s8_shape_len(desc.logical_shape, "A16 input")?;
                if padded_len != expected_padded {
                    return Err(SimError::Io(format!(
                        "A16 input {:?} requires logical shape [M, 1, K] and {expected_padded} padded bytes, got {:?} and {padded_len} bytes",
                        desc.name, desc.logical_shape
                    )));
                }
                if raw_i8.len() != padded_len {
                    return Err(SimError::Io(format!(
                        "A16 input {:?} requires {padded_len} packed PL_HL_S8S8 bytes, got {}",
                        desc.name,
                        raw_i8.len()
                    )));
                }
                let raw_u8: Vec<u8> = raw_i8.iter().map(|&v| v as u8).collect();
                self.ddr.write_host(*addr, &raw_u8)?;
                continue;
            }
            if is_batched_planar {
                if raw_i8.len() != padded_len {
                    return Err(SimError::Io(format!(
                        "batched planar input {:?} requires {padded_len} padded bytes for shape {:?}, got {}",
                        desc.name,
                        desc.padded_shape,
                        raw_i8.len()
                    )));
                }
                let raw_u8: Vec<u8> = raw_i8.iter().map(|&v| v as u8).collect();
                self.ddr.write_host(*addr, &raw_u8)?;
                continue;
            }
            if raw_i8.len() != logical_len && raw_i8.len() != padded_len {
                return Err(SimError::Io(format!(
                    "input {:?} length {} does not match logical ({logical_len}) or padded ({padded_len}) shape {:?}",
                    desc.name,
                    raw_i8.len(),
                    desc.logical_shape
                )));
            }
            let raw_u8: Vec<u8> = raw_i8.iter().map(|&v| v as u8).collect();
            // Zero padded region first so trailing padding channels are deterministic zeros
            if padded_len > 0 {
                self.ddr.write_host(*addr, &vec![0u8; padded_len])?;
            }
            if raw_u8.len() == logical_len
                && let Some(map) = &desc.copy_map
            {
                for ((&src_off, &dst_off), &len) in map
                    .src_offsets
                    .iter()
                    .zip(&map.dst_offsets)
                    .zip(&map.lengths)
                {
                    let s = src_off as usize;
                    let l = len as usize;
                    let end = s
                        .checked_add(l)
                        .ok_or_else(|| SimError::Io("input copy_map slice overflow".to_string()))?;
                    if end > raw_u8.len() {
                        return Err(SimError::Io(format!(
                            "input {:?} copy_map range [{s}..{end}) exceeds input len {}",
                            desc.name,
                            raw_u8.len()
                        )));
                    }
                    let dst_addr = addr.checked_add(u64::from(dst_off)).ok_or_else(|| {
                        SimError::Io("input copy_map DDR address overflow".to_string())
                    })?;
                    self.ddr.write_host(dst_addr, &raw_u8[s..end])?;
                }
            } else {
                self.ddr.write_host(*addr, &raw_u8)?;
            }
        }

        // 2. Zero output DDR buffers before run so stale outputs cannot mask bugs
        for ((_, addr), &(_, padded_len)) in prog.outputs.iter().zip(&output_lengths) {
            if padded_len > 0 {
                self.ddr.write_host(*addr, &vec![0u8; padded_len])?;
            }
        }

        // 3. Reset core execution state (preserving IMEM / SRAM across cold -> warm)
        let cold_start = !prog.has_booted_cold;
        self.ddr.reset_stats();
        self.clusters[0].reset_for_run();
        self.clusters[1].reset_for_run();
        self.inter_cluster_start_sig = [false; 2];
        self.inter_cluster_done_sig = [false; 2];
        self.inter_cluster_start_us = [0.0; 2];
        self.inter_cluster_done_us = [0.0; 2];

        match prog.mode {
            LatencyExecMode::Single => {
                self.clusters[0].local_cores[0].state = CoreRunState::Running;
            }
            LatencyExecMode::Global4 => {
                self.clusters[0].global_core.state = CoreRunState::Running;
            }
            LatencyExecMode::Global8 => {
                self.clusters[0].global_core.state = CoreRunState::Running;
                self.clusters[1].global_core.state = CoreRunState::Running;
            }
        }

        // 4. Cooperative multi-cluster / multi-core execution loop
        let mut trace_events = Vec::new();
        self.run_scheduler(prog.mode, &mut trace_events, sink)?;
        prog.has_booted_cold = true;

        // 5. Gather @OPT outputs from DDR
        let mut outputs = Vec::with_capacity(prog.outputs.len());
        for ((desc, addr), (logical_len, padded_len)) in prog.outputs.iter().zip(output_lengths) {
            let raw_planar_out = is_o16_planar || is_batched_planar_out;
            let host_len = if raw_planar_out {
                padded_len
            } else {
                logical_len
            };
            let mut host_buf = vec![0u8; host_len];
            if raw_planar_out {
                self.ddr.read_host(*addr, &mut host_buf)?;
            } else if let Some(map) = &desc.copy_map {
                let mut ddr_buf = vec![0u8; padded_len.max(logical_len)];
                self.ddr.read_host(*addr, &mut ddr_buf)?;
                for ((&src_off, &dst_off), &len) in map
                    .src_offsets
                    .iter()
                    .zip(&map.dst_offsets)
                    .zip(&map.lengths)
                {
                    let s = src_off as usize;
                    let d = dst_off as usize;
                    let l = len as usize;
                    let src_end = s.checked_add(l).ok_or_else(|| {
                        SimError::Io("output copy_map source range overflow".to_string())
                    })?;
                    let dst_end = d.checked_add(l).ok_or_else(|| {
                        SimError::Io("output copy_map destination range overflow".to_string())
                    })?;
                    if src_end <= ddr_buf.len() && dst_end <= host_buf.len() {
                        host_buf[d..dst_end].copy_from_slice(&ddr_buf[s..src_end]);
                    }
                }
            } else {
                self.ddr.read_host(*addr, &mut host_buf)?;
            }
            let data_i8: Vec<i8> = host_buf.into_iter().map(|b| b as i8).collect();
            outputs.push(VmOutputTensor {
                name: desc.name.clone(),
                logical_shape: desc.logical_shape,
                padded_shape: desc.padded_shape,
                scales: desc.scales.clone(),
                out_act_bits: prog.out_act_bits,
                data_i8,
            });
        }

        // 6. Collect active core timelines and compute calibrated approximate latency estimate
        let mut timelines = Vec::new();
        match prog.mode {
            LatencyExecMode::Single => {
                timelines.push(self.clusters[0].local_cores[0].timeline.clone());
            }
            LatencyExecMode::Global4 => {
                timelines.push(self.clusters[0].global_core.timeline.clone());
                for c in 0..4 {
                    if (self.clusters[0].barrier.local_kicked_mask & (1 << c)) != 0 {
                        timelines.push(self.clusters[0].local_cores[c].timeline.clone());
                    }
                }
            }
            LatencyExecMode::Global8 => {
                for cluster in &self.clusters {
                    timelines.push(cluster.global_core.timeline.clone());
                    for (c, lc) in cluster.local_cores.iter().enumerate() {
                        if (cluster.barrier.local_kicked_mask & (1 << c)) != 0 {
                            timelines.push(lc.timeline.clone());
                        }
                    }
                }
            }
        }
        let latency = finalize_latency_estimate(
            &self.config.latency_calibration,
            prog.mode,
            cold_start,
            &timelines,
        );

        Ok(VmRunResult {
            mode: prog.mode,
            outputs,
            latency,
            timelines,
            trace_events,
            ddr_allocated_pages: self.ddr.allocated_pages(),
            ddr_resident_bytes: self.ddr.resident_bytes(),
            extrapolated_e8: self
                .clusters
                .iter()
                .flat_map(|c| &c.local_cores)
                .any(|core| core.extrapolated_e8),
        })
    }

    /// Convenience one-shot execution: load `.mxq` into this VM and run with quantized input bytes.
    pub fn run_mxq_i8(
        &mut self,
        mxq: &MxqFile,
        inputs_i8: &[&[i8]],
    ) -> Result<VmRunResult, SimError> {
        let mut prog = self.load_mxq(mxq)?;
        self.execute_loaded(&mut prog, inputs_i8)
    }

    /// Run all active cores cooperatively until all halted or a barrier deadlock is detected.
    fn run_scheduler(
        &mut self,
        mode: LatencyExecMode,
        trace_events: &mut Vec<TraceEvent>,
        mut sink: Option<&mut Sink>,
    ) -> Result<(), SimError> {
        let ddr_bw_scale = match mode {
            LatencyExecMode::Single => 1.0,
            LatencyExecMode::Global4 => 0.35,
            LatencyExecMode::Global8 => 0.19,
        };
        self.replay_mode = match mode {
            LatencyExecMode::Single => rule5::ReplayMode::Single,
            LatencyExecMode::Global4 => rule5::ReplayMode::Global4,
            LatencyExecMode::Global8 => rule5::ReplayMode::Global8,
        };
        let cal = self.config.latency_calibration.clone();
        let record_trace = self.config.record_trace;
        let max_steps = self.config.max_steps_per_core;

        loop {
            self.unblock_ready_barriers(&cal);

            let mut any_running = false;
            let mut any_blocked = false;
            let mut progressed = false;

            // Step global cores first, then local cores, in deterministic order
            for cl in 0..2 {
                match self.clusters[cl].global_core.state {
                    CoreRunState::Running => {
                        any_running = true;
                        // Run a short quantum (up to 64 instructions or until yield/barrier/halt)
                        for _ in 0..64 {
                            if self.clusters[cl].global_core.state != CoreRunState::Running {
                                break;
                            }
                            self.step_global_core(
                                cl,
                                &cal,
                                ddr_bw_scale,
                                max_steps,
                                StepSinks {
                                    legacy: record_trace.then_some(&mut *trace_events),
                                    native: sink.as_deref_mut(),
                                },
                            )?;
                            progressed = true;
                        }
                    }
                    CoreRunState::BlockedOnBarrier(_) => {
                        any_blocked = true;
                    }
                    CoreRunState::Idle | CoreRunState::Halted => {}
                }

                for lc in 0..4 {
                    match self.clusters[cl].local_cores[lc].state {
                        CoreRunState::Running => {
                            any_running = true;
                            for _ in 0..256 {
                                if self.clusters[cl].local_cores[lc].state != CoreRunState::Running
                                {
                                    break;
                                }
                                self.step_local_core(
                                    cl,
                                    lc,
                                    &cal,
                                    ddr_bw_scale,
                                    max_steps,
                                    StepSinks {
                                        legacy: record_trace.then_some(&mut *trace_events),
                                        native: sink.as_deref_mut(),
                                    },
                                )?;
                                progressed = true;
                            }
                        }
                        CoreRunState::BlockedOnBarrier(_) => {
                            any_blocked = true;
                        }
                        CoreRunState::Idle | CoreRunState::Halted => {}
                    }
                }
            }

            if !any_running && !any_blocked {
                break;
            }
            if !progressed {
                // Re-check barriers once before declaring deadlock
                if !self.unblock_ready_barriers(&cal) {
                    let mut blocked_desc = Vec::new();
                    for cluster in &self.clusters {
                        if let CoreRunState::BlockedOnBarrier(w) = cluster.global_core.state {
                            blocked_desc.push(format!(
                                "{}(pc=0x{:x}, {w:?})",
                                cluster.global_core.name, cluster.global_core.pc
                            ));
                        }
                        for lc in &cluster.local_cores {
                            if let CoreRunState::BlockedOnBarrier(w) = lc.state {
                                blocked_desc.push(format!("{}(pc=0x{:x}, {w:?})", lc.name, lc.pc));
                            }
                        }
                    }
                    return Err(SimError::Deadlock {
                        detail: format!(
                            "all active cores blocked on 0x70 barriers: {}",
                            blocked_desc.join(", ")
                        ),
                    });
                }
            }
        }

        Ok(())
    }

    fn unblock_ready_barriers(&mut self, cal: &LatencyCalibration) -> bool {
        let mut unblocked = false;
        for cl in 0..2 {
            let kicked_count = self.clusters[cl].barrier.local_kicked_mask.count_ones() as u8;
            if let CoreRunState::BlockedOnBarrier(wait) = self.clusters[cl].global_core.state {
                match wait {
                    BarrierWait::GlobalWaitLocalsStart => {
                        if kicked_count > 0
                            && self.clusters[cl].barrier.local_start_arrived >= kicked_count
                        {
                            let peer_us = self.clusters[cl].barrier.start_barrier_max_us;
                            self.clusters[cl]
                                .global_core
                                .timeline
                                .record_barrier(cal, false, peer_us);
                            self.clusters[cl].global_core.state = CoreRunState::Running;
                            unblocked = true;
                        }
                    }
                    BarrierWait::GlobalWaitPeerStart { peer_cluster } => {
                        if self.inter_cluster_start_sig[peer_cluster] {
                            let peer_us = self.inter_cluster_start_us[peer_cluster];
                            self.clusters[cl]
                                .global_core
                                .timeline
                                .record_barrier(cal, true, peer_us);
                            self.clusters[cl].global_core.state = CoreRunState::Running;
                            unblocked = true;
                        }
                    }
                    BarrierWait::GlobalWaitLocalsDone { signal_peer_after } => {
                        if kicked_count > 0
                            && self.clusters[cl].barrier.local_done_arrived >= kicked_count
                        {
                            let peer_us = self.clusters[cl].barrier.done_barrier_max_us;
                            self.clusters[cl]
                                .global_core
                                .timeline
                                .record_barrier(cal, false, peer_us);
                            if signal_peer_after {
                                self.inter_cluster_done_sig[cl] = true;
                                self.inter_cluster_done_us[cl] =
                                    self.clusters[cl].global_core.timeline.max_clock_us();
                            }
                            self.clusters[cl].global_core.state = CoreRunState::Running;
                            unblocked = true;
                        }
                    }
                    BarrierWait::GlobalWaitPeerDone { peer_cluster } => {
                        if self.inter_cluster_done_sig[peer_cluster] {
                            let peer_us = self.inter_cluster_done_us[peer_cluster];
                            self.clusters[cl]
                                .global_core
                                .timeline
                                .record_barrier(cal, true, peer_us);
                            self.clusters[cl].global_core.state = CoreRunState::Running;
                            unblocked = true;
                        }
                    }
                    BarrierWait::LocalWaitGlobalStart => {}
                }
            }

            if self.clusters[cl].barrier.global_start_released {
                let g_us = self.clusters[cl].global_core.timeline.max_clock_us();
                for lc in &mut self.clusters[cl].local_cores {
                    if lc.state == CoreRunState::BlockedOnBarrier(BarrierWait::LocalWaitGlobalStart)
                    {
                        lc.timeline.record_barrier(cal, false, g_us);
                        lc.state = CoreRunState::Running;
                        unblocked = true;
                    }
                }
            }
        }
        unblocked
    }

    fn step_global_core(
        &mut self,
        cl: usize,
        cal: &LatencyCalibration,
        ddr_bw_scale: f64,
        max_steps: u64,
        StepSinks {
            legacy: trace,
            native: sink,
        }: StepSinks<'_>,
    ) -> Result<(), SimError> {
        let pc = self.clusters[cl].global_core.pc;
        let core_name = self.clusters[cl].global_core.name.clone();
        self.clusters[cl].global_core.steps += 1;
        if self.clusters[cl].global_core.steps > max_steps {
            return Err(SimError::StepLimitExceeded {
                core: core_name,
                pc,
                limit: max_steps,
            });
        }

        let raw = self.clusters[cl]
            .global_sram
            .fetch_imem_word(&core_name, pc)?;
        let lo = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let hi = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if hi == 0 && lo == 0 {
            return Err(SimError::ZeroPadExecuted {
                core: core_name,
                pc,
            });
        }
        let op = (hi >> 24) as u8;
        let native = sink
            .as_ref()
            .map(|sink| {
                let cluster = &self.clusters[cl];
                let generation = cluster.global_sram.native_imem_generation(&core_name, pc)?;
                sink.begin(
                    CoreId {
                        cluster: cl as u8,
                        core: 4,
                    },
                    pc,
                    [lo, hi],
                    &cluster.global_core.regs,
                    generation,
                )
            })
            .transpose()?;

        match op {
            0x00 | 0x02 | 0x04..=0x06 | 0x08 => {
                if op == 0x08 {
                    let regs = self.clusters[cl].global_core.regs;
                    sram_region_guard(&core_name, pc, hi, lo, &regs)?;
                }
                self.clusters[cl].global_core.timeline.record_scalar(cal);
                self.clusters[cl].global_core.pc = pc + 8;
            }
            0x77 => {
                if (hi & 0x00ff_ffc0) != 0 {
                    return Err(SimError::UnsupportedSubOp {
                        core: core_name,
                        pc,
                        unit: "CTRL_77",
                        detail: format!("non-zero reserved bits in hi=0x{hi:08x}"),
                        raw_hi: hi,
                        raw_lo: lo,
                    });
                }
                self.clusters[cl].global_core.timeline.record_scalar(cal);
                self.clusters[cl].global_core.pc = pc + 8;
            }
            0x0c => {
                let regs = self.clusters[cl].global_core.regs;
                match decode_checked_dma(&core_name, pc, hi, lo, &regs, true)? {
                    DmaDecoded::Sync { unit } => {
                        if unit == 0 {
                            loop_guard(
                                &self.clusters[cl].global_sram,
                                &core_name,
                                pc,
                                hi,
                                lo,
                                "DMA",
                                "u0 DMA_SYNC",
                                |m, n, p| m.fetch_imem_word(n, p),
                            )?;
                        }
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                    }
                    DmaDecoded::GlobalSyncHelper => {
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                    }
                    DmaDecoded::GlobalDoorbell => {
                        self.clusters[cl].global_core.doorbell_rung = true;
                        self.clusters[cl].global_core.timeline.record_fence();
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                    }
                    DmaDecoded::LocalCoreKickMmio {
                        core_idx,
                        pulse_value,
                    } => {
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                        if pulse_value == 1 {
                            self.clusters[cl].barrier.local_kicked_mask |= 1 << core_idx;
                            let start_us = self.clusters[cl].global_core.timeline.max_clock_us();
                            let lc = &mut self.clusters[cl].local_cores[core_idx];
                            lc.reset_for_run();
                            lc.timeline.scalar_us = start_us;
                            lc.state = CoreRunState::Running;
                        }
                    }
                    DmaDecoded::Transfer2d {
                        unit,
                        src_reg,
                        src_stride_reg,
                        chunk_len_reg,
                        num_lines_reg,
                        dst_reg,
                        dst_stride_reg,
                        bank_src,
                        bank_dst,
                    } => {
                        let local_names: [String; 4] =
                            std::array::from_fn(|c| self.clusters[cl].local_cores[c].name.clone());
                        let cluster = &mut self.clusters[cl];
                        let m = execute_global_dma_2d(
                            &core_name,
                            unit,
                            &regs,
                            src_reg,
                            src_stride_reg,
                            chunk_len_reg,
                            num_lines_reg,
                            dst_reg,
                            dst_stride_reg,
                            bank_src,
                            bank_dst,
                            &mut self.ddr,
                            &mut cluster.global_sram,
                            &mut cluster.local_srams,
                            &local_names,
                        )?;
                        cluster.global_core.timeline.record_dma(
                            cal,
                            m.unit,
                            m.total_bytes,
                            m.bank_src,
                            m.bank_dst,
                            ddr_bw_scale,
                            trace,
                        );
                    }
                    DmaDecoded::LocalDoorbell { .. } => {
                        return Err(SimError::UnsupportedSubOp {
                            core: core_name,
                            pc,
                            unit: "DMA",
                            detail: "local doorbell issued on global core".to_string(),
                            raw_hi: hi,
                            raw_lo: lo,
                        });
                    }
                }
                self.clusters[cl].global_core.pc = pc + 8;
            }
            0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d => {
                execute_scalar_op(
                    &core_name,
                    pc,
                    op,
                    hi,
                    lo,
                    &mut self.clusters[cl].global_core.regs,
                )?;
                self.clusters[cl].global_core.timeline.record_scalar(cal);
                self.clusters[cl].global_core.pc = pc + 8;
            }
            0x68 | 0x6a | 0x6b => {
                let next_pc = execute_branch_op(
                    &core_name,
                    pc,
                    op,
                    hi,
                    lo,
                    &self.clusters[cl].global_core.regs,
                )?;
                self.clusters[cl].global_core.timeline.record_scalar(cal);
                self.clusters[cl].global_core.pc = next_pc;
            }
            0x6c => {
                fence_loop_guard(
                    &self.clusters[cl].global_sram,
                    &core_name,
                    pc,
                    hi,
                    lo,
                    |m, n, p| m.fetch_imem_word(n, p),
                )?;
                self.clusters[cl].global_core.timeline.record_fence();
                self.clusters[cl].global_core.timeline.record_scalar(cal);
                self.clusters[cl].global_core.pc = pc + 8;
            }
            0x70 => {
                let Control {
                    sub,
                    signal: sig,
                    wait,
                } = Control::decode(hi, lo);
                self.clusters[cl].global_core.pc = pc + 8;
                let peer = 1 - cl;

                match (sub, sig, wait) {
                    // Initial global sync token (`sub=2, sig=0x0021, wait=0x0000`)
                    (2, 0x0021, 0x0000) => {
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                    }
                    // Start barrier: wait for cluster's 4 local cores (`wait=0x03c8`)
                    (0, 0x0010, 0x03c8) => {
                        self.clusters[cl].global_core.state =
                            CoreRunState::BlockedOnBarrier(BarrierWait::GlobalWaitLocalsStart);
                    }
                    // Global8 inter-cluster start wait (`sig=0x0010, wait=0x0410`)
                    (0, 0x0010, 0x0410) => {
                        self.clusters[cl].global_core.state =
                            CoreRunState::BlockedOnBarrier(BarrierWait::GlobalWaitPeerStart {
                                peer_cluster: peer,
                            });
                    }
                    // Global8 inter-cluster start signal (`sig=0x0410, wait=0x0010`)
                    (0, 0x0410, 0x0010) => {
                        self.inter_cluster_start_sig[cl] = true;
                        self.inter_cluster_start_us[cl] =
                            self.clusters[cl].global_core.timeline.max_clock_us();
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                    }
                    // Release cluster's 4 local cores (`sig=0x0011, wait=0x0010`)
                    (0, 0x0011, 0x0010) => {
                        self.clusters[cl].barrier.global_start_released = true;
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                    }
                    // Completion barrier arm (`sig=0x03d0, wait=0x0011`)
                    (0, 0x03d0, 0x0011) => {
                        self.clusters[cl].global_core.timeline.record_scalar(cal);
                    }
                    // Global4 completion wait (`sig=0x0011, wait=0x03d0`)
                    (0, 0x0011, 0x03d0) => {
                        self.clusters[cl].global_core.state =
                            CoreRunState::BlockedOnBarrier(BarrierWait::GlobalWaitLocalsDone {
                                signal_peer_after: false,
                            });
                    }
                    // Global8 symmetric completion: wait for own 4 locals, then signal peer (`sig=0x0410, wait=0x03d0`)
                    (0, 0x0410, 0x03d0) => {
                        self.clusters[cl].global_core.state =
                            CoreRunState::BlockedOnBarrier(BarrierWait::GlobalWaitLocalsDone {
                                signal_peer_after: true,
                            });
                    }
                    // Global8 symmetric completion peer wait (`sig=0x0011, wait=0x0410`)
                    (0, 0x0011, 0x0410) => {
                        self.clusters[cl].global_core.state =
                            CoreRunState::BlockedOnBarrier(BarrierWait::GlobalWaitPeerDone {
                                peer_cluster: peer,
                            });
                    }
                    _ => {
                        return Err(SimError::UnsupportedSubOp {
                            core: core_name,
                            pc,
                            unit: "GLOBAL_70",
                            detail: format!(
                                "unrecognized global 0x70 barrier sub=0x{sub:x} sig=0x{sig:04x} wait=0x{wait:04x}"
                            ),
                            raw_hi: hi,
                            raw_lo: lo,
                        });
                    }
                }
            }
            0x7c => {
                self.clusters[cl].global_core.timeline.record_fence();
                self.clusters[cl].global_core.state = CoreRunState::Halted;
            }
            _ => {
                return Err(SimError::UnknownOpcode {
                    core: core_name,
                    pc,
                    opcode: op,
                    raw_words: [lo, hi],
                });
            }
        }
        let core = &mut self.clusters[cl].global_core;
        enforce_hardwired_regs(&mut core.regs);
        if let (Some(sink), Some(step)) = (sink, native) {
            sink.finish(step, &core.regs, core.pc);
        }
        Ok(())
    }

    fn step_local_core(
        &mut self,
        cl: usize,
        lc: usize,
        cal: &LatencyCalibration,
        ddr_bw_scale: f64,
        max_steps: u64,
        StepSinks {
            legacy: trace,
            native: sink,
        }: StepSinks<'_>,
    ) -> Result<(), SimError> {
        let pc = self.clusters[cl].local_cores[lc].pc;
        let core_name = self.clusters[cl].local_cores[lc].name.clone();
        self.clusters[cl].local_cores[lc].steps += 1;
        if self.clusters[cl].local_cores[lc].steps > max_steps {
            return Err(SimError::StepLimitExceeded {
                core: core_name,
                pc,
                limit: max_steps,
            });
        }

        let raw = self.clusters[cl].local_srams[lc].fetch_imem_word(&core_name, pc)?;
        let word = Instruction::from_le_bytes(raw);
        let Instruction { hi, lo } = word;
        if hi == 0 && lo == 0 {
            return Err(SimError::ZeroPadExecuted {
                core: core_name,
                pc,
            });
        }
        let op = (hi >> 24) as u8;
        if self.enforce_mac_precedent {
            let cluster = &mut self.clusters[cl];
            let core = &mut cluster.local_cores[lc];
            core.rule5.check_region(&core_name, pc, word, &core.regs)?;
            core.rule5.observe(
                rule5::Site {
                    modes: &[self.replay_mode],
                    core: &core_name,
                    pc,
                },
                word,
                &core.regs,
                || {
                    core.rule5_contexts
                        .at(&cluster.local_srams[lc], &core_name, pc)
                },
                None,
            )?;
        }
        let mut native = sink
            .as_ref()
            .map(|sink| {
                let cluster = &self.clusters[cl];
                let generation = cluster.local_srams[lc].native_imem_generation(&core_name, pc)?;
                sink.begin(
                    CoreId {
                        cluster: cl as u8,
                        core: lc as u8,
                    },
                    pc,
                    [lo, hi],
                    &cluster.local_cores[lc].regs,
                    generation,
                )
            })
            .transpose()?;

        match op {
            // Immediate / dynamic scoreboard descriptors, SRAM_08 region tracker
            0x00 | 0x02 | 0x04..=0x06 | 0x08 => {
                if op == 0x08 {
                    let regs = self.clusters[cl].local_cores[lc].regs;
                    sram_region_guard(&core_name, pc, hi, lo, &regs)?;
                }
                self.clusters[cl].local_cores[lc]
                    .timeline
                    .record_scalar(cal);
                self.clusters[cl].local_cores[lc].pc = pc + 8;
            }
            // Scalar control register op CTRL_77 (`hi = 0x7700_0000 | (reg & 0x3f)`, `lo = mode`)
            0x77 => {
                if (hi & 0x00ff_ffc0) != 0 {
                    return Err(SimError::UnsupportedSubOp {
                        core: core_name,
                        pc,
                        unit: "CTRL_77",
                        detail: format!("non-zero reserved bits in hi=0x{hi:08x}"),
                        raw_hi: hi,
                        raw_lo: lo,
                    });
                }
                self.clusters[cl].local_cores[lc]
                    .timeline
                    .record_scalar(cal);
                self.clusters[cl].local_cores[lc].pc = pc + 8;
            }
            // DMA engine: 2D transfer, sync, or local completion doorbell
            0x0c => {
                let regs = self.clusters[cl].local_cores[lc].regs;
                match decode_checked_dma(&core_name, pc, hi, lo, &regs, false)? {
                    DmaDecoded::Sync { unit } => {
                        if unit == 0 {
                            loop_guard(
                                &self.clusters[cl].local_srams[lc],
                                &core_name,
                                pc,
                                hi,
                                lo,
                                "DMA",
                                "u0 DMA_SYNC",
                                |m, n, p| m.fetch_imem_word(n, p),
                            )?;
                        }
                        self.clusters[cl].local_cores[lc]
                            .timeline
                            .record_scalar(cal);
                    }
                    DmaDecoded::LocalDoorbell { .. } => {
                        self.clusters[cl].local_cores[lc].doorbell_rung = true;
                        self.clusters[cl].local_cores[lc].timeline.record_fence();
                        self.clusters[cl].local_cores[lc]
                            .timeline
                            .record_scalar(cal);
                    }
                    DmaDecoded::Transfer2d {
                        unit,
                        src_reg,
                        src_stride_reg,
                        chunk_len_reg,
                        num_lines_reg,
                        dst_reg,
                        dst_stride_reg,
                        bank_src,
                        bank_dst,
                    } => {
                        let m = execute_local_dma_2d(
                            &core_name,
                            unit,
                            &regs,
                            src_reg,
                            src_stride_reg,
                            chunk_len_reg,
                            num_lines_reg,
                            dst_reg,
                            dst_stride_reg,
                            bank_src,
                            bank_dst,
                            &mut self.ddr,
                            &mut self.clusters[cl].local_srams[lc],
                        )?;
                        self.clusters[cl].local_cores[lc].timeline.record_dma(
                            cal,
                            m.unit,
                            m.total_bytes,
                            m.bank_src,
                            m.bank_dst,
                            ddr_bw_scale,
                            trace,
                        );
                    }
                    DmaDecoded::GlobalDoorbell
                    | DmaDecoded::GlobalSyncHelper
                    | DmaDecoded::LocalCoreKickMmio { .. } => {
                        return Err(SimError::UnsupportedSubOp {
                            core: core_name,
                            pc,
                            unit: "DMA",
                            detail: "global-core DMA control word issued on local core".to_string(),
                            raw_hi: hi,
                            raw_lo: lo,
                        });
                    }
                }
                self.clusters[cl].local_cores[lc].pc = pc + 8;
            }
            // MAC engine (0x10..=0x13)
            0x10..=0x13 => {
                let cluster = &mut self.clusters[cl];
                let core = &mut cluster.local_cores[lc];
                let mut sram = ComputeMemory {
                    sram: &mut cluster.local_srams[lc],
                    trace: native.as_mut(),
                };
                execute_mac_exec(core, &mut sram, pc, hi, lo, cal, trace)?;
                core.pc = pc + 8;
            }
            // Vector / Spatial engine (0x14..=0x17)
            0x14..=0x17 => {
                let cluster = &mut self.clusters[cl];
                let core = &mut cluster.local_cores[lc];
                let mut sram = ComputeMemory {
                    sram: &mut cluster.local_srams[lc],
                    trace: native.as_mut(),
                };
                execute_vec_exec(core, &mut sram, pc, hi, lo, cal, trace)?;
                core.pc = pc + 8;
            }
            // Special Function Unit (0x18..=0x1b)
            0x18..=0x1b => {
                let cluster = &mut self.clusters[cl];
                let core = &mut cluster.local_cores[lc];
                let mut sram = ComputeMemory {
                    sram: &mut cluster.local_srams[lc],
                    trace: native.as_mut(),
                };
                execute_sfu_exec(
                    core,
                    &mut sram,
                    pc,
                    word,
                    cal,
                    trace,
                    self.config.allow_experimental_e8,
                )?;
                core.pc = pc + 8;
            }
            // Scalar moves & ALU
            0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d => {
                execute_scalar_op(
                    &core_name,
                    pc,
                    op,
                    hi,
                    lo,
                    &mut self.clusters[cl].local_cores[lc].regs,
                )?;
                self.clusters[cl].local_cores[lc]
                    .timeline
                    .record_scalar(cal);
                self.clusters[cl].local_cores[lc].pc = pc + 8;
            }
            // Branches & NOP_STALL
            0x68 | 0x6a | 0x6b => {
                let next_pc = execute_branch_op(
                    &core_name,
                    pc,
                    op,
                    hi,
                    lo,
                    &self.clusters[cl].local_cores[lc].regs,
                )?;
                self.clusters[cl].local_cores[lc]
                    .timeline
                    .record_scalar(cal);
                self.clusters[cl].local_cores[lc].pc = next_pc;
            }
            // Pipeline fence
            0x6c => {
                fence_loop_guard(
                    &self.clusters[cl].local_srams[lc],
                    &core_name,
                    pc,
                    hi,
                    lo,
                    |m, n, p| m.fetch_imem_word(n, p),
                )?;
                self.clusters[cl].local_cores[lc].timeline.record_fence();
                self.clusters[cl].local_cores[lc]
                    .timeline
                    .record_scalar(cal);
                self.clusters[cl].local_cores[lc].pc = pc + 8;
            }
            // Cluster barrier on local core (Global4 / Global8)
            0x70 => {
                let Control {
                    sub,
                    signal: sig,
                    wait,
                } = Control::decode(hi, lo);
                self.clusters[cl].local_cores[lc].pc = pc + 8;

                match (sub, sig, wait) {
                    // Local start barrier arrive
                    (0, 0x1800, 0x0000) => {
                        let t = self.clusters[cl].local_cores[lc].timeline.max_clock_us();
                        self.clusters[cl].barrier.start_barrier_max_us =
                            self.clusters[cl].barrier.start_barrier_max_us.max(t);
                        self.clusters[cl].barrier.local_start_arrived += 1;
                        self.clusters[cl].local_cores[lc]
                            .timeline
                            .record_scalar(cal);
                    }
                    // Local start barrier wait for Global Core release
                    (0, 0x0820, 0x1800) => {
                        self.clusters[cl].local_cores[lc].state =
                            CoreRunState::BlockedOnBarrier(BarrierWait::LocalWaitGlobalStart);
                    }
                    // Local completion barrier arrive
                    (0, 0x1840, 0x0840) => {
                        self.clusters[cl].local_cores[lc].timeline.record_fence();
                        let t = self.clusters[cl].local_cores[lc].timeline.max_clock_us();
                        self.clusters[cl].barrier.done_barrier_max_us =
                            self.clusters[cl].barrier.done_barrier_max_us.max(t);
                        self.clusters[cl].barrier.local_done_arrived += 1;
                        self.clusters[cl].local_cores[lc]
                            .timeline
                            .record_scalar(cal);
                    }
                    // Local u=1 (DMA_SYS_LOAD) Weight SRAM fence inside Global4/Global8 local core
                    (0, 0x0840, 0x0840) => {
                        self.clusters[cl].local_cores[lc].timeline.record_fence();
                        self.clusters[cl].local_cores[lc]
                            .timeline
                            .record_scalar(cal);
                    }
                    _ => {
                        return Err(SimError::UnsupportedSubOp {
                            core: core_name,
                            pc,
                            unit: "GLOBAL_70",
                            detail: format!(
                                "unrecognized local 0x70 barrier sub=0x{sub:x} sig=0x{sig:04x} wait=0x{wait:04x}"
                            ),
                            raw_hi: hi,
                            raw_lo: lo,
                        });
                    }
                }
            }
            // Program terminator
            0x7c => {
                self.clusters[cl].local_cores[lc].timeline.record_fence();
                self.clusters[cl].local_cores[lc].state = CoreRunState::Halted;
            }
            // Strict fail-loud on every unknown or unimplemented opcode
            _ => {
                return Err(SimError::UnknownOpcode {
                    core: core_name,
                    pc,
                    opcode: op,
                    raw_words: [lo, hi],
                });
            }
        }
        let core = &mut self.clusters[cl].local_cores[lc];
        enforce_hardwired_regs(&mut core.regs);
        if let (Some(sink), Some(step)) = (sink, native) {
            sink.finish(step, &core.regs, core.pc);
        }
        Ok(())
    }
}

/// Refuse a reachable counted loop containing a fence.
fn fence_loop_guard<M>(
    mem: &M,
    core: &str,
    pc: u32,
    hi: u32,
    lo: u32,
    fetch: impl Fn(&M, &str, u32) -> Result<[u8; 8], SimError>,
) -> Result<(), SimError> {
    loop_guard(mem, core, pc, hi, lo, "FENCE", "FENCE", fetch)
}

#[allow(clippy::too_many_arguments)]
fn loop_guard<M>(
    mem: &M,
    core: &str,
    pc: u32,
    hi: u32,
    lo: u32,
    unit: &'static str,
    what: &str,
    fetch: impl Fn(&M, &str, u32) -> Result<[u8; 8], SimError>,
) -> Result<(), SimError> {
    let edge = mxcc_isa::silicon::counted_loop_at((pc / 8) as usize, |word| {
        let byte_pc = u32::try_from(word).ok()?.checked_mul(8)?;
        fetch(mem, core, byte_pc)
            .ok()
            .map(Instruction::from_le_bytes)
    });
    if let Some((_, branch)) = edge {
        return Err(SimError::UnsupportedSubOp {
            core: core.into(),
            pc,
            unit,
            detail: format!(
                "{what} inside the counted loop closed at byte pc 0x{:08x}",
                branch * 8
            ),
            raw_hi: hi,
            raw_lo: lo,
        });
    }
    Ok(())
}

fn decode_checked_dma(
    core: &str,
    pc: u32,
    hi: u32,
    lo: u32,
    regs: &[u32; 64],
    global: bool,
) -> Result<DmaDecoded, SimError> {
    let dma = decode_dma_op(core, pc, hi, lo, regs, global)?;
    if let DmaDecoded::Transfer2d {
        chunk_len_reg,
        num_lines_reg,
        src_stride_reg,
        dst_stride_reg,
        ..
    } = dma
    {
        let [line, lines, src, dst] =
            [chunk_len_reg, num_lines_reg, src_stride_reg, dst_stride_reg]
                .map(|r| regs[usize::from(r)]);
        if mxcc_isa::sub_line_strided(line, lines, src, dst) {
            return Err(SimError::UnsupportedSubOp {
                core: core.into(),
                pc,
                unit: "DMA",
                detail: format!("rule 2: {lines} lines of {line} B at strides {src}/{dst}"),
                raw_hi: hi,
                raw_lo: lo,
            });
        }
    }
    Ok(dma)
}

fn sram_region_guard(
    core_name: &str,
    pc: u32,
    hi: u32,
    lo: u32,
    regs: &[u32; 64],
) -> Result<(), SimError> {
    let ch = (hi >> 20) & 0xf;
    let addr = regs[Instruction::new(hi, lo).sram_region_address_register()];
    if !mxcc_isa::sram_region_precedented(ch, addr) {
        return Err(SimError::UnsupportedSubOp {
            core: core_name.to_string(),
            pc,
            unit: "SRAM_08",
            detail: format!(
                "rule 3: ch {ch:#x} region at 0x{addr:08x} lacks silicon precedent (1 MiB slot bases, 0x0010_1000 on ch 3/0xE)"
            ),
            raw_hi: hi,
            raw_lo: lo,
        });
    }
    Ok(())
}

fn enforce_hardwired_regs(regs: &mut [u32; 64]) {
    regs[0] = 0;
    regs[1] = 1;
}

fn execute_scalar_op(
    core_name: &str,
    pc: u32,
    op: u8,
    hi: u32,
    lo: u32,
    r: &mut [u32; 64],
) -> Result<(), SimError> {
    let ScalarRegisters {
        dst: rd,
        dst_hi: rd1,
        src: rs,
        src2: rs2,
        sub,
    } = ScalarRegisters::decode(op, hi, lo);
    match op {
        0x20 => {
            r[rd] = lo;
        }
        0x24 => {
            r[rd1] = lo >> 16;
            r[rd] = lo & 0xffff;
        }
        0x2e => {
            r[rd] = r[rs];
        }
        0x2c => {
            let (v0, v1) = (r[rs], r[rs2]);
            r[rd] = v0;
            r[rd1] = v1;
        }
        0x48 | 0x49 | 0x4c | 0x4d => {
            let rhs = if op < 0x4c { lo } else { r[rs2] };
            r[rd] = alu_result(op, sub, r[rs], rhs).ok_or_else(|| SimError::UnsupportedSubOp {
                core: core_name.into(),
                pc,
                unit: match op {
                    0x48 => "ALU_IMM(0x48)",
                    0x49 => "ALU_SUB_IMM(0x49)",
                    0x4c => "ALU_REG(0x4c)",
                    _ => "ALU_SUB_REG(0x4d)",
                },
                detail: format!("unknown sub-opcode 0x{sub:x} for opcode 0x{op:02x}"),
                raw_hi: hi,
                raw_lo: lo,
            })?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn execute_branch_op(
    core_name: &str,
    pc: u32,
    op: u8,
    hi: u32,
    lo: u32,
    r: &[u32; 64],
) -> Result<u32, SimError> {
    match op {
        0x68 => {
            if hi == 0x6800_0040 && lo == 0 {
                Ok(pc + 8)
            } else if hi == 0x6800_0000 {
                if !lo.is_multiple_of(8) {
                    return Err(SimError::InvalidPc {
                        core: core_name.to_string(),
                        pc: lo,
                    });
                }
                Ok(lo)
            } else {
                Err(SimError::UnsupportedSubOp {
                    core: core_name.to_string(),
                    pc,
                    unit: "BRANCH(0x68)",
                    detail: format!(
                        "unrecognized 0x68 condition flags 0x{:06x}",
                        hi & 0x00ff_ffff
                    ),
                    raw_hi: hi,
                    raw_lo: lo,
                })
            }
        }
        0x6a | 0x6b => {
            if branch_taken(op, hi, r) {
                if !lo.is_multiple_of(8) {
                    return Err(SimError::InvalidPc {
                        core: core_name.to_string(),
                        pc: lo,
                    });
                }
                Ok(lo)
            } else {
                Ok(pc + 8)
            }
        }
        _ => unreachable!(),
    }
}

// N11_w8a16o16_w4b_m4_kt64_block{0,1}_n1: OC23/24 reverse between
// the two odd passes. Both have carry, only the second commits output.
// N12_w2a16o16_w4b_interior_n1 OC41/57 put slot 7 before 6 in both
// interior passes. Model the lower middle at the corresponding edge.
// The comparisons constrain its direction more tightly than its distance.
// A 16-tile pass on A8 input takes the same order on the card. It is not modeled: the order only
// matters once a sum reaches the i30 rail, and an A8 sum cannot below K = 32,768.
fn gemm_tile_order(tiles: usize, a16: bool, last: bool) -> impl Iterator<Item = usize> {
    let middle = a16.then_some((tiles - 1) / 2);
    middle
        .filter(|_| !last)
        .into_iter()
        .chain((0..tiles).filter(move |&i| Some(i) != middle))
        .chain(middle.filter(|_| last))
}

fn execute_mac_exec(
    core: &mut CoreExecState,
    sram: &mut ComputeMemory<'_>,
    pc: u32,
    hi: u32,
    lo: u32,
    cal: &LatencyCalibration,
    trace: Option<&mut Vec<TraceEvent>>,
) -> Result<(), SimError> {
    let (ridx, flags) = decode_10_regs(hi, lo);

    // Engine-init dummy cycle (`flags == 0x20`): reset MAC pipeline state cleanly
    if flags == 0x20 {
        core.mac_acc.clear();
        if let Some(trace) = &mut sram.trace {
            trace.accumulator(true);
        }
        core.timeline.record_mac(cal, 1, 0, flags, trace);
        return Ok(());
    }

    let r = &core.regs;
    // P2-05b expands only the horizontal axis. Limit the interpretation of
    // flag 08 to this kernel and the measured W4, single-pass geometry.
    let expand_x = flags == 0x08
        && ridx.map(|idx| r[idx]) == [0, 4, 4, 0, 64, 64, 0x4000, 0x0001_0100, 0x0100_0100, 0]
        && (r[60], r[61], r[63]) == (128, 256, 0);
    if !matches!(flags, 0x00 | 0x01 | 0x03) && !expand_x {
        return Err(SimError::UnsupportedSubOp {
            core: core.name.clone(),
            pc,
            unit: "MAC_EXEC",
            detail: format!("unsupported MAC_EXEC flags=0x{flags:02x}"),
            raw_hi: hi,
            raw_lo: lo,
        });
    }

    // Silicon-confirmed `r63` encoding: `((out_lo_tiles << 16) | in_lo_tiles)`, where each 16-bit
    // half is 0 for 8-bit activations or the `HI -> LO` plane stride in 64-byte tiles (`M` for
    // `M`-row planar `PL_HL_S8S8` tiles; `1` for `M = 1`).
    let in_lo_tiles = (r[63] & 0xffff) as usize;
    let out_lo_tiles = ((r[63] >> 16) & 0xffff) as usize;
    let in_is_16 = in_lo_tiles != 0;
    let out_is_16 = out_lo_tiles != 0;
    let expected_reg0_width =
        (if out_is_16 { 0x1000u32 } else { 0 }) | (if in_is_16 { 0x2000u32 } else { 0 });
    let reg0 = r[ridx[0]];
    let actual_reg0_width = reg0 & 0xb000;
    if actual_reg0_width != expected_reg0_width {
        return Err(SimError::MalformedDescriptor {
            core: core.name.clone(),
            pc,
            message: format!(
                "MAC_EXEC r63=0x{:08x} mismatches regs[0] width bits 0x{actual_reg0_width:04x} (expected 0x{expected_reg0_width:04x})",
                r[63]
            ),
        });
    }
    // Bits 15:11 are a right shift. On A8 input a continuation pass floors the sum it receives
    // before it adds its own tiles (aries-gscale a8s). On A16 input only the first tile that
    // enters a cleared accumulator is floored, which is the slot `gemm_tile_order` moves to the
    // front of the first pass; later passes ignore the field (acc, and the ten-pass N12 chains of
    // b14s, which fit no other reading). Bit 8 does nothing on A16. Shifts 1, 2, 4 and 8 ran.
    let reg9 = r[ridx[9]];
    let slot_shift = (reg9 >> 11) & 0x1f;
    let ran = matches!(slot_shift, 1 | 2 | 4 | 8);
    let valid_reg9 = if in_is_16 {
        matches!(reg9 & !0x0100, 0x0000_0080 | 0x0001_0080)
            || (reg9 & !0xf900 == 0x0001_0080 && ran)
    } else {
        matches!(reg9, 0 | 0x0000_0080) || (reg9 & !0xf800 == 0 && ran)
    };
    if !valid_reg9 {
        return Err(SimError::UnsupportedSubOp {
            core: core.name.clone(),
            pc,
            unit: "MAC_EXEC",
            detail: format!("unsupported MAC_EXEC regs[9]=0x{reg9:08x} for in_is_16={in_is_16}"),
            raw_hi: hi,
            raw_lo: lo,
        });
    }

    let reg6 = r[ridx[6]];
    // Bits 16 and 19 leave the resident read unchanged on the card (W6W, all six groups
    // fit the fixed line-96 read). Bit 22 never ran, so it stays refused.
    let resident = matches!(reg6 & !0x0009_0000, 0xc000 | 0xe000)
        && flags == 0
        && r[63] == 0
        && r[50] == 1
        && ridx.map(|idx| r[idx]) == [0, 1, 1, 0, 0, 64, reg6, 0, 0, 0];
    let (w_fmt, w_byte_off) = if resident {
        // The single W5W load ends at +4096. This read is intentionally
        // outside it. Never infer missing weights from the current blob.
        (MacWeightFormat::W8, 96 * 64)
    } else if let Some(packed) = MacWeightFormat::decode_reg6(reg6) {
        packed
    } else {
        return Err(SimError::UnsupportedSubOp {
            core: core.name.clone(),
            pc,
            unit: "MAC_EXEC",
            detail: format!("unsupported weight mode in regs[6]=0x{reg6:08x}"),
            raw_hi: hi,
            raw_lo: lo,
        });
    };

    let param_line = reg0 & 0x0fff;
    let reg1 = r[ridx[1]];
    let reg2 = r[ridx[2]];
    let k_acc = r[ridx[3]];
    let k_total = r[ridx[5]];
    let reg7 = r[ridx[7]];
    let reg8 = r[ridx[8]];

    if k_total == 0 || !k_total.is_multiple_of(64) {
        return Err(SimError::MalformedDescriptor {
            core: core.name.clone(),
            pc,
            message: format!("MAC_EXEC K={k_total} must be a non-zero multiple of 64"),
        });
    }
    let total_k_tiles = k_total / 64;
    let is_first_pass = k_acc == 0;
    let is_final_pass = r[50] != 0 || (k_acc + 1 >= total_k_tiles);
    if let Some(trace) = &mut sram.trace {
        trace.accumulator(is_first_pass);
    }

    let in_sram_base = r[58];
    let out_sram_base = r[59];
    let in_row_stride = r[60];
    let out_row_stride = r[61];
    let w_sram_base = SRAM_WEIGHT_B0.wrapping_add(w_byte_off);
    let tile_bytes = w_fmt.tile_bytes();

    let is_conv2d = reg7 != 0 || (reg8 >> 24) != 0 || (reg8 & 0xffff) != 0;
    if is_conv2d && slot_shift != 0 {
        return Err(SimError::UnsupportedSubOp {
            core: core.name.clone(),
            pc,
            unit: "MAC_EXEC",
            detail: format!("regs[9]=0x{reg9:08x} shift never ran on a Conv2D"),
            raw_hi: hi,
            raw_lo: lo,
        });
    }
    if is_conv2d && (in_is_16 || out_is_16) {
        return Err(SimError::UnsupportedSubOp {
            core: core.name.clone(),
            pc,
            unit: "MAC_EXEC",
            detail: "A16/O16 Conv2D is not implemented".to_string(),
            raw_hi: hi,
            raw_lo: lo,
        });
    }

    // Bit 14 of regs[0] reads a 64-byte shift table from the line after the high-half line. Each
    // pass reads its own table (aries-gscale b14s, b14x, b14p and pp).
    let chunk_shifts = if reg0 & 0x4000 != 0 {
        // (weights, A16, rows, K tiles per pass, a pass that is first and last)
        let form = (
            w_fmt,
            in_is_16,
            reg1,
            ((reg8 >> 16) & 0xff) + 1,
            is_first_pass && is_final_pass,
        );
        let measured = out_is_16
            && match form {
                (MacWeightFormat::W4, false, 8, 1, true) => r[ridx[2]] == 1,
                (MacWeightFormat::W8, true, 1, 8, false) => reg9 & 0x0001_0000 != 0,
                _ => false,
            };
        if !measured || resident || is_conv2d || flags != 0 || slot_shift != 0 {
            return Err(SimError::UnsupportedSubOp {
                core: core.name.clone(),
                pc,
                unit: "MAC_EXEC",
                detail: format!(
                    "regs[0] bit 14 never ran in this form (O16 output, flags 0 and no regs[9] shift: 8 rows of W4 A8 with one K tile in one pass, or one row of W8 A16 with 8 K tiles per pass; got {form:?}, conv={is_conv2d}, flags=0x{flags:02x}, regs[9]=0x{reg9:08x})"
                ),
                raw_hi: hi,
                raw_lo: lo,
            });
        }
        let line = SRAM_PARAM_BASE.wrapping_add(((reg0 >> 16) + 1) * 64);
        let mut table = [0; 64];
        sram.read(&core.name, line, &mut table)?;
        Some(ChunkShifts::decode(&table))
    } else {
        None
    };

    if !is_conv2d {
        // Linear / 1x1 GEMM tiling
        let k_tiles_pass = ((reg8 >> 16) & 0xff) + 1;
        let m_rows = reg1 as usize;
        let w_out = if in_is_16 {
            let expect_reg2 = if reg9 & 0x0001_0000 == 0 {
                1
            } else {
                2 * k_tiles_pass - 1
            };
            if m_rows == 0 || reg2 != expect_reg2 {
                return Err(SimError::MalformedDescriptor {
                    core: core.name.clone(),
                    pc,
                    message: format!(
                        "A16 MAC_EXEC expects m_rows>=1 and regs[2]={expect_reg2} (got m_rows={m_rows}, regs[2]={reg2}, k_tiles_pass={k_tiles_pass}, reg9=0x{reg9:08x})"
                    ),
                });
            }
            1usize
        } else if k_tiles_pass > 0 && reg2.is_multiple_of(k_tiles_pass) {
            (reg2 / k_tiles_pass) as usize
        } else {
            return Err(SimError::MalformedDescriptor {
                core: core.name.clone(),
                pc,
                message: format!(
                    "MAC_EXEC regs[2]={reg2} is not a multiple of k_tiles_pass={k_tiles_pass}"
                ),
            });
        };
        let num_vecs = m_rows * w_out;
        if num_vecs == 0 {
            return Err(SimError::MalformedDescriptor {
                core: core.name.clone(),
                pc,
                message: "MAC_EXEC zero output rows".to_string(),
            });
        }
        if is_first_pass {
            core.mac_acc.clear();
            core.mac_acc.resize(num_vecs, [0i64; 64]);
        } else if core.mac_acc.len() != num_vecs {
            return Err(SimError::MalformedDescriptor {
                core: core.name.clone(),
                pc,
                message: format!(
                    "MAC_EXEC K-accumulation row mismatch: prev={} vs cur={num_vecs}",
                    core.mac_acc.len()
                ),
            });
        }

        let mut act_64 = [0u8; 64];
        let mut act_128 = [0u8; 128];
        let mut w_tile = vec![0u8; tile_bytes];
        let k_step_bytes = if in_is_16 {
            (in_row_stride as usize).saturating_mul(2)
        } else {
            in_row_stride as usize
        };
        let in_lo_off = in_lo_tiles.saturating_mul(64);
        let out_lo_off = out_lo_tiles.saturating_mul(64);
        // What ran, with flags 0. A8: one row of W2 with O8 output, on the second and last pass.
        // A16: 1, 2 or 4 rows of W8 or W4 with O16 output, the same shift on every pass of a chain
        // of two or more.
        core.mac_pass = if is_first_pass { 0 } else { core.mac_pass + 1 };
        let unmeasured = if in_is_16 {
            if is_first_pass {
                core.mac_slot_shift = slot_shift;
            }
            slot_shift != core.mac_slot_shift
                || (slot_shift != 0
                    && (is_first_pass && is_final_pass
                        || !out_is_16
                        || w_fmt == MacWeightFormat::W2
                        || !matches!(num_vecs, 1 | 2 | 4)
                        || flags != 0))
        } else {
            slot_shift != 0
                && (core.mac_pass != 1
                    || !is_final_pass
                    || out_is_16
                    || w_fmt != MacWeightFormat::W2
                    || num_vecs != 1
                    || flags != 0)
        };
        if unmeasured {
            return Err(SimError::UnsupportedSubOp {
                core: core.name.clone(),
                pc,
                unit: "MAC_EXEC",
                detail: format!("regs[9]=0x{reg9:08x} shift never ran in this form"),
                raw_hi: hi,
                raw_lo: lo,
            });
        }
        if !in_is_16 && slot_shift != 0 {
            for sum in core.mac_acc.as_flattened_mut() {
                *sum >>= slot_shift;
            }
        }
        let shifted_slot = (in_is_16 && slot_shift != 0 && is_first_pass)
            .then_some((k_tiles_pass as usize - 1) / 2);
        for kt in gemm_tile_order(k_tiles_pass as usize, in_is_16, is_final_pass) {
            let w_addr = w_sram_base.wrapping_add((kt * tile_bytes) as u32);
            if resident {
                let mut rows = [[0; 64]; 32];
                sram.read(&core.name, w_addr, rows.as_flattened_mut())?;
                sram.read(&core.name, in_sram_base, &mut act_64)?;
                accumulate_resident_weights(&act_64, &rows, &mut core.mac_acc[0]);
                continue;
            }
            sram.read(&core.name, w_addr, &mut w_tile)?;
            let kt_base = in_sram_base.wrapping_add((kt * k_step_bytes) as u32);
            for row in 0..num_vecs {
                let x_addr = kt_base.wrapping_add((row * 64) as u32);
                if in_is_16 {
                    sram.read(&core.name, x_addr, &mut act_128[0..64])?;
                    let lo_addr = x_addr.wrapping_add(in_lo_off as u32);
                    sram.read(&core.name, lo_addr, &mut act_128[64..128])?;
                    if let Some(i) = chunk_shifts.and_then(|s| {
                        s.unmeasured_high_input(act_128.first_chunk().expect("high plane"))
                    }) {
                        return Err(SimError::UnsupportedSubOp {
                            core: core.name.clone(),
                            pc,
                            unit: "MAC_EXEC",
                            detail: format!(
                                "input {i} of K tile {kt} has high-plane bits below its regs[0] bit 14 input shift; that rounding was never measured"
                            ),
                            raw_hi: hi,
                            raw_lo: lo,
                        });
                    }
                    accumulate_tile_a16(
                        &act_128,
                        &w_tile,
                        w_fmt,
                        chunk_shifts.as_ref(),
                        if shifted_slot == Some(kt) {
                            slot_shift
                        } else {
                            0
                        },
                        &mut core.mac_acc[row],
                    )
                    .map_err(|lane| SimError::UnsupportedSubOp {
                        core: core.name.clone(),
                        pc,
                        unit: "MAC_EXEC",
                        detail: format!(
                            "K tile {kt} lane {lane} has a high-plane dot product with bits below the regs[9] shift {slot_shift}; that rounding was never measured"
                        ),
                        raw_hi: hi,
                        raw_lo: lo,
                    })?;
                } else {
                    sram.read(&core.name, x_addr, &mut act_64)?;
                    let acc = &mut core.mac_acc[row];
                    match &chunk_shifts {
                        Some(shifts) => {
                            mac_accumulate_shifted_64x64(&act_64, &w_tile, w_fmt, shifts, acc);
                        }
                        None => mac_accumulate_tile_64x64(&act_64, &w_tile, w_fmt, acc),
                    }
                }
            }
        }

        if is_final_pass {
            let param_addr = SRAM_PARAM_BASE.wrapping_add(param_line * 64);
            let avail = LOCAL_PARAM_END.saturating_sub(param_addr) as usize;
            let read_len = avail.min(640);
            let mut pbuf = vec![0u8; read_len];
            sram.sram.read(&core.name, param_addr, &mut pbuf)?;
            let params =
                decode_param_tile_64(&pbuf).ok_or_else(|| SimError::MalformedDescriptor {
                    core: core.name.clone(),
                    pc,
                    message: format!(
                        "truncated 0xFF44 Param SRAM tile at 0x{param_addr:08x} (avail={read_len})"
                    ),
                })?;
            sram.parameter(param_addr, params.inline_lut_enabled, Access::OutputRead);

            for row in 0..num_vecs {
                if out_is_16 {
                    let out_128 =
                        mac_finalize_o16_64(&core.mac_acc[row], &params, flags).map_err(|msg| {
                            SimError::UnsupportedSubOp {
                                core: core.name.clone(),
                                pc,
                                unit: "MAC_EXEC",
                                detail: msg,
                                raw_hi: hi,
                                raw_lo: lo,
                            }
                        })?;
                    let hi_dst = out_sram_base.wrapping_add((row * 64) as u32);
                    let lo_dst = hi_dst.wrapping_add(out_lo_off as u32);
                    sram.write(&core.name, hi_dst, &out_128[0..64])?;
                    sram.write(&core.name, lo_dst, &out_128[64..128])?;
                } else {
                    let out_64 =
                        mac_finalize_64(&core.mac_acc[row], &params, flags).map_err(|msg| {
                            SimError::UnsupportedSubOp {
                                core: core.name.clone(),
                                pc,
                                unit: "MAC_EXEC",
                                detail: msg,
                                raw_hi: hi,
                                raw_lo: lo,
                            }
                        })?;
                    let dst_addr = out_sram_base.wrapping_add((row * 64) as u32);
                    sram.write(&core.name, dst_addr, &out_64)?;
                }
            }
        }

        let tile_ops = (num_vecs as u64) * u64::from(k_tiles_pass);
        if let Some(trace) = &mut sram.trace {
            trace.work(Work::Mac {
                format: w_fmt,
                a16: in_is_16,
                o16: out_is_16,
                first: is_first_pass,
                final_pass: is_final_pass,
                tiles: u64::from(k_tiles_pass),
                rows: num_vecs as u64,
                visits: tile_ops,
            });
        }
        let out_vecs = if is_final_pass { num_vecs as u64 } else { 0 };
        core.timeline
            .record_mac(cal, tile_ops, out_vecs, flags, trace);
    } else {
        // 2D Conv2D tiling (silicon-confirmed by p2_04 3x3 s=1 p=1 and p2_05a 3x3 s=2 p=1)
        let pad_top = ((reg7 >> 24) & 0xff) as usize;
        let pad_bottom = ((reg7 >> 16) & 0xff) as usize;
        let pad_left = ((reg7 >> 8) & 0xff) as usize;
        let pad_right = (reg7 & 0xff) as usize;
        let [kh, kw, sh, sw] = if expand_x {
            [1, 2, 1, 1]
        } else {
            reg8.to_be_bytes().map(|v| usize::from(v) + 1)
        };

        let (h_in, w_in, h_out, w_out) = if expand_x {
            // Four output rows consume four input strides, including two
            // retained rows beyond the two rows loaded by the P2 carrier.
            (4, 2, 4, 4)
        } else if sh == 1 && sw == 1 {
            let ho = reg1 as usize;
            let wo = reg2 as usize;
            if ho == 0 || wo == 0 {
                return Err(SimError::MalformedDescriptor {
                    core: core.name.clone(),
                    pc,
                    message: "MAC_EXEC Conv2D zero output spatial size".to_string(),
                });
            }
            let hi_calc = (ho - 1) * sh + kh;
            let wi_calc = (wo - 1) * sw + kw;
            if hi_calc < pad_top + pad_bottom || wi_calc < pad_left + pad_right {
                return Err(SimError::MalformedDescriptor {
                    core: core.name.clone(),
                    pc,
                    message: "MAC_EXEC Conv2D padding exceeds spatial window".to_string(),
                });
            }
            (
                hi_calc - pad_top - pad_bottom,
                wi_calc - pad_left - pad_right,
                ho,
                wo,
            )
        } else {
            // Strided Conv2D: regs[1] = W_in, regs[2] = H_in
            let wi = reg1 as usize;
            let hi_v = reg2 as usize;
            if hi_v + pad_top + pad_bottom < kh || wi + pad_left + pad_right < kw {
                return Err(SimError::MalformedDescriptor {
                    core: core.name.clone(),
                    pc,
                    message: "MAC_EXEC strided Conv2D input smaller than kernel".to_string(),
                });
            }
            let ho = (hi_v + pad_top + pad_bottom - kh) / sh + 1;
            let wo = (wi + pad_left + pad_right - kw) / sw + 1;
            (hi_v, wi, ho, wo)
        };

        let num_pixels = h_out * w_out;
        if is_first_pass {
            core.mac_acc.clear();
            core.mac_acc.resize(num_pixels, [0i64; 64]);
        } else if core.mac_acc.len() != num_pixels {
            return Err(SimError::MalformedDescriptor {
                core: core.name.clone(),
                pc,
                message: format!(
                    "MAC_EXEC Conv2D K-acc pixel mismatch: prev={} vs cur={num_pixels}",
                    core.mac_acc.len()
                ),
            });
        }

        let ic_tiles_pass = total_k_tiles as usize;
        let mut act_64 = [0u8; 64];
        let mut w_tile = vec![0u8; tile_bytes];
        for ic_t in 0..ic_tiles_pass {
            for ky in 0..kh {
                for kx in 0..kw {
                    let tap_tile_idx = (ic_t * kh + ky) * kw + kx;
                    let w_addr = w_sram_base.wrapping_add((tap_tile_idx * tile_bytes) as u32);
                    sram.read(&core.name, w_addr, &mut w_tile)?;

                    for oy in 0..h_out {
                        let iy = (oy * sh + ky) as isize - pad_top as isize;
                        if iy < 0 || iy >= h_in as isize {
                            continue;
                        }
                        for ox in 0..w_out {
                            let ix = if expand_x {
                                if kx == ox % 2 {
                                    continue;
                                }
                                (ox / 2) as isize
                            } else {
                                (ox * sw + kx) as isize - pad_left as isize
                            };
                            if ix < 0 || ix >= w_in as isize {
                                continue;
                            }
                            let x_addr = in_sram_base
                                .wrapping_add((iy as u32).wrapping_mul(in_row_stride))
                                .wrapping_add(((ix as usize * ic_tiles_pass + ic_t) * 64) as u32);
                            sram.sample(&core.name, x_addr, &mut act_64)?;
                            mac_accumulate_tile_64x64(
                                &act_64,
                                &w_tile,
                                w_fmt,
                                &mut core.mac_acc[oy * w_out + ox],
                            );
                        }
                    }
                }
            }
        }

        if is_final_pass {
            let param_addr = SRAM_PARAM_BASE.wrapping_add(param_line * 64);
            let avail = LOCAL_PARAM_END.saturating_sub(param_addr) as usize;
            let read_len = avail.min(640);
            let mut pbuf = vec![0u8; read_len];
            sram.sram.read(&core.name, param_addr, &mut pbuf)?;
            let params =
                decode_param_tile_64(&pbuf).ok_or_else(|| SimError::MalformedDescriptor {
                    core: core.name.clone(),
                    pc,
                    message: format!("truncated 0xFF44 Param SRAM tile at 0x{param_addr:08x}"),
                })?;
            sram.parameter(param_addr, params.inline_lut_enabled, Access::OutputRead);

            for oy in 0..h_out {
                for ox in 0..w_out {
                    let post = if expand_x { 0 } else { flags };
                    let out_64 = mac_finalize_64(&core.mac_acc[oy * w_out + ox], &params, post)
                        .map_err(|msg| SimError::UnsupportedSubOp {
                            core: core.name.clone(),
                            pc,
                            unit: "MAC_EXEC",
                            detail: msg,
                            raw_hi: hi,
                            raw_lo: lo,
                        })?;
                    let dst_addr = out_sram_base
                        .wrapping_add((oy as u32).wrapping_mul(out_row_stride))
                        .wrapping_add((ox * 64) as u32);
                    sram.write(&core.name, dst_addr, &out_64)?;
                }
            }
        }

        let tile_ops = (num_pixels * kh * kw * ic_tiles_pass) as u64;
        if let Some(trace) = &mut sram.trace {
            trace.work(Work::Mac {
                format: w_fmt,
                a16: false,
                o16: false,
                first: is_first_pass,
                final_pass: is_final_pass,
                tiles: (kh * kw * ic_tiles_pass) as u64,
                rows: num_pixels as u64,
                visits: trace.visits,
            });
        }
        let out_vecs = if is_final_pass { num_pixels as u64 } else { 0 };
        core.timeline
            .record_mac(cal, tile_ops, out_vecs, flags, trace);
    }

    Ok(())
}

fn execute_vec_exec(
    core: &mut CoreExecState,
    sram: &mut ComputeMemory<'_>,
    pc: u32,
    hi: u32,
    lo: u32,
    cal: &LatencyCalibration,
    trace: Option<&mut Vec<TraceEvent>>,
) -> Result<(), SimError> {
    let (ridx, flags) = decode_10_regs(hi, lo);
    let r = &core.regs;

    let lut_line = r[ridx[0]] & 0xffff;
    let w_in = r[ridx[1]] as usize;
    let h_in = r[ridx[2]] as usize;
    let src_base = r[ridx[3]];
    let dst_base = r[ridx[4]];
    let in_stride = r[ridx[5]] as usize;
    let out_stride = r[ridx[6]] as usize;
    let pad_cfg = r[ridx[7]];
    let kcfg = r[ridx[8]];

    let kw = (((kcfg >> 24) & 0xff) + 1) as usize;
    let kh = (((kcfg >> 16) & 0xff) + 1) as usize;
    let sw = (((kcfg >> 8) & 0xff) + 1) as usize;
    let sh = ((kcfg & 0xff) + 1) as usize;

    let pad_top = ((pad_cfg >> 24) & 0xff) as usize;
    let pad_bottom = ((pad_cfg >> 16) & 0xff) as usize;
    let pad_left = ((pad_cfg >> 8) & 0xff) as usize;
    let pad_right = (pad_cfg & 0xff) as usize;

    if matches!(flags, 0x10 | 0x12 | 0x38) {
        let unsupported = |detail: String| SimError::UnsupportedSubOp {
            core: core.name.clone(),
            pc,
            unit: "VEC_EXEC",
            detail,
            raw_hi: hi,
            raw_lo: lo,
        };
        let operands = (lut_line, w_in, h_in, in_stride, out_stride, pad_cfg, kcfg);
        let rows = if flags == 0x38 {
            vec_row_sort(core, sram, operands, src_base, dst_base).map_err(|e| match e {
                VecMove::Outside(detail) => unsupported(detail),
                VecMove::Sram(err) => err,
            })?
        } else {
            vec_key_transpose(core, sram, flags, operands, src_base, dst_base).map_err(
                |e| match e {
                    VecMove::Outside(detail) => unsupported(detail),
                    VecMove::Sram(err) => err,
                },
            )?
        };
        if let Some(trace) = &mut sram.trace {
            trace.work(Work::Vec {
                pixels: rows,
                taps: 1,
                visits: trace.visits,
                scattered_rows: 0,
                pwl: false,
            });
        }
        core.timeline.record_vec(cal, rows, 1, flags, trace);
        return Ok(());
    }

    // Hardware bounds guard (prevents unsigned loop underflow / core_st hang)
    if w_in + pad_left + pad_right < kw || h_in + pad_top + pad_bottom < kh {
        return Err(SimError::MalformedDescriptor {
            core: core.name.clone(),
            pc,
            message: format!(
                "VEC_EXEC kernel bounds underflow: W_in={w_in} (pad={pad_left}+{pad_right}) < KW={kw} or H_in={h_in} (pad={pad_top}+{pad_bottom}) < KH={kh}"
            ),
        });
    }

    let w_out = (w_in + pad_left + pad_right - kw) / sw + 1;
    let h_out = (h_in + pad_top + pad_bottom - kh) / sh + 1;

    match flags {
        // 0x00: 2D MaxPool / 1x1 copy / strided row-scatter (silicon-confirmed p2_08a/b, p2_12)
        0x00 => {
            let mut pix = [0u8; 64];
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let mut best = [i8::MIN; 64];
                    let mut any = false;
                    for ky in 0..kh {
                        let iy = (oy * sh + ky) as isize - pad_top as isize;
                        if iy < 0 || iy >= h_in as isize {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = (ox * sw + kx) as isize - pad_left as isize;
                            if ix < 0 || ix >= w_in as isize {
                                continue;
                            }
                            let s_addr = src_base.wrapping_add(
                                ((iy as usize * in_stride + ix as usize) * 64) as u32,
                            );
                            sram.sample(&core.name, s_addr, &mut pix)?;
                            for c in 0..64 {
                                best[c] = best[c].max(pix[c] as i8);
                            }
                            any = true;
                        }
                    }
                    let out_bytes: [u8; 64] = if any {
                        std::array::from_fn(|c| best[c] as u8)
                    } else {
                        [0u8; 64]
                    };
                    let d_addr = dst_base.wrapping_add(((oy * out_stride + ox) * 64) as u32);
                    sram.write(&core.name, d_addr, &out_bytes)?;
                }
            }
            if let Some(trace) = &mut sram.trace {
                trace.work(Work::Vec {
                    pixels: (h_out * w_out) as u64,
                    taps: (kh * kw) as u64,
                    visits: trace.visits,
                    scattered_rows: if out_stride != w_out { h_out as u64 } else { 0 },
                    pwl: false,
                });
            }
            core.timeline
                .record_vec(cal, (h_out * w_out) as u64, (kh * kw) as u64, flags, trace);
        }
        0x30 if (w_in, h_in, in_stride, out_stride, pad_cfg, kcfg) == (1, 1, 1, 1, 0, 0)
            && sfu::vec30(sram, &core.name, ridx.map(|i| r[i]), r[63])? =>
        {
            core.timeline.record_vec(cal, 1, 1, flags, trace);
        }
        // 0x18: 2D Depthwise Conv2D / AvgPool reading 0xFF48 (silicon-confirmed p2_09, p2_10)
        0x18 => {
            // Bit 13 of the record word selects 16-bit pixels: the high plane at the source and the
            // low plane `r63 & 0xffff` lines later. Bit 12 selects O16 output, its low plane
            // `r63 >> 16` lines after the high one. The card ran one 1 x 8 window with the low plane
            // eight lines on and O8 output (aries-gscale dw), and one KH x 1 window over rows 64
            // lines apart with the low plane on the next line, for 8 taps with O8 and 2, 8, 16 or
            // 32 taps with O16 (aries-gscale dwh and gbp). None of them had an inline table in the record.
            let row = (w_in, h_in, pad_cfg, kcfg) == (8, 1, 0, 7 << 24);
            let column = |taps: &[usize]| {
                (w_in, in_stride, out_stride, pad_cfg) == (1, 64, 1, 0)
                    && taps.contains(&h_in)
                    && kcfg as usize == (h_in - 1) << 16
            };
            let (wide, o16) = match (lut_line >> 12, r[63]) {
                (0, _) => (false, false),
                (2, 8) if row => (true, false),
                (2, 1) if column(&[8]) => (true, false),
                (3, 0x0001_0001) if column(&[2, 8, 16, 32]) => (true, true),
                _ => {
                    return Err(SimError::UnsupportedSubOp {
                        core: core.name.clone(),
                        pc,
                        unit: "VEC_EXEC",
                        detail: format!(
                            "0x18 with record word 0x{lut_line:04x}, W={w_in} H={h_in} KW={kw} KH={kh} pad=0x{pad_cfg:08x} r63=0x{:08x} never ran",
                            r[63]
                        ),
                        raw_hi: hi,
                        raw_lo: lo,
                    });
                }
            };
            let rec_addr = SRAM_LUT_BASE.wrapping_add((lut_line & 0x0fff) * 64);
            let mut hdr_buf = [0u8; 640];
            sram.sram.read(&core.name, rec_addr, &mut hdr_buf)?;
            let params =
                decode_param_tile_64(&hdr_buf).ok_or_else(|| SimError::MalformedDescriptor {
                    core: core.name.clone(),
                    pc,
                    message: format!("invalid 0xFF48 DWConv/AvgPool header at 0x{rec_addr:08x}"),
                })?;
            if wide && params.inline_lut_enabled {
                return Err(SimError::UnsupportedSubOp {
                    core: core.name.clone(),
                    pc,
                    unit: "VEC_EXEC",
                    detail: "0x18 over 16-bit pixels never ran with an inline table".into(),
                    raw_hi: hi,
                    raw_lo: lo,
                });
            }
            sram.parameter(rec_addr, params.inline_lut_enabled, Access::Read);
            let w_off: u32 = if params.inline_lut_enabled { 640 } else { 512 };
            let taps_bytes = kh * kw * 64;
            let mut taps = vec![0u8; taps_bytes];
            sram.read(&core.name, rec_addr.wrapping_add(w_off), &mut taps)?;

            let post_fl = if params.inline_lut_enabled {
                0x03
            } else {
                0x00
            };
            let mut pix = [0u8; 64];
            let mut low = [0u8; 64];
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let mut acc = [0i64; 64];
                    for ky in 0..kh {
                        let iy = (oy * sh + ky) as isize - pad_top as isize;
                        if iy < 0 || iy >= h_in as isize {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = (ox * sw + kx) as isize - pad_left as isize;
                            if ix < 0 || ix >= w_in as isize {
                                continue;
                            }
                            let s_addr = src_base.wrapping_add(
                                ((iy as usize * in_stride + ix as usize) * 64) as u32,
                            );
                            sram.sample(&core.name, s_addr, &mut pix)?;
                            let w_row = &taps[(ky * kw + kx) * 64..(ky * kw + kx + 1) * 64];
                            if wide {
                                let addr = s_addr.wrapping_add((r[63] & 0xffff) * 64);
                                sram.sample(&core.name, addr, &mut low)?;
                            }
                            for c in 0..64 {
                                let x = i64::from(pix[c] as i8);
                                let x = if wide {
                                    256 * x + i64::from(low[c] as i8)
                                } else {
                                    x
                                };
                                acc[c] += x * i64::from(w_row[c] as i8);
                            }
                        }
                    }
                    let unsupported = |detail| SimError::UnsupportedSubOp {
                        core: core.name.clone(),
                        pc,
                        unit: "VEC_EXEC",
                        detail,
                        raw_hi: hi,
                        raw_lo: lo,
                    };
                    let d_addr = dst_base.wrapping_add(((oy * out_stride + ox) * 64) as u32);
                    if o16 {
                        let planes =
                            mac_finalize_o16_64(&acc, &params, post_fl).map_err(unsupported)?;
                        let (high, low) = planes.split_at(64);
                        sram.write(&core.name, d_addr, high)?;
                        let low_addr = d_addr.wrapping_add((r[63] >> 16) * 64);
                        sram.write(&core.name, low_addr, low)?;
                    } else {
                        let out_bytes =
                            mac_finalize_64(&acc, &params, post_fl).map_err(unsupported)?;
                        sram.write(&core.name, d_addr, &out_bytes)?;
                    }
                }
            }
            if let Some(trace) = &mut sram.trace {
                trace.work(Work::Vec {
                    pixels: (h_out * w_out) as u64,
                    taps: (kh * kw) as u64,
                    visits: trace.visits,
                    scattered_rows: if out_stride != w_out { h_out as u64 } else { 0 },
                    pwl: params.inline_lut_enabled,
                });
            }
            core.timeline
                .record_vec(cal, (h_out * w_out) as u64, (kh * kw) as u64, flags, trace);
        }
        _ => {
            return Err(SimError::UnsupportedSubOp {
                core: core.name.clone(),
                pc,
                unit: "VEC_EXEC",
                detail: format!("unsupported VEC_EXEC flags=0x{flags:02x}"),
                raw_hi: hi,
                raw_lo: lo,
            });
        }
    }

    Ok(())
}

/// LUT line, W, H, input and output step, pad word and kernel word of a VEC_EXEC.
type VecOperands = (u32, usize, usize, usize, usize, u32, u32);

enum VecMove {
    /// Operands outside what the aries-offload windows measured.
    Outside(String),
    Sram(SimError),
}

impl From<SimError> for VecMove {
    fn from(err: SimError) -> Self {
        Self::Sram(err)
    }
}

/// VEC 0x10 and 0x12, measured in the aries-offload v10 and v12 windows (2026-12-21): byte `d` of
/// key row `h` (64 B at `src + h * in_step`) lands at `dst + d * out_step + h`, so with 64 B steps
/// row `h` becomes column `h` of a 64 x 64 byte tile, counted from `dst`. 0x10 leaves every other
/// tile byte as it was; 0x12 starts from an aligned tile and zeroes the rest of it. Only the
/// measured operand forms are accepted: W = 64, 64 B steps, no pad or kernel word, and rows that
/// stay inside their tile line. Returns the row count.
fn vec_key_transpose(
    core: &CoreExecState,
    sram: &mut ComputeMemory<'_>,
    flags: u8,
    (lut_line, w_in, h_in, in_stride, out_stride, pad_cfg, kcfg): VecOperands,
    src: u32,
    dst: u32,
) -> Result<u64, VecMove> {
    let column = (dst % 64) as usize;
    let measured = lut_line == 1
        && (w_in, in_stride, out_stride, pad_cfg, kcfg) == (64, 64, 64, 0, 0)
        && core.regs[63] == 0
        && h_in >= 1
        && column + h_in <= 64
        && (flags == 0x10 || column == 0);
    if !measured {
        return Err(VecMove::Outside(format!(
            "VEC_EXEC 0x{flags:02x} outside the measured forms (lut={lut_line} W={w_in} H={h_in} steps={in_stride}/{out_stride} pad=0x{pad_cfg:x} kernel=0x{kcfg:x} r63=0x{:x} column={column})",
            core.regs[63]
        )));
    }
    let mut keys = vec![[0u8; 64]; h_in];
    for (h, key) in keys.iter_mut().enumerate() {
        sram.read(&core.name, src.wrapping_add((h * in_stride) as u32), key)?;
    }
    if flags == 0x12 {
        for d in 0..64 {
            sram.write(
                &core.name,
                dst.wrapping_add((d * out_stride) as u32),
                &[0; 64],
            )?;
        }
    }
    for d in 0..64 {
        let column: Vec<u8> = keys.iter().map(|key| key[d]).collect();
        sram.write(
            &core.name,
            dst.wrapping_add((d * out_stride) as u32),
            &column,
        )?;
    }
    Ok(h_in as u64)
}

/// VEC 0x38, measured in the aries-offload v38 window (2026-12-21) with LUT header 0x3000, W = 1,
/// unit steps, pad word 0x2000 and kernel word `(K << 24) | 0x10000`: each of the H rows holds
/// 16-bit values as a high plane (`src + h * 64`) and a low plane `r63 & 0xffff` lines later. The
/// output row is the first K values sorted in descending order, then zeros, written with the same
/// layout at `dst` and the plane distance `r63 >> 16`. Returns the row count.
fn vec_row_sort(
    core: &CoreExecState,
    sram: &mut ComputeMemory<'_>,
    (lut_line, w_in, h_in, in_stride, out_stride, pad_cfg, kcfg): VecOperands,
    src: u32,
    dst: u32,
) -> Result<u64, VecMove> {
    let lanes = (kcfg >> 24) as usize;
    let r63 = core.regs[63];
    let (in_planes, out_planes) = ((r63 & 0xffff) as usize, (r63 >> 16) as usize);
    let measured = lut_line == 0x3000
        && (w_in, in_stride, out_stride, pad_cfg, kcfg & 0x00ff_ffff)
            == (1, 1, 1, 0x2000, 0x1_0000)
        && (1..=64).contains(&lanes)
        && (1..=in_planes).contains(&h_in)
        && h_in <= out_planes;
    if !measured {
        return Err(VecMove::Outside(format!(
            "VEC_EXEC 0x38 outside the measured form (lut=0x{lut_line:x} W={w_in} H={h_in} steps={in_stride}/{out_stride} pad=0x{pad_cfg:x} kernel=0x{kcfg:x} r63=0x{r63:x})"
        )));
    }
    for h in 0..h_in {
        let (mut high, mut low) = ([0u8; 64], [0u8; 64]);
        sram.read(&core.name, src.wrapping_add((h * 64) as u32), &mut high)?;
        sram.read(
            &core.name,
            src.wrapping_add(((in_planes + h) * 64) as u32),
            &mut low,
        )?;
        let value = |d: usize| 256 * i32::from(high[d] as i8) + i32::from(low[d] as i8);
        let mut order: Vec<usize> = (0..lanes).collect();
        order.sort_by_key(|&d| std::cmp::Reverse(value(d)));
        let (mut out_high, mut out_low) = ([0u8; 64], [0u8; 64]);
        for (lane, &d) in order.iter().enumerate() {
            out_high[lane] = high[d];
            out_low[lane] = low[d];
        }
        sram.write(&core.name, dst.wrapping_add((h * 64) as u32), &out_high)?;
        sram.write(
            &core.name,
            dst.wrapping_add(((out_planes + h) * 64) as u32),
            &out_low,
        )?;
    }
    Ok(h_in as u64)
}

fn execute_sfu_exec(
    core: &mut CoreExecState,
    sram: &mut ComputeMemory<'_>,
    pc: u32,
    Instruction { hi, lo }: Instruction,
    cal: &LatencyCalibration,
    trace: Option<&mut Vec<TraceEvent>>,
    allow_experimental_e8: bool,
) -> Result<(), SimError> {
    let (ridx, flags) = decode_10_regs(hi, lo);
    let r = &core.regs;
    if matches!(flags, 0x08 | 0x48 | 0x68 | 0xe0 | 0xe8 | 0xf3) {
        let outcome = sfu::execute(
            sram,
            &core.name,
            flags,
            ridx.map(|i| r[i]),
            r[63],
            allow_experimental_e8,
        )?;
        match outcome {
            sfu::Outcome::Written | sfu::Outcome::ExtrapolatedE8 => {
                core.extrapolated_e8 |= outcome == sfu::Outcome::ExtrapolatedE8;
                core.timeline.record_sfu(cal, 1, flags, trace);
                return Ok(());
            }
            sfu::Outcome::UnverifiedE8 => {
                return Err(SimError::UnsupportedSubOp {
                    core: core.name.clone(),
                    pc,
                    unit: "SFU_EXEC",
                    detail:
                        "E8 product outside the silicon-confirmed range requires --experimental-e8"
                            .into(),
                    raw_hi: hi,
                    raw_lo: lo,
                });
            }
            sfu::Outcome::Unsupported => {}
        }
    }

    match flags {
        // Exact engine-init SFU priming cycle (`0x1801_080e_009c_2010`)
        0x10 if hi == 0x1801_080e && lo == 0x009c_2010 => {
            let dst = r[ridx[4]];
            sram.write(&core.name, dst, &[0u8; 64])?;
            core.timeline.record_sfu(cal, 1, flags, trace);
        }
        // Silicon-confirmed ActSRAM zero-fill / clear (`p2_13_sfu_fill_fl12` 64/64 exact)
        0x12 => {
            let mode = r[ridx[0]];
            if mode != 0x0000_ffff {
                return Err(SimError::UnsupportedSubOp {
                    core: core.name.clone(),
                    pc,
                    unit: "SFU_EXEC",
                    detail: format!("SFU fl=0x12 only supports mode 0x0000ffff, got 0x{mode:08x}"),
                    raw_hi: hi,
                    raw_lo: lo,
                });
            }
            let row_bytes = r[ridx[1]] as usize;
            let rows = r[ridx[2]] as usize;
            let dst_base = r[ridx[4]];
            let out_stride = r[ridx[6]] as usize;
            let zeros = vec![0u8; row_bytes];
            for row in 0..rows {
                let d_addr = dst_base.wrapping_add((row * out_stride) as u32);
                sram.write(&core.name, d_addr, &zeros)?;
            }
            let tiles = ((rows * row_bytes).div_ceil(64)) as u64;
            if let Some(trace) = &mut sram.trace {
                trace.work(Work::Sfu {
                    rows: rows as u32,
                    row_bytes: row_bytes as u32,
                });
            }
            core.timeline.record_sfu(cal, tiles, flags, trace);
        }
        _ => {
            return Err(SimError::UnsupportedSubOp {
                core: core.name.clone(),
                pc,
                unit: "SFU_EXEC",
                detail: format!("unsupported SFU_EXEC flags=0x{flags:02x}"),
                raw_hi: hi,
                raw_lo: lo,
            });
        }
    }
    Ok(())
}

fn collect_bundle_blobs_and_patches(
    bundle: &Bundle,
    variant_filter: Option<u32>,
) -> (Vec<BinBlob>, HashMap<usize, Vec<RlcPatch>>) {
    let mut blobs: Vec<BinBlob> = bundle.blobs.clone();
    let mut patches: HashMap<usize, Vec<RlcPatch>> = HashMap::new();

    match &bundle.tail {
        TailSection::V7Rlc(groups) => {
            let mut isa_indices: Vec<usize> = blobs
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    matches!(b.kind, BlobKind::Instructions | BlobKind::Bootstrap).then_some(i)
                })
                .collect();
            let mut used = std::collections::HashSet::new();
            for (gi, g) in groups.iter().enumerate() {
                let Some(tb) = g.target_blobs.first() else {
                    continue;
                };
                let matched = isa_indices
                    .get(gi)
                    .copied()
                    .filter(|&bi| {
                        !used.contains(&bi)
                            && blobs[bi].locs.iter().any(|l| l.npu_addr == tb.blob_addr)
                    })
                    .or_else(|| {
                        isa_indices.iter().copied().find(|&bi| {
                            !used.contains(&bi)
                                && blobs[bi].locs.iter().any(|l| l.npu_addr == tb.blob_addr)
                        })
                    });
                if let Some(bi) = matched {
                    used.insert(bi);
                    patches.insert(bi, g.patches.clone());
                }
            }
            let _ = &mut isa_indices;
        }
        TailSection::V8InbIvg { inb, .. } => {
            for entry in inb {
                if let Some(vid) = variant_filter
                    && entry.variant_id != vid
                {
                    continue;
                }
                let idx = blobs.len();
                blobs.push(entry.blob.clone());
                patches.insert(idx, entry.patches.clone());
            }
        }
    }

    (blobs, patches)
}

fn select_exec_mode(
    bundle: &Bundle,
    all_blobs: &[BinBlob],
    pref: VmMode,
) -> Result<LatencyExecMode, SimError> {
    let has_single = all_blobs.iter().any(|b| {
        b.kind == BlobKind::Bootstrap
            && b.locs
                .iter()
                .any(|l| l.npu_addr == ARIES_IMEM_C0_LOCAL0 && (l.mode_mask & 0xf) == 0)
    });
    let has_c0_global = all_blobs.iter().any(|b| {
        b.kind == BlobKind::Bootstrap && b.locs.iter().any(|l| l.npu_addr == ARIES_IMEM_C0_GLOBAL)
    });
    let has_c1_global = all_blobs.iter().any(|b| {
        b.kind == BlobKind::Bootstrap && b.locs.iter().any(|l| l.npu_addr == ARIES_IMEM_C1_GLOBAL)
    });
    let has_global4 = has_c0_global
        && all_blobs.iter().any(|b| {
            b.kind == BlobKind::Bootstrap
                && b.locs
                    .iter()
                    .any(|l| l.npu_addr == ARIES_IMEM_C0_GLOBAL && (l.mode_mask & 0xf) == 3)
        });
    let has_global8 = has_c0_global
        && has_c1_global
        && all_blobs.iter().any(|b| {
            b.kind == BlobKind::Bootstrap
                && b.locs
                    .iter()
                    .any(|l| l.npu_addr == ARIES_IMEM_C1_GLOBAL && (l.mode_mask & 0xf) == 4)
        });

    match pref {
        VmMode::Single => Ok(LatencyExecMode::Single),
        VmMode::Global4 => Ok(LatencyExecMode::Global4),
        VmMode::Global8 => Ok(LatencyExecMode::Global8),
        VmMode::Auto => {
            if has_global8 && !has_single && !has_global4 {
                Ok(LatencyExecMode::Global8)
            } else if has_global4 && !has_single {
                Ok(LatencyExecMode::Global4)
            } else if has_single {
                Ok(LatencyExecMode::Single)
            } else if has_global8 || (has_c0_global && has_c1_global) {
                Ok(LatencyExecMode::Global8)
            } else if has_c0_global {
                Ok(LatencyExecMode::Global4)
            } else if bundle.cores.iter().any(|c| (c.mode_mask & 0xf) == 4) {
                Ok(LatencyExecMode::Global8)
            } else if bundle.cores.iter().any(|c| (c.mode_mask & 0xf) == 3) {
                Ok(LatencyExecMode::Global4)
            } else {
                Ok(LatencyExecMode::Single)
            }
        }
    }
}

fn pick_loc_for_mode(
    locs: &[mxcc_container::TargetLoc],
    target_nib: u32,
) -> Option<mxcc_container::TargetLoc> {
    locs.iter()
        .copied()
        .find(|l| (l.mode_mask & 0xf) == target_nib)
        .or_else(|| (locs.len() == 1).then_some(locs[0]))
}

fn find_min_ddr_addr(bundle: &Bundle, all_blobs: &[BinBlob]) -> Option<u64> {
    let mut min_addr: Option<u64> = None;
    let mut consider = |addr: u64| {
        if addr >= ARIES_DRAM_BASE_ADDR {
            min_addr = Some(min_addr.map_or(addr, |cur| cur.min(addr)));
        }
    };
    for t in bundle.inputs.iter().chain(&bundle.outputs) {
        for l in &t.locs {
            consider(l.npu_addr);
        }
    }
    for b in all_blobs {
        for l in &b.locs {
            consider(l.npu_addr);
        }
    }
    min_addr
}

#[cfg(test)]
mod tests {
    use mxcc_container::MmaEntry;
    use mxcc_target::{
        AriesGemmIsaKnobs, AriesGemmSpec, CoreMode, GeneratedProbe, compile_aries_gemm,
        generate_silicon_probe_suite,
    };
    use serde_json::json;

    use super::*;

    fn probe() -> GeneratedProbe {
        generate_silicon_probe_suite()
            .into_iter()
            .find(|probe| probe.name == "01a_dma_minimal")
            .unwrap()
    }

    fn a16_mxq() -> MxqFile {
        compile_aries_gemm(&AriesGemmSpec {
            name: "a16_input",
            m: 1,
            k: 256,
            n: 64,
            bits: 8,
            w_q: &[1; 256 * 64],
            w_scales: &[1.0; 64],
            bias: None,
            in_scale: 1.0 / 32_639.0,
            out_scale: 1.0 / 127.0,
            out_scales: None,
            mxq_version: 7,
            core_mode: CoreMode::Single,
            knobs: AriesGemmIsaKnobs::default().with_act_bits(16, 8),
        })
        .unwrap()
    }

    #[test]
    fn execute_loaded_rejects_overflowing_output_shape() {
        let mut probe = probe();
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        for padded_shape in [[65_536, 65_536, 65_536], [u32::MAX, u32::MAX, 2]] {
            probe.mxq.bundles[0].outputs[0].padded_shape = padded_shape;
            let mxq = MxqFile::parse(&probe.mxq.to_bytes()).unwrap();
            let mut prog = vm.load_mxq(&mxq).unwrap();
            let pages_before = vm.ddr.allocated_pages();
            let result = vm.execute_loaded(&mut prog, &[&probe.input_i8]);
            assert!(
                matches!(result, Err(SimError::Io(msg)) if msg.contains("output padded shape"))
            );
            assert_eq!(vm.ddr.allocated_pages(), pages_before);
        }
    }

    #[test]
    fn execute_loaded_rejects_oversized_input_shape() {
        let mut probe = probe();
        probe.mxq.bundles[0].inputs[0].padded_shape = [u32::MAX, 4, 4];
        let mxq = MxqFile::parse(&probe.mxq.to_bytes()).unwrap();
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog = vm.load_mxq(&mxq).unwrap();
        let pages_before = vm.ddr.allocated_pages();
        let result = vm.execute_loaded(&mut prog, &[&probe.input_i8]);
        assert!(matches!(result, Err(SimError::Io(msg)) if msg.contains("input padded shape")));
        assert_eq!(vm.ddr.allocated_pages(), pages_before);
    }

    #[test]
    fn execute_loaded_rejects_truncated_a16_input() {
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog = vm.load_mxq(&a16_mxq()).unwrap();
        prog.inputs[0].0.copy_map = None;

        let result = vm.execute_loaded(&mut prog, &[&[0i8; 256]]);
        assert!(
            matches!(&result, Err(SimError::Io(msg)) if msg.contains("requires 512 packed PL_HL_S8S8 bytes, got 256")),
            "{result:?}"
        );
    }

    #[test]
    fn execute_loaded_rejects_mismatched_a16_input_layout() {
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog = vm.load_mxq(&a16_mxq()).unwrap();
        let input = [0i8; 512];
        for (logical_shape, padded_shape, input_len) in [
            ([1, 1, 256], [1, 1, 384], 384),
            ([1, 2, 128], [1, 1, 512], 512),
        ] {
            let desc = &mut prog.inputs[0].0;
            desc.logical_shape = logical_shape;
            desc.padded_shape = padded_shape;

            let result = vm.execute_loaded(&mut prog, &[&input[..input_len]]);
            assert!(
                matches!(&result, Err(SimError::Io(msg)) if msg.contains("requires logical shape [M, 1, ")),
                "{result:?}"
            );
        }
    }

    #[test]
    fn load_mxq_defaults_and_validates_activation_widths() {
        let mut mxq = probe().mxq;
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        mxq.mma.clear();
        let prog = vm.load_mxq(&mxq).unwrap();
        assert_eq!((prog.in_act_bits, prog.out_act_bits), (8, 8));

        for (metadata, expected) in [
            (json!({}), (8, 8)),
            (json!({"mxcc_sim": {}}), (8, 8)),
            (json!({"mxcc_sim": {"in_act_bits": 16}}), (16, 8)),
            (json!({"mxcc_sim": {"out_act_bits": 16}}), (8, 16)),
            (
                json!({"mxcc_sim": {"in_act_bits": 8, "out_act_bits": 8}}),
                (8, 8),
            ),
        ] {
            mxq.mma = vec![MmaEntry::from_json(0x1fe0, &metadata)];
            let prog = vm.load_mxq(&mxq).unwrap();
            assert_eq!((prog.in_act_bits, prog.out_act_bits), expected);
        }

        for metadata in [
            json!({"mxcc_sim": {"in_act_bits": 12}}),
            json!({"mxcc_sim": {"out_act_bits": 264}}),
            json!({"mxcc_sim": {"out_act_bits": null}}),
            json!({"mxcc_sim": {"in_act_bits": "16"}}),
        ] {
            mxq.mma = vec![MmaEntry::from_json(0x1fe0, &metadata)];
            assert!(
                matches!(vm.load_mxq(&mxq), Err(SimError::Io(_))),
                "{metadata}"
            );
        }
    }

    #[test]
    fn execute_loaded_keeps_a8_layout_when_padding_matches_o16() {
        let mut probe = probe();
        probe.mxq.bundles[0].outputs[0].padded_shape = [1, 1, 128];
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        let result = vm.run_mxq_i8(&probe.mxq, &[&probe.input_i8]).unwrap();
        let output = &result.outputs[0];
        assert_eq!(output.out_act_bits, 8);
        assert_eq!(output.data_i8, probe.expected_i8);
        assert_eq!(output.to_i16(), None);
        let expected: Vec<_> = probe.expected_i8.into_iter().map(f32::from).collect();
        assert_eq!(output.to_f32(), expected);
    }

    #[test]
    fn execute_loaded_rejects_mismatched_o16_layout() {
        let mut probe = probe();
        probe.mxq.mma[0] = MmaEntry::from_json(0x1fe0, &json!({"mxcc_sim": {"out_act_bits": 16}}));
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        for (logical, padded) in [([1, 1, 64], [1, 1, 64]), ([1, 2, 32], [1, 1, 128])] {
            let desc = &mut probe.mxq.bundles[0].outputs[0];
            desc.logical_shape = logical;
            desc.padded_shape = padded;
            let result = vm.run_mxq_i8(&probe.mxq, &[&probe.input_i8]);
            assert!(matches!(result, Err(SimError::Io(msg)) if msg.contains("O16 output")));
        }
    }

    #[test]
    fn g2_probe_suite_cold_and_warm_match_golden_bytes_in_vm() {
        let probes = mxcc_target::generate_g2_probe_suite();
        assert_eq!(probes.len(), 34);
        let mut verified = 0usize;
        for p in &probes {
            let rep = crate::validate_container(&p.mxq);
            assert!(
                rep.is_ok(),
                "G2 probe {} failed static validation: {:?}",
                p.id,
                rep.errors().collect::<Vec<_>>()
            );
            let mut vm = AriesVm::new(VmConfig::default()).unwrap();
            let mut prog = vm.load_mxq(&p.mxq).unwrap_or_else(|e| {
                panic!("load_mxq failed on G2 probe {}: {e}", p.id);
            });
            let in_i8: Vec<i8> = p.raw_input.iter().map(|&b| b as i8).collect();
            let exp_i8: Vec<i8> = p.raw_expected.iter().map(|&b| b as i8).collect();
            for pass in ["cold", "warm"] {
                let res = vm.execute_loaded(&mut prog, &[&in_i8]).unwrap_or_else(|e| {
                    panic!("execute_loaded ({pass}) failed on G2 probe {}: {e}", p.id);
                });
                assert_eq!(
                    res.outputs[0].data_i8, exp_i8,
                    "G2 probe {} ({pass}) output mismatch in AriesVm",
                    p.id
                );
            }
            verified += 1;
        }
        assert_eq!(verified, 34);
    }

    #[test]
    fn dual_variant_global8_4bank_mxqv8_matches_decode_and_prefill_bit_exact() {
        let (k, n, m_batch) = (256usize, 512usize, 32usize);
        let w_q: Vec<i8> = (0..n * k)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(11)) % 19) as i8) - 9)
            .collect();
        let w_scales = vec![0.02f32; n];
        let out_scales = vec![0.005f32; n];
        let spec = mxcc_target::AriesGemmSpec {
            name: "g2_dual_g8_w8a16",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 1.0 / 32_639.0,
            out_scale: 0.005,
            out_scales: Some(&out_scales),
            mxq_version: 8,
            core_mode: mxcc_target::CoreMode::Global8,
            knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let single_var = mxcc_target::compile_aries_gemm(&spec).unwrap();
        let dual_var = mxcc_target::compile_aries_gemm_variants(
            &spec,
            &[m_batch],
            mxcc_target::BatchedGemmKnobs::default(),
        )
        .unwrap();

        // Zero duplicate weight bytes vs single-variant Global8 carrier.
        let single_w_bytes: usize = single_var.bundles[0]
            .blobs
            .iter()
            .filter(|b| b.kind == BlobKind::Weights)
            .map(|b| b.data.len())
            .sum();
        let dual_w_bytes: usize = dual_var.bundles[0]
            .blobs
            .iter()
            .filter(|b| b.kind == BlobKind::Weights)
            .map(|b| b.data.len())
            .sum();
        assert_eq!(dual_w_bytes, single_w_bytes);

        // Static validation must pass with 0 errors and 0 warnings.
        let rep = crate::validate_container(&dual_var);
        assert!(
            rep.is_ok(),
            "dual-variant MXQv8 failed validation: {:?}",
            rep.errors().collect::<Vec<_>>()
        );

        // Build M_batch distinct A16 input rows (PL_HL_S8S8: 128 B per 64-ch tile).
        let row_in_bytes = (k / 64) * 128;
        let row_out_bytes = (n / 64) * 128;
        let mut all_in = vec![0i8; m_batch * row_in_bytes];
        for r in 0..m_batch {
            for b in 0..row_in_bytes {
                all_in[r * row_in_bytes + b] = (((r * 13 + b * 7 + 3) % 23) as i8) - 11;
            }
        }

        // Execute decode_m1 variant independently for each of the 32 rows.
        let mut vm_dec = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog_dec = vm_dec.load_mxq_variant(&dual_var, 1).unwrap();
        let mut expected_all_out = Vec::with_capacity(m_batch * row_out_bytes);
        for r in 0..m_batch {
            let row_slice = &all_in[r * row_in_bytes..(r + 1) * row_in_bytes];
            let res = vm_dec.execute_loaded(&mut prog_dec, &[row_slice]).unwrap();
            expected_all_out.extend_from_slice(&res.outputs[0].data_i8);
        }

        let all_in_u8: Vec<u8> = all_in.iter().map(|&b| b as u8).collect();
        let packed_u8 = mxcc_target::pack_batched_activations_planar_tile_major(
            &all_in_u8,
            m_batch,
            k / 64,
            true,
            32,
        );
        let packed_i8: Vec<i8> = packed_u8.into_iter().map(|b| b as i8).collect();

        // Execute prefill_m32 variant (cold and warm) on the EXACT SAME dual-variant carrier.
        let mut vm_pre = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog_pre = vm_pre.load_mxq_variant(&dual_var, m_batch).unwrap();
        for pass in ["cold", "warm"] {
            let res = vm_pre.execute_loaded(&mut prog_pre, &[&packed_i8]).unwrap();
            let got_u8: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
            let unpacked_u8 = mxcc_target::unpack_batched_output_planar_per_oc_tile(
                &got_u8,
                m_batch,
                n / 64,
                true,
            );
            let unpacked_i8: Vec<i8> = unpacked_u8.into_iter().map(|b| b as i8).collect();
            assert_eq!(
                unpacked_i8, expected_all_out,
                "dual-variant Global8 prefill_m32 ({pass}) must match 32x decode_m1 bit-exact"
            );
        }
        for bank in 0..4 {
            assert!(
                vm_pre.ddr.bank_stats()[bank].read_bytes > 0,
                "Global8 prefill_m32 must read DDR bank {bank}"
            );
        }

        // Odd k_tiles = 3 (K = 192) must match 8x decode_m1 bit-exact.
        let k_odd = 192usize;
        let n_odd = 512usize;
        let m_odd = 8usize;
        let w_odd: Vec<i8> = (0..n_odd * k_odd)
            .map(|i| (((i * 23 + 11) % 15) as i8) - 7)
            .collect();
        let w_odd_scales = vec![0.02f32; n_odd];
        let out_odd_scales = vec![0.05f32; n_odd];
        let spec_odd = mxcc_target::AriesGemmSpec {
            name: "g8_dual_var_odd_ktiles",
            m: 1,
            k: k_odd,
            n: n_odd,
            bits: 8,
            w_q: &w_odd,
            w_scales: &w_odd_scales,
            bias: None,
            in_scale: 0.01,
            out_scale: 0.05,
            out_scales: Some(&out_odd_scales),
            mxq_version: 8,
            core_mode: mxcc_target::CoreMode::Global8,
            knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let dual_odd = mxcc_target::compile_aries_gemm_variants(
            &spec_odd,
            &[m_odd],
            mxcc_target::BatchedGemmKnobs::default(),
        )
        .unwrap();
        assert!(crate::validate_container(&dual_odd).is_ok());
        let row_in_odd = (k_odd / 64) * 128;
        let row_out_odd = (n_odd / 64) * 128;
        let mut all_in_odd = vec![0i8; m_odd * row_in_odd];
        for r in 0..m_odd {
            for b in 0..row_in_odd {
                all_in_odd[r * row_in_odd + b] = (((r * 19 + b * 5 + 1) % 21) as i8) - 10;
            }
        }
        let mut vm_odd_dec = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog_odd_dec = vm_odd_dec.load_mxq_variant(&dual_odd, 1).unwrap();
        let mut exp_odd = Vec::with_capacity(m_odd * row_out_odd);
        for r in 0..m_odd {
            let res = vm_odd_dec
                .execute_loaded(
                    &mut prog_odd_dec,
                    &[&all_in_odd[r * row_in_odd..(r + 1) * row_in_odd]],
                )
                .unwrap();
            exp_odd.extend_from_slice(&res.outputs[0].data_i8);
        }
        let all_in_u8: Vec<u8> = all_in_odd.iter().map(|&b| b as u8).collect();
        let packed_u8 = mxcc_target::pack_batched_activations_planar_tile_major(
            &all_in_u8,
            m_odd,
            k_odd / 64,
            true,
            32,
        );
        let packed_i8: Vec<i8> = packed_u8.into_iter().map(|b| b as i8).collect();
        let mut vm_odd_pre = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog_odd_pre = vm_odd_pre.load_mxq_variant(&dual_odd, m_odd).unwrap();
        let res_odd = vm_odd_pre
            .execute_loaded(&mut prog_odd_pre, &[&packed_i8])
            .unwrap();
        let got_odd_u8: Vec<u8> = res_odd.outputs[0]
            .data_i8
            .iter()
            .map(|&b| b as u8)
            .collect();
        let unp_odd_i8: Vec<i8> = mxcc_target::unpack_batched_output_planar_per_oc_tile(
            &got_odd_u8,
            m_odd,
            n_odd / 64,
            true,
        )
        .into_iter()
        .map(|b| b as i8)
        .collect();
        assert_eq!(
            unp_odd_i8, exp_odd,
            "odd k_tiles=3 PlanarTileMajor prefill_m8 must match 8x decode_m1 bit-exact"
        );

        // Multi-super-chunk K = 2176 (k_tiles = 34 = 32 + 2) in BOTH W8A16->O16 and W4A16->O16.
        for bits in [8u8, 4u8] {
            let k_big = 2176usize;
            let n_big = 512usize;
            let m_big = 16usize;
            let w_big: Vec<i8> = (0..n_big * k_big)
                .map(|i| {
                    if bits == 4 {
                        (((i * 17 + 5) % 13) as i8) - 6
                    } else {
                        (((i * 29 + 3) % 19) as i8) - 9
                    }
                })
                .collect();
            let w_big_scales = vec![0.02f32; n_big];
            let out_big_scales = vec![0.05f32; n_big];
            let spec_big = mxcc_target::AriesGemmSpec {
                name: "g8_dual_var_multi_superchunk",
                m: 1,
                k: k_big,
                n: n_big,
                bits,
                w_q: &w_big,
                w_scales: &w_big_scales,
                bias: None,
                in_scale: 0.01,
                out_scale: 0.05,
                out_scales: Some(&out_big_scales),
                mxq_version: 8,
                core_mode: mxcc_target::CoreMode::Global8,
                knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
            };
            let dual_big = mxcc_target::compile_aries_gemm_variants(
                &spec_big,
                &[m_big],
                mxcc_target::BatchedGemmKnobs::default(),
            )
            .unwrap();
            assert!(crate::validate_container(&dual_big).is_ok());

            let row_in_big = (k_big / 64) * 128;
            let row_out_big = (n_big / 64) * 128;
            let mut all_in_big = vec![0i8; m_big * row_in_big];
            for r in 0..m_big {
                for b in 0..row_in_big {
                    all_in_big[r * row_in_big + b] = (((r * 13 + b * 7 + 1) % 17) as i8) - 8;
                }
            }

            let mut vm_dec = AriesVm::new(VmConfig::default()).unwrap();
            let mut prog_dec = vm_dec.load_mxq_variant(&dual_big, 1).unwrap();
            let mut exp_big = Vec::with_capacity(m_big * row_out_big);
            for r in 0..m_big {
                let res = vm_dec
                    .execute_loaded(
                        &mut prog_dec,
                        &[&all_in_big[r * row_in_big..(r + 1) * row_in_big]],
                    )
                    .unwrap();
                exp_big.extend_from_slice(&res.outputs[0].data_i8);
            }

            let all_in_u8: Vec<u8> = all_in_big.iter().map(|&b| b as u8).collect();
            let packed_u8 = mxcc_target::pack_batched_activations_planar_tile_major(
                &all_in_u8,
                m_big,
                k_big / 64,
                true,
                32,
            );
            let packed_i8: Vec<i8> = packed_u8.into_iter().map(|b| b as i8).collect();

            let mut vm_pre = AriesVm::new(VmConfig::default()).unwrap();
            let mut prog_pre = vm_pre.load_mxq_variant(&dual_big, m_big).unwrap();
            for pass in ["cold", "warm"] {
                let res = vm_pre.execute_loaded(&mut prog_pre, &[&packed_i8]).unwrap();
                let got_u8: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
                let unp_i8: Vec<i8> = mxcc_target::unpack_batched_output_planar_per_oc_tile(
                    &got_u8,
                    m_big,
                    n_big / 64,
                    true,
                )
                .into_iter()
                .map(|b| b as i8)
                .collect();
                assert_eq!(
                    unp_i8, exp_big,
                    "multi-superchunk K=2176 W{bits}A16O16 ({pass}) must match 16x decode_m1 bit-exact"
                );
            }
        }
    }

    #[test]
    fn dual_variant_global8_k6144_m32_actsram_reload_matches_decode_bit_exact() {
        let k = 6144usize;
        let n = 512usize;
        let m = 32usize;
        let w_q: Vec<i8> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 19) as i8) - 9)
            .collect();
        let w_scales = vec![0.02f32; n];
        let out_scales = vec![0.05f32; n];
        let spec = mxcc_target::AriesGemmSpec {
            name: "g8_k6144_m32_kreload",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 0.01,
            out_scale: 0.05,
            out_scales: Some(&out_scales),
            mxq_version: 8,
            core_mode: mxcc_target::CoreMode::Global8,
            knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let dual = mxcc_target::compile_aries_gemm_variants(
            &spec,
            &[m],
            mxcc_target::BatchedGemmKnobs::default(),
        )
        .expect("compile dual K=6144");
        assert!(crate::validate_container(&dual).is_ok());

        let row_in = (k / 64) * 128;
        let row_out = (n / 64) * 128;
        let mut all_in = vec![0i8; m * row_in];
        for r in 0..m {
            for b in 0..row_in {
                all_in[r * row_in + b] = (((r * 17 + b * 5 + 3) % 15) as i8) - 7;
            }
        }
        let mut vm_dec = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog_dec = vm_dec.load_mxq_variant(&dual, 1).unwrap();
        let mut exp_all = Vec::with_capacity(m * row_out);
        for r in 0..m {
            let res = vm_dec
                .execute_loaded(&mut prog_dec, &[&all_in[r * row_in..(r + 1) * row_in]])
                .unwrap();
            exp_all.extend_from_slice(&res.outputs[0].data_i8);
        }

        let k_super_lim = mxcc_target::batched_super_chunk_lim(
            m as u32,
            128,
            spec.knobs.max_k_tiles_per_super_chunk,
        ) as usize;
        assert_eq!(k_super_lim, 32);
        let all_in_u8: Vec<u8> = all_in.iter().map(|&b| b as u8).collect();
        let packed_i8: Vec<i8> = mxcc_target::pack_batched_activations_planar_tile_major(
            &all_in_u8,
            m,
            k / 64,
            true,
            k_super_lim,
        )
        .into_iter()
        .map(|b| b as i8)
        .collect();

        let mut vm_pre = AriesVm::new(VmConfig::default()).unwrap();
        let mut prog_pre = vm_pre.load_mxq_variant(&dual, m).unwrap();
        for pass in ["cold", "warm"] {
            let res = vm_pre.execute_loaded(&mut prog_pre, &[&packed_i8]).unwrap();
            let got_u8: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
            let unp_i8: Vec<i8> =
                mxcc_target::unpack_batched_output_planar_per_oc_tile(&got_u8, m, n / 64, true)
                    .into_iter()
                    .map(|b| b as i8)
                    .collect();
            assert_eq!(
                unp_i8, exp_all,
                "K=6144 M=32 ActSRAM K-reload ({pass}) must match 32x decode_m1 bit-exact"
            );
        }
    }

    #[test]
    fn a16_split_weight_reload_above_m64_matches_decode_bit_exact_across_k_and_m() {
        // 1. Minimal reproducer from G2 review: M=128, K=2048, N=64, W4 & W8, A16/O16, W[0,64]=1,
        // x[r,64] = 1 + r % 6 -> first 4 decode & batched outputs must both be [1, 2, 3, 4].
        for bits in [4u8, 8u8] {
            let (m, k, n) = (128usize, 2048usize, 64usize);
            let mut w_q = vec![0i8; n * k];
            w_q[64] = 1; // W[0, 64] = 1 (K-tile 1 -> odd pass)
            let w_scales = vec![1.0f32; n];
            let out_scales = vec![1.0f32; n];
            let spec = mxcc_target::AriesGemmSpec {
                name: "a16_split_small",
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0,
                out_scale: 1.0,
                out_scales: Some(&out_scales),
                mxq_version: 8,
                core_mode: mxcc_target::CoreMode::Single,
                knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
            };
            let dual = mxcc_target::compile_aries_gemm_variants(
                &spec,
                &[m],
                mxcc_target::BatchedGemmKnobs::default(),
            )
            .expect("compile split small");
            assert!(crate::validate_container(&dual).is_ok());

            let row_in = (k / 64) * 128;
            let mut all_in = vec![0i8; m * row_in];
            for r in 0..m {
                let v = (1 + (r % 6)) as i32;
                let (hi, lo) = mxcc_quant::encode_a16_s8s8_lane(v);
                // K-tile 1, lane 0: tile byte offset = 1*128, HI at +0, LO at +64
                all_in[r * row_in + 128] = hi;
                all_in[r * row_in + 128 + 64] = lo;
            }
            let all_in_u8: Vec<u8> = all_in.iter().map(|&b| b as u8).collect();
            let packed_i8: Vec<i8> = mxcc_target::pack_batched_activations_planar_tile_major(
                &all_in_u8,
                m,
                k / 64,
                true,
                16,
            )
            .into_iter()
            .map(|b| b as i8)
            .collect();

            let mut vm_pre = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
            let mut prog_pre = vm_pre.load_mxq_variant(&dual, m).unwrap();
            for pass in ["cold", "warm"] {
                let res = vm_pre.execute_loaded(&mut prog_pre, &[&packed_i8]).unwrap();
                let got_u8: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
                let unp =
                    mxcc_target::unpack_batched_output_planar_per_oc_tile(&got_u8, m, 1, true);
                let first4: Vec<i32> = (0..4)
                    .map(|r| {
                        mxcc_quant::decode_a16_s8s8_lane(
                            unp[r * 128] as i8,
                            unp[r * 128 + 64] as i8,
                        )
                    })
                    .collect();
                assert_eq!(first4, vec![1, 2, 3, 4], "W{bits} M=128 variants {pass}");
            }

            let standalone_spec = mxcc_target::AriesGemmSpec { m, ..spec };
            let standalone = mxcc_target::compile_aries_gemm_batched(
                &standalone_spec,
                &mxcc_target::BatchedGemmKnobs::default(),
            )
            .expect("compile split small standalone batched");
            assert!(crate::validate_container(&standalone).is_ok());
            let mut vm_sb = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
            let mut prog_sb = vm_sb.load_mxq(&standalone).unwrap();
            for pass in ["cold", "warm"] {
                let res = vm_sb.execute_loaded(&mut prog_sb, &[&packed_i8]).unwrap();
                let got_u8: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
                let unp =
                    mxcc_target::unpack_batched_output_planar_per_oc_tile(&got_u8, m, 1, true);
                let first4: Vec<i32> = (0..4)
                    .map(|r| {
                        mxcc_quant::decode_a16_s8s8_lane(
                            unp[r * 128] as i8,
                            unp[r * 128 + 64] as i8,
                        )
                    })
                    .collect();
                assert_eq!(first4, vec![1, 2, 3, 4], "W{bits} M=128 batched {pass}");
            }
        }

        // 2. Global8 W8/A16/O16 K=2048 N=512 across M in [64, 65, 96, 128] + odd/multi-block
        // boundaries K in [1088, 2049, 6144] across W4 & W8, cold and warm.
        let cases: &[(mxcc_target::CoreMode, u8, usize, usize, &[usize])] = &[
            (
                mxcc_target::CoreMode::Global8,
                8,
                2048,
                512,
                &[64, 65, 96, 128],
            ),
            (mxcc_target::CoreMode::Global8, 4, 2048, 512, &[65, 128]),
            (mxcc_target::CoreMode::Single, 8, 1088, 64, &[65, 128]),
            (mxcc_target::CoreMode::Single, 4, 1088, 64, &[128]),
            (mxcc_target::CoreMode::Single, 8, 2049, 65, &[65, 128]),
            (mxcc_target::CoreMode::Global8, 8, 6144, 512, &[65, 96, 128]),
        ];
        for &(mode, bits, k, n, ms) in cases {
            let k_tiles = k.div_ceil(64);
            let oc_tiles = n.div_ceil(64);
            let mut w_q = vec![0i8; n * k];
            let w_mod = if bits == 4 { 7i32 } else { 13i32 };
            let w_off = if bits == 4 { 3i32 } else { 6i32 };
            for j in 0..n {
                for t in 0..k_tiles {
                    let col = 64 * t + (j % 64);
                    if col < k {
                        w_q[j * k + col] = (((5 * j + 11 * t) as i32) % w_mod - w_off) as i8;
                    }
                }
            }
            let w_scales = vec![1.0f32; n];
            let out_scales = vec![2.0f32; n];
            let spec = mxcc_target::AriesGemmSpec {
                name: "a16_split_matrix",
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0,
                out_scale: 2.0,
                out_scales: Some(&out_scales),
                mxq_version: 8,
                core_mode: mode,
                knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
            };
            let dual = mxcc_target::compile_aries_gemm_variants(
                &spec,
                ms,
                mxcc_target::BatchedGemmKnobs::default(),
            )
            .expect("compile split matrix");
            let report = crate::validate_container(&dual);
            // The partial second output tile exercises numerics outside rule 5b.
            if k == 2049 {
                assert!(!report.is_ok() && report.errors().all(|e| e.message.contains("rule 5b")));
            } else {
                assert!(report.is_ok(), "{:?}", report.findings);
            }

            let max_m = *ms.last().unwrap();
            let row_in = k_tiles * 128;
            let row_out = oc_tiles * 128;
            let mut all_in = vec![0i8; max_m * row_in];
            for r in 0..max_m {
                for i in 0..k {
                    let v = ((3 * (r + 1) + 5 * (i / 64) + 13 * (i % 64)) as i32) % 9 - 4;
                    let (hi, lo) = mxcc_quant::encode_a16_s8s8_lane(v);
                    let t = i / 64;
                    let lane = i % 64;
                    all_in[r * row_in + t * 128 + lane] = hi;
                    all_in[r * row_in + t * 128 + 64 + lane] = lo;
                }
            }
            let mut vm_dec = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
            let mut prog_dec = vm_dec.load_mxq_variant(&dual, 1).unwrap();
            let mut dec_rows = Vec::with_capacity(max_m * row_out);
            for r in 0..max_m {
                let res = vm_dec
                    .execute_loaded(&mut prog_dec, &[&all_in[r * row_in..(r + 1) * row_in]])
                    .unwrap();
                dec_rows.extend_from_slice(&res.outputs[0].data_i8);
            }

            for &m in ms {
                let in_u8: Vec<u8> = all_in[..m * row_in].iter().map(|&b| b as u8).collect();
                let packed_i8: Vec<i8> = mxcc_target::pack_batched_activations_planar_tile_major(
                    &in_u8, m, k_tiles, true, 32,
                )
                .into_iter()
                .map(|b| b as i8)
                .collect();
                let exp_u8: Vec<u8> = dec_rows[..m * row_out].iter().map(|&b| b as u8).collect();
                let exp_planar: Vec<i8> =
                    mxcc_target::pack_batched_output_planar_per_oc_tile(&exp_u8, m, oc_tiles, true)
                        .into_iter()
                        .map(|b| b as i8)
                        .collect();
                let mut vm_pre = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
                let mut prog_pre = vm_pre.load_mxq_variant(&dual, m).unwrap();
                for pass in ["cold", "warm"] {
                    let res = vm_pre.execute_loaded(&mut prog_pre, &[&packed_i8]).unwrap();
                    assert_eq!(
                        res.outputs[0].data_i8, exp_planar,
                        "mismatch mode={mode:?} W{bits} K={k} N={n} M={m} ({pass})"
                    );
                }
            }
        }
    }

    #[test]
    fn vm_load_mxq_variant_batched_planar_io_all_width_combos_aligned_and_partial() {
        // 1. Exact review reproducer: W8 M=4 K=N=64, W[0,0]=1, first-column [1,2,3,4],
        // verifying A8/O16, A16/O8, A8/O8, A16/O16 via public load_mxq_variant + execute_loaded.
        for &(in_b, out_b) in &[(8u8, 16u8), (16, 8), (8, 8), (16, 16)] {
            let (m, k, n) = (4usize, 64usize, 64usize);
            let mut w_q = vec![0i8; n * k];
            w_q[0] = 1;
            let w_scales = vec![1.0f32; n];
            let out_scales = vec![1.0f32; n];
            let spec = mxcc_target::AriesGemmSpec {
                name: "vm_planar_small",
                m: 1,
                k,
                n,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0,
                out_scale: 1.0,
                out_scales: Some(&out_scales),
                mxq_version: 8,
                core_mode: mxcc_target::CoreMode::Single,
                knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(in_b, out_b),
            };
            let dual = mxcc_target::compile_aries_gemm_variants(
                &spec,
                &[m],
                mxcc_target::BatchedGemmKnobs::default(),
            )
            .expect("compile small planar");

            let in_tile_bytes = if in_b == 16 { 128 } else { 64 };
            let mut row_in = vec![0u8; m * in_tile_bytes];
            for r in 0..m {
                let v = (r + 1) as i32;
                if in_b == 16 {
                    let (hi, lo) = mxcc_quant::encode_a16_s8s8_lane(v);
                    row_in[r * 128] = hi as u8;
                    row_in[r * 128 + 64] = lo as u8;
                } else {
                    row_in[r * 64] = (v as i8) as u8;
                }
            }
            let packed_i8: Vec<i8> = mxcc_target::pack_batched_activations_planar_tile_major(
                &row_in,
                m,
                1,
                in_b == 16,
                32,
            )
            .into_iter()
            .map(|b| b as i8)
            .collect();

            let mut vm = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
            let mut prog = vm.load_mxq_variant(&dual, m).unwrap();
            assert!(prog.batched_planar_io);
            // Truncated input MUST be rejected cleanly.
            assert!(vm.execute_loaded(&mut prog, &[&packed_i8[..64]]).is_err());

            for pass in ["cold", "warm"] {
                let res = vm.execute_loaded(&mut prog, &[&packed_i8]).unwrap();
                let raw_u8: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
                let unp = mxcc_target::unpack_batched_output_planar_per_oc_tile(
                    &raw_u8,
                    m,
                    1,
                    out_b == 16,
                );
                let got: Vec<i32> = (0..m)
                    .map(|r| {
                        if out_b == 16 {
                            mxcc_quant::decode_a16_s8s8_lane(
                                unp[r * 128] as i8,
                                unp[r * 128 + 64] as i8,
                            )
                        } else {
                            i32::from(unp[r * 64] as i8)
                        }
                    })
                    .collect();
                assert_eq!(got, vec![1, 2, 3, 4], "A{in_b}/O{out_b} {pass}");
            }
        }

        // 2. All 8 (W4/W8) x (A8/A16) x (O8/O16) combos on aligned (128x128) and partial (65x65)
        // tiles at M=4, cold & warm, through public load_mxq_variant + execute_loaded.
        for &(k, n) in &[(128usize, 128usize), (65, 65)] {
            let k_tiles = k.div_ceil(64);
            let oc_tiles = n.div_ceil(64);
            let m = 4usize;
            for bits in [4u8, 8u8] {
                let w_q: Vec<i8> = (0..n * k)
                    .map(|i| {
                        let m_val = if bits == 4 { 7i32 } else { 11i32 };
                        let off = if bits == 4 { 3i32 } else { 5i32 };
                        (((i * 19 + 5) as i32) % m_val - off) as i8
                    })
                    .collect();
                let w_scales = vec![0.05f32; n];
                let out_scales = vec![0.10f32; n];
                for in_b in [8u8, 16u8] {
                    for out_b in [8u8, 16u8] {
                        let spec = mxcc_target::AriesGemmSpec {
                            name: "vm_planar_8way",
                            m: 1,
                            k,
                            n,
                            bits,
                            w_q: &w_q,
                            w_scales: &w_scales,
                            bias: None,
                            in_scale: 0.04,
                            out_scale: 0.10,
                            out_scales: Some(&out_scales),
                            mxq_version: 8,
                            core_mode: mxcc_target::CoreMode::Single,
                            knobs: mxcc_target::AriesGemmIsaKnobs::default()
                                .with_act_bits(in_b, out_b),
                        };
                        let dual = mxcc_target::compile_aries_gemm_variants(
                            &spec,
                            &[m],
                            mxcc_target::BatchedGemmKnobs::default(),
                        )
                        .expect("compile 8way");

                        let in_tile_b = if in_b == 16 { 128 } else { 64 };
                        let out_tile_b = if out_b == 16 { 128 } else { 64 };
                        let row_in_pad = k_tiles * in_tile_b;
                        let mut all_in_pad = vec![0u8; m * row_in_pad];
                        let mut dec_inputs: Vec<Vec<i8>> = Vec::with_capacity(m);
                        for r in 0..m {
                            let mut log_row = vec![0i8; k];
                            for i in 0..k {
                                let v = ((r * 7 + i * 3 + 1) as i32 % 15) - 7;
                                if in_b == 16 {
                                    let (hi, lo) = mxcc_quant::encode_a16_s8s8_lane(v * 3);
                                    let t = i / 64;
                                    let lane = i % 64;
                                    all_in_pad[r * row_in_pad + t * 128 + lane] = hi as u8;
                                    all_in_pad[r * row_in_pad + t * 128 + 64 + lane] = lo as u8;
                                } else {
                                    all_in_pad[r * row_in_pad + i] = (v as i8) as u8;
                                    log_row[i] = v as i8;
                                }
                            }
                            if in_b == 16 {
                                dec_inputs.push(
                                    all_in_pad[r * row_in_pad..(r + 1) * row_in_pad]
                                        .iter()
                                        .map(|&b| b as i8)
                                        .collect(),
                                );
                            } else {
                                dec_inputs.push(log_row);
                            }
                        }

                        // Reference: M independent decode runs -> pack padded output rows planar.
                        let mut vm_dec =
                            AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
                        let mut prog_dec = vm_dec.load_mxq_variant(&dual, 1).unwrap();
                        let row_out_pad = oc_tiles * out_tile_b;
                        let mut dec_pad_u8 = vec![0u8; m * row_out_pad];
                        for (r, inp) in dec_inputs.iter().enumerate() {
                            let res = vm_dec.execute_loaded(&mut prog_dec, &[inp]).unwrap();
                            for (idx, &b) in res.outputs[0].data_i8.iter().enumerate() {
                                dec_pad_u8[r * row_out_pad + idx] = b as u8;
                            }
                        }
                        let exp_planar: Vec<i8> =
                            mxcc_target::pack_batched_output_planar_per_oc_tile(
                                &dec_pad_u8,
                                m,
                                oc_tiles,
                                out_b == 16,
                            )
                            .into_iter()
                            .map(|b| b as i8)
                            .collect();

                        let packed_in_i8: Vec<i8> =
                            mxcc_target::pack_batched_activations_planar_tile_major(
                                &all_in_pad,
                                m,
                                k_tiles,
                                in_b == 16,
                                32,
                            )
                            .into_iter()
                            .map(|b| b as i8)
                            .collect();

                        let mut vm_pre =
                            AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
                        let mut prog_pre = vm_pre.load_mxq_variant(&dual, m).unwrap();
                        for pass in ["cold", "warm"] {
                            let res = vm_pre
                                .execute_loaded(&mut prog_pre, &[&packed_in_i8])
                                .unwrap();
                            assert_eq!(
                                res.outputs[0].data_i8, exp_planar,
                                "8-way mismatch K={k} N={n} W{bits}A{in_b}O{out_b} ({pass})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a16_saturation_order_matches_decode_across_m1_to_m128_single_and_global8() {
        // Reproduces G2-R2 saturating i30 reduction-order case:
        // K=2048, tiles 0,1,2,30 filled with x=30000; W[0]=+127 on tiles 0,2,30 and -127 on tile 1;
        // output scale 32768, no bias -> exact decode order (0,2,30 then 1) yields 8943 for EVERY
        // M in [1, 4, 64, 65, 96, 128] on both Single N=64 and Global8 N=512 (variants + standalone).
        for &(mode, n) in &[
            (mxcc_target::CoreMode::Single, 64usize),
            (mxcc_target::CoreMode::Global8, 512usize),
        ] {
            let k = 2048usize;
            let k_tiles = k / 64;
            let oc_tiles = n / 64;
            let mut w_q = vec![0i8; n * k];
            for c in 0..64 {
                w_q[c] = 127; // tile 0
                w_q[64 + c] = -127; // tile 1
                w_q[2 * 64 + c] = 127; // tile 2
                w_q[30 * 64 + c] = 127; // tile 30
            }
            let w_scales = vec![1.0f32; n];
            let out_scales = vec![32768.0f32; n];
            let spec = mxcc_target::AriesGemmSpec {
                name: "sat_order",
                m: 1,
                k,
                n,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0,
                out_scale: 32768.0,
                out_scales: Some(&out_scales),
                mxq_version: 8,
                core_mode: mode,
                knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
            };
            let prefill_ms = [4usize, 64, 65, 96, 128];
            let dual = mxcc_target::compile_aries_gemm_variants(
                &spec,
                &prefill_ms,
                mxcc_target::BatchedGemmKnobs::default(),
            )
            .expect("compile sat_order variants");
            let vrep = crate::validate_container(&dual);
            assert!(
                vrep.is_ok(),
                "validate sat_order failed: {:?}",
                vrep.findings
            );

            // Build one M=1 input row with 30000 in all 64 lanes of tiles 0, 1, 2, 30.
            let (hi30k, lo30k) = mxcc_quant::encode_a16_s8s8_lane(30_000);
            let row_in_bytes = k_tiles * 128;
            let mut one_row = vec![0u8; row_in_bytes];
            for kt in [0usize, 1, 2, 30] {
                for c in 0..64 {
                    one_row[kt * 128 + c] = hi30k as u8;
                    one_row[kt * 128 + 64 + c] = lo30k as u8;
                }
            }
            let one_row_i8: Vec<i8> = one_row.iter().map(|&b| b as i8).collect();
            let mut vm_dec = AriesVm::new(VmConfig::default()).unwrap();
            let mut prog_dec = vm_dec.load_mxq_variant(&dual, 1).unwrap();
            let res_dec = vm_dec
                .execute_loaded(&mut prog_dec, &[&one_row_i8])
                .unwrap();
            let dec_val = mxcc_quant::decode_a16_s8s8_lane(
                res_dec.outputs[0].data_i8[0],
                res_dec.outputs[0].data_i8[64],
            );
            assert_eq!(dec_val, 8943, "decode reference for {mode:?}");

            for &m in &prefill_ms {
                let mut all_in = Vec::with_capacity(m * row_in_bytes);
                for _ in 0..m {
                    all_in.extend_from_slice(&one_row);
                }
                let packed_i8: Vec<i8> = mxcc_target::pack_batched_activations_planar_tile_major(
                    &all_in, m, k_tiles, true, 32,
                )
                .into_iter()
                .map(|b| b as i8)
                .collect();

                // Check multi-variant entry point cold & warm.
                let mut vm_pre = AriesVm::new(VmConfig::default()).unwrap();
                let mut prog_pre = vm_pre.load_mxq_variant(&dual, m).unwrap();
                for pass in ["cold", "warm"] {
                    let res = vm_pre.execute_loaded(&mut prog_pre, &[&packed_i8]).unwrap();
                    let got_u8: Vec<u8> = res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
                    let unp = mxcc_target::unpack_batched_output_planar_per_oc_tile(
                        &got_u8, m, oc_tiles, true,
                    );
                    for r in 0..m {
                        let got = mxcc_quant::decode_a16_s8s8_lane(
                            unp[r * oc_tiles * 128] as i8,
                            unp[r * oc_tiles * 128 + 64] as i8,
                        );
                        assert_eq!(
                            got, 8943,
                            "{mode:?} variants M={m} row={r} ({pass}) saturation order drifted"
                        );
                    }
                }

                // Check standalone `compile_aries_gemm_batched` entry point cold & warm.
                if mode == mxcc_target::CoreMode::Single && matches!(m, 65 | 128) {
                    let sb_spec = mxcc_target::AriesGemmSpec { m, ..spec };
                    let sb = mxcc_target::compile_aries_gemm_batched(
                        &sb_spec,
                        &mxcc_target::BatchedGemmKnobs::default(),
                    )
                    .expect("compile standalone sat_order");
                    assert!(crate::validate_container(&sb).is_ok());
                    let mut vm_sb = AriesVm::new(VmConfig::default()).unwrap();
                    let mut prog_sb = vm_sb.load_mxq(&sb).unwrap();
                    for pass in ["cold", "warm"] {
                        let res = vm_sb.execute_loaded(&mut prog_sb, &[&packed_i8]).unwrap();
                        let got_u8: Vec<u8> =
                            res.outputs[0].data_i8.iter().map(|&b| b as u8).collect();
                        let unp = mxcc_target::unpack_batched_output_planar_per_oc_tile(
                            &got_u8, m, oc_tiles, true,
                        );
                        for r in 0..m {
                            let got = mxcc_quant::decode_a16_s8s8_lane(
                                unp[r * oc_tiles * 128] as i8,
                                unp[r * oc_tiles * 128 + 64] as i8,
                            );
                            assert_eq!(
                                got, 8943,
                                "Single standalone M={m} row={r} ({pass}) saturation order drifted"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn standalone_batched_o8_partial_tiles_preserve_all_rows_v7_and_v8() {
        // Reproduces G2-R2 & G2-R3 standalone O8 partial-tile bug across BOTH PlanarTileMajor and
        // RowMajor input layouts:
        // Single W8, M=4, K=64, N in {65, 129}, A8 & A16, O8, MXQv7 & v8, W[n-1, 0]=1, x[r,0]=r+1.
        for &layout in &[
            mxcc_target::BatchedActLayout::PlanarTileMajor,
            mxcc_target::BatchedActLayout::RowMajor,
        ] {
            for &n in &[65usize, 129usize] {
                let (m, k) = (4usize, 64usize);
                let oc_tiles = n.div_ceil(64);
                let last_tile = oc_tiles - 1;
                let last_lane = (n - 1) % 64;
                let mut w_q = vec![0i8; n * k];
                w_q[(n - 1) * k] = 1;
                let w_scales = vec![1.0f32; n];
                let out_scales = vec![1.0f32; n];
                for &in_b in &[8u8, 16u8] {
                    for &ver in &[7u16, 8u16] {
                        let spec = mxcc_target::AriesGemmSpec {
                            name: "standalone_o8_partial",
                            m,
                            k,
                            n,
                            bits: 8,
                            w_q: &w_q,
                            w_scales: &w_scales,
                            bias: None,
                            in_scale: 1.0,
                            out_scale: 1.0,
                            out_scales: Some(&out_scales),
                            mxq_version: ver,
                            core_mode: mxcc_target::CoreMode::Single,
                            knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(in_b, 8),
                        };
                        let knobs = mxcc_target::BatchedGemmKnobs {
                            act_layout: layout,
                            ..mxcc_target::BatchedGemmKnobs::default()
                        };
                        let mxq = mxcc_target::compile_aries_gemm_batched(&spec, &knobs)
                            .expect("compile standalone partial O8");
                        let bytes = mxq.to_bytes();
                        let reparsed = mxcc_container::MxqFile::parse(&bytes).expect("reparse");
                        let vrep = crate::validate_container(&reparsed);
                        // A16 input with O8 output has not run at this shape.
                        assert!(
                            vrep.errors().all(
                                |e| in_b == 16 && e.message.contains("rule 5b replay geometry")
                            ),
                            "validate failed: {:?}",
                            vrep.findings
                        );

                        let row_in = if in_b == 16 { 128 } else { 64 };
                        let mut all_in = vec![0u8; m * row_in];
                        for r in 0..m {
                            let v = (r + 1) as i32;
                            if in_b == 16 {
                                let (hi, lo) = mxcc_quant::encode_a16_s8s8_lane(v);
                                all_in[r * row_in] = hi as u8;
                                all_in[r * row_in + 64] = lo as u8;
                            } else {
                                all_in[r * row_in] = v as u8;
                            }
                        }
                        let packed_i8: Vec<i8> =
                            if layout == mxcc_target::BatchedActLayout::RowMajor && in_b == 8 {
                                all_in.into_iter().map(|b| b as i8).collect()
                            } else {
                                mxcc_target::pack_batched_activations_planar_tile_major(
                                    &all_in,
                                    m,
                                    1,
                                    in_b == 16,
                                    32,
                                )
                                .into_iter()
                                .map(|b| b as i8)
                                .collect()
                            };

                        let mut vm = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
                        let mut prog = vm.load_mxq(&reparsed).unwrap();
                        for pass in ["cold", "warm"] {
                            let res = vm.execute_loaded(&mut prog, &[&packed_i8]).unwrap();
                            assert_eq!(
                                res.outputs[0].data_i8.len(),
                                m * oc_tiles * 64,
                                "layout={layout:?} N={n} A{in_b} v{ver} ({pass}) must return full padded planar bytes"
                            );
                            let got: Vec<i8> = (0..m)
                                .map(|r| {
                                    res.outputs[0].data_i8[last_tile * m * 64 + r * 64 + last_lane]
                                })
                                .collect();
                            assert_eq!(
                                got,
                                vec![1i8, 2, 3, 4],
                                "layout={layout:?} N={n} A{in_b} v{ver} ({pass}) dropped partial-tile rows"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reject_nondefault_k_super_chunk_limit_across_all_gemm_entry_points() {
        let (k, n) = (2048usize, 64usize);
        let w_q = vec![0i8; n * k];
        let w_scales = vec![1.0f32; n];
        for bad_lim in [16usize, 31usize, 64usize] {
            let mut knobs = mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16);
            knobs.max_k_tiles_per_super_chunk = bad_lim;
            let spec = mxcc_target::AriesGemmSpec {
                name: "bad_klim",
                m: 1,
                k,
                n,
                bits: 8,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 1.0,
                out_scale: 1.0,
                out_scales: None,
                mxq_version: 8,
                core_mode: mxcc_target::CoreMode::Single,
                knobs,
            };
            assert!(
                mxcc_target::compile_aries_gemm(&spec).is_err(),
                "compile_aries_gemm must reject max_k_tiles_per_super_chunk={bad_lim}"
            );
            let spec_m4 = mxcc_target::AriesGemmSpec { m: 4, ..spec };
            assert!(
                mxcc_target::compile_aries_gemm_batched(
                    &spec_m4,
                    &mxcc_target::BatchedGemmKnobs::default(),
                )
                .is_err(),
                "compile_aries_gemm_batched must reject max_k_tiles_per_super_chunk={bad_lim}"
            );
            assert!(
                mxcc_target::compile_aries_gemm_variants(
                    &spec,
                    &[4],
                    mxcc_target::BatchedGemmKnobs::default(),
                )
                .is_err(),
                "compile_aries_gemm_variants must reject max_k_tiles_per_super_chunk={bad_lim}"
            );
        }
    }

    #[test]
    fn validate_container_rejects_swapped_inb_variants_missing_local_shifted_boot_and_short_boot() {
        // Exercise four variant mutations on Global8 W8/A16/O16 K=192 N=512
        // M=[1,4,8,16,32,64,65,96,128].
        let (k, n) = (192usize, 512usize);
        let w_q = vec![1i8; n * k];
        let w_scales = vec![0.02f32; n];
        let out_scales = vec![0.05f32; n];
        let spec = mxcc_target::AriesGemmSpec {
            name: "var_mut",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 0.01,
            out_scale: 0.05,
            out_scales: Some(&out_scales),
            mxq_version: 8,
            core_mode: mxcc_target::CoreMode::Global8,
            knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let valid = mxcc_target::compile_aries_gemm_variants(
            &spec,
            &[4, 8, 16, 32, 64, 65, 96, 128],
            mxcc_target::BatchedGemmKnobs::default(),
        )
        .expect("compile valid multi-variant");
        let rep = crate::validate_container(&valid);
        assert!(rep.is_ok(), "valid baseline failed: {:?}", rep.findings);

        // 1. Swap variant IDs 4 (M=32) and 5 (M=64) on all @INB entries while leaving @IVG/@MMA intact.
        let mut swapped = valid.clone();
        if let mxcc_container::TailSection::V8InbIvg { ref mut inb, .. } = swapped.bundles[0].tail {
            for e in inb.iter_mut() {
                if e.variant_id == 4 {
                    e.variant_id = 5;
                } else if e.variant_id == 5 {
                    e.variant_id = 4;
                }
            }
        }
        let swapped = mxcc_container::MxqFile::parse(&swapped.to_bytes()).expect("reparse swapped");
        assert!(
            !crate::validate_container(&swapped).is_ok(),
            "swapped @INB variant IDs 4<->5 must fail validation"
        );

        // 2. Remove the first M=32 (variant 4) local instruction blob.
        let mut missing_local = valid.clone();
        if let mxcc_container::TailSection::V8InbIvg { ref mut inb, .. } =
            missing_local.bundles[0].tail
            && let Some(pos) = inb.iter().position(|e| {
                e.variant_id == 4 && e.blob.kind == mxcc_container::BlobKind::Instructions
            })
        {
            inb.remove(pos);
        }
        let missing_local =
            mxcc_container::MxqFile::parse(&missing_local.to_bytes()).expect("reparse missing");
        assert!(
            !crate::validate_container(&missing_local).is_ok(),
            "missing local instruction blob must fail validation"
        );

        // 3. Shift a bootstrap IMEM address by +1 byte.
        let mut shifted_boot = valid.clone();
        if let mxcc_container::TailSection::V8InbIvg { ref mut inb, .. } =
            shifted_boot.bundles[0].tail
            && let Some(e) = inb
                .iter_mut()
                .find(|e| e.variant_id == 4 && e.blob.kind == mxcc_container::BlobKind::Bootstrap)
        {
            e.blob.locs[0].npu_addr += 1;
        }
        let shifted_boot =
            mxcc_container::MxqFile::parse(&shifted_boot.to_bytes()).expect("reparse shifted");
        assert!(
            !crate::validate_container(&shifted_boot).is_ok(),
            "1-byte shifted bootstrap IMEM address must fail validation"
        );

        // 4. Truncate a bootstrap to 4 bytes.
        let mut short_boot = valid.clone();
        if let mxcc_container::TailSection::V8InbIvg { ref mut inb, .. } =
            short_boot.bundles[0].tail
            && let Some(e) = inb
                .iter_mut()
                .find(|e| e.variant_id == 4 && e.blob.kind == mxcc_container::BlobKind::Bootstrap)
        {
            e.blob.data = vec![0x7c, 0x00, 0x00, 0x00];
            e.blob.checksum = e
                .blob
                .data
                .iter()
                .fold(0u32, |acc, &b| acc.wrapping_add(u32::from(b)));
        }
        let short_boot =
            mxcc_container::MxqFile::parse(&short_boot.to_bytes()).expect("reparse short");
        assert!(
            !crate::validate_container(&short_boot).is_ok(),
            "4-byte truncated bootstrap must fail validation"
        );
    }

    #[test]
    fn validate_container_rejects_strided_dma_overflow_and_overlapping_output_stores() {
        // Build a valid Global8 W8/A16/O16 K=192 N=512 M=1+64 multi-variant container.
        // At M=64, input load uses multiple lines (even K=2 tiles * 64 rows * 128 B = 16,384 B -> 4 lines x 4096 B)
        // and each local core's output store writes 64 rows * 128 B = 8,192 B (2 lines x 4096 B).
        let (k, n) = (192usize, 512usize);
        let w_q = vec![1i8; n * k];
        let w_scales = vec![1.0f32; n];
        let out_scales = vec![1.0f32; n];
        let spec = mxcc_target::AriesGemmSpec {
            name: "g8_stride_cov_check",
            m: 1,
            k,
            n,
            bits: 8,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 1.0,
            out_scale: 1.0,
            out_scales: Some(&out_scales),
            mxq_version: 8,
            core_mode: mxcc_target::CoreMode::Global8,
            knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let mxq = mxcc_target::compile_aries_gemm_variants(
            &spec,
            &[64],
            mxcc_target::BatchedGemmKnobs::default(),
        )
        .expect("compile multi-variant M=1+64");
        let valid = mxcc_container::MxqFile::parse(&mxq.to_bytes()).expect("reparse valid");
        assert!(
            crate::validate_container(&valid).is_ok(),
            "unmodified M=1+64 container must pass validation"
        );

        let recompute_cksum = |data: &[u8]| -> u32 {
            data.iter()
                .fold(0u32, |acc, &b| acc.wrapping_add(u32::from(b)))
        };

        // Helper: find local instruction blobs of variant 1 (M=64) by finding the 8 local streams
        // (excluding the 2 controller streams, which are shorter).
        let find_local_indices = |m: &mxcc_container::MxqFile| -> Vec<usize> {
            let mxcc_container::TailSection::V8InbIvg { ref inb, .. } = m.bundles[0].tail else {
                panic!("expected V8");
            };
            let mut idxs: Vec<usize> = inb
                .iter()
                .enumerate()
                .filter(|(_, e)| {
                    e.variant_id == 1 && e.blob.kind == mxcc_container::BlobKind::Instructions
                })
                .map(|(i, _)| i)
                .collect();
            // Local blobs are emitted before the controller blob in each cluster; filter to blobs
            // containing a MAC_EXEC instruction.
            idxs.retain(|&i| {
                mxcc_isa::decode_stream(&inb[i].blob.data)
                    .map(|ins| ins.iter().any(|x| (x.hi >> 26) == 0b00_0100))
                    .unwrap_or(false)
            });
            assert_eq!(idxs.len(), 8);
            idxs
        };

        // 1. Inflate u=0 DMA_LOAD src_stride so chunk_len*num_lines fits, but strided extent
        // exceeds the M=64 input window.
        let mut bad_in_stride = valid.clone();
        let local_idxs = find_local_indices(&bad_in_stride);
        if let mxcc_container::TailSection::V8InbIvg { ref mut inb, .. } =
            bad_in_stride.bundles[0].tail
        {
            let blob = &mut inb[local_idxs[0]].blob;
            let mut insts = mxcc_isa::decode_stream(&blob.data).unwrap();
            // Find the first u=0 DDR->SRAM DMA_2D (uses r29 as src_stride=4096, chunk_len=4096,
            // num_lines=4 in r23). Change its src_stride_reg to r45 after setting r45 = 65536
            // using the unused NOP slot right before the DMA (or replace an adjacent scratch reg).
            // Easier & exact: find the u=0 DMA_2D and point its src_stride_reg to a register
            // holding a larger value (e.g. r38 = parity_bytes = 16384 > 4096 -> 3*16384+4096 = 53248 > 24576!).
            let dma_pos = insts
                .iter()
                .position(|x| {
                    (x.hi >> 24) == 0x0c
                        && (x.lo & 0x0001_0000) == 0
                        && ((x.hi >> 21) & 0x7) == 0
                        && ((x.lo >> 8) & 0xf) == 8
                        && (x.lo & 0xf) == 0
                })
                .expect("u=0 DMA_LOAD");
            // r38 holds parity_bytes (16384); setting src_stride_reg = 38 keeps chunk_len*lines=16384
            // unchanged while pushing last_end = base + 3*16384 + 4096 = 53248 > 24576 input window!
            insts[dma_pos].hi = (insts[dma_pos].hi & !(0x3f << 9)) | (38u32 << 9);
            blob.data = mxcc_isa::encode_stream(&insts);
            blob.checksum = recompute_cksum(&blob.data);
        }
        let bad_in_stride = mxcc_container::MxqFile::parse(&bad_in_stride.to_bytes()).unwrap();
        let rep1 = crate::validate_container(&bad_in_stride);
        assert!(
            !rep1.is_ok(),
            "inflated u=0 DMA_LOAD src_stride must fail validation"
        );
        assert!(
            rep1.errors()
                .any(|f| f.message.contains("DMA_LOAD u=0 strided extent")),
            "expected strided input extent error, got: {:?}",
            rep1.findings
        );

        // 2. Inflate u=5 DMA_STORE dst_stride so chunk_len*num_lines fits, but strided extent
        // exceeds the M=64 output window (each local core writes 2 lines x 4096 B; point
        // dst_stride_reg to r38 = 16384 on the last core, pushing last_end past out_limit!).
        let mut bad_out_stride = valid.clone();
        let local_idxs = find_local_indices(&bad_out_stride);
        if let mxcc_container::TailSection::V8InbIvg { ref mut inb, .. } =
            bad_out_stride.bundles[0].tail
        {
            let blob = &mut inb[local_idxs[7]].blob;
            let mut insts = mxcc_isa::decode_stream(&blob.data).unwrap();
            let dma_pos = insts
                .iter()
                .position(|x| {
                    (x.hi >> 24) == 0x0c
                        && (x.lo & 0x0001_0000) == 0
                        && ((x.hi >> 21) & 0x7) == 5
                        && ((x.lo >> 8) & 0xf) == 0
                        && (x.lo & 0xf) == 8
                })
                .expect("u=5 DMA_STORE");
            // Point dst_stride_reg (lo bits 22:17) to r38 (16384): on core 7 (dst=out+7*8192),
            // line 1 lands at out+7*8192+16384+4096 = out+77824 > out+65536!
            insts[dma_pos].lo = (insts[dma_pos].lo & !(0x3f << 17)) | (38u32 << 17);
            blob.data = mxcc_isa::encode_stream(&insts);
            blob.checksum = recompute_cksum(&blob.data);
        }
        let bad_out_stride = mxcc_container::MxqFile::parse(&bad_out_stride.to_bytes()).unwrap();
        let rep2 = crate::validate_container(&bad_out_stride);
        assert!(
            !rep2.is_ok(),
            "inflated u=5 DMA_STORE dst_stride must fail validation"
        );
        assert!(
            rep2.errors()
                .any(|f| f.message.contains("DMA_STORE u=5 strided extent")),
            "expected strided output extent error, got: {:?}",
            rep2.findings
        );

        // 3. Overlapping output stores across cores: zero core 1's initial `ALU_ADD_IMM r33, r33, out_byte_off`
        // so core 1 writes over core 0's output DDR window while total stored bytes across all 8
        // cores STILL equals 65,536 B (core 0 written twice, core 1 never written!).
        let mut overlap_out = valid.clone();
        let local_idxs = find_local_indices(&overlap_out);
        if let mxcc_container::TailSection::V8InbIvg { ref mut inb, .. } =
            overlap_out.bundles[0].tail
        {
            let blob1 = &mut inb[local_idxs[1]].blob;
            let mut insts1 = mxcc_isa::decode_stream(&blob1.data).unwrap();
            let add33 = insts1
                .iter_mut()
                .find(|x| {
                    (x.hi >> 24) == 0x48
                        && ((x.hi >> 16) & 0xff) == 0x00
                        && ((x.hi >> 6) & 0x3f) == 33
                        && (x.hi & 0x3f) == 33
                        && x.lo != 0
                })
                .expect("core 1 ALU_ADD_IMM r33, r33, out_byte_off");
            add33.lo = 0;
            blob1.data = mxcc_isa::encode_stream(&insts1);
            blob1.checksum = recompute_cksum(&blob1.data);
        }
        let overlap_out = mxcc_container::MxqFile::parse(&overlap_out.to_bytes()).unwrap();
        let rep3 = crate::validate_container(&overlap_out);
        assert!(
            !rep3.is_ok(),
            "overlapping output DMA_STORE across cores must fail validation"
        );
        assert!(
            rep3.errors()
                .any(|f| f.message.contains("DMA_STORE overlap")),
            "expected output overlap error, got: {:?}",
            rep3.findings
        );
    }

    #[test]
    fn dual_variant_hybrid_global4_decode_global8_prefill_bit_exact() {
        for &(k, n, bits, in_bits, out_bits, m_batch) in &[
            (256usize, 512usize, 8u8, 16u8, 16u8, 32usize), // W8A16O16
            (256, 832, 8, 16, 16, 32),                      // odd oc_tiles=13
            (256, 512, 4, 8, 16, 64),                       // W4A8O16 M=64
            (256, 832, 4, 8, 16, 64),                       // W4A8O16 odd oc_tiles=13
            (256, 512, 4, 8, 8, 64),                        // W4A8O8 M=64
        ] {
            let w_q: Vec<i8> = (0..n * k)
                .map(|i| {
                    let v = ((i * 37 + 11) % 15) as i8 - 7;
                    if bits == 4 { v } else { v.saturating_mul(11) }
                })
                .collect();
            let out_scales = vec![0.005f32; n];
            let spec = mxcc_target::AriesGemmSpec {
                name: "hybrid_g4_dec_g8_pre",
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &vec![0.02f32; n],
                bias: None,
                in_scale: 0.01,
                out_scale: 0.005,
                out_scales: Some(&out_scales),
                mxq_version: 8,
                core_mode: mxcc_target::CoreMode::Global8,
                knobs: mxcc_target::AriesGemmIsaKnobs::default().with_act_bits(in_bits, out_bits),
            };
            let g8_ref = mxcc_target::compile_aries_gemm_variants(
                &spec,
                &[m_batch],
                mxcc_target::BatchedGemmKnobs::default(),
            )
            .unwrap();
            let hybrid = mxcc_target::compile_aries_gemm_variants(
                &spec,
                &[m_batch],
                mxcc_target::BatchedGemmKnobs {
                    decode_global4: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let w_ref: usize = g8_ref.bundles[0]
                .blobs
                .iter()
                .filter(|b| b.kind == BlobKind::Weights)
                .map(|b| b.data.len())
                .sum();
            let w_hyb: usize = hybrid.bundles[0]
                .blobs
                .iter()
                .filter(|b| b.kind == BlobKind::Weights)
                .map(|b| b.data.len())
                .sum();
            assert_eq!(w_ref, w_hyb);
            let rep_ref = crate::validate_container(&g8_ref);
            let rep = crate::validate_container(&hybrid);
            let ref_errs: Vec<_> = rep_ref.errors().map(|f| f.message.clone()).collect();
            let hyb_errs: Vec<_> = rep.errors().map(|f| f.message.clone()).collect();
            // Global4 decode has no clean run at these widths, so rule 5b may refuse either
            // container. Nothing else may.
            assert!(
                ref_errs
                    .iter()
                    .chain(&hyb_errs)
                    .all(|e| e.contains("rule 5b replay geometry")),
                "k={k} n={n} bits={bits} out={out_bits}: {ref_errs:?} {hyb_errs:?}"
            );
            if bits == 8 {
                assert!(
                    ref_errs.is_empty(),
                    "W8A16O16 Global8 ran clean: {ref_errs:?}"
                );
            }

            let row_in_bytes = if in_bits == 16 { (k / 64) * 128 } else { k };
            let x_row: Vec<i8> = (0..row_in_bytes)
                .map(|i| ((i * 19 + 5) % 21) as i8 - 10)
                .collect();

            let mut vm_ref = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
            let mut p_ref = vm_ref.load_mxq_variant(&g8_ref, 1).unwrap();
            assert_eq!(p_ref.mode, LatencyExecMode::Global8);
            let o_ref = vm_ref.execute_loaded(&mut p_ref, &[&x_row]).unwrap();

            let mut vm_hyb = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
            let mut p_hyb = vm_hyb.load_mxq_variant(&hybrid, 1).unwrap();
            assert_eq!(p_hyb.mode, LatencyExecMode::Global4);
            let o_hyb = vm_hyb.execute_loaded(&mut p_hyb, &[&x_row]).unwrap();
            assert_eq!(
                o_ref.outputs[0].data_i8, o_hyb.outputs[0].data_i8,
                "decode mismatch k={k} n={n} bits={bits} out={out_bits}"
            );

            let mut vm_pre = AriesVm::new_for_numerics_test(VmConfig::default()).unwrap();
            let p_pre = vm_pre.load_mxq_variant(&hybrid, m_batch).unwrap();
            assert_eq!(p_pre.mode, LatencyExecMode::Global8);
        }
    }

    #[test]
    fn vec_attention_moves_follow_the_measured_rules() {
        use mxcc_isa::{SRAM_ACT_1A, SRAM_ACT_2A};
        let mut local = LocalSram::default();
        let mut mem = ComputeMemory {
            sram: &mut local,
            trace: None,
        };
        let mut core = CoreExecState::new("t".into(), 0);
        let line = |mem: &mut ComputeMemory<'_>, addr: u32| {
            let mut buf = [0u8; 64];
            mem.read("t", addr, &mut buf).unwrap();
            buf
        };
        let keys: Vec<u8> = (0..128).map(|i| i as u8).collect();
        mem.write("t", SRAM_ACT_1A, &keys).unwrap();
        // 0x10 at column 40 with two rows: byte d of row h lands at tile line d, byte 40 + h.
        for d in 0..64 {
            mem.write("t", SRAM_ACT_2A + 64 * d, &[0xaa; 64]).unwrap();
        }
        let operands = (1, 64, 2, 64, 64, 0, 0);
        assert!(matches!(
            vec_key_transpose(
                &core,
                &mut mem,
                0x10,
                operands,
                SRAM_ACT_1A,
                SRAM_ACT_2A + 40
            ),
            Ok(2)
        ));
        for d in 0..64u32 {
            let row = line(&mut mem, SRAM_ACT_2A + 64 * d);
            assert_eq!(
                (row[39], row[40], row[41], row[42]),
                (0xaa, d as u8, 64 + d as u8, 0xaa)
            );
        }
        // 0x12 from an aligned tile zeroes the rest of the tile.
        assert!(matches!(
            vec_key_transpose(&core, &mut mem, 0x12, operands, SRAM_ACT_1A, SRAM_ACT_2A),
            Ok(2)
        ));
        let row = line(&mut mem, SRAM_ACT_2A + 64 * 5);
        assert_eq!((row[0], row[1], row[2], row[40]), (5, 69, 0, 0));
        // Rows that leave their tile line, and 0x12 off a tile boundary, stay refused.
        assert!(matches!(
            vec_key_transpose(
                &core,
                &mut mem,
                0x10,
                operands,
                SRAM_ACT_1A,
                SRAM_ACT_2A + 63
            ),
            Err(VecMove::Outside(_))
        ));
        assert!(matches!(
            vec_key_transpose(
                &core,
                &mut mem,
                0x12,
                operands,
                SRAM_ACT_1A,
                SRAM_ACT_2A + 1
            ),
            Err(VecMove::Outside(_))
        ));
        // 0x38 with K = 4 on one row: values 256 * hi + lo of lanes 0..3 are 513, -2, 1000, -300
        // (lane 4 = 30000 lies past K); the output holds them sorted down, then zeros.
        core.regs[63] = 0x0007_0007;
        let values = [513i32, -2, 1000, -300, 30000];
        let (mut high, mut low) = ([0u8; 64], [0u8; 64]);
        for (d, v) in values.iter().enumerate() {
            let h = (v + 128) >> 8;
            high[d] = h as i8 as u8;
            low[d] = (v - 256 * h) as i8 as u8;
        }
        mem.write("t", SRAM_ACT_1A, &high).unwrap();
        mem.write("t", SRAM_ACT_1A + 7 * 64, &low).unwrap();
        let sort = (0x3000, 1, 1, 1, 1, 0x2000, (4 << 24) | 0x1_0000);
        assert!(matches!(
            vec_row_sort(&core, &mut mem, sort, SRAM_ACT_1A, SRAM_ACT_2A),
            Ok(1)
        ));
        let (out_high, out_low) = (
            line(&mut mem, SRAM_ACT_2A),
            line(&mut mem, SRAM_ACT_2A + 7 * 64),
        );
        let out: Vec<i32> = (0..6)
            .map(|d| 256 * i32::from(out_high[d] as i8) + i32::from(out_low[d] as i8))
            .collect();
        assert_eq!(out, [1000, 513, -2, -300, 0, 0]);
    }
}
