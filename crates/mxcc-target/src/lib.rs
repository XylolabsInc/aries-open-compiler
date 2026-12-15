// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! Hardware target abstraction and Mobilint ARIES MLA100 (`aries-rb`) lowering backend.

use std::collections::HashMap;

use mxcc_calib::CalibrationStats;
use mxcc_container::*;
use mxcc_ir::{FusedAct, Graph, Op, ValueId};
use mxcc_isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, Instruction, SRAM_ACT_1A, emit_imem_bootstrap, encode_stream,
};
use mxcc_quant::{
    QuantConfig, WeightQuantMethod, align_up, apply_smoothquant_to_weights,
    build_activation_lut_i8, compute_smoothquant_scales, encode_post_mac_params,
    pack_weights_aries_int4, pack_weights_aries_int4_with_interleave, pack_weights_aries_int8,
    quantize_gptq, quantize_per_channel_minmax, quantize_per_channel_mse,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod gemm;
pub mod probes;
pub use gemm::{AriesGemmIsaKnobs, AriesGemmSpec, compile_aries_gemm};
pub use probes::{
    GeneratedProbe, ProbeManifestEntry, build_compile_gemm_probe, emit_ax31_shape_probes,
    generate_silicon_probe_suite,
};

#[derive(Debug, Error)]
pub enum TargetError {
    #[error("DDR memory budget exceeded: needed {needed} bytes, limit {limit} bytes")]
    DdrOverflow { needed: u64, limit: u64 },

    #[error("graph has no inputs or outputs")]
    EmptyBoundary,

    #[error("lowering failed at node {node:?}: {message}")]
    Lowering { node: String, message: String },
}

pub type Result<T> = std::result::Result<T, TargetError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoreMode {
    Single,
    Multi,
    Global4,
    Global8,
    /// Emit all 4 core modes (Single + Multi + Global4 + Global8) like public Mobilint vision `.mxq` files.
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileTargetOptions {
    pub core_mode: CoreMode,
    pub mxq_version: u16,
    pub max_ddr_bytes: u64,
}

impl Default for CompileTargetOptions {
    fn default() -> Self {
        Self {
            core_mode: CoreMode::Single,
            mxq_version: 7,
            max_ddr_bytes: 16u64 << 30, // 16 GiB default MLA100 DDR budget
        }
    }
}

/// Hardware target specification trait.
pub trait Target {
    fn name(&self) -> &'static str;
    fn arch_id(&self) -> u32;
    fn num_clusters(&self) -> usize;
    fn cores_per_cluster(&self) -> usize;
    fn mac_tile_oc(&self) -> usize;
    fn mac_tile_ic(&self) -> usize;
    fn ddr_base(&self) -> u64;
    fn local_sram_bytes(&self) -> usize;
    fn l2_sram_bytes(&self) -> usize;

    fn compile(
        &self,
        graph: &Graph,
        calib: &CalibrationStats,
        qcfg: &QuantConfig,
        opts: &CompileTargetOptions,
    ) -> Result<MxqFile>;
}

/// Mobilint ARIES MLA100 (`aries-rb`) NPU target: 2 clusters x 5 cores (4 local + 1 global).
#[derive(Debug, Clone, Copy, Default)]
pub struct AriesMla100;

/// Simulation descriptor embedded in `@MMA["mxcc_sim"]` pointing directly into the `.mxq`
/// container's actual `0xFF4C` packed weights, `0xFF44` post-MAC parameters, and `0xFF48` LUTs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimPlan {
    pub input_vid: usize,
    pub output_vid: usize,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub input_scale: f32,
    pub output_scale: f32,
    pub params_blob_idx: Option<usize>,
    pub lut_blob_idx: Option<usize>,
    pub ops: Vec<SimOp>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimOp {
    pub name: String,
    pub inputs: Vec<usize>,
    pub output: usize,
    pub out_shape: Vec<usize>,
    pub in_scale: f32,
    pub out_scale: f32,
    pub kind: SimOpKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SimOpKind {
    Conv2d {
        weight_blob_idx: usize,
        param_byte_offset: usize,
        base_shift: i32,
        lut_byte_offset: Option<usize>,
        oc: usize,
        ic: usize,
        kh: usize,
        kw: usize,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        groups: usize,
        bits: u8,
        act: FusedAct,
        w_scales: Vec<f32>,
    },
    Linear {
        weight_blob_idx: usize,
        param_byte_offset: usize,
        base_shift: i32,
        lut_byte_offset: Option<usize>,
        oc: usize,
        ic: usize,
        bits: u8,
        bank_interleaved: bool,
        act: FusedAct,
        w_scales: Vec<f32>,
        smooth_scales: Option<Vec<f32>>,
    },
    SwiGlu {
        gate_blob_idx: usize,
        up_blob_idx: usize,
        down_blob_idx: usize,
        gate_scales: Vec<f32>,
        up_scales: Vec<f32>,
        down_scales: Vec<f32>,
        d: usize,
        ff: usize,
        bits: u8,
    },
    RmsNorm {
        gamma: Vec<f32>,
        eps: f32,
    },
    LayerNorm {
        gamma: Vec<f32>,
        beta: Option<Vec<f32>>,
        eps: f32,
    },
    RoPE {
        head_dim: usize,
        theta: f32,
    },
    GqaAttention {
        scale: f32,
    },
    MaxPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    AvgPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    GlobalAvgPool,
    Relu,
    Clip {
        min: f32,
        max: f32,
    },
    Gelu,
    Silu,
    Sigmoid,
    Softmax,
    Add,
    Sub,
    Mul,
    Div,
    MatMul,
    Flatten {
        axis: usize,
    },
    Reshape,
    Transpose {
        perm: Vec<usize>,
    },
    Constant {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    Identity,
}

struct DdrArena {
    base: u64,
    cursor: u64,
    limit: u64,
    regions: Vec<RlcRegion>,
}

impl DdrArena {
    fn new(base: u64, limit: u64) -> Self {
        Self {
            base,
            cursor: 0,
            limit,
            regions: Vec::new(),
        }
    }

    fn alloc(&mut self, size: usize, align: usize, kind: u32) -> Result<u64> {
        let a = align.max(64) as u64;
        let off = self.cursor.div_ceil(a) * a;
        let sz = (size.max(64) as u64).div_ceil(64) * 64;
        if off + sz > self.limit {
            return Err(TargetError::DdrOverflow {
                needed: off + sz,
                limit: self.limit,
            });
        }
        self.cursor = off + sz;
        let addr = self.base + off;
        self.regions.push(RlcRegion {
            npu_addr: addr,
            size: sz,
            kind,
        });
        Ok(addr)
    }
}

fn shape_to_hwc(shape: &[usize]) -> ([u32; 3], [u32; 3]) {
    match shape.len() {
        4 => {
            // NCHW -> NHWC
            let h = shape[2] as u32;
            let w = shape[3] as u32;
            let c = shape[1] as u32;
            let w_pad = align_up(w as usize, 64) as u32;
            ([h, w, c], [h, w_pad, c])
        }
        3 => {
            let h = shape[0] as u32;
            let w = shape[1] as u32;
            let c = shape[2] as u32;
            let c_pad = align_up(c as usize, 64) as u32;
            ([h, w, c], [h, w, c_pad])
        }
        2 => {
            let c = shape[1] as u32;
            let c_pad = align_up(c as usize, 64) as u32;
            ([1, 1, c], [1, 1, c_pad])
        }
        1 => {
            let c = shape[0] as u32;
            let c_pad = align_up(c as usize, 64) as u32;
            ([1, 1, c], [1, 1, c_pad])
        }
        _ => ([1, 1, 1], [1, 1, 64]),
    }
}

fn core_configs_for_mode(mode: CoreMode) -> Vec<CoreConfig> {
    let single = || {
        vec![CoreConfig {
            core_id: 1,
            cluster_id: 1,
            mode_mask: 0x20,
        }]
    };
    let multi = || {
        vec![
            CoreConfig {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x01,
            },
            CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x21,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 1,
                mode_mask: 0x41,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 1,
                mode_mask: 0x81,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 1,
                mode_mask: 0x101,
            },
        ]
    };
    let global4 = || {
        vec![
            CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x23,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 1,
                mode_mask: 0x43,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 1,
                mode_mask: 0x83,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 1,
                mode_mask: 0x103,
            },
            CoreConfig {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x03,
            },
        ]
    };
    let global8 = || {
        vec![
            CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x24,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 1,
                mode_mask: 0x44,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 1,
                mode_mask: 0x84,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 1,
                mode_mask: 0x104,
            },
            CoreConfig {
                core_id: -2,
                cluster_id: 1,
                mode_mask: 0x04,
            },
            CoreConfig {
                core_id: 1,
                cluster_id: 2,
                mode_mask: 0x24,
            },
            CoreConfig {
                core_id: 2,
                cluster_id: 2,
                mode_mask: 0x44,
            },
            CoreConfig {
                core_id: 3,
                cluster_id: 2,
                mode_mask: 0x84,
            },
            CoreConfig {
                core_id: 4,
                cluster_id: 2,
                mode_mask: 0x104,
            },
            CoreConfig {
                core_id: -2,
                cluster_id: 2,
                mode_mask: 0x04,
            },
        ]
    };
    match mode {
        CoreMode::Single => single(),
        CoreMode::Multi => multi(),
        CoreMode::Global4 => global4(),
        CoreMode::Global8 => global8(),
        CoreMode::All => {
            let mut v = single();
            v.extend(multi());
            v.extend(global4());
            v.extend(global8());
            v
        }
    }
}

fn loc_for(core: CoreConfig, npu_addr: u64) -> TargetLoc {
    TargetLoc {
        core_id: core.core_id,
        cluster_id: core.cluster_id,
        mode_mask: core.mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr,
    }
}

/// Lower one core's execution schedule into a 64-bit ARIES instruction stream + `@RLC` patch list.
#[allow(clippy::too_many_arguments)]
fn emit_core_isa_program(
    input_addr: u64,
    input_bytes: usize,
    output_addr: u64,
    output_bytes: usize,
    scratch_addr: u64,
    params_addr: Option<(u64, usize)>,
    weight_refs: &[(u64, usize, [usize; 2], [usize; 2])], // (addr, len, strides, dilations)
    core_shard_idx: usize,
    total_shards: usize,
) -> (Vec<u8>, Vec<RlcPatch>) {
    let mut insts: Vec<Instruction> = Vec::new();
    type PatchLists = (Vec<u32>, Vec<u32>, Vec<u32>);
    let mut patch_map: HashMap<u64, PatchLists> = HashMap::new();

    // Standard ARIES program prologue (matches observed AlexNet/MobileNetV2 words 0..10):
    // First execution enters at word 8 (0x40) after 0xFF14 overwrites IMEM; subsequent runs
    // start at word 0 and jump via word 6 to the re-entry preamble.
    for _ in 0..6 {
        insts.push(Instruction::nop_stall());
    }
    let reentry_branch_idx = insts.len();
    insts.push(Instruction::branch(0, 0x40)); // patched below once re-entry PC is known
    insts.push(Instruction::fence());

    // Word 8 (0x40): one-time init (local SRAM base pointers + params load)
    insts.push(Instruction::movi(54, 0x0060_0040));
    insts.push(Instruction::movi(22, 0x0090_0000));
    insts.push(Instruction::movi(23, 0x00a0_0000));
    insts.push(Instruction::movi(43, 0x00b2_0000));

    // Load post-MAC parameter table (0xFF44) into SRAM[r22] if present (matches AlexNet w[11..14])
    if let Some((p_addr, p_len)) = params_addr {
        let movi_idx = insts.len() as u32;
        insts.push(Instruction::movi(
            26,
            (p_addr - ARIES_DRAM_BASE_ADDR) as u32,
        ));
        let chunks = p_len.div_ceil(4096).clamp(1, u16::MAX as usize) as u16;
        insts.push(Instruction::movi_pair(7, 6, chunks, 0x1000));
        insts.push(Instruction::dma_cfg(0, 0x0040_0040));
        let dma_idx = insts.len() as u32;
        insts.push(Instruction::dma_load_1d(26, 22, 7, 6));
        let e = patch_map.entry(p_addr).or_default();
        e.0.push(movi_idx);
        e.1.push(dma_idx);
    }

    // Drain initial DMA & jump past re-entry preamble into main body
    insts.push(Instruction::movi(54, 0x0060_0040));
    insts.push(Instruction::dma_cfg(0, 0x0400_0000));
    insts.push(Instruction::dma_xfer(0xa0_0000, 0x0001_0000));
    insts.push(Instruction::dma_cfg(0, 0x0020_0000));
    insts.push(Instruction::dma_xfer(0x00_0000, 0x0001_0000));
    let skip_reentry_idx = insts.len();
    insts.push(Instruction::branch(0, 0)); // patched below to main body PC

    // Re-entry preamble (runs on 2nd+ invocation when 0xFF40 is already resident in IMEM)
    let reentry_pc = (insts.len() * 8) as u32;
    insts[reentry_branch_idx] = Instruction::branch(0, reentry_pc);
    insts.push(Instruction::movi(55, 0x0060_0040));
    insts.push(Instruction::dma_cfg(0, 0x0040_0000));
    insts.push(Instruction::dma_xfer(0x20_0000, 0x0001_0000));
    insts.push(Instruction::dma_cfg(0, 0x0400_0000));
    insts.push(Instruction::dma_xfer(0xa0_0000, 0x0001_0000));
    insts.push(Instruction::dma_cfg(0, 0x0020_0000));
    insts.push(Instruction::dma_xfer(0x00_0000, 0x0001_0000));

    // Main body PC
    let body_pc = (insts.len() * 8) as u32;
    insts[skip_reentry_idx] = Instruction::branch(0, body_pc);

    // Calibrated 1D DMA chunking helper: split `bytes` into `(lines, chunk_bytes)` aligned to 64B.
    let dma_dims = |bytes: usize| -> (u16, u16) {
        let aligned = align_up(bytes.max(64), 64);
        if aligned <= 4096 {
            (1, aligned as u16)
        } else {
            let lines = aligned.div_ceil(4096).clamp(1, u16::MAX as usize) as u16;
            (lines, 4096)
        }
    };

    // Pure-DMA passthrough / identity lowering when no weighted MAC layers exist:
    // uses silicon-verified unit-0 DMA_LOAD (DDR -> Act SRAM 0x0010_0000) signaling unit 5
    // (0x0420) followed by unit-5 DMA_STORE (Act SRAM 0x0010_0000 -> DDR) waiting on 0x0420.
    if weight_refs.is_empty() {
        let xfer_bytes = input_bytes.min(output_bytes).max(64);
        let (lines, chunk_len) = dma_dims(xfer_bytes);

        insts.push(Instruction::movi(22, SRAM_ACT_1A));
        let in_movi = insts.len() as u32;
        insts.push(Instruction::movi(
            26,
            (input_addr - ARIES_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(7, 6, lines, chunk_len));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, align_up(xfer_bytes, 64) as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len() as u32;
        insts.push(Instruction::dma_load_act_1d(26, 22, 7, 6));
        let e = patch_map.entry(input_addr).or_default();
        e.0.push(in_movi);
        e.1.push(in_dma);

        let out_movi = insts.len() as u32;
        insts.push(Instruction::movi(
            27,
            (output_addr - ARIES_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        ));
        let out_dma = insts.len() as u32;
        insts.push(Instruction::dma_store_1d(22, 27, 7, 6));
        let eo = patch_map.entry(output_addr).or_default();
        eo.0.push(out_movi);
        eo.2.push(out_dma);
    } else {
        // Calibrated DMA load of model input tensor into local SRAM[r22]
        let (in_lines, in_chunk) = dma_dims(input_bytes);
        {
            let movi_idx = insts.len() as u32;
            insts.push(Instruction::movi(
                26,
                (input_addr - ARIES_DRAM_BASE_ADDR) as u32,
            ));
            insts.push(Instruction::movi_pair(7, 6, in_lines, in_chunk));
            insts.push(Instruction::dma_cfg(0, 0x0040_0040));
            let dma_idx = insts.len() as u32;
            insts.push(Instruction::dma_load_1d(26, 22, 7, 6));
            insts.push(Instruction::dma_cfg(0, 0x0040_0000));
            insts.push(Instruction::dma_xfer(0x20_0000, 0x0001_0000));
            let e = patch_map.entry(input_addr).or_default();
            e.0.push(movi_idx);
            e.1.push(dma_idx);
        }

        // Per-layer weight DMA + geometry setup + MAC execution (partitioned across shards)
        for (layer_idx, &(w_addr, w_len, strides, dilations)) in weight_refs.iter().enumerate() {
            let shard_bytes = (w_len / total_shards.max(1)).max(64);
            let shard_off = (core_shard_idx * shard_bytes).min(w_len.saturating_sub(64));
            let eff_addr = w_addr + (shard_off as u64);
            let (w_lines, w_chunk) = dma_dims(shard_bytes.min(256 * 1024));
            let movi_idx = insts.len() as u32;
            insts.push(Instruction::movi(
                26,
                (eff_addr - ARIES_DRAM_BASE_ADDR) as u32,
            ));
            insts.push(Instruction::movi_pair(7, 6, w_lines, w_chunk));
            insts.push(Instruction::dma_cfg(0, 0x0040_0040));
            let dma_idx = insts.len() as u32;
            insts.push(Instruction::dma_load_1d(26, 43, 7, 6));
            insts.push(Instruction::dma_cfg(0, 0x0040_0000));
            insts.push(Instruction::dma_xfer(0x20_0000, 0x0001_0000));

            let sd_word = ((strides[0] as u32 & 0xff) << 24)
                | ((strides[1] as u32 & 0xff) << 16)
                | ((dilations[0] as u32 & 0xff) << 8)
                | (dilations[1] as u32 & 0xff);
            insts.push(Instruction::movi(30, sd_word));
            insts.push(Instruction::conv_cfg(0x30_0000, 0x0204_0004));
            // MAC_EXEC (major opcode 0x10; internal sub-fields pending silicon calibration)
            insts.push(Instruction::mac_exec(0x1a_e03f, 0xfe83_c001));
            insts.push(Instruction::fence());

            let e = patch_map.entry(eff_addr).or_default();
            e.0.push(movi_idx);
            e.1.push(dma_idx);

            if layer_idx + 1 < weight_refs.len() {
                let s_movi = insts.len() as u32;
                insts.push(Instruction::movi(
                    27,
                    (scratch_addr - ARIES_DRAM_BASE_ADDR) as u32,
                ));
                insts.push(Instruction::movi_pair(7, 6, 1, 64));
                insts.push(Instruction::dma_cfg(0, 0x0400_0400));
                let s_store = insts.len() as u32;
                insts.push(Instruction::dma_store_1d(23, 27, 7, 6));
                let se = patch_map.entry(scratch_addr).or_default();
                se.0.push(s_movi);
                se.2.push(s_store);
            }
        }

        // Calibrated DMA store of final output tensor from SRAM[r23] back to DDR
        let (out_lines, out_chunk) = dma_dims(output_bytes);
        {
            let movi_idx = insts.len() as u32;
            insts.push(Instruction::movi(
                27,
                (output_addr - ARIES_DRAM_BASE_ADDR) as u32,
            ));
            insts.push(Instruction::movi_pair(7, 6, out_lines, out_chunk));
            insts.push(Instruction::dma_cfg(0, 0x0400_0400));
            let dma_idx = insts.len() as u32;
            insts.push(Instruction::dma_store_1d(23, 27, 7, 6));
            let e = patch_map.entry(output_addr).or_default();
            e.0.push(movi_idx);
            e.2.push(dma_idx);
        }
    }

    // Verified 6-word ARIES single-core completion epilogue (drain + 0x0081_ffc0 DONE doorbell)
    // followed by FENCE + 7 x HALT + pad to 64-byte boundary.
    insts.extend_from_slice(&Instruction::single_core_done_epilogue());
    insts.push(Instruction::fence());
    for _ in 0..7 {
        insts.push(Instruction::halt());
    }
    while !(insts.len() * 8).is_multiple_of(64) {
        insts.push(Instruction::zero_pad());
    }

    let mut patches: Vec<RlcPatch> = patch_map
        .into_iter()
        .map(|(base_addr, (l0, l1, l2))| RlcPatch {
            base_addr,
            movi_sites: l0,
            dma_load_sites: l1,
            dma_store_sites: l2,
        })
        .collect();
    patches.sort_by_key(|p| p.base_addr);

    (encode_stream(&insts), patches)
}

impl Target for AriesMla100 {
    fn name(&self) -> &'static str {
        "aries-rb"
    }
    fn arch_id(&self) -> u32 {
        TARGET_ARCH_ARIES_RB
    }
    fn num_clusters(&self) -> usize {
        2
    }
    fn cores_per_cluster(&self) -> usize {
        5
    }
    fn mac_tile_oc(&self) -> usize {
        64
    }
    fn mac_tile_ic(&self) -> usize {
        64
    }
    fn ddr_base(&self) -> u64 {
        ARIES_DRAM_BASE_ADDR
    }
    fn local_sram_bytes(&self) -> usize {
        2 * 1024 * 1024
    }
    fn l2_sram_bytes(&self) -> usize {
        16 * 1024 * 1024
    }

    fn compile(
        &self,
        graph: &Graph,
        calib: &CalibrationStats,
        qcfg: &QuantConfig,
        opts: &CompileTargetOptions,
    ) -> Result<MxqFile> {
        let &inp_vid = graph.inputs.first().ok_or(TargetError::EmptyBoundary)?;
        let &out_vid = graph.outputs.first().ok_or(TargetError::EmptyBoundary)?;

        let cores = core_configs_for_mode(opts.core_mode);
        let primary_core = cores[0];

        let mut arena = DdrArena::new(self.ddr_base(), opts.max_ddr_bytes);

        let inp_info = graph.value(inp_vid);
        let out_info = graph.value(out_vid);
        let (in_hwc, in_hwc_pad) = shape_to_hwc(&inp_info.ty.shape);
        let (out_hwc, out_hwc_pad) = shape_to_hwc(&out_info.ty.shape);

        let in_bytes =
            (in_hwc_pad[0] as usize) * (in_hwc_pad[1] as usize) * (in_hwc_pad[2] as usize);
        let out_bytes =
            ((out_hwc_pad[0] as usize) * (out_hwc_pad[1] as usize) * (out_hwc_pad[2] as usize))
                .max(4096);

        let input_addr = arena.alloc(in_bytes, 4096, 1)?;
        let output_addr = arena.alloc(out_bytes, 4096, 2)?;

        // Peak intermediate activation scratch size
        let peak_act: usize = graph
            .values
            .iter()
            .map(|v| align_up(v.ty.numel(), 64))
            .max()
            .unwrap_or(4096)
            .max(4096);
        let scratch_addr = arena.alloc(peak_act, 4096, 0)?;

        // Quantize weights, pack 0xFF4C blobs, build 0xFF44 post-MAC params and 0xFF48 LUTs
        let mut blobs: Vec<BinBlob> = Vec::new();
        let mut params_buf: Vec<u8> = Vec::new();
        let mut lut_buf: Vec<u8> = Vec::new();
        let mut weight_refs: Vec<(u64, usize, [usize; 2], [usize; 2])> = Vec::new();
        let mut sim_ops: Vec<SimOp> = Vec::new();

        let scale_of = |vid: ValueId| -> f32 {
            calib
                .value_scales
                .get(&vid)
                .copied()
                .unwrap_or(1.0 / 127.0)
                .max(1e-6)
        };

        let quantize_matrix = |node_idx: usize, w: &[f32], oc: usize, k: usize, in_vid: ValueId| {
            let mut smooth_used: Option<Vec<f32>> = None;
            let qw = match qcfg.weight_method {
                WeightQuantMethod::MinMax => quantize_per_channel_minmax(w, oc, k, qcfg.bits),
                WeightQuantMethod::MseClip => quantize_per_channel_mse(w, oc, k, qcfg.bits),
                WeightQuantMethod::SmoothQuant { alpha } => {
                    if let Some(am) = calib.value_ch_absmax.get(&in_vid)
                        && am.len() == k
                    {
                        let s = compute_smoothquant_scales(am, w, oc, k, alpha);
                        let w_rot = apply_smoothquant_to_weights(w, oc, k, &s);
                        smooth_used = Some(s);
                        quantize_per_channel_mse(&w_rot, oc, k, qcfg.bits)
                    } else {
                        quantize_per_channel_mse(w, oc, k, qcfg.bits)
                    }
                }
                WeightQuantMethod::Gptq {
                    damp_percent,
                    actorder,
                    block_size,
                } => {
                    if let Some(h) = calib.linear_hessians.get(&node_idx) {
                        quantize_gptq(w, oc, k, h, qcfg.bits, damp_percent, actorder, block_size)
                    } else {
                        quantize_per_channel_mse(w, oc, k, qcfg.bits)
                    }
                }
            };
            (qw, smooth_used)
        };

        for (node_idx, node) in graph.nodes.iter().enumerate() {
            let in_vid = node.inputs.first().copied().unwrap_or(inp_vid);
            let in_scale = scale_of(in_vid);
            let out_scale = scale_of(node.output);
            let out_shape = graph.value(node.output).ty.shape.clone();

            let kind = match &node.op {
                Op::Conv2d {
                    weight,
                    bias,
                    strides,
                    pads,
                    dilations,
                    groups,
                    act,
                } => {
                    let (oc, ic_g, kh, kw) = (
                        weight.dims[0],
                        weight.dims[1],
                        weight.dims[2],
                        weight.dims[3],
                    );
                    let k = ic_g * kh * kw;
                    let qw = match qcfg.weight_method {
                        WeightQuantMethod::MinMax => {
                            quantize_per_channel_minmax(&weight.data, oc, k, qcfg.bits)
                        }
                        _ => quantize_per_channel_mse(&weight.data, oc, k, qcfg.bits),
                    };
                    let packed = if qcfg.bits == 4 {
                        pack_weights_aries_int4(&qw.qdata, oc, ic_g, kh, kw)
                    } else {
                        pack_weights_aries_int8(&qw.qdata, oc, ic_g, kh, kw, false)
                    };
                    let w_addr = arena.alloc(packed.len(), 64, 5)?;
                    let w_blob_idx = blobs.len();
                    weight_refs.push((w_addr, packed.len(), *strides, *dilations));
                    blobs.push(BinBlob::new(
                        BlobKind::Weights,
                        vec![loc_for(primary_core, w_addr)],
                        packed,
                    ));

                    // Bias correction (optional): adjust bias for mean quantization error
                    let mut b_vec = bias.clone().unwrap_or_else(|| vec![0.0; oc]);
                    if qcfg.bias_correction
                        && let Some(in_means) = calib.value_means.get(&in_vid)
                        && in_means.len() == ic_g * groups
                    {
                        for c in 0..oc {
                            let g = c / (oc / (*groups).max(1));
                            let mut err = 0.0f64;
                            for ci in 0..ic_g {
                                let m = f64::from(in_means[g * ic_g + ci]);
                                for hw in 0..(kh * kw) {
                                    let idx = (c * ic_g + ci) * (kh * kw) + hw;
                                    let w_fp = f64::from(weight.data[idx]);
                                    let w_dq = f64::from(qw.qdata[idx]) * f64::from(qw.scales[c]);
                                    err += (w_fp - w_dq) * m;
                                }
                            }
                            b_vec[c] += err as f32;
                        }
                    }

                    let param_off = params_buf.len();
                    let (p_bytes, base_shift) =
                        encode_post_mac_params(&b_vec, in_scale, &qw.scales, out_scale, 1.0);
                    params_buf.extend_from_slice(&p_bytes);

                    let lut_off =
                        if matches!(act, FusedAct::Clip { .. } | FusedAct::Gelu | FusedAct::Silu) {
                            let o = lut_buf.len();
                            let lut = build_activation_lut_i8(*act, out_scale, out_scale);
                            lut_buf.extend_from_slice(&lut);
                            Some(o)
                        } else {
                            None
                        };

                    SimOpKind::Conv2d {
                        weight_blob_idx: w_blob_idx,
                        param_byte_offset: param_off,
                        base_shift,
                        lut_byte_offset: lut_off,
                        oc,
                        ic: ic_g,
                        kh,
                        kw,
                        strides: *strides,
                        pads: *pads,
                        dilations: *dilations,
                        groups: *groups,
                        bits: qcfg.bits,
                        act: *act,
                        w_scales: qw.scales,
                    }
                }
                Op::Linear { weight, bias, act } => {
                    let (oc, ic) = (weight.dims[0], weight.dims[1]);
                    let (qw, smooth_scales) =
                        quantize_matrix(node_idx, &weight.data, oc, ic, in_vid);
                    let bank_interleaved = ic >= 128;
                    let packed = if qcfg.bits == 4 {
                        pack_weights_aries_int4_with_interleave(
                            &qw.qdata,
                            oc,
                            ic,
                            1,
                            1,
                            bank_interleaved,
                        )
                    } else {
                        pack_weights_aries_int8(&qw.qdata, oc, ic, 1, 1, bank_interleaved)
                    };
                    let w_addr = arena.alloc(packed.len(), 64, 5)?;
                    let w_blob_idx = blobs.len();
                    weight_refs.push((w_addr, packed.len(), [1, 1], [1, 1]));
                    blobs.push(BinBlob::new(
                        BlobKind::Weights,
                        vec![loc_for(primary_core, w_addr)],
                        packed,
                    ));

                    let mut b_vec = bias.clone().unwrap_or_else(|| vec![0.0; oc]);
                    if qcfg.bias_correction
                        && smooth_scales.is_none()
                        && let Some(in_means) = calib.value_means.get(&in_vid)
                        && in_means.len() == ic
                    {
                        for c in 0..oc {
                            let mut err = 0.0f64;
                            for (j, &m) in in_means.iter().enumerate().take(ic) {
                                let idx = c * ic + j;
                                let w_fp = f64::from(weight.data[idx]);
                                let w_dq = f64::from(qw.qdata[idx]) * f64::from(qw.scales[c]);
                                err += (w_fp - w_dq) * f64::from(m);
                            }
                            b_vec[c] += err as f32;
                        }
                    }

                    let param_off = params_buf.len();
                    let (p_bytes, base_shift) =
                        encode_post_mac_params(&b_vec, in_scale, &qw.scales, out_scale, 1.0);
                    params_buf.extend_from_slice(&p_bytes);

                    let lut_off =
                        if matches!(act, FusedAct::Clip { .. } | FusedAct::Gelu | FusedAct::Silu) {
                            let o = lut_buf.len();
                            let lut = build_activation_lut_i8(*act, out_scale, out_scale);
                            lut_buf.extend_from_slice(&lut);
                            Some(o)
                        } else {
                            None
                        };

                    SimOpKind::Linear {
                        weight_blob_idx: w_blob_idx,
                        param_byte_offset: param_off,
                        base_shift,
                        lut_byte_offset: lut_off,
                        oc,
                        ic,
                        bits: qcfg.bits,
                        bank_interleaved,
                        act: *act,
                        w_scales: qw.scales,
                        smooth_scales,
                    }
                }
                Op::SwiGlu {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let (ff, d) = (w_gate.dims[0], w_gate.dims[1]);
                    let mut pack_sub = |wt: &mxcc_ir::WeightTensor| -> Result<(usize, Vec<f32>)> {
                        let (oc, ic) = (wt.dims[0], wt.dims[1]);
                        let qw = quantize_per_channel_mse(&wt.data, oc, ic, qcfg.bits);
                        let packed = if qcfg.bits == 4 {
                            pack_weights_aries_int4(&qw.qdata, oc, ic, 1, 1)
                        } else {
                            pack_weights_aries_int8(&qw.qdata, oc, ic, 1, 1, false)
                        };
                        let addr = arena.alloc(packed.len(), 64, 5)?;
                        let idx = blobs.len();
                        weight_refs.push((addr, packed.len(), [1, 1], [1, 1]));
                        blobs.push(BinBlob::new(
                            BlobKind::Weights,
                            vec![loc_for(primary_core, addr)],
                            packed,
                        ));
                        Ok((idx, qw.scales))
                    };
                    let (gate_blob_idx, gate_scales) = pack_sub(w_gate)?;
                    let (up_blob_idx, up_scales) = pack_sub(w_up)?;
                    let (down_blob_idx, down_scales) = pack_sub(w_down)?;
                    // Add a SiLU LUT entry
                    let silu_lut = build_activation_lut_i8(FusedAct::Silu, in_scale, out_scale);
                    lut_buf.extend_from_slice(&silu_lut);
                    SimOpKind::SwiGlu {
                        gate_blob_idx,
                        up_blob_idx,
                        down_blob_idx,
                        gate_scales,
                        up_scales,
                        down_scales,
                        d,
                        ff,
                        bits: qcfg.bits,
                    }
                }
                Op::RmsNorm { gamma, eps } => SimOpKind::RmsNorm {
                    gamma: gamma.clone(),
                    eps: *eps,
                },
                Op::LayerNorm { gamma, beta, eps } => SimOpKind::LayerNorm {
                    gamma: gamma.clone(),
                    beta: beta.clone(),
                    eps: *eps,
                },
                Op::RoPE { head_dim, theta } => SimOpKind::RoPE {
                    head_dim: *head_dim,
                    theta: *theta,
                },
                Op::GqaAttention { scale, .. } => SimOpKind::GqaAttention { scale: *scale },
                Op::MaxPool2d {
                    kernel,
                    strides,
                    pads,
                } => SimOpKind::MaxPool2d {
                    kernel: *kernel,
                    strides: *strides,
                    pads: *pads,
                },
                Op::AvgPool2d {
                    kernel,
                    strides,
                    pads,
                } => SimOpKind::AvgPool2d {
                    kernel: *kernel,
                    strides: *strides,
                    pads: *pads,
                },
                Op::GlobalAvgPool => SimOpKind::GlobalAvgPool,
                Op::Relu => SimOpKind::Relu,
                Op::Clip { min, max } => SimOpKind::Clip {
                    min: *min,
                    max: *max,
                },
                Op::Gelu => SimOpKind::Gelu,
                Op::Silu => SimOpKind::Silu,
                Op::Sigmoid => SimOpKind::Sigmoid,
                Op::Softmax { .. } => SimOpKind::Softmax,
                Op::Add => SimOpKind::Add,
                Op::Sub => SimOpKind::Sub,
                Op::Mul => SimOpKind::Mul,
                Op::Div => SimOpKind::Div,
                Op::MatMul => SimOpKind::MatMul,
                Op::Flatten { axis } => SimOpKind::Flatten { axis: *axis },
                Op::Reshape { .. } => SimOpKind::Reshape,
                Op::Transpose { perm } => SimOpKind::Transpose { perm: perm.clone() },
                Op::Constant(wt) => SimOpKind::Constant {
                    shape: wt.dims.clone(),
                    data: wt.data.clone(),
                },
                Op::Identity => SimOpKind::Identity,
                other => {
                    return Err(TargetError::Lowering {
                        node: node.name.clone(),
                        message: format!("unlowered op {:?}", other.name()),
                    });
                }
            };

            sim_ops.push(SimOp {
                name: node.name.clone(),
                inputs: node.inputs.iter().map(|v| v.0).collect(),
                output: node.output.0,
                out_shape,
                in_scale,
                out_scale,
                kind,
            });
        }

        // Emit 0xFF44 post-MAC parameters blob if non-empty
        let (params_blob_idx, params_ref) = if !params_buf.is_empty() {
            let p_len = params_buf.len();
            let p_addr = arena.alloc(p_len, 64, 6)?;
            let idx = blobs.len();
            blobs.push(BinBlob::new(
                BlobKind::Params,
                vec![loc_for(primary_core, p_addr)],
                params_buf,
            ));
            (Some(idx), Some((p_addr, p_len)))
        } else {
            (None, None)
        };

        // Emit 0xFF48 activation LUT blob if non-empty
        let lut_blob_idx = if !lut_buf.is_empty() {
            let l_addr = arena.alloc(lut_buf.len(), 64, 6)?;
            let idx = blobs.len();
            blobs.push(BinBlob::new(
                BlobKind::Lut,
                vec![loc_for(primary_core, l_addr)],
                lut_buf,
            ));
            Some(idx)
        } else {
            None
        };

        // Emit per-core 64-bit ARIES instruction streams (0xFF40) + IMEM bootstraps (0xFF14) + relocations
        let mut rlc_groups: Vec<RlcGroup> = Vec::new();
        let mut inb_entries: Vec<InbEntry> = Vec::new();

        // Group cores by low-nibble execution mode so each mode has its own IMEM bootstrap(s)
        let total_local = cores.iter().filter(|c| c.core_id > 0).count().max(1);
        let mut local_idx = 0usize;
        let mut first_prog_for_cluster: HashMap<(u32, u16), (u64, usize)> = HashMap::new();

        for &core in &cores {
            let mode_nibble = core.mode_mask & 0x0f;
            let shard = if core.core_id > 0 {
                let s = local_idx % total_local;
                local_idx += 1;
                s
            } else {
                0
            };
            let (isa_bytes, patches) = emit_core_isa_program(
                input_addr,
                in_bytes,
                output_addr,
                out_bytes,
                scratch_addr,
                params_ref,
                &weight_refs,
                shard,
                if mode_nibble >= 3 { total_local } else { 1 },
            );
            let isa_len = isa_bytes.len();
            let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6)?;
            first_prog_for_cluster
                .entry((mode_nibble, core.cluster_id))
                .or_insert((isa_addr, isa_len));

            let blob = BinBlob::new(
                BlobKind::Instructions,
                vec![loc_for(core, isa_addr)],
                isa_bytes,
            );
            if opts.mxq_version >= 8 {
                inb_entries.push(InbEntry {
                    blob,
                    regions: arena.regions.clone(),
                    patches,
                    variant_id: 0,
                });
            } else {
                blobs.push(blob);
                rlc_groups.push(RlcGroup {
                    regions: arena.regions.clone(),
                    patches,
                    target_blobs: vec![RlcTargetBlob {
                        blob_addr: isa_addr,
                        blob_slot: 0,
                    }],
                });
            }
        }

        // Emit one 128-byte 0xFF14 IMEM bootstrap per (mode, cluster)
        let mut boot_keys: Vec<(u32, u16)> = first_prog_for_cluster.keys().copied().collect();
        boot_keys.sort();
        for (mode_nibble, cluster_id) in boot_keys {
            let (prog_addr, prog_len) = first_prog_for_cluster[&(mode_nibble, cluster_id)];
            let is_global = mode_nibble != 0;
            let imem_addr = match (is_global, cluster_id) {
                (false, _) => ARIES_IMEM_C0_LOCAL0,
                (true, 1) => ARIES_IMEM_C0_GLOBAL,
                (true, _) => ARIES_IMEM_C1_GLOBAL,
            };
            let boot_core = CoreConfig {
                core_id: if is_global { -2 } else { 1 },
                cluster_id,
                mode_mask: if is_global { mode_nibble } else { 0x20 },
            };
            let boot_bytes = emit_imem_bootstrap(
                (prog_addr - ARIES_DRAM_BASE_ADDR) as u32,
                prog_len,
                is_global,
            )
            .to_vec();
            let boot_patch = RlcPatch {
                base_addr: prog_addr,
                movi_sites: vec![1],
                dma_load_sites: vec![6],
                dma_store_sites: vec![],
            };
            let blob = BinBlob::new(
                BlobKind::Bootstrap,
                vec![loc_for(boot_core, imem_addr)],
                boot_bytes,
            );
            if opts.mxq_version >= 8 {
                inb_entries.push(InbEntry {
                    blob,
                    regions: arena.regions.clone(),
                    patches: vec![boot_patch],
                    variant_id: 0,
                });
            } else {
                blobs.push(blob);
                rlc_groups.push(RlcGroup {
                    regions: arena.regions.clone(),
                    patches: vec![boot_patch],
                    target_blobs: vec![RlcTargetBlob {
                        blob_addr: imem_addr,
                        blob_slot: 0x14,
                    }],
                });
            }
        }

        // Build @IPT and @OPT descriptors with verified scatter-gather copy maps
        let in_scale = scale_of(inp_vid);
        let out_scale = scale_of(out_vid);

        let mut ipt = TensorDesc {
            name: format!("{}_channel_last", inp_info.name),
            locs: vec![loc_for(primary_core, input_addr)],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002, // scalar scale + scatter-gather layout map
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: in_hwc,
            logical_shape: in_hwc,
            padded_shape: in_hwc_pad,
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![in_scale],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
                in_hwc[0],
                in_hwc[1],
                in_hwc_pad[1],
                in_hwc[2],
            )),
        };
        ipt.recompute_checksums();

        let mut opt = TensorDesc {
            name: out_info.name.clone(),
            locs: vec![loc_for(primary_core, output_addr)],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: out_hwc,
            logical_shape: out_hwc,
            padded_shape: out_hwc_pad,
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![out_scale],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
                out_hwc[0],
                out_hwc[1],
                out_hwc_pad[1],
                out_hwc[2],
            )),
        };
        opt.recompute_checksums();

        // Embed clean @MMA metadata including SimPlan
        let sim_plan = SimPlan {
            input_vid: inp_vid.0,
            output_vid: out_vid.0,
            input_shape: inp_info.ty.shape.clone(),
            output_shape: out_info.ty.shape.clone(),
            input_scale: in_scale,
            output_scale: out_scale,
            params_blob_idx,
            lut_blob_idx,
            ops: sim_ops,
        };

        let mut shape_map = serde_json::Map::new();
        for v in &graph.values {
            shape_map.insert(v.name.clone(), serde_json::json!(v.ty.shape));
        }

        let mma_json = serde_json::json!({
            "info": {
                "infTypeMap": { "sg1": "Deeplearning" },
                "layerOrder": ["sg1"],
                "modelInputList": [ipt.name],
                "modelOutputList": [opt.name],
                "opset": graph.opset,
                "source": "onnx",
                "srcShapeMap": shape_map,
            },
            "provenance": {
                "compiler": "aries-open-compiler/mxcc",
                "version": "0.1.0",
                "targetDevice": self.name(),
                "bits": qcfg.bits,
            },
            "sg1": {
                "bundleIndex": 0,
                "inputList": [ipt.name],
                "isUnsupported": false,
                "layerName": "sg1",
                "layerType": "DeepLearning",
                "outputList": [opt.name],
                "removeActList": [],
            },
            "mxcc_sim": sim_plan,
        });

        let tail = if opts.mxq_version >= 8 {
            let ivg = vec![IvgMode {
                mode_id: match opts.core_mode {
                    CoreMode::Single | CoreMode::Multi => 0x80,
                    CoreMode::Global4 => 0x83,
                    CoreMode::Global8 | CoreMode::All => 0x84,
                },
                variants: vec![IvgVariant {
                    name: "default".to_string(),
                    variant_idx: 0,
                    meta: [0, 0, 0, 0],
                    conds: vec![],
                }],
            }];
            TailSection::V8InbIvg {
                inb: inb_entries,
                ivg,
            }
        } else {
            TailSection::V7Rlc(rlc_groups)
        };

        let mut file = MxqFile {
            header: MxqHeader {
                reserved0: 0,
                format_version: opts.mxq_version,
                target_arch: self.arch_id(),
                compiler_patch: 0,
                compiler_minor: 1,
                compiler_major: 0,
                flags: 0,
                file_checksum: 0,
                components: vec![
                    ComponentRev {
                        name: "aries-open-compiler".to_string(),
                        git_rev: *b"00000001",
                    },
                    ComponentRev {
                        name: "mxcc-container".to_string(),
                        git_rev: *b"00000001",
                    },
                ],
            },
            mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
            gcx: if opts.mxq_version >= 8 {
                Some([0u8; 20])
            } else {
                None
            },
            bundles: vec![Bundle {
                mta: [0, 0],
                cores,
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs,
                rmi: vec![
                    RmiEntry {
                        id: 16,
                        index: 0,
                        scale: 1.0,
                        zero_point: 0,
                    },
                    RmiEntry {
                        id: 17,
                        index: 1,
                        scale: 1.0,
                        zero_point: 0,
                    },
                ],
                cad: vec![],
                tail,
            }],
        };
        file.recompute_checksums();
        Ok(file)
    }
}
