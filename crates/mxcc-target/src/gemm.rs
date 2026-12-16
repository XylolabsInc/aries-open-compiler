// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Clean-room ARIES MLA100 native GEMM `.mxq` compiler (`Y = X @ W^T + b`).
//!
//! Supports arbitrary `(M, K, N)` in both **W4xA8** (`OC_pair_B32`) and **W8xA8** (INT8) while
//! keeping IMEM compact (`< 6 KiB` even for `102400 x 4096` `lm_head`) via hardware `BR_6b`
//! ping-pong loops over `<= 128`-OC-tile `0xFF44` Param SRAM chunks (`<= 64 KiB`) and
//! `<= 32`-K-tile Weight SRAM super-chunks (`<= 64 KiB` W4 / `<= 128 KiB` INT8).

use std::collections::HashMap;

use mxcc_container::*;
use mxcc_ir::FusedAct;
use mxcc_isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG,
    DEP_MAC_OUT, DEP_MAC1, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT, Instruction,
    MAC_WEIGHT_W4_FLAG, SRAM_ACT_0A, SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B, SRAM_DUMMY_SCRATCH,
    SRAM_PARAM_BASE, SRAM_WEIGHT_B0, SRAM_WEIGHT_B1, emit_imem_bootstrap, encode_stream,
};
use mxcc_quant::{
    ARIES_POST_MAC_SHIFT_OFFSET, align_up, encode_post_mac_params,
    encode_post_mac_params_per_channel, pack_weights_aries_int4_with_interleave,
    pack_weights_aries_int8,
};

use crate::{CoreMode, SimOp, SimOpKind, SimPlan, TargetError};

/// Single-place hardware ISA configuration knobs for ARIES GEMM emission.
///
/// If live silicon micro-probe confirmation requires adjusting any flag, shift bias, or bank
/// ceiling, updating `AriesGemmIsaKnobs::default()` updates every compiled GEMM subgraph at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AriesGemmIsaKnobs {
    /// Emit the 48-word single-core engine priming sequence before GEMM execution.
    pub use_engine_init: bool,
    /// `DEP ch=0x3` bit-18 commit flag (`0x04_0000`) on the final K-pass writing INT8 output.
    pub ch3_commit_flag: u32,
    /// When `true`, also set `ch3_commit_flag` on non-committing K-accumulation passes.
    pub ch3_flag_all_passes: bool,
    /// `MAC_EXEC reg6` precision flag selecting W4xA8 (`0x4000`).
    pub w4_reg6_flag: u32,
    /// `0xFF44` Stripe-7 `byte[496]` right-shift bias relative to Q0.16 (`23` -> `eff = m*2^-(b+nib-7)`).
    pub param_shift_offset: i32,
    /// Maximum OC-tiles (`x 512B`) loaded into `0x0090_0000` Param SRAM per chunk (`128` = `64 KiB`).
    pub max_param_oc_tiles_per_chunk: usize,
    /// Maximum K-tiles (`x 64` channels) per Weight SRAM super-chunk (`32` = `2048` ICs, matching `pack.rs`).
    pub max_k_tiles_per_super_chunk: usize,
}

impl Default for AriesGemmIsaKnobs {
    fn default() -> Self {
        Self {
            use_engine_init: true,
            ch3_commit_flag: DEP_CH3_COMMIT_FLAG,
            ch3_flag_all_passes: false,
            w4_reg6_flag: MAC_WEIGHT_W4_FLAG,
            param_shift_offset: ARIES_POST_MAC_SHIFT_OFFSET,
            max_param_oc_tiles_per_chunk: 128,
            max_k_tiles_per_super_chunk: 32,
        }
    }
}

/// Specification for compiling one Linear/GEMM projection `Y[M, N] = X[M, K] @ W[N, K]^T + b[N]`
/// into a standalone ARIES MLA100 `.mxq` subgraph.
pub struct AriesGemmSpec<'a> {
    pub name: &'a str,
    /// Batch / sequence token count (currently `M = 1` for decode; single-tile supports arbitrary `M`).
    pub m: usize,
    /// Input feature dimension `K`.
    pub k: usize,
    /// Output feature dimension `N`.
    pub n: usize,
    /// Weight bitwidth: `4` (W4xA8 `OC_pair_B32`) or `8` (W8xA8 INT8).
    pub bits: u8,
    /// Quantized weights `[N, K]` row-major (`[-8, 7]` for W4, `[-127, 127]` for W8).
    pub w_q: &'a [i8],
    /// Per-output-channel weight scales `[N]`.
    pub w_scales: &'a [f32],
    /// Optional FP32 bias `[N]`.
    pub bias: Option<&'a [f32]>,
    /// Input activation quantization scale.
    pub in_scale: f32,
    /// Scalar output activation quantization scale (used when `out_scales` is `None`).
    pub out_scale: f32,
    /// Optional per-output-channel hardware `0xFF44` scales `[N]` (eliminates output channel outlier crushing).
    pub out_scales: Option<&'a [f32]>,
    /// MXQ container format version (`7` or `8`).
    pub mxq_version: u16,
    /// Execution core mode (`Single` for Stage 2).
    pub core_mode: CoreMode,
    /// Hardware ISA emission knobs.
    pub knobs: AriesGemmIsaKnobs,
}

struct GemmArena {
    cursor: u64,
    regions: Vec<RlcRegion>,
}

impl GemmArena {
    fn new() -> Self {
        Self {
            cursor: 0,
            regions: Vec::new(),
        }
    }

    fn alloc(&mut self, size: usize, align: usize, kind: u32) -> u64 {
        let a = align.max(64) as u64;
        let off = self.cursor.div_ceil(a) * a;
        let sz = (size.max(64) as u64).div_ceil(64) * 64;
        self.cursor = off + sz;
        let addr = ARIES_DRAM_BASE_ADDR + off;
        self.regions.push(RlcRegion {
            npu_addr: addr,
            size: sz,
            kind,
        });
        addr
    }
}

type PatchLists = (Vec<u32>, Vec<u32>, Vec<u32>);

#[derive(Default)]
struct GemmPatches {
    map: HashMap<u64, PatchLists>,
}

impl GemmPatches {
    fn movi(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .0
            .push(word_idx as u32);
    }

    fn dma_load(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .1
            .push(word_idx as u32);
    }

    fn dma_store(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .2
            .push(word_idx as u32);
    }

    fn finish(self) -> Vec<RlcPatch> {
        let mut patches: Vec<RlcPatch> = self
            .map
            .into_iter()
            .map(|(base_addr, (l0, l1, l2))| RlcPatch {
                base_addr,
                movi_sites: l0,
                dma_load_sites: l1,
                dma_store_sites: l2,
            })
            .collect();
        patches.sort_by_key(|p| p.base_addr);
        patches
    }
}

fn single_core_cfg() -> CoreConfig {
    CoreConfig {
        core_id: 1,
        cluster_id: 1,
        mode_mask: 0x20,
    }
}

fn single_core_loc(npu_addr: u64) -> TargetLoc {
    let c = single_core_cfg();
    TargetLoc {
        core_id: c.core_id,
        cluster_id: c.cluster_id,
        mode_mask: c.mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr,
    }
}

fn emit_prologue(insts: &mut Vec<Instruction>, use_engine_init: bool) {
    for _ in 0..6 {
        insts.push(Instruction::nop_stall());
    }
    let reentry_branch_idx = insts.len();
    insts.push(Instruction::branch(0, 0x40));
    insts.push(Instruction::fence());

    // Word 8 (0x40): cold-start drain (leaves u=1 with bootstrap 0x40, primes u=5 and u=0)
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_STORE, 0));
    insts.push(Instruction::dma_sync(5));
    insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_ACT_LOAD, 0));
    insts.push(Instruction::dma_sync(0));
    let skip_reentry_idx = insts.len();
    insts.push(Instruction::branch(0, 0));

    // Re-entry preamble (runs on 2nd+ invocation when 0xFF40 is already in IMEM)
    let reentry_pc = (insts.len() * 8) as u32;
    insts[reentry_branch_idx] = Instruction::branch(0, reentry_pc);
    insts.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_SYS_LOAD, 0));
    insts.push(Instruction::dma_sync(1));
    insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_STORE, 0));
    insts.push(Instruction::dma_sync(5));
    insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_ACT_LOAD, 0));
    insts.push(Instruction::dma_sync(0));

    let body_pc = (insts.len() * 8) as u32;
    insts[skip_reentry_idx] = Instruction::branch(0, body_pc);

    if use_engine_init {
        insts.extend(Instruction::single_core_engine_init());
        insts.push(Instruction::ctrl_77(45, 0));
        insts.push(Instruction::ctrl_77(44, 1));
        insts.push(Instruction::movi(5, 0));
    }
}

fn emit_epilogue(insts: &mut Vec<Instruction>) {
    insts.extend_from_slice(&Instruction::single_core_done_epilogue());
    insts.push(Instruction::fence());
    for _ in 0..7 {
        insts.push(Instruction::halt());
    }
    while !(insts.len() * 8).is_multiple_of(64) {
        insts.push(Instruction::zero_pad());
    }
}

/// Emit one OC-tile step (across all `k_chunks`) using runtime pointers:
/// - `r34`: DDR weight offset for this OC tile (advanced in-place by `oc_w_bytes`)
/// - `r33`: DDR output offset for this OC tile (advanced in-place by `64`)
/// - `r31`: Param SRAM 64B-line pointer (advanced in-place by `8`)
/// - `r5`: OC-tile counter (advanced in-place by `1`)
#[allow(clippy::too_many_arguments)]
fn emit_one_oc_tile_step(
    insts: &mut Vec<Instruction>,
    patches: &mut GemmPatches,
    w_addr: u64,
    out_addr: u64,
    k_tiles: u32,
    k_chunks: &[u32],
    tile_bytes: u32,
    is_w4: bool,
    knobs: AriesGemmIsaKnobs,
    bank_parity: u8, // 0 -> Bank 0A; 1 -> Bank 0B
    is_first_global: bool,
    wait_param_reload: bool,
    is_last_global: bool,
) {
    let out_sram = if bank_parity == 0 {
        SRAM_ACT_0A
    } else {
        SRAM_ACT_0B
    };

    insts.push(Instruction::movi(36, out_sram));
    // r5 holds the global OC-tile index and serves as the hardware SRAM_08 ch=0xd slot register
    insts.push(Instruction::sram_region(0xd, 5, 37, 0, 36, 29));

    let mut k_acc_start = 0u32;
    let mut act_half_off = 0u32;

    for (ci, &chunk_tiles) in k_chunks.iter().enumerate() {
        let is_first_chunk = ci == 0;
        let is_last_chunk = ci + 1 == k_chunks.len();
        let even_tiles = chunk_tiles.div_ceil(2);
        let odd_tiles = chunk_tiles - even_tiles;
        let chunk_w_bytes = chunk_tiles * tile_bytes;
        let even_w_bytes = even_tiles * tile_bytes;

        // Strictly alternate Weight SRAM banks (B0 <-> B1) across EVERY consecutive K-chunk
        // both within an OC tile and across OC-tile boundaries so pipelined u=1 prefetch for
        // chunk ci+1 never overwrites the bank still being drained by chunk ci Pass B.
        let w_bank_idx = if k_chunks.len().is_multiple_of(2) {
            ci % 2
        } else {
            (usize::from(bank_parity) + ci) % 2
        };
        let w_bank_off: u32 = if w_bank_idx == 0 { 0 } else { 0x0002_0000 };
        let w_sram_dst = if w_bank_idx == 0 {
            SRAM_WEIGHT_B0
        } else {
            SRAM_WEIGHT_B1
        };

        // 1. Load this K-chunk's weights via 2D u=1 DMA (line len = 2048B W4 / 4096B INT8 <= AXI4 4 KiB)
        insts.push(Instruction::movi_pair(
            41,
            42,
            chunk_tiles as u16,
            tile_bytes as u16,
        ));
        insts.push(Instruction::movi(43, w_sram_dst));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
        ));
        let w_dma = insts.len();
        insts.push(Instruction::dma_load_1d(34, 43, 41, 42));
        patches.dma_load(w_addr, w_dma);
        insts.push(Instruction::alu_add_imm(34, 34, chunk_w_bytes));

        // 2. Pass A (Bank A: even K-tiles of this chunk)
        let wait_u3_a = is_first_global && is_first_chunk;
        if wait_u3_a {
            insts.push(Instruction::movi(62, 0));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if is_last_global {
            // Release this K-chunk's even ActSRAM slice (exact match to AlexNet FC2 [0x04ce..0x04d0])
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, SRAM_ACT_1A + act_half_off));
            insts.push(Instruction::movi(52, even_tiles * 64));
        } else {
            insts.push(Instruction::movi(51, 0));
        }
        let a_commits = is_last_chunk && odd_tiles == 0;
        if a_commits {
            insts.push(Instruction::movi(50, 1));
            insts.push(Instruction::movi(49, out_sram));
            insts.push(Instruction::movi(53, 0x40));
        } else {
            insts.push(Instruction::movi(50, 0));
        }
        insts.push(Instruction::movi(58, SRAM_ACT_1A + act_half_off));
        insts.push(Instruction::movi(59, out_sram));

        let ch9_wait_a = if wait_u3_a {
            DEP_SYNC_ACT_MAC | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        // Consume SRAM_08 ch=0xd (0xc000) on the final K-chunk Pass A (matches AlexNet FC2 [0x0519..0x0526])
        // and wait on u=3 (DEP_SYNC_ACT_MAC) when entering oct=0 or right after a mid-stream Param SRAM reload.
        let mut ch3_wait_a = DEP_MAC_OUT;
        if wait_u3_a || (wait_param_reload && is_first_chunk) {
            ch3_wait_a |= DEP_SYNC_ACT_MAC;
        }
        if is_last_chunk {
            ch3_wait_a |= DEP_SRAM_REGION;
        }
        let ch3_fl_a = if a_commits || knobs.ch3_flag_all_passes {
            knobs.ch3_commit_flag
        } else {
            0
        };
        let ch3_sig_a = if a_commits {
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        let ch5_sig_a = if odd_tiles == 0 {
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_a));
        insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(
            0x5,
            0,
            DEP_MAC_ENG,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_last(0x5, 0, ch5_sig_a, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(
            0x3,
            ch3_fl_a,
            DEP_MAC_OUT,
            ch3_wait_a,
        ));
        insts.push(Instruction::dep_last(0x3, ch3_fl_a, ch3_sig_a, DEP_MAC_OUT));

        let w_reg6_a = if is_w4 {
            (w_bank_off << 11) | knobs.w4_reg6_flag
        } else {
            w_bank_off << 10
        };
        insts.push(Instruction::movi(23, even_tiles));
        insts.push(Instruction::movi(25, (even_tiles - 1) << 16));
        insts.push(Instruction::movi(
            28,
            if a_commits { k_tiles - 1 } else { k_acc_start },
        ));
        insts.push(Instruction::movi(26, w_reg6_a));
        insts.push(Instruction::mac_exec_10(
            [31, 1, 23, 28, 5, 24, 26, 0, 25, 0],
            0x00,
        ));

        if odd_tiles == 0 {
            k_acc_start += chunk_tiles;
            act_half_off += even_tiles * 64;
            continue;
        }

        // 3. Pass B (Bank B: odd K-tiles of this chunk; commits final INT8 on last chunk!)
        let wait_u3_b = is_first_global && is_first_chunk;
        if wait_u3_b {
            insts.push(Instruction::movi(62, 1));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if is_last_global {
            // Release this K-chunk's odd ActSRAM slice (exact match to AlexNet FC2 [0x054b..0x054d])
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, SRAM_ACT_1B + act_half_off));
            insts.push(Instruction::movi(52, odd_tiles * 64));
        } else {
            insts.push(Instruction::movi(51, 0));
        }
        if is_last_chunk {
            insts.push(Instruction::movi(50, 1));
            insts.push(Instruction::movi(49, out_sram));
            insts.push(Instruction::movi(53, 0x40));
        } else {
            insts.push(Instruction::movi(50, 0));
        }
        insts.push(Instruction::movi(58, SRAM_ACT_1B + act_half_off));

        let ch9_wait_b = if wait_u3_b {
            DEP_SYNC_ACT_MAC | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        let ch3_wait_b = if wait_u3_b {
            DEP_SYNC_ACT_MAC | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        let ch3_fl = if is_last_chunk || knobs.ch3_flag_all_passes {
            knobs.ch3_commit_flag
        } else {
            0
        };
        let ch3_sig = if is_last_chunk {
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_b));
        insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(0x5, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_last(
            0x5,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
            DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_first(0x3, ch3_fl, DEP_MAC_OUT, ch3_wait_b));
        insts.push(Instruction::dep_last(0x3, ch3_fl, ch3_sig, DEP_MAC_OUT));

        let w_reg6_b = if is_w4 {
            ((w_bank_off + even_w_bytes) << 11) | knobs.w4_reg6_flag
        } else {
            (w_bank_off + even_w_bytes) << 10
        };
        // Exact match to AlexNet FC2 [0x0542]: chunk end index - 1 (= k_tiles - 1 on last chunk)
        let k_acc_b = k_acc_start + chunk_tiles - 1;
        if odd_tiles != even_tiles {
            insts.push(Instruction::movi(23, odd_tiles));
            insts.push(Instruction::movi(25, (odd_tiles - 1) << 16));
        }
        insts.push(Instruction::movi(30, k_acc_b));
        insts.push(Instruction::movi(26, w_reg6_b));
        insts.push(Instruction::mac_exec_10(
            [31, 1, 23, 30, 5, 24, 26, 0, 25, 0],
            0x00,
        ));

        k_acc_start += chunk_tiles;
        act_half_off += even_tiles * 64;
    }

    // 4. Sync u=4 -> Store 64B OC tile from out_sram -> DDR[r33] via u=5
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));
    insts.push(Instruction::sram_region(0xe, 5, 39, 0, 36, 29));
    insts.push(Instruction::movi(54, out_sram));
    insts.push(Instruction::movi(56, 0x40));
    insts.push(Instruction::mov_reg(62, 5));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    insts.push(Instruction::dma_store_1d_contig(36, 29, 33));
    patches.dma_store(out_addr, out_dma);

    // Advance DDR output pointer, param line pointer, and OC-tile index
    insts.push(Instruction::alu_add_imm(33, 33, 64));
    insts.push(Instruction::alu_add_imm(31, 31, 8));
    insts.push(Instruction::alu_add_imm(5, 5, 1));
}

/// Emit compact single-core ARIES instruction stream for `M = 1, K >= 128, N >= 64` GEMM using
/// `<= 64 KiB` Param SRAM chunk reloads and a `BR_6b` ping-pong loop over pairs of OC-tiles.
#[allow(clippy::too_many_arguments)]
fn emit_general_gemm_m1_stream(
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    p_addr: u64,
    k_pad: usize,
    n_pad: usize,
    is_w4: bool,
    knobs: AriesGemmIsaKnobs,
) -> (Vec<Instruction>, Vec<RlcPatch>) {
    let mut insts = Vec::new();
    let mut patches = GemmPatches::default();

    emit_prologue(&mut insts, knobs.use_engine_init);

    let k_tiles = (k_pad / 64) as u32;
    let total_even_k = k_tiles.div_ceil(2);
    let total_odd_k = k_tiles - total_even_k;
    let oc_tiles = n_pad / 64;
    let tile_bytes: u32 = if is_w4 { 2048 } else { 4096 };

    // Partition K-tiles into <= 32-tile super-chunks (exact match to pack.rs 2048-IC super-tiles)
    let super_lim = knobs.max_k_tiles_per_super_chunk.max(2) as u32;
    let mut k_chunks = Vec::new();
    let mut rem_k = k_tiles;
    while rem_k > 0 {
        let take = rem_k.min(super_lim);
        k_chunks.push(take);
        rem_k -= take;
    }

    // 1. Load all even K-tiles into ActSRAM Bank A (0x0010_0000) and all odd K-tiles into Bank B (0x0040_0000)
    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(27, 0x80)); // DDR stride between same-parity K-tiles
    insts.push(Instruction::movi(29, 0x40)); // 64B per K-tile

    for parity in 0u32..2 {
        let n_lines = if parity == 0 {
            total_even_k
        } else {
            total_odd_k
        };
        if n_lines == 0 {
            continue;
        }
        let sram_dst = if parity == 0 {
            SRAM_ACT_1A
        } else {
            SRAM_ACT_1B
        };
        let parity_bytes = n_lines * 64;
        let slot_reg = parity as u8;
        insts.push(Instruction::movi(23, n_lines));
        insts.push(Instruction::movi(38, parity_bytes));
        insts.push(Instruction::movi(43, sram_dst));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - ARIES_DRAM_BASE_ADDR) as u32 + parity * 64,
        ));
        insts.push(Instruction::sram_region(0x9, slot_reg, 35, 0, 43, 38));
        insts.push(Instruction::movi(54, sram_dst));
        insts.push(Instruction::movi(56, parity_bytes));
        insts.push(Instruction::movi(62, parity));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_2d(0, 46, 27, 29, 23, 43, 29, 8, 0));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        insts.push(Instruction::sram_region(0xa, slot_reg, 0, 0, 43, 38));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dma_sync(3));
    }

    // Initialize runtime pointers shared across all Param Chunks & OC tiles
    let w_base_movi = insts.len();
    insts.push(Instruction::movi(
        34,
        (w_addr - ARIES_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(w_addr, w_base_movi);
    let out_base_movi = insts.len();
    insts.push(Instruction::movi(
        33,
        (out_addr - ARIES_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(out_addr, out_base_movi);

    insts.push(Instruction::movi(24, k_pad as u32)); // reg5 = K
    insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
    insts.push(Instruction::movi(39, u32::from(DEP_DMA_STORE)));
    insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
    insts.push(Instruction::movi(60, 0x40));
    insts.push(Instruction::movi(61, 0x40));
    insts.push(Instruction::movi(63, 0));
    insts.push(Instruction::movi(5, 0)); // global OC-tile index

    // Partition OC-tiles into <= 128-tile (<= 64 KiB) Param SRAM chunks.
    // To keep IMEM tiny even for lm_head (1600 OC-tiles = 13 chunks), each param chunk reloads
    // 0xFF44 via u=1 (keeping u=1's 0x0002 MAC token intact!) and executes a compact BR_6b loop.
    let p_chunk_max = knobs.max_param_oc_tiles_per_chunk.max(2);
    let p_base_movi = insts.len();
    insts.push(Instruction::movi(
        44,
        (p_addr - ARIES_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(p_addr, p_base_movi);

    let mut global_done = 0usize;
    while global_done < oc_tiles {
        let chunk_oc = (oc_tiles - global_done).min(p_chunk_max);
        let chunk_p_bytes = (chunk_oc * 512) as u32;

        // Mid-stream Param SRAM reload barrier (exact match to DeiT-Tiny [0x1ecc..0x1ed2]):
        // wait for u=4 (all prior MAC_OUT reads of 0x0090_0000 complete!) before overwriting params.
        if global_done > 0 {
            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            insts.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                DEP_SYNC_MAC_OUT,
            ));
            insts.push(Instruction::dma_sync(4));
        } else {
            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        }

        // Reload this chunk's 0xFF44 params into 0x0090_0000 via 2D u=1 DMA (<= 4 KiB/line).
        // A 1-OC-tile chunk uses a full 4096B page transfer to satisfy the Single Param SRAM rule.
        // Signal u=3 (DEP_SYNC_ACT_MAC) in addition to self so a u=3 barrier guarantees the new
        // Param SRAM contents land BEFORE MAC_OUT (ch=0x3) prefetches 0x0090_0000 for this chunk.
        let p_wait = if global_done > 0 {
            DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD
        } else {
            DEP_DMA_SYS_LOAD
        };
        let (p_lines, p_line_bytes) = if chunk_oc == 1 {
            (1u16, 4096u16)
        } else {
            (chunk_oc as u16, 512u16)
        };
        insts.push(Instruction::movi_pair(41, 42, p_lines, p_line_bytes));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
            p_wait,
        ));
        let p_dma = insts.len();
        insts.push(Instruction::dma_load_1d(44, 22, 41, 42));
        patches.dma_load(p_addr, p_dma);
        insts.push(Instruction::alu_add_imm(44, 44, chunk_p_bytes));
        insts.push(Instruction::movi(31, 0)); // reset param 64B-line ptr to 0 for this chunk

        // Synchronize Param SRAM DMA completion via u=3:
        // - chunk 0: join p_dma into u=3 before oct=0's wait_u3_a DMA_SYNC(3).
        // - chunk > 0: emit u=3 -> MAC_OUT (DEP_MAC_OUT) token consumed by the peeled first tile.
        insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        insts.push(Instruction::movi(62, 0));
        let p_sync_sig = if global_done > 0 {
            DEP_SYNC_ACT_MAC | DEP_MAC_OUT
        } else {
            DEP_SYNC_ACT_MAC
        };
        insts.push(Instruction::dep_first(
            0x0,
            0,
            p_sync_sig,
            DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
        ));
        insts.push(Instruction::dma_sync(3));

        let chunk_start = global_done;
        let chunk_end = global_done + chunk_oc;
        let mut cur = chunk_start;

        // Peel first tile of chunk:
        // - oct == 0 consumes u=3 Bank A/B handoffs (which now also follow chunk 0 p_dma)
        // - oct == chunk_start > 0 consumes the u=3 -> ch=0x3 Param SRAM reload barrier
        if cur == 0 {
            let is_last = oc_tiles == 1;
            emit_one_oc_tile_step(
                &mut insts,
                &mut patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                tile_bytes,
                is_w4,
                knobs,
                0,
                true,
                false,
                is_last,
            );
            cur += 1;
        } else {
            let is_last = cur + 1 == oc_tiles;
            emit_one_oc_tile_step(
                &mut insts,
                &mut patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                tile_bytes,
                is_w4,
                knobs,
                (cur % 2) as u8,
                false,
                true,
                is_last,
            );
            cur += 1;
        }

        // Peel odd tile if needed so main BR_6b loop runs on aligned even/odd ping-pong pairs
        let reserve_last = usize::from(chunk_end == oc_tiles && cur < chunk_end);
        let loop_end_raw = chunk_end - reserve_last;
        if cur < loop_end_raw && (cur % 2 == 1) {
            emit_one_oc_tile_step(
                &mut insts,
                &mut patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                tile_bytes,
                is_w4,
                knobs,
                1,
                false,
                false,
                false,
            );
            cur += 1;
        }

        // Compact hardware BR_6b ping-pong loop processing 2 OC tiles (Bank 0A + Bank 0B) per iter
        let pairs = (loop_end_raw.saturating_sub(cur)) / 2;
        if pairs > 0 {
            let pair_target = (cur + pairs * 2) as u32;
            insts.push(Instruction::movi(45, pair_target));
            let loop_pc = (insts.len() * 8) as u32;
            emit_one_oc_tile_step(
                &mut insts,
                &mut patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                tile_bytes,
                is_w4,
                knobs,
                0,
                false,
                false,
                false,
            );
            emit_one_oc_tile_step(
                &mut insts,
                &mut patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                tile_bytes,
                is_w4,
                knobs,
                1,
                false,
                false,
                false,
            );
            insts.push(Instruction::branch_lt(5, 45, loop_pc));
            cur += pairs * 2;
        }

        // Handle any trailing 1-2 peeled tiles in this chunk (including global last tile releasing Bank A/B)
        while cur < chunk_end {
            let is_last = cur + 1 == oc_tiles;
            emit_one_oc_tile_step(
                &mut insts,
                &mut patches,
                w_addr,
                out_addr,
                k_tiles,
                &k_chunks,
                tile_bytes,
                is_w4,
                knobs,
                (cur % 2) as u8,
                false,
                false,
                is_last,
            );
            cur += 1;
        }

        global_done = chunk_end;
    }

    emit_epilogue(&mut insts);
    (insts, patches.finish())
}

/// Emit single-tile `M x 64 x 64` GEMM stream when `K <= 64 && N <= 64`.
#[allow(clippy::too_many_arguments)]
fn emit_single_tile_stream(
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    p_addr: u64,
    m_rows: u32,
    is_w4: bool,
    knobs: AriesGemmIsaKnobs,
) -> (Vec<Instruction>, Vec<RlcPatch>) {
    let mut insts = Vec::new();
    let mut patches = GemmPatches::default();
    emit_prologue(&mut insts, knobs.use_engine_init);

    let act_bytes = m_rows * 64;
    let w_bytes: u32 = if is_w4 { 2048 } else { 4096 };
    let w_reg6: u32 = if is_w4 { knobs.w4_reg6_flag } else { 0 };

    // Load 4096B page of 0xFF44 into Param SRAM 0x0090_0000 via u=1 (r54=0x0060_0040)
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
    let p_movi = insts.len();
    insts.push(Instruction::movi(
        44,
        (p_addr - ARIES_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(7, 6, 1, 4096));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD,
        DEP_DMA_SYS_LOAD,
    ));
    let p_dma = insts.len();
    insts.push(Instruction::dma_load_1d(44, 22, 7, 6));
    patches.movi(p_addr, p_movi);
    patches.dma_load(p_addr, p_dma);

    // Load input activations first (SRAM_08 order: 9, a, d, e)
    insts.push(Instruction::movi(43, SRAM_ACT_1A));
    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(38, act_bytes));
    let in_movi = insts.len();
    insts.push(Instruction::movi(
        46,
        (in_addr - ARIES_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
    insts.push(Instruction::movi(54, SRAM_ACT_1A));
    insts.push(Instruction::movi(56, act_bytes));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
    ));
    let in_dma = insts.len();
    insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
    patches.movi(in_addr, in_movi);
    patches.dma_load(in_addr, in_dma);

    insts.push(Instruction::sram_region(0xa, 0, 0, 0, 43, 38));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_sync(3));

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    let w_movi = insts.len();
    insts.push(Instruction::movi(
        46,
        (w_addr - ARIES_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi(42, w_bytes));
    insts.push(Instruction::movi(43, SRAM_WEIGHT_B0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
    ));
    let w_dma = insts.len();
    insts.push(Instruction::dma_load_1d_contig(1, 46, 42, 43));
    patches.movi(w_addr, w_movi);
    patches.dma_load(w_addr, w_dma);

    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
        DEP_SYNC_ACT_MAC,
    ));
    insts.push(Instruction::dma_sync(3));

    insts.push(Instruction::movi(36, SRAM_ACT_0A));
    insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
    insts.push(Instruction::movi(29, act_bytes));
    insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));

    insts.push(Instruction::movi(51, 1));
    insts.push(Instruction::movi(48, SRAM_ACT_1A));
    insts.push(Instruction::movi(52, act_bytes));
    insts.push(Instruction::movi(50, 1));
    insts.push(Instruction::movi(49, SRAM_ACT_0A));
    insts.push(Instruction::movi(53, act_bytes));
    insts.push(Instruction::movi(58, SRAM_ACT_1A));
    insts.push(Instruction::movi(59, SRAM_ACT_0A));
    insts.push(Instruction::movi(60, act_bytes));
    insts.push(Instruction::movi(61, act_bytes));
    insts.push(Instruction::movi(63, 0));
    // Hardware-reserved SRAM_08 ch=0xd slot register for MAC_OUT (must match ch=0xd slot=0!)
    insts.push(Instruction::movi(5, 0));

    insts.push(Instruction::dep_first(
        0x9,
        0,
        DEP_MAC_ENG,
        DEP_SYNC_ACT_MAC | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
    insts.push(Instruction::dep_first(
        0x5,
        0,
        DEP_MAC_ENG,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(
        0x5,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_first(
        0x3,
        knobs.ch3_commit_flag,
        DEP_MAC_OUT,
        DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dep_last(
        0x3,
        knobs.ch3_commit_flag,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
        DEP_MAC_OUT,
    ));

    insts.push(Instruction::movi(31, 0));
    insts.push(Instruction::movi(20, m_rows));
    insts.push(Instruction::movi(24, 64));
    insts.push(Instruction::movi(26, w_reg6));
    insts.push(Instruction::mac_exec_10(
        [31, 20, 1, 0, 0, 24, 26, 0, 0, 0],
        0x00,
    ));

    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));

    insts.push(Instruction::movi(27, u32::from(DEP_DMA_STORE)));
    let out_movi = insts.len();
    insts.push(Instruction::movi(
        47,
        (out_addr - ARIES_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0xe, 0, 27, 0, 36, 29));
    insts.push(Instruction::movi(54, SRAM_ACT_0A));
    insts.push(Instruction::movi(56, act_bytes));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    insts.push(Instruction::dma_store_1d_contig(36, 29, 47));
    patches.movi(out_addr, out_movi);
    patches.dma_store(out_addr, out_dma);

    emit_epilogue(&mut insts);
    (insts, patches.finish())
}

/// Compile one quantized Linear/GEMM projection into a validated, self-contained ARIES `.mxq`.
pub fn compile_aries_gemm(spec: &AriesGemmSpec<'_>) -> crate::Result<MxqFile> {
    if spec.bits != 4 && spec.bits != 8 {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!("unsupported bits {} (expected 4 or 8)", spec.bits),
        });
    }
    if spec.m == 0 || spec.k == 0 || spec.n == 0 {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: format!("zero GEMM dimension ({}x{}x{})", spec.m, spec.k, spec.n),
        });
    }
    if spec.w_q.len() != spec.n * spec.k || spec.w_scales.len() != spec.n {
        return Err(TargetError::Lowering {
            node: spec.name.to_string(),
            message: "weight or scale buffer length mismatch".to_string(),
        });
    }

    let is_w4 = spec.bits == 4;
    let is_single_tile = spec.k <= 64 && spec.n <= 64;
    let k_pad = align_up(spec.k, 64);
    let n_pad = align_up(spec.n, 64);
    let bank_interleaved = k_pad >= 128;

    let w_packed = if is_w4 {
        pack_weights_aries_int4_with_interleave(spec.w_q, spec.n, spec.k, 1, 1, bank_interleaved)
    } else {
        pack_weights_aries_int8(spec.w_q, spec.n, spec.k, 1, 1, bank_interleaved)
    };

    let bias_vec: Vec<f32> = match spec.bias {
        Some(b) => b.to_vec(),
        None => vec![0.0f32; spec.n],
    };
    let (mut p_bytes, base_shift) = if let Some(os) = spec.out_scales {
        if os.len() != spec.n {
            return Err(TargetError::Lowering {
                node: spec.name.to_string(),
                message: format!("out_scales length {} != N {}", os.len(), spec.n),
            });
        }
        encode_post_mac_params_per_channel(&bias_vec, spec.in_scale, spec.w_scales, os, 1.0)
    } else {
        encode_post_mac_params(&bias_vec, spec.in_scale, spec.w_scales, spec.out_scale, 1.0)
    };
    // Allow knobs.param_shift_offset to adjust every tile's byte[496] if calibrated on silicon
    if spec.knobs.param_shift_offset != ARIES_POST_MAC_SHIFT_OFFSET {
        let delta = spec.knobs.param_shift_offset - ARIES_POST_MAC_SHIFT_OFFSET;
        for blk in p_bytes.as_chunks_mut::<512>().0 {
            blk[496] = (i32::from(blk[496]) + delta).clamp(0, 255) as u8;
        }
    }

    let p_chunk_max = spec.knobs.max_param_oc_tiles_per_chunk.max(2);
    let oc_tiles = n_pad / 64;
    let last_chunk_offset = ((oc_tiles.saturating_sub(1)) / p_chunk_max) * p_chunk_max * 512;
    let min_p_bytes = p_bytes.len().max(last_chunk_offset + 4096);
    let padded_p = align_up(min_p_bytes, 4096);
    p_bytes.resize(padded_p, 0);

    let mut arena = GemmArena::new();
    let in_addr = arena.alloc(spec.m * k_pad, 4096, 1);
    let out_addr = arena.alloc(spec.m * n_pad, 4096, 2);
    let w_addr = arena.alloc(w_packed.len(), 4096, 5);
    let p_addr = arena.alloc(p_bytes.len(), 4096, 6);

    let (insts, patches) = if is_single_tile {
        emit_single_tile_stream(
            in_addr,
            out_addr,
            w_addr,
            p_addr,
            spec.m as u32,
            is_w4,
            spec.knobs,
        )
    } else {
        emit_general_gemm_m1_stream(
            in_addr, out_addr, w_addr, p_addr, k_pad, n_pad, is_w4, spec.knobs,
        )
    };

    let isa_bytes = encode_stream(&insts);
    let isa_len = isa_bytes.len();
    let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6);

    let mut blobs = vec![
        BinBlob::new(BlobKind::Weights, vec![single_core_loc(w_addr)], w_packed),
        BinBlob::new(BlobKind::Params, vec![single_core_loc(p_addr)], p_bytes),
    ];

    let boot_bytes =
        emit_imem_bootstrap((isa_addr - ARIES_DRAM_BASE_ADDR) as u32, isa_len, false).to_vec();
    let boot_patch = RlcPatch {
        base_addr: isa_addr,
        movi_sites: vec![1],
        dma_load_sites: vec![6],
        dma_store_sites: vec![],
    };

    let isa_blob = BinBlob::new(
        BlobKind::Instructions,
        vec![single_core_loc(isa_addr)],
        isa_bytes,
    );
    let boot_blob = BinBlob::new(
        BlobKind::Bootstrap,
        vec![single_core_loc(ARIES_IMEM_C0_LOCAL0)],
        boot_bytes,
    );

    let tail = if spec.mxq_version >= 8 {
        TailSection::V8InbIvg {
            inb: vec![
                InbEntry {
                    blob: isa_blob,
                    regions: arena.regions.clone(),
                    patches,
                    variant_id: 0,
                },
                InbEntry {
                    blob: boot_blob,
                    regions: arena.regions.clone(),
                    patches: vec![boot_patch],
                    variant_id: 0,
                },
            ],
            ivg: vec![IvgMode {
                mode_id: 0x80,
                variants: vec![IvgVariant {
                    name: "decode_m1".to_string(),
                    variant_idx: 0,
                    meta: [0, 0, 0, 0],
                    conds: vec![],
                }],
            }],
        }
    } else {
        blobs.push(isa_blob);
        blobs.push(boot_blob);
        TailSection::V7Rlc(vec![
            RlcGroup {
                regions: arena.regions.clone(),
                patches,
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: isa_addr,
                    blob_slot: 0,
                }],
            },
            RlcGroup {
                regions: arena.regions.clone(),
                patches: vec![boot_patch],
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: ARIES_IMEM_C0_LOCAL0,
                    blob_slot: 0x14,
                }],
            },
        ])
    };

    let in_hwc = [spec.m as u32, 1, spec.k as u32];
    let in_hwc_pad = [spec.m as u32, 1, k_pad as u32];
    let out_hwc = [spec.m as u32, 1, spec.n as u32];
    let out_hwc_pad = [spec.m as u32, 1, n_pad as u32];

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![single_core_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: in_hwc,
        logical_shape: in_hwc,
        padded_shape: in_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![spec.in_scale],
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
        name: "output".to_string(),
        locs: vec![single_core_loc(out_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: if spec.out_scales.is_some() {
            0x0003
        } else {
            0x0002
        },
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: out_hwc,
        logical_shape: out_hwc,
        padded_shape: out_hwc_pad,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: match spec.out_scales {
            Some(os) => os.to_vec(),
            None => vec![spec.out_scale],
        },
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

    let sim_plan = SimPlan {
        paired_shifts: true,
        input_vid: 0,
        output_vid: 1,
        output_vids: vec![1],
        addresses: vec![],
        input_shape: vec![spec.m, spec.k],
        output_shape: vec![spec.m, spec.n],
        input_scale: spec.in_scale,
        output_scale: spec.out_scale,
        params_blob_idx: Some(1),
        lut_blob_idx: None,
        ops: vec![SimOp {
            name: spec.name.to_string(),
            inputs: vec![0],
            output: 1,
            out_shape: vec![spec.m, spec.n],
            in_scale: spec.in_scale,
            out_scale: spec.out_scale,
            kind: SimOpKind::Linear {
                weight_blob_idx: 0,
                param_byte_offset: 0,
                base_shift,
                lut_byte_offset: None,
                oc: spec.n,
                ic: spec.k,
                bits: spec.bits,
                bank_interleaved,
                act: FusedAct::None,
                w_scales: spec.w_scales.to_vec(),
                smooth_scales: None,
            },
        }],
    };

    let mma_json = serde_json::json!({
        // Populate non-null recurrentStates and srcShapeMap for MXQv7 metadata readers while
        // preserving the native mxcc-llm source tag (not claiming ONNX origin).
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "mxcc-llm",
            "srcShapeMap": {
                "input": [1, in_hwc[0], in_hwc[1], in_hwc[2]],
                "output": [1, out_hwc[0], out_hwc[1], out_hwc[2]],
            },
            "projectionName": spec.name,
        },
        "provenance": {
            "compiler": "aries-open-compiler/mxcc",
            "version": "0.1.0",
            "targetDevice": "aries-rb",
            "bits": spec.bits,
            "mode": format!("{:?}", spec.core_mode),
        },
        "sg1": {
            "bundleIndex": 0,
            "inputList": ["input"],
            "isUnsupported": false,
            "layerName": "sg1",
            "layerType": "DeepLearning",
            "outputList": ["output"],
            "removeActList": [],
        },
        "mxcc_sim": sim_plan,
    });

    let mut file = MxqFile {
        header: MxqHeader {
            reserved0: 0,
            format_version: spec.mxq_version,
            target_arch: TARGET_ARCH_ARIES_RB,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "aries-open-compiler".to_string(),
                    git_rev: *b"00000003",
                },
                ComponentRev {
                    name: "mxcc-container".to_string(),
                    git_rev: *b"00000003",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: if spec.mxq_version >= 8 {
            Some([0u8; 20])
        } else {
            None
        },
        bundles: vec![Bundle {
            mta: [0, 0],
            cores: vec![single_core_cfg()],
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, VecDeque};

    struct SimStats {
        steps: usize,
        halted: bool,
        deadlocks: Vec<String>,
        u1_max_line: u32,
        param_bytes: u64,
        weight_bytes: u64,
        out_stores: Vec<(u32, u32)>,
        mac_oc_tiles: Vec<u32>,
        mac_commits: usize,
    }

    /// True asynchronous multi-unit FIFO hardware scoreboard + dataflow simulator for emitted
    /// ARIES GEMM streams (models MAC0/MAC1/MAC_OUT/VEC/SFU/u0/u1/u3/u4/u5 FIFOs, SRAM_08,
    /// scalar ALU/BR_6b loops, DMA line bounds, and MAC_EXEC register arguments).
    #[allow(clippy::too_many_arguments)]
    fn sim_async_scoreboard(
        insts: &[Instruction],
        start_wi: usize,
        is_reentry: bool,
        in_off: u32,
        out_off: u32,
        w_off: u32,
        p_off: u32,
        k_pad: u32,
        is_w4: bool,
    ) -> SimStats {
        let mut r = [0u32; 64];
        r[0] = 0;
        r[1] = 1;
        let mut pc = start_wi;

        let units: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10];
        let mut fifos: [VecDeque<(usize, u16, u16, bool)>; 16] =
            std::array::from_fn(|_| VecDeque::new());
        let mut tokens = [[0i32; 16]; 16];
        if !is_reentry {
            // 0xFF14 bootstrap executed u=1 (bit 6) with sig=0x0040
            tokens[6][6] = 1;
        }
        let mut sram08: BTreeMap<u32, i32> = BTreeMap::new();
        let mut pending: [Vec<(u16, u16)>; 16] = std::array::from_fn(|_| Vec::new());

        let drain_ready = |fifos: &mut [VecDeque<(usize, u16, u16, bool)>; 16],
                           tokens: &mut [[i32; 16]; 16],
                           sram08: &mut BTreeMap<u32, i32>| {
            let mut progressed = true;
            while progressed {
                progressed = false;
                for &ubit in &units {
                    while let Some(&(_, sig, wait, check_self_peer)) = fifos[ubit].front() {
                        let need_s8 = (wait & 0xc000) == 0xc000;
                        let um = 1u32 << ubit;
                        if need_s8 && *sram08.get(&um).unwrap_or(&0) <= 0 {
                            break;
                        }
                        let lo_bit = if check_self_peer { 0 } else { 2 };
                        let mut ok = true;
                        for (sb, &tok) in tokens[ubit].iter().enumerate().take(14).skip(lo_bit) {
                            if ((wait >> sb) & 1) != 0 && tok <= 0 {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                        fifos[ubit].pop_front();
                        if need_s8 {
                            *sram08.entry(um).or_default() -= 1;
                        }
                        for (sb, tok) in tokens[ubit].iter_mut().enumerate().take(14).skip(lo_bit) {
                            if ((wait >> sb) & 1) != 0 {
                                *tok -= 1;
                            }
                        }
                        for (db, row) in tokens.iter_mut().enumerate().take(14) {
                            if ((sig >> db) & 1) != 0 {
                                row[ubit] += 1;
                            }
                        }
                        progressed = true;
                    }
                }
            }
        };

        let mut steps = 0usize;
        let mut halted = false;
        let mut u1_max_line = 0u32;
        let mut param_bytes = 0u64;
        let mut weight_bytes = 0u64;
        let mut prev_w_bank: Option<u32> = None;
        let mut expect_param_reload_ch3_wait = false;
        let mut param_reload_count = 0usize;
        let mut out_stores = Vec::new();
        let mut mac_oc_tiles = Vec::new();
        let mut mac_commits = 0usize;
        let max_steps = 2_000_000usize;

        while pc < insts.len() && steps < max_steps {
            steps += 1;
            let ins = insts[pc];
            let lo = ins.lo;
            let hi = ins.hi;
            let op = hi >> 24;
            let mut next_pc = pc + 1;

            match op {
                0x20 => {
                    let rd = (hi & 63) as usize;
                    if rd >= 2 {
                        r[rd] = lo;
                    }
                }
                0x24 => {
                    let rhi = ((hi >> 6) & 63) as usize;
                    let rlo = (hi & 63) as usize;
                    if rhi >= 2 {
                        r[rhi] = (lo >> 16) & 0xffff;
                    }
                    if rlo >= 2 {
                        r[rlo] = lo & 0xffff;
                    }
                }
                0x2c | 0x2e => {
                    let rd0 = (hi & 63) as usize;
                    let rs0 = ((lo >> 26) & 63) as usize;
                    let rd1 = ((hi >> 6) & 63) as usize;
                    let rs1 = ((lo >> 20) & 63) as usize;
                    if rd0 >= 2 {
                        r[rd0] = r[rs0];
                    }
                    if op == 0x2c && rd1 >= 2 {
                        r[rd1] = r[rs1];
                    }
                }
                0x48 => {
                    let sub = (hi >> 16) & 0xf0;
                    let rs = ((hi >> 6) & 63) as usize;
                    let rd = (hi & 63) as usize;
                    if rd >= 2 {
                        r[rd] = match sub {
                            0x00 | 0x10 => r[rs].wrapping_add(lo),
                            0x20 | 0x30 => r[rs].wrapping_shl(lo & 31),
                            0x40 | 0x50 => r[rs].wrapping_shr(lo & 31),
                            _ => r[rd],
                        };
                    }
                }
                0x68 => {
                    if !(hi == 0x6800_0040 && lo == 0) {
                        let ra = ((hi >> 6) & 63) as usize;
                        let rb = (hi & 63) as usize;
                        if r[ra] == r[rb] {
                            next_pc = (lo / 8) as usize;
                        }
                    }
                }
                0x6b => {
                    let ra = ((hi >> 6) & 63) as usize;
                    let rb = (hi & 63) as usize;
                    if r[ra] < r[rb] {
                        next_pc = (lo / 8) as usize;
                    }
                }
                0x04..=0x06 => {
                    let ch = ((hi >> 20) & 0xf) as usize;
                    let sig = (lo >> 16) as u16;
                    let wait = (lo & 0xffff) as u16;
                    if op == 0x04 {
                        pending[ch].clear();
                    }
                    pending[ch].push((sig, wait));
                }
                0x08 => {
                    let r_um = ((hi >> 8) & 63) as usize;
                    let um = r[r_um];
                    if um != 0 {
                        *sram08.entry(um).or_default() += 1;
                    }
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x0c => {
                    let u = (hi >> 21) & 7;
                    let is_sync = lo == 0x0001_0000 || lo == 0x0381_0800;
                    if !is_sync {
                        let ra = ((hi >> 15) & 63) as usize;
                        let rc = ((hi >> 3) & 63) as usize;
                        let rd = (((hi & 7) << 3) | ((lo >> 29) & 7)) as usize;
                        let re = ((lo >> 23) & 63) as usize;
                        let len = r[rc];
                        let nlin = r[rd];
                        let bytes = u64::from(len) * u64::from(nlin);
                        if u == 1 {
                            u1_max_line = u1_max_line.max(len);
                            if r[re] == SRAM_PARAM_BASE {
                                assert!(r[ra] >= p_off, "param DMA src below p_off: 0x{:x}", r[ra]);
                                assert!(
                                    bytes <= 65536,
                                    "param SRAM chunk overflow: {bytes}B > 64 KiB"
                                );
                                if param_bytes > 0 {
                                    param_reload_count += 1;
                                    expect_param_reload_ch3_wait = true;
                                }
                                param_bytes += bytes;
                            } else {
                                assert!(
                                    r[re] == SRAM_WEIGHT_B0 || r[re] == SRAM_WEIGHT_B1,
                                    "unexpected u=1 weight dst 0x{:x}",
                                    r[re]
                                );
                                assert_ne!(
                                    prev_w_bank,
                                    Some(r[re]),
                                    "consecutive weight DMAs targeted same SRAM bank 0x{:x} at pc=0x{:x}",
                                    r[re],
                                    pc
                                );
                                prev_w_bank = Some(r[re]);
                                assert!(
                                    r[ra] >= w_off,
                                    "weight DMA src below w_off: 0x{:x}",
                                    r[ra]
                                );
                                assert!(
                                    bytes <= 131_072,
                                    "weight SRAM bank overflow: {bytes}B > 128 KiB"
                                );
                                weight_bytes += bytes;
                            }
                        } else if u == 0 {
                            assert!(r[ra] >= in_off, "act load below in_off");
                        } else if u == 5 {
                            assert!(r[re] >= out_off, "act store below out_off");
                            out_stores.push((r[re] - out_off, bytes as u32));
                        }
                    }
                    let ubit = match u {
                        0 => Some(5usize),
                        1 => Some(6),
                        3 => Some(8),
                        4 => Some(9),
                        5 => Some(10),
                        _ => None,
                    };
                    if let Some(ub) = ubit {
                        for &(sig, wait) in &pending[0] {
                            fifos[ub].push_back((pc, sig, wait, true));
                        }
                        pending[0].clear();
                    }
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x10..=0x13 => {
                    let word = (u64::from(hi) << 32) | u64::from(lo);
                    let mut mregs = [0usize; 10];
                    for (i, slot) in mregs.iter_mut().enumerate() {
                        *slot = ((word >> (53 - i * 5)) & 0x1f) as usize;
                    }
                    // Skip the two dummy MACs in single_core_engine_init (flags == 0x20)
                    if (lo & 0xff) == 0x00 {
                        if expect_param_reload_ch3_wait {
                            let ch3_first_wait = pending[0x3].first().map(|&(_, w)| w).unwrap_or(0);
                            assert_ne!(
                                ch3_first_wait & DEP_SYNC_ACT_MAC,
                                0,
                                "first MAC_OUT after mid-stream Param SRAM reload must wait on u=3 (DEP_SYNC_ACT_MAC)"
                            );
                            expect_param_reload_ch3_wait = false;
                        }
                        assert_eq!(r[mregs[5]], k_pad, "MAC reg5 != k_pad");
                        let w_r6 = r[mregs[6]];
                        if is_w4 {
                            assert_ne!(w_r6 & MAC_WEIGHT_W4_FLAG, 0, "W4 flag missing in reg6");
                        } else {
                            assert_eq!(w_r6 & MAC_WEIGHT_W4_FLAG, 0, "W4 flag set in INT8 reg6");
                        }
                        let k_acc = r[mregs[3]];
                        let oc_t = r[mregs[4]];
                        if r[50] == 1 {
                            assert_eq!(
                                k_acc,
                                (k_pad / 64) - 1,
                                "committing MAC must have reg3 == k_tiles - 1"
                            );
                            mac_commits += 1;
                            mac_oc_tiles.push(oc_t);
                        }
                    }
                    for &(ch, ub) in &[(0x5usize, 1usize), (0x9, 0), (0x3, 2)] {
                        for &(sig, wait) in &pending[ch] {
                            fifos[ub].push_back((pc, sig, wait, false));
                        }
                        pending[ch].clear();
                    }
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x14 => {
                    for &(sig, wait) in &pending[0] {
                        fifos[3].push_back((pc, sig, wait, true));
                    }
                    pending[0].clear();
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x18 => {
                    for &(sig, wait) in &pending[0] {
                        fifos[4].push_back((pc, sig, wait, true));
                    }
                    pending[0].clear();
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x6c => {
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                }
                0x7c => {
                    drain_ready(&mut fifos, &mut tokens, &mut sram08);
                    halted = true;
                    break;
                }
                _ => {}
            }
            pc = next_pc;
        }

        assert!(
            !expect_param_reload_ch3_wait,
            "mid-stream param reload ({param_reload_count}) was not consumed by MAC_OUT"
        );
        drain_ready(&mut fifos, &mut tokens, &mut sram08);
        let mut deadlocks = Vec::new();
        for &ub in &units {
            for &(wi, sig, wait, _) in &fifos[ub] {
                deadlocks.push(format!(
                    "[0x{wi:04x}] ubit={ub} stalled wait=0x{wait:04x} sig=0x{sig:04x}"
                ));
            }
        }
        SimStats {
            steps,
            halted,
            deadlocks,
            u1_max_line,
            param_bytes,
            weight_bytes,
            out_stores,
            mac_oc_tiles,
            mac_commits,
        }
    }

    #[test]
    fn gemm_streams_pass_async_hardware_scoreboard_all_ax31_and_edge_shapes() {
        let cases: &[(&str, usize, usize, bool)] = &[
            // Edge shapes
            ("edge_64x64_w4", 64, 64, true),
            ("edge_64x64_i8", 64, 64, false),
            ("edge_64x128_w4", 64, 128, true),
            ("edge_128x64_w4", 128, 64, true),
            ("edge_192x192_w4", 192, 192, true),
            ("edge_128x2112_k33_w4", 128, 2112, true),
            ("edge_8320x64_2pchunks_w4", 8320, 64, true),
            ("edge_8320x2112_2pchunks_k33_w4", 8320, 2112, true),
            // Exact skt/A.X-3.1-Light LlamaForCausalLM shapes (W4 + W8)
            ("ax31_qkv_4096x4096_w4", 4096, 4096, true),
            ("ax31_qkv_4096x4096_i8", 4096, 4096, false),
            ("ax31_gate_10880x4096_w4", 10880, 4096, true),
            ("ax31_down_4096x10880_w4", 4096, 10880, true),
            ("ax31_lm_head_102400x4096_w4", 102400, 4096, true),
            ("ax31_lm_head_102400x4096_i8", 102400, 4096, false),
        ];

        let knobs = AriesGemmIsaKnobs::default();
        for &(label, n, k, is_w4) in cases {
            let k_pad = align_up(k, 64);
            let n_pad = align_up(n, 64);
            let oc_tiles = n_pad / 64;
            let k_tiles = k_pad / 64;
            let tile_bytes: u64 = if is_w4 { 2048 } else { 4096 };
            let in_addr = ARIES_DRAM_BASE_ADDR;
            let out_addr = ARIES_DRAM_BASE_ADDR + 0x0010_0000;
            let w_addr = ARIES_DRAM_BASE_ADDR + 0x0100_0000;
            let p_addr = ARIES_DRAM_BASE_ADDR + 0x2000_0000;

            let (insts, _patches) = if k_pad == 64 && n_pad == 64 {
                emit_single_tile_stream(in_addr, out_addr, w_addr, p_addr, 1, is_w4, knobs)
            } else {
                emit_general_gemm_m1_stream(
                    in_addr, out_addr, w_addr, p_addr, k_pad, n_pad, is_w4, knobs,
                )
            };

            let imem_bytes = insts.len() * 8;
            assert!(
                imem_bytes < 0x1_ffc0,
                "{label}: IMEM {imem_bytes}B exceeds 128 KiB SRAM!"
            );

            for (mode, start_wi, is_re) in [("cold", 8usize, false), ("reentry", 0usize, true)] {
                let st = sim_async_scoreboard(
                    &insts,
                    start_wi,
                    is_re,
                    (in_addr - ARIES_DRAM_BASE_ADDR) as u32,
                    (out_addr - ARIES_DRAM_BASE_ADDR) as u32,
                    (w_addr - ARIES_DRAM_BASE_ADDR) as u32,
                    (p_addr - ARIES_DRAM_BASE_ADDR) as u32,
                    k_pad as u32,
                    is_w4,
                );
                assert!(
                    st.halted && st.deadlocks.is_empty(),
                    "{label} ({mode}): halted={} steps={} deadlocks={:?}",
                    st.halted,
                    st.steps,
                    st.deadlocks
                );
                assert!(
                    st.u1_max_line <= 4096,
                    "{label} ({mode}): u=1 line len {}B > 4096B AXI4 limit",
                    st.u1_max_line
                );
                let p_chunk_max = knobs.max_param_oc_tiles_per_chunk.max(2);
                let expected_param_bytes = if (k_pad == 64 && n_pad == 64) || oc_tiles == 1 {
                    4096
                } else {
                    let full_chunks = oc_tiles / p_chunk_max;
                    let rem = oc_tiles % p_chunk_max;
                    let rem_bytes = if rem == 1 {
                        4096u64
                    } else {
                        (rem as u64) * 512
                    };
                    (full_chunks as u64) * (p_chunk_max as u64) * 512 + rem_bytes
                };
                assert_eq!(
                    st.param_bytes, expected_param_bytes,
                    "{label} ({mode}): param DMA bytes mismatch"
                );
                assert_eq!(
                    st.weight_bytes,
                    (oc_tiles as u64) * (k_tiles as u64) * tile_bytes,
                    "{label} ({mode}): weight DMA bytes mismatch"
                );
                assert_eq!(
                    st.mac_commits, oc_tiles,
                    "{label} ({mode}): committing MAC count != oc_tiles"
                );
                let expected_octs: Vec<u32> = (0..oc_tiles as u32).collect();
                assert_eq!(
                    st.mac_oc_tiles, expected_octs,
                    "{label} ({mode}): MAC oc_tile sequence mismatch"
                );
                let expected_stores: Vec<(u32, u32)> =
                    (0..oc_tiles as u32).map(|i| (i * 64, 64)).collect();
                assert_eq!(
                    st.out_stores, expected_stores,
                    "{label} ({mode}): DDR output store coverage mismatch"
                );
            }
        }
    }

    #[test]
    fn compile_aries_gemm_single_tile_and_multitile_pass_mxqv7_validation() {
        use mxcc_isa::validate_container;
        for &(name, k, n, bits) in &[
            ("single_tile_64x64_i8", 64usize, 64usize, 8u8),
            ("single_tile_64x64_w4", 64usize, 64usize, 4u8),
            ("single_oc_256x64_w4", 256usize, 64usize, 4u8),
            ("multitile_256x256_w4", 256usize, 256usize, 4u8),
        ] {
            let weights_q = vec![1i8; n * k];
            let w_scales = vec![0.05f32; n];
            let bias = vec![0.0f32; n];
            let spec = AriesGemmSpec {
                name,
                m: 1,
                k,
                n,
                bits,
                w_q: &weights_q,
                w_scales: &w_scales,
                bias: Some(&bias),
                in_scale: 0.05,
                out_scale: 0.05,
                out_scales: None,
                core_mode: CoreMode::Single,
                mxq_version: 7,
                knobs: AriesGemmIsaKnobs::default(),
            };
            let mxq = compile_aries_gemm(&spec).expect("compile_aries_gemm");
            let rep = validate_container(&mxq);
            assert!(
                rep.is_ok() && rep.warnings().next().is_none(),
                "{name} failed validation: {:?}",
                rep.findings
            );
            let mma = mxq.mma[0].decode_json().expect("decode @MMA");
            assert!(mma["info"]["recurrentStates"].is_object());
            assert!(mma["info"]["srcShapeMap"].is_object());
            let isa_blob = mxq.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Instructions)
                .expect("ISA blob");
            let insts = mxcc_isa::decode_stream(&isa_blob.data).expect("decode_stream");
            let ei_idx = insts
                .iter()
                .position(|w| w.hi == 0x0400_0000 && w.lo == 0x0020_0278)
                .expect("engine_init");
            let ei_end = ei_idx + 2;
            assert_eq!(
                insts.get(ei_end + 1),
                Some(&Instruction::ctrl_77(45, 0)),
                "{name} missing adjacent CTRL_77 r45=0 at word {}",
                ei_end + 1
            );
            assert_eq!(
                insts.get(ei_end + 2),
                Some(&Instruction::ctrl_77(44, 1)),
                "{name} missing adjacent CTRL_77 r44=1 at word {}",
                ei_end + 2
            );
            assert_eq!(
                insts.get(ei_end + 3),
                Some(&Instruction::movi(5, 0)),
                "{name} missing adjacent movi(r5, 0) at word {}",
                ei_end + 3
            );
        }
    }
}
