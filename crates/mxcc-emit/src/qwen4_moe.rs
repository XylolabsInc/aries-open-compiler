// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `Qwen4-35B-A3B` (`model_type: "qwen4_moe"` / `"qwen4_moe_text"`) compiler (`mxcc compile-llm`)
//! emitting native ARIES MLA100 `.mxq` subgraphs, compact 4-bank DDR heterogeneous MoE expert
//! slabs, compact host INT8 mHC (`Qwen4GatedResidual`) weights, and optional host block-32 INT2
//! PLE (`Qwen4PLELayer`) sidecar files into an `.mxqpack` (`MXQP` v2) bundle with
//! `ArchFamily::Qwen4MoE`.
//!
//! Architecture summary (`Qwen/Qwen4-35B-A3B`, 40 layers `LLLF * 10`):
//! - 30 Gated DeltaNet (`linear_attention`) layers using **sigmoid** output gate
//!   (`output_gate_type = "sigmoid"`, `y = rms_norm(ssm_out, linear_attn.norm.weight) * sigmoid(z)`,
//!   one-centered `linear_attn.norm.weight`) + 10 gated full-attention (`full_attention`) layers
//!   with zero-centered `q_norm`/`k_norm`, partial RoPE (`0.25`, `theta = 10_000_000`), and fused
//!   interleaved `[Q_head, Gate_head]` `q_proj` (`attn_output_gate = true`). Sparse
//!   `.self_attn.indexer.*` weights are skipped (mathematically identical to dense causal attention
//!   for all `seq_len <= 2048`).
//! - **Delta 1 (`Qwen4GatedResidual` 4-stream mHC, `hc_count = 4, hc_lowrank = 256`)**:
//!   Residual state has `hc_count` parallel streams `[4, H]`. Every layer wraps attention/GDN and
//!   MoE with `attn_hyper_connection` and `mlp_hyper_connection`, plus the final
//!   `hyper_connection_mixer` replacing `model.norm`. Stored as compact per-row symmetric Q8 host
//!   tensors (`~340 MiB` host RAM, zero MLA100 DRAM).
//! - **Delta 2 (`Qwen4PLELayer` at 1-based `ple_layer_ids = [2]` -> 0-based `layers.1.ple.*`)**:
//!   Pure 64-bit integer n-gram hashing (`qwen4_ngram_row_ids`) + host block-32 symmetric INT2
//!   lookup (`40 B/row`, embedded for small tests or external `--ple-out` sidecar for 35B) +
//!   `key_proj`/`value_proj` + signed-sqrt gate + 9-slot dilated depthwise conv1d (`k=4, d=3`).
//! - **Delta 3 (256-expert SwiGLU MoE + gated shared expert on ALL 40 layers)**:
//!   Reuses `aries_ext::moe_dispatch::MoeLayerDispatch` (`RouterScoring::SoftmaxTopK`,
//!   `norm_topk_prob = true`, `MoeActivation::SwiGlu`), supporting heterogeneous bitwidth groups
//!   (e.g., `W4` hot + `W2` cold experts in the same layer) plus scalar-gated shared expert
//!   (`sigmoid(x @ shared_expert_gate.T) * shared_swiglu(x)`).

use mxcc_quant::PortableMath;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use mxcc_container::{ARIES_DRAM_BASE_ADDR, BlobKind, MxqFile};
use mxcc_ext::{
    ArchComponentRef, ArchFamily, HostTensorDtype, LayerQuantMeta, MxqPackBuilder, MxqPackReader,
    MxqPackValidator, QuantMethodTag, QuantScheme, TensorLayout, W6PlanesMeta, XyloArch,
    XyloDynParams, XyloExt, XyloIoHints, XyloQuant,
};
use mxcc_quant::{
    ARIES_W6_A16_CODE_MAX, ARIES_W6_PLANE_FACTOR, WeightQuantMethod,
    quantize_gptq_from_activations_with_options, quantize_per_channel_minmax,
    quantize_per_channel_mse,
};
use mxcc_sim::validate_container;
use mxcc_target::{AriesGemmSpec, CoreMode, compile_aries_gemm};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gemma4::compute_shard_count_for_mode_resident_checked;
use crate::llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlmEvalReport, SafetensorEntry,
    argmax_f32, bf16_to_f32, check_a16_calib_entry, compute_per_channel_out_scales, cosine_f32,
    decode_host_tensor_f32 as decode_raw_host_f32, f16_to_f32, f32_slice_to_le_bytes,
    fwht_blocks_inplace, fwht_vecs, index_safetensors_file, kl_divergence_logits,
    matmul_batch_f32 as llm_matmul_batch_f32, matrix_row_rms, matvec_f32, nll_for_target,
    o16_fallback_step, o16_out_step, partition_oc_shards, rms_norm_f32,
};
use crate::sim::{CachedAriesLinear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

const BANK_STRIDE: u64 = 0x1_0000_0000;
const MAX_DDR_BANKS: usize = 4;

/// Magic bytes at the start of an external Qwen4 INT2-b32 symmetric PLE sidecar file.
pub const PLE_INT2_SIDECAR_MAGIC: [u8; 8] = *b"Q4PLE2B0";
/// Sidecar header length in bytes (64-byte aligned).
pub const PLE_INT2_SIDECAR_HEADER_BYTES: usize = 64;
/// Sidecar header format version.
pub const PLE_INT2_SIDECAR_VERSION: u32 = 1;
/// Maximum PLE INT2 byte size embedded directly inside `.mxqpack` when `--ple-out` is omitted.
const MAX_EMBEDDED_PLE_BYTES: u64 = 128 * 1024 * 1024;

/// Per-bank `@WEG` weight slices plus Bank-0 `@PRM` descriptor bytes for one compiled expert.
type ExpertWegPrm = ([Option<Vec<u8>>; MAX_DDR_BANKS], Vec<u8>);

/// Per-layer `(gate_up_bits_per_expert, down_bits_per_expert)` overrides for heterogeneous MoE
/// expert width groups (e.g., hot experts at W4 + cold experts at W2 inside `MoeExpertBank`).
pub type Qwen4MoEExpertBitsMap = BTreeMap<usize, (Vec<u8>, Vec<u8>)>;

/// Packed byte width per row of symmetric block-32 INT2 PLE (`40 B/row` for `row_dim = 128`).
#[inline]
pub const fn ple_int2_row_bytes(row_dim: usize) -> usize {
    (row_dim / 16) * 4 + (row_dim / 32) * 2
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).p_exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.p_exp()
    } else {
        (1.0 + x.p_exp()).p_ln()
    }
}

fn swiglu_vec(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu_f32(g) * u)
        .collect()
}

fn matmul_batch_f32(w: &[f32], oc: usize, ic: usize, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    llm_matmul_batch_f32(xs, w, oc, ic)
}

fn decode_host_tensor_f32(reader: &MxqPackReader<'_>, name: &str) -> Result<Vec<f32>> {
    let entry = reader
        .manifest
        .find_entry(name)
        .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' not found")))?;
    let dtype = entry.dtype;
    let raw = reader
        .read_entry(name)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    Ok(decode_raw_host_f32(&raw, dtype))
}

fn decode_optional_host_tensor_f32(
    reader: &MxqPackReader<'_>,
    name: &str,
) -> Result<Option<Vec<f32>>> {
    if reader.manifest.find_entry(name).is_none() {
        return Ok(None);
    }
    decode_host_tensor_f32(reader, name).map(Some)
}

fn quantize_rows_q8(mat: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; rows * cols];
    let mut scales = vec![1.0f32; rows];
    q8.par_chunks_mut(cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .for_each(|(r, (dst, scale_out))| {
            let row = &mat[r * cols..(r + 1) * cols];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let inv = 1.0 / sc;
            *scale_out = sc;
            for (d, &v) in dst.iter_mut().zip(row.iter()) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        });
    (q8, scales)
}

fn dequant_rows_q8_to_f32(q8: &[u8], scales: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let sc = scales[r];
        let src = &q8[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (d, &q) in dst.iter_mut().zip(src.iter()) {
            *d = f32::from(q as i8) * sc;
        }
    }
    out
}

fn decode_host_q8_or_f32_matrix(
    reader: &MxqPackReader<'_>,
    base: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let entry = reader
        .manifest
        .find_entry(base)
        .ok_or_else(|| EmitError::Other(format!("host matrix '{base}' not found")))?;
    let raw = reader
        .read_entry(base)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    match entry.dtype {
        Some(HostTensorDtype::Q8) => {
            let scales = decode_host_tensor_f32(reader, &format!("{base}_scales"))?;
            if raw.len() != rows * cols || scales.len() != rows {
                return Err(EmitError::Other(format!(
                    "host Q8 matrix '{base}' size mismatch (q8={}, scales={}, expected {rows}x{cols})",
                    raw.len(),
                    scales.len()
                )));
            }
            Ok(dequant_rows_q8_to_f32(&raw, &scales, rows, cols))
        }
        other => {
            let v = decode_raw_host_f32(&raw, other);
            if v.len() != rows * cols {
                return Err(EmitError::Other(format!(
                    "host matrix '{base}' len {} != {rows}x{cols}",
                    v.len()
                )));
            }
            Ok(v)
        }
    }
}

// ============================================================================
// Pure 64-bit Integer N-Gram Hash & Symmetric Block-32 INT2 PLE Codec
// ============================================================================

/// Compute exact per-token n-gram table row indices using pure 64-bit integer multiply/XOR/modulo.
///
/// Matches `Qwen4MoeTextNGramEmbedding.forward` bit-for-bit across both multi-token prefill
/// (`len > 1`) and incremental single-token decode (`len == 1`), including `eos_token_id` segment
/// resets and Euclidean modulo (`i64::rem_euclid`) matching `torch.remainder`.
///
/// Returns `(row_ids [S][(ngram_size - 1) * heads_per_ngram], next_prev_context [ngram_size - 1])`.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_ngram_row_ids(
    token_ids: &[usize],
    layer_multipliers: &[i64],
    ngram_heads_vocab_sizes: &[i64],
    ngram_heads_offsets: &[i64],
    eos_token_id: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    prev_context: Option<&[i64]>,
) -> (Vec<Vec<usize>>, Vec<i64>) {
    let ctx_len = ngram_size.saturating_sub(1);
    let eos = eos_token_id as i64;
    let mut prev = vec![eos; ctx_len];
    if let Some(p) = prev_context {
        if p.len() >= ctx_len {
            prev.copy_from_slice(&p[p.len() - ctx_len..]);
        } else {
            let pad = ctx_len - p.len();
            prev[pad..].copy_from_slice(p);
        }
    }

    let mut history: Vec<i64> = Vec::with_capacity(ctx_len + token_ids.len());
    history.extend_from_slice(&prev);
    for &t in token_ids {
        history.push(t as i64);
    }

    let seq_len = history.len();
    let mut pos_in_seg = vec![0i64; seq_len];
    let mut prev_eos_inc = -1i64;
    for (p, &tok) in history.iter().enumerate() {
        let prev_eos = prev_eos_inc;
        let seg_start = prev_eos + 1;
        pos_in_seg[p] = (p as i64) - seg_start;
        if tok == eos {
            prev_eos_inc = p as i64;
        }
    }

    let total_heads = ctx_len * heads_per_ngram;
    let mut out = Vec::with_capacity(token_ids.len());
    let mut shifted = vec![0i64; ngram_size];

    for p in ctx_len..seq_len {
        shifted[0] = history[p];
        for (shift, sh_slot) in shifted.iter_mut().enumerate().skip(1) {
            let src_pos = (p as i64) - (shift as i64);
            let valid = pos_in_seg[p] >= (shift as i64) && src_pos >= 0;
            *sh_slot = if valid {
                history[src_pos as usize]
            } else {
                eos
            };
        }

        let mut row_ids = Vec::with_capacity(total_heads);
        for ngram in 2..=ngram_size {
            let s_idx = (ngram - 2) * heads_per_ngram;
            let mut mixed = shifted[0].wrapping_mul(layer_multipliers[0]);
            for k in 1..ngram {
                mixed ^= shifted[k].wrapping_mul(layer_multipliers[k]);
            }
            for h_i in 0..heads_per_ngram {
                let head = s_idx + h_i;
                let vsize = ngram_heads_vocab_sizes[head];
                let off = ngram_heads_offsets[head];
                let rid = mixed.rem_euclid(vsize) + off;
                row_ids.push(rid as usize);
            }
        }
        out.push(row_ids);
    }

    let next_prev = if ctx_len > 0 {
        history[seq_len - ctx_len..].to_vec()
    } else {
        Vec::new()
    };
    (out, next_prev)
}

/// Pack `[num_rows, row_dim]` FP32 PLE rows into 4-level symmetric L2-MSE optimal block-32 INT2.
///
/// Block-32 symmetric 4-level INT2 codec:
/// - Levels: `{-1.5, -0.5, +0.5, +1.5} * scale_bf16` (2-bit codes `0, 1, 2, 3`) with 3 alternating
///   least-squares scale-refit iterations per 32-element group.
/// - Per-row layout (`40 B/row` for `row_dim = 128`):
///   `[row_dim / 16 u32 LE packed code words | row_dim / 32 u16 LE BF16 scales]`.
pub fn pack_ple_int2_b32_sym(
    rows_f32: &[f32],
    num_rows: usize,
    row_dim: usize,
) -> Result<Vec<u8>> {
    if row_dim == 0 || !row_dim.is_multiple_of(32) {
        return Err(EmitError::Other(format!(
            "PLE row_dim must be a positive multiple of 32, got {row_dim}"
        )));
    }
    if rows_f32.len() != num_rows * row_dim {
        return Err(EmitError::Other(format!(
            "PLE input len {} != {num_rows} x {row_dim}",
            rows_f32.len()
        )));
    }
    let row_bytes = ple_int2_row_bytes(row_dim);
    let n_groups = row_dim / 32;
    let n_words = row_dim / 16;
    let mut out = vec![0u8; num_rows * row_bytes];

    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, dst)| {
            let row = &rows_f32[r * row_dim..(r + 1) * row_dim];
            let scales_off = n_words * 4;
            for g in 0..n_groups {
                let grp = &row[g * 32..(g + 1) * 32];
                let amax = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let mut sc = (amax / 1.85).max(1e-8);
                for _ in 0..3 {
                    let mut num = 0.0f32;
                    let mut den = 0.0f32;
                    for &v in grp {
                        let q = (v / sc + 2.0).floor().clamp(0.0, 3.0);
                        let lvl = q - 1.5;
                        num += v * lvl;
                        den += lvl * lvl;
                    }
                    sc = (num / den.max(1e-8)).max(1e-8);
                }
                let sc_bf16 = f32_to_bf16(sc);
                let scf = bf16_to_f32(sc_bf16).max(1e-8);
                for sub in 0..2 {
                    let mut word = 0u32;
                    for j in 0..16 {
                        let v = grp[sub * 16 + j];
                        let q = (v / scf + 2.0).floor().clamp(0.0, 3.0) as u32;
                        word |= (q & 3) << (2 * j);
                    }
                    let w_off = (g * 2 + sub) * 4;
                    dst[w_off..w_off + 4].copy_from_slice(&word.to_le_bytes());
                }
                let s_off = scales_off + g * 2;
                dst[s_off..s_off + 2].copy_from_slice(&sc_bf16.to_le_bytes());
            }
        });

    Ok(out)
}

/// Dequantize one packed symmetric block-32 INT2 PLE row into `dst[0..row_dim]`.
pub fn dequant_ple_int2_b32_sym_row(
    row_bytes: &[u8],
    row_dim: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row_dim == 0 || !row_dim.is_multiple_of(32) {
        return Err(EmitError::Other(format!(
            "PLE row_dim must be a positive multiple of 32, got {row_dim}"
        )));
    }
    let expected = ple_int2_row_bytes(row_dim);
    if row_bytes.len() < expected || dst.len() < row_dim {
        return Err(EmitError::Other(format!(
            "PLE dequant buffer too small (bytes={} < {expected}, dst={} < {row_dim})",
            row_bytes.len(),
            dst.len()
        )));
    }
    let n_groups = row_dim / 32;
    let scales_off = (row_dim / 16) * 4;
    for g in 0..n_groups {
        let s_off = scales_off + g * 2;
        let sc = bf16_to_f32(u16::from_le_bytes([row_bytes[s_off], row_bytes[s_off + 1]]));
        for sub in 0..2 {
            let w_off = (g * 2 + sub) * 4;
            let word = u32::from_le_bytes([
                row_bytes[w_off],
                row_bytes[w_off + 1],
                row_bytes[w_off + 2],
                row_bytes[w_off + 3],
            ]);
            let base = g * 32 + sub * 16;
            for j in 0..16 {
                let q = ((word >> (2 * j)) & 3) as f32;
                dst[base + j] = (q - 1.5) * sc;
            }
        }
    }
    Ok(())
}

/// Build the 64-byte header for a Qwen4 INT2-b32 symmetric PLE sidecar file.
pub fn encode_ple_int2_sidecar_header(
    num_rows: u64,
    row_dim: usize,
) -> [u8; PLE_INT2_SIDECAR_HEADER_BYTES] {
    let mut hdr = [0u8; PLE_INT2_SIDECAR_HEADER_BYTES];
    hdr[0..8].copy_from_slice(&PLE_INT2_SIDECAR_MAGIC);
    hdr[8..12].copy_from_slice(&PLE_INT2_SIDECAR_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&(row_dim as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&num_rows.to_le_bytes());
    hdr[24..28].copy_from_slice(&(ple_int2_row_bytes(row_dim) as u32).to_le_bytes());
    hdr
}

/// Serialize a complete in-memory PLE INT2-b32 sidecar (`64 B header + packed_rows`).
pub fn encode_ple_int2_sidecar_bytes(
    num_rows: u64,
    row_dim: usize,
    packed_rows: &[u8],
) -> Vec<u8> {
    let hdr = encode_ple_int2_sidecar_header(num_rows, row_dim);
    let mut out = Vec::with_capacity(PLE_INT2_SIDECAR_HEADER_BYTES + packed_rows.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(packed_rows);
    out
}

/// Write a PLE INT2-b32 sidecar file (`64 B header + packed_rows`) to `path`.
pub fn write_ple_int2_sidecar(
    path: &Path,
    num_rows: u64,
    row_dim: usize,
    packed_rows: &[u8],
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| EmitError::Other(format!("creating {}: {e}", parent.display())))?;
    }
    let file = File::create(path)
        .map_err(|e| EmitError::Other(format!("creating {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    let hdr = encode_ple_int2_sidecar_header(num_rows, row_dim);
    w.write_all(&hdr)
        .map_err(|e| EmitError::Other(format!("writing PLE header: {e}")))?;
    w.write_all(packed_rows)
        .map_err(|e| EmitError::Other(format!("writing PLE payload: {e}")))?;
    w.flush()
        .map_err(|e| EmitError::Other(format!("flushing PLE sidecar: {e}")))?;
    Ok(())
}

// ============================================================================
// Exact FP32 Math: mHC (Qwen4GatedResidual), PLE, Sigmoid-GDN, Full Attn, MoE
// ============================================================================

struct HcWeights {
    /// Pre-baked `1.0 + hc_norm.weight`, layout `[hc_count * H]`.
    norm_gamma: Vec<f32>,
    /// `[hc_lowrank, hc_count * H]`.
    w_down: Vec<f32>,
    /// `[hc_count * H, hc_lowrank]`.
    w_up: Vec<f32>,
    /// Optional `[hc_count, hc_count * H]` (`None` on final `hyper_connection_mixer`).
    block_inject: Option<Vec<f32>>,
}

impl HcWeights {
    /// Exact port of `Qwen4GatedResidual::route_decode` on one token `hyper [hc_count * H]`.
    fn route_one(
        &self,
        hyper: &[f32],
        hc_count: usize,
        h: usize,
        lowrank: usize,
        eps: f32,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let total = hc_count * h;
        let inv_hc = 1.0 / (hc_count as f32);
        let mut normed = vec![0.0f32; total];
        for c in 0..hc_count {
            let n = rms_norm_f32(
                &hyper[c * h..(c + 1) * h],
                &self.norm_gamma[c * h..(c + 1) * h],
                eps,
            );
            normed[c * h..(c + 1) * h].copy_from_slice(&n);
        }
        let down_lr = matvec_f32(&normed, &self.w_down, lowrank, total);
        let act_lr: Vec<f32> = down_lr.iter().map(|&v| silu_f32(v * inv_hc)).collect();
        let up_logits = matvec_f32(&act_lr, &self.w_up, total, lowrank);

        let mut mixed = vec![0.0f32; h];
        for c in 0..hc_count {
            let u_c = &up_logits[c * h..(c + 1) * h];
            let n_c = &normed[c * h..(c + 1) * h];
            for d in 0..h {
                mixed[d] += sigmoid_f32(u_c[d]) * n_c[d];
            }
        }
        for v in &mut mixed {
            *v *= inv_hc;
        }

        let inject = self.block_inject.as_ref().map(|w_inj| {
            let raw = matvec_f32(&normed, w_inj, hc_count, total);
            raw.iter()
                .map(|&v| 2.0 * sigmoid_f32(v * inv_hc))
                .collect::<Vec<f32>>()
        });
        (mixed, inject)
    }

    fn inject_one(hyper: &mut [f32], branch_out: &[f32], inject: &[f32], hc_count: usize, h: usize) {
        for (c, &inj_c) in inject.iter().enumerate().take(hc_count) {
            let dst = &mut hyper[c * h..(c + 1) * h];
            for (d, &b) in dst.iter_mut().zip(branch_out.iter()) {
                *d += inj_c * b;
            }
        }
    }
}

struct PleLayerWeights {
    /// `[hc_count * H, ple_embed_dim]`
    key_proj: Vec<f32>,
    /// `[H, ple_embed_dim]`
    value_proj: Vec<f32>,
    /// Pre-baked `1.0 + norm_key.weight` `[hc_count * H]`
    gamma_key: Vec<f32>,
    /// Pre-baked `1.0 + norm_query.weight` `[hc_count * H]`
    gamma_query: Vec<f32>,
    /// Pre-baked `1.0 + norm_conv.weight` `[hc_count * H]`
    gamma_conv: Vec<f32>,
    /// `[hc_count * H, conv_kernel_size]` (tap 0 oldest `t-9`, tap `k-1` newest `t`)
    conv1d_w: Vec<f32>,
    layer_multipliers: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    ngram_heads_offsets: Vec<i64>,
}

/// Exact port of `Qwen4PLELayer::step_decode` for one token, mutating `conv_ring` (`state_len`
/// slots of `[hc_count * H]`) and adding the PLE delta into `hyper [hc_count * H]`.
#[allow(clippy::too_many_arguments)]
fn ple_step_inplace(
    hyper: &mut [f32],
    emb_row: &[f32],
    ple: &PleLayerWeights,
    conv_ring: &mut [Vec<f32>],
    hc_count: usize,
    h: usize,
    ple_embed_dim: usize,
    conv_k: usize,
    conv_dilation: usize,
    eps: f32,
) {
    let total = hc_count * h;
    let inv_sqrt_h = (h as f32).sqrt().recip();

    let key_flat = matvec_f32(emb_row, &ple.key_proj, total, ple_embed_dim);
    let val_row = matvec_f32(emb_row, &ple.value_proj, h, ple_embed_dim);

    let mut sig_g = vec![0.0f32; hc_count];
    for c in 0..hc_count {
        let kn = rms_norm_f32(
            &key_flat[c * h..(c + 1) * h],
            &ple.gamma_key[c * h..(c + 1) * h],
            eps,
        );
        let qn = rms_norm_f32(
            &hyper[c * h..(c + 1) * h],
            &ple.gamma_query[c * h..(c + 1) * h],
            eps,
        );
        let dot: f64 = kn
            .iter()
            .zip(qn.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let gate_raw = (dot as f32) * inv_sqrt_h;
        let abs_g = gate_raw.abs().max(1e-6);
        let sgn_g = if gate_raw > 0.0 {
            1.0f32
        } else if gate_raw < 0.0 {
            -1.0f32
        } else {
            0.0f32
        };
        sig_g[c] = sigmoid_f32(sgn_g * abs_g.sqrt());
    }

    let mut gated = vec![0.0f32; total];
    let mut gated_normed = vec![0.0f32; total];
    for c in 0..hc_count {
        let g_c = sig_g[c];
        let dst = &mut gated[c * h..(c + 1) * h];
        for (d, &v) in dst.iter_mut().zip(val_row.iter()) {
            *d = g_c * v;
        }
        let cn = rms_norm_f32(dst, &ple.gamma_conv[c * h..(c + 1) * h], eps);
        gated_normed[c * h..(c + 1) * h].copy_from_slice(&cn);
    }

    // Dilated depthwise conv1d (k=4, dilation=3 -> state_len=9 slots [t-9..t-1]).
    for ch in 0..total {
        let cw = &ple.conv1d_w[ch * conv_k..(ch + 1) * conv_k];
        let mut acc = gated_normed[ch] * cw[conv_k - 1];
        for (tap, &w_tap) in cw.iter().take(conv_k - 1).enumerate() {
            let slot_idx = tap * conv_dilation;
            acc += conv_ring[slot_idx][ch] * w_tap;
        }
        hyper[ch] += gated[ch] + silu_f32(acc);
    }

    let state_len = conv_ring.len();
    if state_len > 0 {
        conv_ring.rotate_left(1);
        conv_ring[state_len - 1].copy_from_slice(&gated_normed);
    }
}

/// Exact float32 causal Gated DeltaNet chunk evaluation supporting Qwen4's **sigmoid** `z` gate
/// (`use_sigmoid_gate = true`) as well as Qwen3.5's `silu` gate (`use_sigmoid_gate = false`).
#[allow(clippy::too_many_arguments)]
fn qwen4_gdn_chunk_f32(
    raw_qkv: &[Vec<f32>],
    zs: &[Vec<f32>],
    a_vals: &[Vec<f32>],
    b_vals: &[Vec<f32>],
    conv1d_w: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    conv_k: usize,
    eps: f32,
    use_sigmoid_gate: bool,
) -> Vec<Vec<f32>> {
    let seq_len = raw_qkv.len();
    let key_dim = hk * dk;
    let val_dim = hv * dv;
    let conv_dim = 2 * key_dim + val_dim;
    let rep = (hv / hk.max(1)).max(1);
    let q_scale = (dk as f32).sqrt().recip();

    let mixed: Vec<Vec<f32>> = (0..seq_len)
        .into_par_iter()
        .map(|t| {
            let mut dst = vec![0.0f32; conv_dim];
            for c in 0..conv_dim {
                let cw = &conv1d_w[c * conv_k..(c + 1) * conv_k];
                let mut acc = 0.0f32;
                for (j, &w_j) in cw.iter().enumerate() {
                    let src_t = (t as isize) - ((conv_k - 1 - j) as isize);
                    if src_t >= 0 {
                        acc += raw_qkv[src_t as usize][c] * w_j;
                    }
                }
                dst[c] = silu_f32(acc);
            }
            dst
        })
        .collect();

    let per_head: Vec<Vec<Vec<f32>>> = (0..hv)
        .into_par_iter()
        .map(|h_idx| {
            let kh = h_idx / rep;
            let mut state = vec![0.0f32; dk * dv];
            let mut q_normed = vec![0.0f32; dk];
            let mut k_normed = vec![0.0f32; dk];
            let mut kv_mem = vec![0.0f32; dv];
            let mut y_head = vec![0.0f32; dv];
            let mut head_outs = Vec::with_capacity(seq_len);

            for t in 0..seq_len {
                let m = &mixed[t];
                let z_h = &zs[t][h_idx * dv..(h_idx + 1) * dv];
                let q_raw = &m[kh * dk..(kh + 1) * dk];
                let k_raw = &m[key_dim + kh * dk..key_dim + (kh + 1) * dk];
                let v_raw = &m[2 * key_dim + h_idx * dv..2 * key_dim + (h_idx + 1) * dv];

                let q_ss: f64 = q_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
                for i in 0..dk {
                    q_normed[i] = q_raw[i] * q_inv;
                }
                let k_ss: f64 = k_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
                for i in 0..dk {
                    k_normed[i] = k_raw[i] * k_inv;
                }

                let beta = sigmoid_f32(b_vals[t][h_idx]);
                let g = -a_log[h_idx].p_exp() * softplus_f32(a_vals[t][h_idx] + dt_bias[h_idx]);
                let decay = g.p_exp();

                for s in &mut state {
                    *s *= decay;
                }
                kv_mem.fill(0.0);
                for i in 0..dk {
                    let ki = k_normed[i];
                    let row = &state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        kv_mem[j] += row[j] * ki;
                    }
                }
                for i in 0..dk {
                    let ki = k_normed[i];
                    let row = &mut state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        let delta_j = (v_raw[j] - kv_mem[j]) * beta;
                        row[j] += ki * delta_j;
                    }
                }
                y_head.fill(0.0);
                for i in 0..dk {
                    let qi = q_normed[i];
                    let row = &state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        y_head[j] += row[j] * qi;
                    }
                }

                // One-centered RMSNorm(y_head, norm_w, eps) * gate(z_head)
                let y_ms: f64 = y_head
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / (dv as f64);
                let y_inv = (y_ms + f64::from(eps)).sqrt().recip() as f32;
                let mut dst_h = vec![0.0f32; dv];
                for j in 0..dv {
                    let gate = if use_sigmoid_gate {
                        sigmoid_f32(z_h[j])
                    } else {
                        silu_f32(z_h[j])
                    };
                    dst_h[j] = (y_head[j] * y_inv * norm_w[j]) * gate;
                }
                head_outs.push(dst_h);
            }
            head_outs
        })
        .collect();

    let mut out = vec![vec![0.0f32; val_dim]; seq_len];
    for (h_idx, head_outs) in per_head.into_iter().enumerate() {
        for (t, dst_h) in head_outs.into_iter().enumerate() {
            out[t][h_idx * dv..(h_idx + 1) * dv].copy_from_slice(&dst_h);
        }
    }
    out
}

fn split_q_gate_f32(qg: &[f32], n_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut q = Vec::with_capacity(n_heads * head_dim);
    let mut g = Vec::with_capacity(n_heads * head_dim);
    for h in 0..n_heads {
        let base = h * 2 * head_dim;
        q.extend_from_slice(&qg[base..base + head_dim]);
        g.extend_from_slice(&qg[base + head_dim..base + 2 * head_dim]);
    }
    (q, g)
}

fn rms_norm_heads_inplace(x: &mut [f32], gamma: &[f32], eps: f32) {
    let hd = gamma.len();
    for head in x.chunks_exact_mut(hd) {
        let normed = rms_norm_f32(head, gamma, eps);
        head.copy_from_slice(&normed);
    }
}

fn partial_rope_inplace(
    x: &mut [f32],
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    rope_theta: f64,
) {
    let rot_half = rotary_dim / 2;
    if rot_half == 0 {
        return;
    }
    let mut cos = Vec::with_capacity(rot_half);
    let mut sin = Vec::with_capacity(rot_half);
    for i in 0..rot_half {
        let inv_freq = rope_theta
            .p_powf(2.0 * (i as f64) / (rotary_dim as f64))
            .recip();
        let angle = (pos as f64) * inv_freq;
        cos.push(angle.p_cos() as f32);
        sin.push(angle.p_sin() as f32);
    }
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..rot_half {
            let x1 = head[i];
            let x2 = head[i + rot_half];
            head[i] = x1 * cos[i] - x2 * sin[i];
            head[i + rot_half] = x2 * cos[i] + x1 * sin[i];
        }
    }
}

fn causal_gqa_step_f32(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = (head_dim as f64).sqrt().recip();
    let gqa = (n_heads / n_kv_heads.max(1)).max(1);
    let seq_len = k_cache.len();
    let mut out = vec![0.0f32; n_heads * head_dim];
    for h in 0..n_heads {
        let kv_h = h / gqa;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_s = f64::NEG_INFINITY;
        for kt in k_cache {
            let kh = &kt[kv_h * head_dim..(kv_h + 1) * head_dim];
            let dot: f64 = qh
                .iter()
                .zip(kh.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let s = dot * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_e = 0.0f64;
        for s in &mut scores {
            *s = (*s - max_s).p_exp();
            sum_e += *s;
        }
        let inv = 1.0 / sum_e.max(1e-30);
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &w) in scores.iter().enumerate() {
            let p = (w * inv) as f32;
            let vh = &v_cache[t][kv_h * head_dim..(kv_h + 1) * head_dim];
            for (d, &vv) in oh.iter_mut().zip(vh.iter()) {
                *d += p * vv;
            }
        }
    }
    out
}

/// Deterministic `SoftmaxTopK` host router matching `aries_ext::moe_dispatch::MoeRouter`.
fn route_softmax_topk_f32(
    x: &[f32],
    router_w: &[f32],
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> Vec<(usize, f32)> {
    let h = x.len();
    let mut logits = Vec::with_capacity(num_experts);
    let mut max_l = f32::NEG_INFINITY;
    for e in 0..num_experts {
        let row = &router_w[e * h..(e + 1) * h];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        max_l = max_l.max(dot);
        logits.push(dot);
    }
    let mut sum_e = 0.0f64;
    let mut probs = Vec::with_capacity(num_experts);
    for &l in &logits {
        let p = (l - max_l).p_exp();
        sum_e += f64::from(p);
        probs.push(p);
    }
    let inv_sum = (1.0 / sum_e.max(1e-30)) as f32;
    for p in &mut probs {
        *p *= inv_sum;
    }
    let mut order: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    order.truncate(top_k);
    let denom: f32 = if norm_topk_prob {
        order.iter().map(|(_, w)| *w).sum::<f32>().max(1e-20)
    } else {
        1.0
    };
    order.into_iter().map(|(e, w)| (e, w / denom)).collect()
}

// ============================================================================
// Wire-Compatible MoE & PLE Metadata (mirrors `aries_ext`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MoeGroupMeta {
    bits: u8,
    template_mxq: String,
    expert_ids: Vec<usize>,
    weg_entries: [Option<String>; MAX_DDR_BANKS],
    weg_per_expert_bytes: [usize; MAX_DDR_BANKS],
    prm_entry: String,
    prm_per_expert_bytes: usize,
    out_scales_entry: String,
    out_scales_per_expert: usize,
    max_w_l2_entry: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MoeBankMeta {
    k: usize,
    n: usize,
    groups: Vec<MoeGroupMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MoeLayerMeta {
    version: u32,
    num_experts: usize,
    top_k: usize,
    moe_intermediate_size: usize,
    shared_intermediate_size: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    scoring: String,
    activation: serde_json::Value,
    up_bank: MoeBankMeta,
    down_bank: MoeBankMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Qwen4PleMeta {
    version: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
    ple_embed_dim: usize,
    row_dim: usize,
    conv_kernel_size: usize,
    conv_dilation: usize,
    total_rows: u64,
    embedded_table: bool,
    layer_multipliers: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    ngram_heads_offsets: Vec<i64>,
}

// ============================================================================
// Configuration & Detection
// ============================================================================

/// Returns `true` when `config_path` describes a `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`)
/// checkpoint.
pub fn is_qwen4_moe_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    let check_mt = |obj: &serde_json::Value| {
        obj.get("model_type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| {
                let low = s.to_ascii_lowercase();
                low == "qwen4_moe" || low == "qwen4_moe_text"
            })
    };
    if check_mt(&v) || v.get("text_config").is_some_and(check_mt) {
        return true;
    }
    v.get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .any(|s| s.to_ascii_lowercase().contains("qwen4moe"))
        })
}

/// Parsed configuration for `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4MoEConfig {
    pub model_name: String,
    pub model_type: String,
    pub tensor_prefix: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub layer_types: Vec<String>,
    // mHC hyper-connections
    pub hc_count: usize,
    pub hc_lowrank: usize,
    // GDN linear attention
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub output_gate_type: String,
    // Full attention
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    // MoE + gated shared expert
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    // Host PLE
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_conv_dilation: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub split_ngram_parts: usize,
}

impl Qwen4MoEConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing Qwen4-MoE config: {e}")))?;
        let has_text_cfg = top
            .get("text_config")
            .is_some_and(serde_json::Value::is_object);
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let req_usize = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| {
                    EmitError::Other(format!("Qwen4-MoE config missing integer '{k}'"))
                })
        };
        let opt_usize = |k: &str, default: usize| -> usize {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(default)
        };

        let hidden_size = req_usize("hidden_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let vocab_size = req_usize("vocab_size")?;
        let max_position_embeddings = opt_usize("max_position_embeddings", 1_048_576);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(1e-6);
        let tie_word_embeddings = v
            .get("tie_word_embeddings")
            .or_else(|| top.get("tie_word_embeddings"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as u32);
        let eos_val = v
            .get("eos_token_id")
            .or_else(|| top.get("eos_token_id"))
            .or_else(|| v.get("eos_token_ids"));
        let eos_token_ids = match eos_val {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|x| x as u32).into_iter().collect()
            }
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_u64().map(|u| u as u32))
                .collect(),
            _ => Vec::new(),
        };

        let layer_types: Vec<String> = v
            .get("layer_types")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_else(|| {
                let interval = opt_usize("full_attention_interval", 4).max(1);
                (0..num_hidden_layers)
                    .map(|l| {
                        if (l + 1).is_multiple_of(interval) {
                            "full_attention".to_string()
                        } else {
                            "linear_attention".to_string()
                        }
                    })
                    .collect()
            });
        if layer_types.len() != num_hidden_layers {
            return Err(EmitError::Other(format!(
                "Qwen4-MoE layer_types len {} != num_hidden_layers {num_hidden_layers}",
                layer_types.len()
            )));
        }

        let hc_count = opt_usize("hc_count", 4);
        let hc_lowrank = opt_usize("hc_lowrank", 256);

        let linear_num_key_heads = opt_usize("linear_num_key_heads", 16);
        let linear_num_value_heads = opt_usize("linear_num_value_heads", 32);
        let linear_key_head_dim = opt_usize("linear_key_head_dim", 128);
        let linear_value_head_dim = opt_usize("linear_value_head_dim", 128);
        let linear_conv_kernel_dim = opt_usize("linear_conv_kernel_dim", 4);
        let output_gate_type = v
            .get("output_gate_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("sigmoid")
            .to_string();

        let num_attention_heads = opt_usize("num_attention_heads", 16);
        let num_key_value_heads = opt_usize("num_key_value_heads", 2);
        let head_dim = opt_usize("head_dim", 256);
        let attn_output_gate = v
            .get("attn_output_gate")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let rope_params = v.get("rope_parameters").filter(|x| x.is_object());
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                v.get("partial_rotary_factor")
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(0.25);
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .or_else(|| v.get("rope_theta").and_then(serde_json::Value::as_f64))
            .unwrap_or(10_000_000.0);

        let num_experts = opt_usize("num_experts", 256);
        let num_experts_per_tok = opt_usize("num_experts_per_tok", 8);
        let moe_intermediate_size = opt_usize("moe_intermediate_size", 512);
        let shared_expert_intermediate_size = opt_usize("shared_expert_intermediate_size", 512);
        let norm_topk_prob = v
            .get("norm_topk_prob")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);

        let ple_layer_ids: Vec<usize> = v
            .get("ple_layer_ids")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        let ple_embed_dim = opt_usize("ple_embed_dim", hidden_size);
        let ple_conv_kernel_size = opt_usize("ple_conv_kernel_size", 4);
        let ple_conv_dilation = opt_usize("ple_conv_dilation", 3);
        let ngram_size = opt_usize("ngram_size", 3);
        let heads_per_ngram = opt_usize("heads_per_ngram", 8);
        let split_ngram_parts = opt_usize("split_ngram_parts", 1);

        let tensor_prefix = v
            .get("tensor_prefix")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                if has_text_cfg {
                    "model.language_model".to_string()
                } else {
                    "model".to_string()
                }
            });
        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        Ok(Self {
            model_name,
            model_type: "qwen4_moe_text".to_string(),
            tensor_prefix,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            layer_types,
            hc_count,
            hc_lowrank,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            output_gate_type,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_output_gate,
            partial_rotary_factor,
            rope_theta,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ple_conv_dilation,
            ngram_size,
            heads_per_ngram,
            split_ngram_parts,
        })
    }

    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&txt, fallback_name)
    }

    /// Tiny 4-layer `LLLF` synthetic Qwen4-MoE (`L0..L2 = GDN(sigmoid)`, `L3 = FullAttn`,
    /// PLE at layer 1 via 1-based `ple_layer_ids = [2]`, 4-stream mHC, 8-expert SwiGLU MoE top-2 +
    /// gated shared expert). Every NPU projection has `K = 256` and `N in {256, 512, 768}`,
    /// matching MLA100 Rule-5b (`rule5_clean.txt`) for W8, W4, and W2.
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-qwen4-moe-4L-256".to_string(),
            model_type: "qwen4_moe_text".to_string(),
            tensor_prefix: "model.language_model".to_string(),
            hidden_size: 256,
            num_hidden_layers: 4,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            layer_types: vec![
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "linear_attention".to_string(),
                "full_attention".to_string(),
            ],
            hc_count: 4,
            hc_lowrank: 32,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_conv_kernel_dim: 4,
            output_gate_type: "sigmoid".to_string(),
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            attn_output_gate: true,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            shared_expert_intermediate_size: 256,
            norm_topk_prob: true,
            ple_layer_ids: vec![2],
            ple_embed_dim: 512,
            ple_conv_kernel_size: 4,
            ple_conv_dilation: 3,
            ngram_size: 3,
            heads_per_ngram: 8,
            split_ngram_parts: 1,
        }
    }

    pub fn tkey(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.tensor_prefix)
    }

    pub fn is_linear_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|s| s == "linear_attention")
    }

    /// `ple_layer_ids` uses 1-based layer numbering (`[2]` -> layer index `1`).
    pub fn is_ple_layer(&self, l: usize) -> bool {
        self.ple_layer_ids.contains(&(l + 1))
    }

    pub fn uses_sigmoid_gdn_gate(&self) -> bool {
        self.output_gate_type.eq_ignore_ascii_case("sigmoid")
    }

    pub fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdn_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_val_dim()
    }

    pub fn gdn_in_proj_dim(&self) -> usize {
        self.gdn_conv_dim() + self.gdn_val_dim()
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn q_proj_out_dim(&self) -> usize {
        if self.attn_output_gate {
            2 * self.q_dim()
        } else {
            self.q_dim()
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn rotary_dim(&self) -> usize {
        let raw = (self.head_dim as f64 * self.partial_rotary_factor).round() as usize;
        (raw & !1).min(self.head_dim)
    }

    pub fn ple_num_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    pub fn ple_row_dim(&self) -> usize {
        self.ple_embed_dim / self.ple_num_heads().max(1)
    }

    pub fn eos_token_id(&self) -> usize {
        self.eos_token_ids
            .first()
            .copied()
            .unwrap_or(248_044) as usize
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        for role in [
            "gdn_in_proj",
            "gdn_qkv_proj",
            "gdn_z_proj",
            "gdn_out_proj",
            "qkv_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "shared_gate_up_proj",
            "shared_gate_proj",
            "shared_up_proj",
            "shared_down_proj",
            "moe_gate_up_proj",
            "moe_down_proj",
            "lm_head",
        ] {
            let (in_b, out_b) = opts.effective_act_bits_for(role);
            if in_b == 16 || out_b == 16 {
                return true;
            }
        }
        false
    }
}

// ============================================================================
// Weight Source Trait, Safetensors Loader, and Synthetic Model
// ============================================================================

fn expand_hc_norm(raw: Vec<f32>, hc_count: usize, h: usize, name: &str) -> Result<Vec<f32>> {
    if raw.len() == hc_count * h {
        Ok(raw.into_iter().map(|w| 1.0 + w).collect())
    } else if raw.len() == h {
        let mut out = Vec::with_capacity(hc_count * h);
        for _ in 0..hc_count {
            out.extend(raw.iter().map(|&w| 1.0 + w));
        }
        Ok(out)
    } else {
        Err(EmitError::Other(format!(
            "norm '{name}' len {} != {} or {h}",
            raw.len(),
            hc_count * h
        )))
    }
}

pub trait Qwen4MoEWeightSource: Send + Sync {
    fn config(&self) -> &Qwen4MoEConfig;
    fn has_tensor(&self, name: &str) -> bool;
    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
    fn read_tensor_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>)>;

    fn read_optional_tensor_f32(&self, name: &str) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        if self.has_tensor(name) {
            self.read_tensor_f32(name).map(Some)
        } else {
            Ok(None)
        }
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        let _ = filename;
        None
    }

    /// Read `(gate_w[I_moe, H], up_w[I_moe, H], down_w[H, I_moe])` for routed expert `e` of layer `l`.
    /// Supports both per-expert keys (`experts.{e}.{gate,up,down}_proj.weight`) and stacked 3D
    /// tensors (`experts.gate_up_proj` + `experts.down_proj`, handling both `[E, N, K]` and `[E, K, N]`).
    fn read_expert_weights(
        &self,
        l: usize,
        e: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cfg = self.config();
        let g_key = cfg.tkey(&format!("layers.{l}.mlp.experts.{e}.gate_proj.weight"));
        let u_key = cfg.tkey(&format!("layers.{l}.mlp.experts.{e}.up_proj.weight"));
        let d_key = cfg.tkey(&format!("layers.{l}.mlp.experts.{e}.down_proj.weight"));
        if self.has_tensor(&g_key) && self.has_tensor(&u_key) && self.has_tensor(&d_key) {
            let (_, gw) = self.read_tensor_f32(&g_key)?;
            let (_, uw) = self.read_tensor_f32(&u_key)?;
            let (_, dw) = self.read_tensor_f32(&d_key)?;
            return Ok((gw, uw, dw));
        }
        let gu_key = cfg.tkey(&format!("layers.{l}.mlp.experts.gate_up_proj"));
        let dn_key = cfg.tkey(&format!("layers.{l}.mlp.experts.down_proj"));
        let (gu_shape, gu_all) = self.read_tensor_f32(&gu_key)?;
        let (dn_shape, dn_all) = self.read_tensor_f32(&dn_key)?;
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let gu_stride = 2 * mi * h;
        let dn_stride = h * mi;
        let gu_e = &gu_all[e * gu_stride..(e + 1) * gu_stride];
        let (gw, uw) = if gu_shape.len() == 3 && gu_shape[1] == h && gu_shape[2] == 2 * mi {
            // Transposed [E, H, 2*mi] -> [2*mi, H]
            let mut g = vec![0.0f32; mi * h];
            let mut u = vec![0.0f32; mi * h];
            for col in 0..h {
                for r in 0..mi {
                    g[r * h + col] = gu_e[col * (2 * mi) + r];
                    u[r * h + col] = gu_e[col * (2 * mi) + mi + r];
                }
            }
            (g, u)
        } else {
            (gu_e[..mi * h].to_vec(), gu_e[mi * h..].to_vec())
        };
        let dn_e = &dn_all[e * dn_stride..(e + 1) * dn_stride];
        let dw = if dn_shape.len() == 3 && dn_shape[1] == mi && dn_shape[2] == h {
            // Transposed [E, mi, H] -> [H, mi]
            let mut d = vec![0.0f32; h * mi];
            for col in 0..mi {
                for r in 0..h {
                    d[r * mi + col] = dn_e[col * h + r];
                }
            }
            d
        } else {
            dn_e.to_vec()
        };
        Ok((gw, uw, dw))
    }

    #[allow(clippy::type_complexity)]
    fn read_shared_expert_weights(
        &self,
        l: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>)> {
        let cfg = self.config();
        let gate_w = self
            .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.mlp.shared_expert_gate.weight")))?
            .map(|(_, v)| v);
        for stem in ["shared_expert", "shared_experts"] {
            let g_key = cfg.tkey(&format!("layers.{l}.mlp.{stem}.gate_proj.weight"));
            let u_key = cfg.tkey(&format!("layers.{l}.mlp.{stem}.up_proj.weight"));
            let d_key = cfg.tkey(&format!("layers.{l}.mlp.{stem}.down_proj.weight"));
            if self.has_tensor(&g_key) && self.has_tensor(&u_key) && self.has_tensor(&d_key) {
                let (_, gw) = self.read_tensor_f32(&g_key)?;
                let (_, uw) = self.read_tensor_f32(&u_key)?;
                let (_, dw) = self.read_tensor_f32(&d_key)?;
                return Ok((gw, uw, dw, gate_w));
            }
        }
        Err(EmitError::Other(format!(
            "layer {l} missing shared_expert/shared_experts weights"
        )))
    }

    fn read_ple_ngram_rows_f32(&self, l: usize, row_ids: &[usize]) -> Result<Vec<f32>>;

    /// Total row count of the PLE n-gram embedding table for layer `l`.
    fn ple_table_total_rows(&self, l: usize) -> Result<u64>;

    /// Stream-pack the entire PLE n-gram table into symmetric block-32 INT2 bytes (`row_bytes/row`)
    /// writing either into `out_path` (with 64-byte header) or returning in-memory packed bytes.
    fn pack_ple_table_int2(&self, l: usize, out_path: Option<&Path>) -> Result<(u64, Option<Vec<u8>>)>;
}

fn read_hc_weights<S: Qwen4MoEWeightSource>(
    src: &S,
    prefix: &str,
    with_inject: bool,
) -> Result<HcWeights> {
    let cfg = src.config();
    let (_, raw_norm) = src.read_tensor_f32(&format!("{prefix}.hc_norm.weight"))?;
    let norm_gamma = expand_hc_norm(raw_norm, cfg.hc_count, cfg.hidden_size, prefix)?;
    let (_, w_down) = src.read_tensor_f32(&format!("{prefix}.input_mix_weight_down.weight"))?;
    let (_, w_up) = src.read_tensor_f32(&format!("{prefix}.input_mix_weight_up.weight"))?;
    let block_inject = if with_inject {
        Some(src.read_tensor_f32(&format!("{prefix}.block_inject_weight.weight"))?.1)
    } else {
        None
    };
    Ok(HcWeights {
        norm_gamma,
        w_down,
        w_up,
        block_inject,
    })
}

fn read_ple_layer_weights<S: Qwen4MoEWeightSource>(src: &S, l: usize) -> Result<PleLayerWeights> {
    let cfg = src.config();
    let p = cfg.tkey(&format!("layers.{l}.ple"));
    let (_, key_proj) = src.read_tensor_f32(&format!("{p}.key_proj.weight"))?;
    let (_, value_proj) = src.read_tensor_f32(&format!("{p}.value_proj.weight"))?;
    let (_, nk) = src.read_tensor_f32(&format!("{p}.norm_key.weight"))?;
    let (_, nq) = src.read_tensor_f32(&format!("{p}.norm_query.weight"))?;
    let (_, nc) = src.read_tensor_f32(&format!("{p}.norm_conv.weight"))?;
    let gamma_key = expand_hc_norm(nk, cfg.hc_count, cfg.hidden_size, "ple.norm_key")?;
    let gamma_query = expand_hc_norm(nq, cfg.hc_count, cfg.hidden_size, "ple.norm_query")?;
    let gamma_conv = expand_hc_norm(nc, cfg.hc_count, cfg.hidden_size, "ple.norm_conv")?;
    let (_, conv1d_w) = src.read_tensor_f32(&format!("{p}.conv1d.weight"))?;
    let (_, layer_multipliers) =
        src.read_tensor_i64(&format!("{p}.ple_embedding.layer_multipliers"))?;
    let (_, ngram_heads_vocab_sizes) =
        src.read_tensor_i64(&format!("{p}.ple_embedding.ngram_heads_vocab_sizes"))?;
    let (_, ngram_heads_offsets) =
        src.read_tensor_i64(&format!("{p}.ple_embedding.ngram_heads_offsets"))?;
    Ok(PleLayerWeights {
        key_proj,
        value_proj,
        gamma_key,
        gamma_query,
        gamma_conv,
        conv1d_w,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
    })
}

pub struct Qwen4MoESafetensorsDir {
    dir: PathBuf,
    config: Qwen4MoEConfig,
    index: HashMap<String, SafetensorEntry>,
}

impl Qwen4MoESafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen4-moe");
        let mut config = Qwen4MoEConfig::from_hf_config_json(&dir.join("config.json"), fallback)?;
        let mut index = HashMap::new();
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| EmitError::Other(format!("reading {}: {e}", idx_path.display())))?;
            let v: serde_json::Value = serde_json::from_str(&txt)
                .map_err(|e| EmitError::Other(format!("parsing index json: {e}")))?;
            let mut shards: Vec<String> = v
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .map(|m| {
                    m.values()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            shards.sort();
            shards.dedup();
            for sf in shards {
                index_safetensors_file(&dir.join(sf), &mut index)?;
            }
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                return Err(EmitError::Other(format!(
                    "no model.safetensors or model.safetensors.index.json in {}",
                    dir.display()
                )));
            }
            index_safetensors_file(&single, &mut index)?;
        }

        if index.contains_key("model.language_model.embed_tokens.weight") {
            config.tensor_prefix = "model.language_model".to_string();
        } else if index.contains_key("language_model.model.embed_tokens.weight") {
            config.tensor_prefix = "language_model.model".to_string();
        } else if index.contains_key("model.embed_tokens.weight") {
            config.tensor_prefix = "model".to_string();
        }

        // Auto-detect attn_output_gate from the first full_attention layer's q_proj shape.
        if let Some(full_l) = (0..config.num_hidden_layers).find(|&l| !config.is_linear_attn_layer(l))
        {
            let qk = config.tkey(&format!("layers.{full_l}.self_attn.q_proj.weight"));
            if let Some(ent) = index.get(&qk) {
                let q_dim = config.q_dim();
                if ent.shape.first() == Some(&(2 * q_dim)) {
                    config.attn_output_gate = true;
                } else if ent.shape.first() == Some(&q_dim) {
                    config.attn_output_gate = false;
                }
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
        })
    }

    fn resolve_ple_table_entries(&self, l: usize) -> Result<Vec<&SafetensorEntry>> {
        let p = self.config.tkey(&format!("layers.{l}.ple.ple_embedding"));
        for single in [
            format!("{p}.embedding.weight"),
            format!("{p}.ngram_embedding.weight"),
            format!("{p}.embeddings.weight"),
        ] {
            if let Some(ent) = self.index.get(&single) {
                return Ok(vec![ent]);
            }
        }
        for prefix in [
            "ngram_embedding.shard_",
            "embeddings.",
            "ngram_embeddings.",
            "embedding_parts.",
        ] {
            let first = format!("{p}.{prefix}0.weight");
            if self.index.contains_key(&first) {
                let mut parts = Vec::new();
                for idx in 0..self.config.split_ngram_parts.max(1024) {
                    let key = format!("{p}.{prefix}{idx}.weight");
                    if let Some(ent) = self.index.get(&key) {
                        parts.push(ent);
                    } else {
                        break;
                    }
                }
                if !parts.is_empty() {
                    return Ok(parts);
                }
            }
        }
        Err(EmitError::Other(format!(
            "layer {l} PLE n-gram embedding table not found under prefix '{p}'"
        )))
    }

    fn read_entry_rows_f32(
        ent: &SafetensorEntry,
        start_row: usize,
        num_rows: usize,
        row_dim: usize,
    ) -> Result<Vec<f32>> {
        let elem_bytes = match ent.dtype.as_str() {
            "BF16" | "F16" => 2usize,
            "F32" => 4usize,
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported PLE safetensors dtype '{other}'"
                )));
            }
        };
        let byte_off = (start_row as u64) * (row_dim as u64) * (elem_bytes as u64);
        let byte_len = num_rows * row_dim * elem_bytes;
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start + byte_off))
            .map_err(|e| EmitError::Other(format!("seeking PLE rows: {e}")))?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading PLE rows: {e}")))?;
        Ok(match ent.dtype.as_str() {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            _ => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        })
    }
}

impl Qwen4MoEWeightSource for Qwen4MoESafetensorsDir {
    fn config(&self) -> &Qwen4MoEConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Qwen4-MoE safetensors in {}",
                self.dir.display()
            ))
        })?;
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{name}': {e}")))?;
        let mut raw = vec![0u8; ent.byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading '{name}': {e}")))?;
        let floats = match ent.dtype.as_str() {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported float safetensors dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((ent.shape.clone(), floats))
    }

    fn read_tensor_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "integer tensor '{name}' missing from Qwen4-MoE safetensors in {}",
                self.dir.display()
            ))
        })?;
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start))
            .map_err(|e| EmitError::Other(format!("seeking '{name}': {e}")))?;
        let mut raw = vec![0u8; ent.byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading '{name}': {e}")))?;
        let vals = match ent.dtype.as_str() {
            "I64" => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect(),
            "I32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i64::from(i32::from_le_bytes(*b)))
                .collect(),
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported integer safetensors dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((ent.shape.clone(), vals))
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(filename)).ok()
    }

    fn read_ple_ngram_rows_f32(&self, l: usize, row_ids: &[usize]) -> Result<Vec<f32>> {
        let row_dim = self.config.ple_row_dim();
        let parts = self.resolve_ple_table_entries(l)?;
        let mut offsets = Vec::with_capacity(parts.len() + 1);
        let mut acc = 0usize;
        offsets.push(0);
        for ent in &parts {
            let nrows = ent.shape.first().copied().unwrap_or(0);
            acc += nrows;
            offsets.push(acc);
        }
        let mut out = Vec::with_capacity(row_ids.len() * row_dim);
        for &rid in row_ids {
            let mut found = None;
            for (pi, ent) in parts.iter().enumerate() {
                if rid >= offsets[pi] && rid < offsets[pi + 1] {
                    found = Some((ent, rid - offsets[pi]));
                    break;
                }
            }
            let (ent, local_row) = found.ok_or_else(|| {
                EmitError::Other(format!("PLE row_id {rid} out of bounds (total={acc})"))
            })?;
            let row = Self::read_entry_rows_f32(ent, local_row, 1, row_dim)?;
            out.extend_from_slice(&row);
        }
        Ok(out)
    }

    fn ple_table_total_rows(&self, l: usize) -> Result<u64> {
        let parts = self.resolve_ple_table_entries(l)?;
        Ok(parts
            .iter()
            .map(|e| e.shape.first().copied().unwrap_or(0) as u64)
            .sum())
    }

    fn pack_ple_table_int2(
        &self,
        l: usize,
        out_path: Option<&Path>,
    ) -> Result<(u64, Option<Vec<u8>>)> {
        let row_dim = self.config.ple_row_dim();
        let parts = self.resolve_ple_table_entries(l)?;
        let total_rows: u64 = parts
            .iter()
            .map(|e| e.shape.first().copied().unwrap_or(0) as u64)
            .sum();
        let row_bytes = ple_int2_row_bytes(row_dim);
        let total_packed_bytes = total_rows * (row_bytes as u64);

        const CHUNK_ROWS: usize = 65_536;
        if let Some(path) = out_path {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| EmitError::Other(format!("creating {}: {e}", parent.display())))?;
            }
            let file = File::create(path)
                .map_err(|e| EmitError::Other(format!("creating {}: {e}", path.display())))?;
            let mut w = BufWriter::new(file);
            w.write_all(&encode_ple_int2_sidecar_header(total_rows, row_dim))
                .map_err(|e| EmitError::Other(format!("writing PLE header: {e}")))?;
            for ent in parts {
                let nrows = ent.shape.first().copied().unwrap_or(0);
                let mut r0 = 0usize;
                while r0 < nrows {
                    let take = CHUNK_ROWS.min(nrows - r0);
                    let chunk_f32 = Self::read_entry_rows_f32(ent, r0, take, row_dim)?;
                    let packed = pack_ple_int2_b32_sym(&chunk_f32, take, row_dim)?;
                    w.write_all(&packed)
                        .map_err(|e| EmitError::Other(format!("writing PLE chunk: {e}")))?;
                    r0 += take;
                }
            }
            w.flush()
                .map_err(|e| EmitError::Other(format!("flushing PLE sidecar: {e}")))?;
            return Ok((total_rows, None));
        }

        if total_packed_bytes > MAX_EMBEDDED_PLE_BYTES {
            return Err(EmitError::Other(format!(
                "PLE INT2 table ({total_rows} rows, {:.2} MiB) exceeds embedded limit ({} MiB); pass --ple-out <path> to emit an external host PLE sidecar",
                total_packed_bytes as f64 / (1024.0 * 1024.0),
                MAX_EMBEDDED_PLE_BYTES / (1024 * 1024),
            )));
        }
        let mut all_packed = Vec::with_capacity(total_packed_bytes as usize);
        for ent in parts {
            let nrows = ent.shape.first().copied().unwrap_or(0);
            let mut r0 = 0usize;
            while r0 < nrows {
                let take = CHUNK_ROWS.min(nrows - r0);
                let chunk_f32 = Self::read_entry_rows_f32(ent, r0, take, row_dim)?;
                let packed = pack_ple_int2_b32_sym(&chunk_f32, take, row_dim)?;
                all_packed.extend_from_slice(&packed);
                r0 += take;
            }
        }
        Ok((
            total_rows,
            Some(encode_ple_int2_sidecar_bytes(total_rows, row_dim, &all_packed)),
        ))
    }
}

/// Deterministic synthetic `Qwen4MoE` model for fast end-to-end compilation & accuracy tests.
pub struct SyntheticQwen4MoEModel {
    pub config: Qwen4MoEConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub i64_tensors: BTreeMap<String, (Vec<usize>, Vec<i64>)>,
    pub ple_table: BTreeMap<usize, (usize, Vec<f32>)>,
}

impl SyntheticQwen4MoEModel {
    pub fn generate(config: Qwen4MoEConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        fn next_norm(st: &mut u64) -> f32 {
            let mut acc = 0.0f32;
            for _ in 0..4 {
                *st = st
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
                acc += u;
            }
            acc - 2.0
        }
        fn make_mat(st: &mut u64, rows: usize, cols: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..rows * cols).map(|_| next_norm(st) * scale).collect();
            (vec![rows, cols], v)
        }
        fn make_vec(st: &mut u64, len: usize, base: f32, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..len).map(|_| base + next_norm(st) * scale).collect();
            (vec![len], v)
        }

        let h = config.hidden_size;
        let hc = config.hc_count;
        let lr = config.hc_lowrank;
        let hc_h = hc * h;
        let gdn_conv = config.gdn_conv_dim();
        let gdn_val = config.gdn_val_dim();
        let hv = config.linear_num_value_heads;
        let dv = config.linear_value_head_dim;
        let ck = config.linear_conv_kernel_dim;
        let q_dim = config.q_dim();
        let q_out = config.q_proj_out_dim();
        let kv_dim = config.kv_dim();
        let mi = config.moe_intermediate_size;
        let si = config.shared_expert_intermediate_size;

        let inv_h = (h as f32).sqrt().recip() * 0.45;
        let inv_hch = (hc_h as f32).sqrt().recip() * 0.45;
        let inv_lr = (lr as f32).sqrt().recip() * 0.45;
        let inv_v = (gdn_val.max(1) as f32).sqrt().recip() * 0.45;
        let inv_q = (q_dim.max(1) as f32).sqrt().recip() * 0.45;
        let inv_m = (mi.max(1) as f32).sqrt().recip() * 0.35;
        let inv_s = (si.max(1) as f32).sqrt().recip() * 0.35;

        let mut tensors = BTreeMap::new();
        let mut i64_tensors = BTreeMap::new();
        let mut ple_table = BTreeMap::new();

        tensors.insert(
            config.tkey("embed_tokens.weight"),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );

        let insert_hc = |tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
                         prefix: String,
                         with_inject: bool,
                         st: &mut u64| {
            tensors.insert(
                format!("{prefix}.hc_norm.weight"),
                (vec![hc, h], make_vec(st, hc_h, 0.0, 0.05).1),
            );
            tensors.insert(
                format!("{prefix}.input_mix_weight_down.weight"),
                make_mat(st, lr, hc_h, inv_hch),
            );
            tensors.insert(
                format!("{prefix}.input_mix_weight_up.weight"),
                make_mat(st, hc_h, lr, inv_lr),
            );
            if with_inject {
                tensors.insert(
                    format!("{prefix}.block_inject_weight.weight"),
                    make_mat(st, hc, hc_h, inv_hch),
                );
            }
        };

        for l in 0..config.num_hidden_layers {
            insert_hc(
                &mut tensors,
                config.tkey(&format!("layers.{l}.attn_hyper_connection")),
                true,
                &mut st,
            );
            insert_hc(
                &mut tensors,
                config.tkey(&format!("layers.{l}.mlp_hyper_connection")),
                true,
                &mut st,
            );

            if config.is_ple_layer(l) {
                let p = config.tkey(&format!("layers.{l}.ple"));
                let ped = config.ple_embed_dim;
                let inv_pe = (ped as f32).sqrt().recip() * 0.45;
                tensors.insert(
                    format!("{p}.key_proj.weight"),
                    make_mat(&mut st, hc_h, ped, inv_pe),
                );
                tensors.insert(
                    format!("{p}.value_proj.weight"),
                    make_mat(&mut st, h, ped, inv_pe),
                );
                tensors.insert(
                    format!("{p}.norm_key.weight"),
                    (vec![hc, h], make_vec(&mut st, hc_h, 0.0, 0.05).1),
                );
                tensors.insert(
                    format!("{p}.norm_query.weight"),
                    (vec![hc, h], make_vec(&mut st, hc_h, 0.0, 0.05).1),
                );
                tensors.insert(
                    format!("{p}.norm_conv.weight"),
                    (vec![hc, h], make_vec(&mut st, hc_h, 0.0, 0.05).1),
                );
                tensors.insert(
                    format!("{p}.conv1d.weight"),
                    (
                        vec![hc_h, 1, config.ple_conv_kernel_size],
                        make_mat(&mut st, hc_h, config.ple_conv_kernel_size, 0.2).1,
                    ),
                );

                // Small deterministic prime-sized tables for synthetic PLE.
                let n_heads = config.ple_num_heads();
                let primes: [i64; 16] = [
                    131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211,
                ];
                let vsizes: Vec<i64> = (0..n_heads).map(|i| primes[i % primes.len()]).collect();
                let mut offsets = Vec::with_capacity(n_heads);
                let mut total_rows = 0i64;
                for &vs in &vsizes {
                    offsets.push(total_rows);
                    total_rows += vs;
                }
                let mults: Vec<i64> = vec![1_000_003, 1_000_033, 1_000_037];
                i64_tensors.insert(
                    format!("{p}.ple_embedding.layer_multipliers"),
                    (vec![mults.len()], mults),
                );
                i64_tensors.insert(
                    format!("{p}.ple_embedding.ngram_heads_vocab_sizes"),
                    (vec![vsizes.len()], vsizes),
                );
                i64_tensors.insert(
                    format!("{p}.ple_embedding.ngram_heads_offsets"),
                    (vec![offsets.len()], offsets),
                );
                let row_dim = config.ple_row_dim();
                let tbl_vals: Vec<f32> = (0..(total_rows as usize) * row_dim)
                    .map(|_| next_norm(&mut st) * 0.2)
                    .collect();
                ple_table.insert(l, (total_rows as usize, tbl_vals));
            }

            if config.is_linear_attn_layer(l) {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                    make_mat(&mut st, gdn_conv, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                    make_mat(&mut st, gdn_val, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")),
                    make_mat(&mut st, hv, h, inv_h * 0.5),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")),
                    make_mat(&mut st, hv, h, inv_h * 0.5),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")),
                    (vec![gdn_conv, 1, ck], make_mat(&mut st, gdn_conv, ck, 0.25).1),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.A_log")),
                    make_vec(&mut st, hv, -1.5, 0.2),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.dt_bias")),
                    make_vec(&mut st, hv, -0.5, 0.2),
                );
                // linear_attn.norm.weight is ONE-centered on Qwen4!
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.norm.weight")),
                    make_vec(&mut st, dv, 1.0, 0.05),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")),
                    make_mat(&mut st, h, gdn_val, inv_v * 0.7),
                );
            } else {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.q_proj.weight")),
                    make_mat(&mut st, q_out, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.k_proj.weight")),
                    make_mat(&mut st, kv_dim, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.v_proj.weight")),
                    make_mat(&mut st, kv_dim, h, inv_h),
                );
                // Zero-centered q_norm & k_norm
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.q_norm.weight")),
                    make_vec(&mut st, config.head_dim, 0.0, 0.05),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.k_norm.weight")),
                    make_vec(&mut st, config.head_dim, 0.0, 0.05),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.self_attn.o_proj.weight")),
                    make_mat(&mut st, h, q_dim, inv_q * 0.7),
                );
            }

            // MoE + gated shared expert on EVERY layer
            tensors.insert(
                config.tkey(&format!("layers.{l}.mlp.gate.weight")),
                make_mat(&mut st, config.num_experts, h, inv_h),
            );
            if si > 0 {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert.gate_proj.weight")),
                    make_mat(&mut st, si, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert.up_proj.weight")),
                    make_mat(&mut st, si, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert.down_proj.weight")),
                    make_mat(&mut st, h, si, inv_s),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.shared_expert_gate.weight")),
                    make_mat(&mut st, 1, h, inv_h),
                );
            }
            for e in 0..config.num_experts {
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.experts.{e}.gate_proj.weight")),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.experts.{e}.up_proj.weight")),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    config.tkey(&format!("layers.{l}.mlp.experts.{e}.down_proj.weight")),
                    make_mat(&mut st, h, mi, inv_m),
                );
            }
        }

        // Final hyper_connection_mixer (replaces model.norm)
        insert_hc(
            &mut tensors,
            config.tkey("hyper_connection_mixer"),
            false,
            &mut st,
        );
        if !config.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".to_string(),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }

        Self {
            config,
            tensors,
            i64_tensors,
            ple_table,
        }
    }
}

impl Qwen4MoEWeightSource for SyntheticQwen4MoEModel {
    fn config(&self) -> &Qwen4MoEConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name) || self.i64_tensors.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic Qwen4-MoE tensor '{name}' missing")))
    }

    fn read_tensor_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>)> {
        self.i64_tensors.get(name).cloned().ok_or_else(|| {
            EmitError::Other(format!(
                "synthetic Qwen4-MoE i64 tensor '{name}' missing"
            ))
        })
    }

    fn read_ple_ngram_rows_f32(&self, l: usize, row_ids: &[usize]) -> Result<Vec<f32>> {
        let row_dim = self.config.ple_row_dim();
        let (nrows, tbl) = self
            .ple_table
            .get(&l)
            .ok_or_else(|| EmitError::Other(format!("synthetic PLE table missing for layer {l}")))?;
        let mut out = Vec::with_capacity(row_ids.len() * row_dim);
        for &rid in row_ids {
            if rid >= *nrows {
                return Err(EmitError::Other(format!(
                    "synthetic PLE row_id {rid} >= {nrows}"
                )));
            }
            out.extend_from_slice(&tbl[rid * row_dim..(rid + 1) * row_dim]);
        }
        Ok(out)
    }

    fn ple_table_total_rows(&self, l: usize) -> Result<u64> {
        let (nrows, _) = self
            .ple_table
            .get(&l)
            .ok_or_else(|| EmitError::Other(format!("synthetic PLE table missing for layer {l}")))?;
        Ok(*nrows as u64)
    }

    fn pack_ple_table_int2(
        &self,
        l: usize,
        out_path: Option<&Path>,
    ) -> Result<(u64, Option<Vec<u8>>)> {
        let row_dim = self.config.ple_row_dim();
        let (nrows, tbl) = self
            .ple_table
            .get(&l)
            .ok_or_else(|| EmitError::Other(format!("synthetic PLE table missing for layer {l}")))?;
        let packed = pack_ple_int2_b32_sym(tbl, *nrows, row_dim)?;
        if let Some(path) = out_path {
            write_ple_int2_sidecar(path, *nrows as u64, row_dim, &packed)?;
            Ok((*nrows as u64, None))
        } else {
            Ok((
                *nrows as u64,
                Some(encode_ple_int2_sidecar_bytes(*nrows as u64, row_dim, &packed)),
            ))
        }
    }
}

// ============================================================================
// FP32 Forward Pass + Per-Role & Per-Expert Calibration
// ============================================================================

fn record_calib_proj(
    calib: &mut LlamaCalibData,
    proj_name: &str,
    xs_raw: &[Vec<f32>],
    ys: &[Vec<f32>],
    oc: usize,
    collect_inputs: bool,
    hadamard_max_block: usize,
) {
    if xs_raw.is_empty() || ys.is_empty() {
        return;
    }
    let xs_cal = if hadamard_max_block > 1 {
        fwht_vecs(xs_raw, hadamard_max_block)
    } else {
        xs_raw.to_vec()
    };
    let smooth = vec![1.0f32; xs_cal[0].len()];
    let scales = compute_per_channel_out_scales(&xs_cal, ys, &smooth, oc);
    calib.out_scales.insert(proj_name.to_string(), scales);
    if collect_inputs {
        calib
            .calib_inputs
            .entry(proj_name.to_string())
            .or_default()
            .extend(xs_cal);
    }
}

/// Exact FP32 forward pass over independent causal chunks, collecting per-projection and
/// per-expert calibration output scales (and optional GPTQ activations).
pub fn calibrate_qwen4_moe_fp32_chunks_rot<S: Qwen4MoEWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    forward_and_calibrate_qwen4_moe_fp32(
        src,
        chunks,
        max_layers,
        collect_inputs,
        hadamard_max_block,
        false,
    )
}

fn forward_and_calibrate_qwen4_moe_fp32<S: Qwen4MoEWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
    force_retain_logits: bool,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    if chunks.iter().all(|c| c.is_empty()) {
        return Err(EmitError::Other("empty calibration chunks".into()));
    }
    let cfg = src.config();
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let hc = cfg.hc_count;
    let lr = cfg.hc_lowrank;
    let hc_h = hc * h;
    let eps = cfg.rms_norm_eps;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let hv = cfg.linear_num_value_heads;
    let q_dim = cfg.q_dim();
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();
    let rot_dim = cfg.rotary_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;

    let (_, embed) = src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?;
    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();

    // Initialize 4-stream hyper state by replicating token embedding across all `hc` streams.
    let mut hypers: Vec<Vec<f32>> = Vec::with_capacity(total_tok);
    for ch in chunks {
        for &tid in *ch {
            if tid >= cfg.vocab_size {
                return Err(EmitError::Other(format!(
                    "token id {tid} >= vocab_size {}",
                    cfg.vocab_size
                )));
            }
            let e = &embed[tid * h..(tid + 1) * h];
            let mut hyp = Vec::with_capacity(hc_h);
            for _ in 0..hc {
                hyp.extend_from_slice(e);
            }
            hypers.push(hyp);
        }
    }
    drop(embed);

    let mut calib = LlamaCalibData::default();

    for l in 0..n_layers {
        // 1. Optional Layer-1 Host PLE (runs at start of layer before attn_hc).
        if cfg.is_ple_layer(l) {
            let ple = read_ple_layer_weights(src, l)?;
            let state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ple_conv_dilation;
            let mut cursor = 0usize;
            for ch in chunks {
                let (row_ids_seq, _) = qwen4_ngram_row_ids(
                    ch,
                    &ple.layer_multipliers,
                    &ple.ngram_heads_vocab_sizes,
                    &ple.ngram_heads_offsets,
                    cfg.eos_token_id(),
                    cfg.ngram_size,
                    cfg.heads_per_ngram,
                    None,
                );
                let mut conv_ring = vec![vec![0.0f32; hc_h]; state_len];
                for (pos, rids) in row_ids_seq.iter().enumerate() {
                    let emb_row = src.read_ple_ngram_rows_f32(l, rids)?;
                    ple_step_inplace(
                        &mut hypers[cursor + pos],
                        &emb_row,
                        &ple,
                        &mut conv_ring,
                        hc,
                        h,
                        cfg.ple_embed_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ple_conv_dilation,
                        eps,
                    );
                }
                cursor += ch.len();
            }
        }

        // 2. Attention/GDN hyper-connection route -> mixer -> inject.
        let attn_hc = read_hc_weights(
            src,
            &cfg.tkey(&format!("layers.{l}.attn_hyper_connection")),
            true,
        )?;
        let mut attn_xs = Vec::with_capacity(total_tok);
        let mut attn_injs = Vec::with_capacity(total_tok);
        for hyp in &hypers {
            let (m, inj) = attn_hc.route_one(hyp, hc, h, lr, eps);
            attn_xs.push(m);
            attn_injs.push(inj.expect("attn_hc has block_inject"));
        }

        let attn_outs = if cfg.is_linear_attn_layer(l) {
            let (_, w_qkv) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")))?;
            let (_, w_z) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")))?;
            let (_, w_a) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")))?;
            let (_, w_b) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")))?;
            let (_, conv_w) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")))?;
            let (_, a_log) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.A_log")))?;
            let (_, dt_bias) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.dt_bias")))?;
            let (_, norm_w) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.norm.weight")))?;
            let (_, w_out) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")))?;

            let qkvs = matmul_batch_f32(&w_qkv, gdn_conv, h, &attn_xs);
            let zs = matmul_batch_f32(&w_z, gdn_val, h, &attn_xs);
            let a_vals = matmul_batch_f32(&w_a, hv, h, &attn_xs);
            let b_vals = matmul_batch_f32(&w_b, hv, h, &attn_xs);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gdn_qkv_proj"),
                &attn_xs,
                &qkvs,
                gdn_conv,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gdn_z_proj"),
                &attn_xs,
                &zs,
                gdn_val,
                false,
                hadamard_max_block,
            );

            let mut core_all = Vec::with_capacity(total_tok);
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let core = qwen4_gdn_chunk_f32(
                    &qkvs[cursor..cursor + clen],
                    &zs[cursor..cursor + clen],
                    &a_vals[cursor..cursor + clen],
                    &b_vals[cursor..cursor + clen],
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &norm_w,
                    cfg.linear_num_key_heads,
                    hv,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                    cfg.linear_conv_kernel_dim,
                    eps,
                    cfg.uses_sigmoid_gdn_gate(),
                );
                core_all.extend(core);
                cursor += clen;
            }
            let outs = matmul_batch_f32(&w_out, h, gdn_val, &core_all);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gdn_out_proj"),
                &core_all,
                &outs,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            outs
        } else {
            let (_, qw) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_proj.weight")))?;
            let (_, kw) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_proj.weight")))?;
            let (_, vw) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.v_proj.weight")))?;
            let (_, ow) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.o_proj.weight")))?;
            let q_norm: Option<Vec<f32>> = src
                .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_norm.weight")))?
                .map(|(_, v)| v.into_iter().map(|w| 1.0 + w).collect());
            let k_norm: Option<Vec<f32>> = src
                .read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_norm.weight")))?
                .map(|(_, v)| v.into_iter().map(|w| 1.0 + w).collect());

            let q_raws = matmul_batch_f32(&qw, q_out, h, &attn_xs);
            let k_raws = matmul_batch_f32(&kw, kv_dim, h, &attn_xs);
            let v_raws = matmul_batch_f32(&vw, kv_dim, h, &attn_xs);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_q_proj"),
                &attn_xs,
                &q_raws,
                q_out,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_k_proj"),
                &attn_xs,
                &k_raws,
                kv_dim,
                false,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_v_proj"),
                &attn_xs,
                &v_raws,
                kv_dim,
                false,
                hadamard_max_block,
            );

            let mut attns = Vec::with_capacity(total_tok);
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let mut kc = Vec::with_capacity(clen);
                let mut vc = Vec::with_capacity(clen);
                for pos in 0..clen {
                    let idx = cursor + pos;
                    let (mut q, q_gate) = if cfg.attn_output_gate {
                        let (q_s, g_s) =
                            split_q_gate_f32(&q_raws[idx], cfg.num_attention_heads, cfg.head_dim);
                        (q_s, Some(g_s))
                    } else {
                        (q_raws[idx].clone(), None)
                    };
                    let mut k = k_raws[idx].clone();
                    if let Some(ref qn) = q_norm {
                        rms_norm_heads_inplace(&mut q, qn, eps);
                    }
                    if let Some(ref kn) = k_norm {
                        rms_norm_heads_inplace(&mut k, kn, eps);
                    }
                    partial_rope_inplace(&mut q, cfg.head_dim, rot_dim, pos, cfg.rope_theta);
                    partial_rope_inplace(&mut k, cfg.head_dim, rot_dim, pos, cfg.rope_theta);
                    kc.push(k);
                    vc.push(v_raws[idx].clone());
                    let mut attn = causal_gqa_step_f32(
                        &q,
                        &kc,
                        &vc,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                    if let Some(ref g) = q_gate {
                        for (a, &gv) in attn.iter_mut().zip(g.iter()) {
                            *a *= sigmoid_f32(gv);
                        }
                    }
                    attns.push(attn);
                }
                cursor += clen;
            }
            let os = matmul_batch_f32(&ow, h, q_dim, &attns);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_o_proj"),
                &attns,
                &os,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            os
        };

        for ((hyp, out), inj) in hypers
            .iter_mut()
            .zip(attn_outs.iter())
            .zip(attn_injs.iter())
        {
            HcWeights::inject_one(hyp, out, inj, hc, h);
        }

        // 3. MLP hyper-connection route -> MoE (+ gated shared expert) -> inject.
        let mlp_hc = read_hc_weights(
            src,
            &cfg.tkey(&format!("layers.{l}.mlp_hyper_connection")),
            true,
        )?;
        let mut mlp_xs = Vec::with_capacity(total_tok);
        let mut mlp_injs = Vec::with_capacity(total_tok);
        for hyp in &hypers {
            let (m, inj) = mlp_hc.route_one(hyp, hc, h, lr, eps);
            mlp_xs.push(m);
            mlp_injs.push(inj.expect("mlp_hc has block_inject"));
        }

        let (_, router_w) =
            src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.mlp.gate.weight")))?;
        let mut moe_outs = vec![vec![0.0f32; h]; total_tok];

        if si > 0 {
            let (sgw, suw, sdw, sg_gate) = src.read_shared_expert_weights(l)?;
            let sgs = matmul_batch_f32(&sgw, si, h, &mlp_xs);
            let sus = matmul_batch_f32(&suw, si, h, &mlp_xs);
            let sacts: Vec<Vec<f32>> = sgs
                .iter()
                .zip(sus.iter())
                .map(|(g, u)| swiglu_vec(g, u))
                .collect();
            let sds = matmul_batch_f32(&sdw, h, si, &sacts);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_gate_proj"),
                &mlp_xs,
                &sgs,
                si,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_up_proj"),
                &mlp_xs,
                &sus,
                si,
                false,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_shared_down_proj"),
                &sacts,
                &sds,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            for ((mo, sd), x) in moe_outs.iter_mut().zip(sds.iter()).zip(mlp_xs.iter()) {
                let g_scale = match sg_gate.as_deref() {
                    Some(w) => {
                        let dot: f32 = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
                        sigmoid_f32(dot)
                    }
                    None => 1.0,
                };
                for (a, &b) in mo.iter_mut().zip(sd.iter()) {
                    *a += b * g_scale;
                }
            }
        }

        let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.num_experts];
        for (t, xn) in mlp_xs.iter().enumerate() {
            let routed = route_softmax_topk_f32(
                xn,
                &router_w,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            );
            for (eid, wt) in routed {
                expert_tokens[eid].push((t, wt));
            }
        }
        for (e, toks) in expert_tokens.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let (gw, uw, dw) = src.read_expert_weights(l, e)?;
            let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| mlp_xs[t].clone()).collect();
            let gs = matmul_batch_f32(&gw, mi, h, &ex_xs);
            let us = matmul_batch_f32(&uw, mi, h, &ex_xs);
            let mut gus = Vec::with_capacity(toks.len());
            let mut acts = Vec::with_capacity(toks.len());
            for (g, u) in gs.iter().zip(us.iter()) {
                let mut gu = Vec::with_capacity(2 * mi);
                gu.extend_from_slice(g);
                gu.extend_from_slice(u);
                gus.push(gu);
                acts.push(swiglu_vec(g, u));
            }
            let ds = matmul_batch_f32(&dw, h, mi, &acts);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_moe_e{e:03}_gate_up"),
                &ex_xs,
                &gus,
                2 * mi,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_moe_e{e:03}_down"),
                &acts,
                &ds,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            for (&(t, wt), dv) in toks.iter().zip(ds.iter()) {
                for (a, &b) in moe_outs[t].iter_mut().zip(dv.iter()) {
                    *a += b * wt;
                }
            }
        }

        for ((hyp, out), inj) in hypers
            .iter_mut()
            .zip(moe_outs.iter())
            .zip(mlp_injs.iter())
        {
            HcWeights::inject_one(hyp, out, inj, hc, h);
        }
    }

    // 4. Final hyper_connection_mixer -> lm_head.
    let final_hc = read_hc_weights(src, &cfg.tkey("hyper_connection_mixer"), false)?;
    let lm_xns: Vec<Vec<f32>> = hypers
        .iter()
        .map(|hyp| final_hc.route_one(hyp, hc, h, lr, eps).0)
        .collect();
    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };

    let retain_logits = force_retain_logits || total_tok <= 64;
    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let mut lm_gmax = 1e-6f32;
    for batch in lm_xns.chunks(64) {
        let ys = matmul_batch_f32(&lm_w, cfg.vocab_size, h, batch);
        for (x, y) in batch.iter().zip(ys) {
            let x_peak = x.iter().fold(1e-7f32, |m, &v| m.max(v.abs()));
            let y_peak = y.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            lm_gmax = lm_gmax.max(y_peak / x_peak);
            if retain_logits {
                all_logits.push(y);
            }
        }
    }
    calib
        .out_scales
        .insert("lm_head".into(), vec![(lm_gmax * 1.25 / 127.0).max(1e-7)]);
    if collect_inputs {
        let lm_cal = if hadamard_max_block > 1 {
            fwht_vecs(&lm_xns, hadamard_max_block)
        } else {
            lm_xns
        };
        calib.calib_inputs.insert("lm_head".into(), lm_cal);
    }

    Ok((all_logits, calib))
}

// ============================================================================
// Compiler: Qwen4MoE -> .mxqpack (Host INT8 mHC + Host INT2 PLE + 4-Bank MoE)
// ============================================================================

fn extract_mxq_weg_prm_by_bank(mxq: &MxqFile) -> Result<ExpertWegPrm> {
    let bundle = mxq
        .bundles
        .first()
        .ok_or_else(|| EmitError::Other("compiled expert MXQ has no bundle".into()))?;
    let mut by_bank: [Option<Vec<u8>>; MAX_DDR_BANKS] = [None, None, None, None];
    let mut prm: Option<Vec<u8>> = None;
    for blob in &bundle.blobs {
        match blob.kind {
            BlobKind::Weights => {
                let addr = blob
                    .locs
                    .first()
                    .map(|l| l.npu_addr)
                    .unwrap_or(ARIES_DRAM_BASE_ADDR);
                let bank = addr
                    .checked_sub(ARIES_DRAM_BASE_ADDR)
                    .map(|r| (r / BANK_STRIDE) as usize)
                    .unwrap_or(0);
                if bank >= MAX_DDR_BANKS {
                    return Err(EmitError::Other(format!(
                        "expert weight blob bank {bank} >= {MAX_DDR_BANKS}"
                    )));
                }
                by_bank[bank]
                    .get_or_insert_with(Vec::new)
                    .extend_from_slice(&blob.data);
            }
            BlobKind::Params if prm.is_none() => {
                prm = Some(blob.data.clone());
            }
            _ => {}
        }
    }
    let prm =
        prm.ok_or_else(|| EmitError::Other("compiled expert MXQ missing @PRM blob".into()))?;
    Ok((by_bank, prm))
}

struct CompileAcc {
    subgraphs_emitted: usize,
    host_tensors_emitted: usize,
    total_npu_weight_bytes: u64,
    components: Vec<ArchComponentRef>,
    quant_layers: Vec<LayerQuantMeta>,
    observed_bits: BTreeSet<u8>,
}

fn add_host_q8_matrix(
    builder: &mut MxqPackBuilder,
    acc: &mut CompileAcc,
    name: &str,
    mat: &[f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (q8, scales) = quantize_rows_q8(mat, rows, cols);
    builder
        .add_host_tensor(
            name,
            HostTensorDtype::Q8,
            vec![rows as u64, cols as u64],
            &q8,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            format!("{name}_scales"),
            HostTensorDtype::Fp32,
            vec![rows as u64],
            &f32_slice_to_le_bytes(&scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 2;
    Ok(())
}

fn emit_hc_host_tensors(
    builder: &mut MxqPackBuilder,
    acc: &mut CompileAcc,
    prefix: &str,
    hc_w: &HcWeights,
    hc_count: usize,
    h: usize,
    lowrank: usize,
) -> Result<()> {
    let hc_h = hc_count * h;
    builder
        .add_host_tensor(
            format!("{prefix}_norm"),
            HostTensorDtype::Fp32,
            vec![hc_h as u64],
            &f32_slice_to_le_bytes(&hc_w.norm_gamma),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 1;
    add_host_q8_matrix(
        builder,
        acc,
        &format!("{prefix}_w_down"),
        &hc_w.w_down,
        lowrank,
        hc_h,
    )?;
    add_host_q8_matrix(
        builder,
        acc,
        &format!("{prefix}_w_up"),
        &hc_w.w_up,
        hc_h,
        lowrank,
    )?;
    if let Some(ref inj) = hc_w.block_inject {
        builder
            .add_host_tensor(
                format!("{prefix}_block_inject"),
                HostTensorDtype::Fp32,
                vec![hc_count as u64, hc_h as u64],
                &f32_slice_to_le_bytes(inj),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
    }
    Ok(())
}

fn quantize_matrix(
    w_f32: &[f32],
    oc: usize,
    ic: usize,
    bits: u8,
    calib_key: &str,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> mxcc_quant::QuantizedWeight {
    let acts = calib
        .and_then(|c| c.calib_inputs.get(calib_key))
        .map(Vec::as_slice);
    match opts.weight_method {
        WeightQuantMethod::MinMax => quantize_per_channel_minmax(w_f32, oc, ic, bits),
        WeightQuantMethod::Gptq {
            damp_percent,
            actorder,
            block_size,
        } => {
            if let Some(xs) = acts
                && !xs.is_empty()
                && xs[0].len() == ic
            {
                let w4_opts = opts.w4_gptq_options(ic, xs.len());
                quantize_gptq_from_activations_with_options(
                    w_f32,
                    oc,
                    ic,
                    xs,
                    bits,
                    damp_percent,
                    actorder,
                    block_size,
                    w4_opts,
                    None,
                )
            } else {
                quantize_per_channel_mse(w_f32, oc, ic, bits)
            }
        }
        _ => quantize_per_channel_mse(w_f32, oc, ic, bits),
    }
}

/// Compile one MoE bank (`gate_up` or `down`) across `0..num_experts` into one or more homogeneous
/// bitwidth groups (`g0`, `g1`, ...) inside `MoeBankMeta` so heterogeneous W4+W2 expert widths
/// in the same layer work seamlessly with `aries_ext::moe_dispatch::MoeExpertBank`.
#[allow(clippy::too_many_arguments)]
fn compile_moe_expert_bank<F>(
    builder: &mut MxqPackBuilder,
    acc: &mut CompileAcc,
    l: usize,
    bank_tag: &str,
    role: &str,
    k: usize,
    n: usize,
    expert_bits: &[u8],
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    core_mode: CoreMode,
    mut read_weight: F,
) -> Result<MoeBankMeta>
where
    F: FnMut(usize) -> Result<Vec<f32>>,
{
    let (in_b, out_b) = opts.effective_act_bits_for(role);
    let knobs = opts
        .knobs
        .with_act_bits(in_b, out_b)
        .with_o16_headroom_log2(opts.o16_out_headroom.log2());
    if in_b == 16 || out_b == 16 {
        builder.require_a16_activations();
    }

    let mut distinct_bits: Vec<u8> = Vec::new();
    for &b in expert_bits {
        if !distinct_bits.contains(&b) {
            distinct_bits.push(b);
        }
    }

    let mut groups = Vec::with_capacity(distinct_bits.len());
    for (g_idx, &bits) in distinct_bits.iter().enumerate() {
        acc.observed_bits.insert(bits);
        if bits == 6 && in_b != 16 {
            return Err(EmitError::Other(format!(
                "layer {l} {role} W6 requires 16-bit input activations"
            )));
        }
        if bits == 6 {
            builder.require_w6_planes();
        }
        let expert_ids: Vec<usize> = expert_bits
            .iter()
            .enumerate()
            .filter_map(|(eid, &b)| (b == bits).then_some(eid))
            .collect();

        let in_scale = if bits == 6 {
            1.0f32 / ARIES_W6_A16_CODE_MAX as f32
        } else if in_b == 16 {
            1.0f32 / 32_639.0f32
        } else {
            1.0f32 / 127.0f32
        };

        let mut weg_slabs: [Vec<u8>; MAX_DDR_BANKS] = Default::default();
        let mut weg_per = [0usize; MAX_DDR_BANKS];
        let mut prm_slab: Vec<u8> = Vec::new();
        let mut prm_per = 0usize;
        let mut out_scales_all: Vec<f32> = Vec::with_capacity(expert_ids.len() * n);
        let mut max_w_l2_all: Vec<f32> = Vec::with_capacity(expert_ids.len());
        let mut tmpl_bytes: Option<Vec<u8>> = None;

        let tmpl_stem = format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}_tmpl");
        for (slot, &eid) in expert_ids.iter().enumerate() {
            let mut w_f32 = read_weight(eid)?;
            if opts.hadamard_max_block > 1 {
                let hblk = opts.hadamard_max_block;
                w_f32
                    .par_chunks_mut(k)
                    .for_each(|row| fwht_blocks_inplace(row, hblk));
            }
            let ckey = format!("layer_{l:02}_moe_e{eid:03}_{bank_tag}");
            let qw = quantize_matrix(&w_f32, n, k, bits, &ckey, opts, calib);
            let w_rms = matrix_row_rms(&w_f32, n, k);
            drop(w_f32);

            let raw_scales = calib
                .and_then(|c| c.out_scales.get(&ckey))
                .filter(|v| v.len() == n);
            let eff_scales: Vec<f32> = match raw_scales {
                Some(v) if out_b == 16 => v
                    .iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect(),
                Some(v) => v.clone(),
                None if out_b == 16 => vec![o16_fallback_step(w_rms, opts.o16_out_headroom); n],
                None => vec![(w_rms * 3.0 / 127.0).max(1e-6); n],
            };
            let spec = AriesGemmSpec {
                name: &tmpl_stem,
                m: 1,
                k,
                n,
                bits,
                w_q: &qw.qdata,
                w_scales: &qw.scales,
                bias: None,
                in_scale,
                out_scale: eff_scales[0],
                out_scales: Some(&eff_scales),
                mxq_version: opts.mxq_version,
                core_mode,
                knobs,
            };
            let mxq = compile_aries_gemm(&spec)?;
            if slot == 0 {
                let rep = validate_container(&mxq);
                if !rep.is_ok() {
                    return Err(EmitError::Other(format!(
                        "MoE template '{tmpl_stem}' failed validation: {:?}",
                        rep.errors().collect::<Vec<_>>()
                    )));
                }
                tmpl_bytes = Some(mxq.to_bytes());
            }
            let w_l2 = CachedAriesLinear::from_mxq(&mxq)
                .map(|c| c.max_w_l2)
                .unwrap_or(0.0);
            let (banks, prm) = extract_mxq_weg_prm_by_bank(&mxq)?;
            for b in 0..MAX_DDR_BANKS {
                if let Some(bytes) = banks[b].as_ref() {
                    if slot == 0 {
                        weg_per[b] = bytes.len();
                    } else if bytes.len() != weg_per[b] {
                        return Err(EmitError::Other(format!(
                            "layer {l} expert {eid} {bank_tag} bank {b} @WEG size mismatch"
                        )));
                    }
                    weg_slabs[b].extend_from_slice(bytes);
                }
            }
            if slot == 0 {
                prm_per = prm.len();
            } else if prm.len() != prm_per {
                return Err(EmitError::Other(format!(
                    "layer {l} expert {eid} {bank_tag} @PRM size mismatch"
                )));
            }
            prm_slab.extend_from_slice(&prm);
            out_scales_all.extend_from_slice(&eff_scales);
            max_w_l2_all.push(w_l2);
            acc.total_npu_weight_bytes += ((n * k) as u64 * u64::from(bits)) / 8;
        }

        let tmpl_entry = format!("{tmpl_stem}.mxq");
        builder
            .add_mxq_subgraph(&tmpl_entry, tmpl_bytes.as_deref().unwrap_or(&[]))
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.subgraphs_emitted += 1;

        let mut weg_entries: [Option<String>; MAX_DDR_BANKS] = [None, None, None, None];
        for b in 0..MAX_DDR_BANKS {
            if weg_per[b] > 0 {
                let ename = format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}_weg_b{b}");
                builder
                    .add_host_tensor(
                        &ename,
                        HostTensorDtype::RawBytes,
                        vec![weg_slabs[b].len() as u64],
                        &weg_slabs[b],
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
                weg_entries[b] = Some(ename);
            }
        }
        let prm_entry = format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}_prm");
        builder
            .add_host_tensor(
                &prm_entry,
                HostTensorDtype::RawBytes,
                vec![prm_slab.len() as u64],
                &prm_slab,
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let out_scales_entry = format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}_out_scales");
        builder
            .add_host_tensor(
                &out_scales_entry,
                HostTensorDtype::Fp32,
                vec![out_scales_all.len() as u64],
                &f32_slice_to_le_bytes(&out_scales_all),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let max_w_l2_entry = format!("layer_{l:02}_moe_{bank_tag}_g{g_idx}_max_w_l2");
        builder
            .add_host_tensor(
                &max_w_l2_entry,
                HostTensorDtype::Fp32,
                vec![max_w_l2_all.len() as u64],
                &f32_slice_to_le_bytes(&max_w_l2_all),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 3;

        groups.push(MoeGroupMeta {
            bits,
            template_mxq: tmpl_entry,
            expert_ids,
            weg_entries,
            weg_per_expert_bytes: weg_per,
            prm_entry,
            prm_per_expert_bytes: prm_per,
            out_scales_entry,
            out_scales_per_expert: n,
            max_w_l2_entry,
        });
    }

    Ok(MoeBankMeta { k, n, groups })
}

/// Compile a `Qwen4MoE` model into a verified `.mxqpack` (`MXQP` v2) bundle.
pub fn compile_qwen4_moe_to_mxqpack_calibrated<S: Qwen4MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    ple_out_path: Option<&Path>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    compile_qwen4_moe_to_mxqpack_with_expert_bits(src, opts, calib, None, ple_out_path)
}

/// Compile a `Qwen4MoE` model with optional per-layer, per-expert bitwidth overrides
/// (`expert_bits_map`, e.g., W4 hot experts + W2 cold experts in the same layer) and optional
/// external INT2-b32 PLE sidecar path (`ple_out_path`).
pub fn compile_qwen4_moe_to_mxqpack_with_expert_bits<S: Qwen4MoEWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&Qwen4MoEExpertBitsMap>,
    ple_out_path: Option<&Path>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = src.config();
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let hc = cfg.hc_count;
    let lr = cfg.hc_lowrank;
    let hc_h = hc * h;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let hv = cfg.linear_num_value_heads;
    let dv = cfg.linear_value_head_dim;
    let ck = cfg.linear_conv_kernel_dim;
    let q_dim = cfg.q_dim();
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_expert_intermediate_size;
    let oc_shards = opts.oc_shards.max(1);

    let pack_uses_a16 = cfg.emits_any_a16(opts);
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;

    let mut builder = MxqPackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);
    let mut acc = CompileAcc {
        subgraphs_emitted: 0,
        host_tensors_emitted: 0,
        total_npu_weight_bytes: 0,
        components: Vec::new(),
        quant_layers: Vec::new(),
        observed_bits: BTreeSet::new(),
    };

    // 1. Q8 host embed_tokens.
    let (_, embed_f32) = src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?;
    add_host_q8_matrix(
        &mut builder,
        &mut acc,
        "embed_tokens",
        &embed_f32,
        cfg.vocab_size,
        h,
    )?;
    drop(embed_f32);

    if opts.hadamard_max_block > 1 {
        builder.require_hadamard_rotation();
        builder
            .add_host_tensor(
                "hadamard_max_block",
                HostTensorDtype::Fp32,
                vec![1],
                &(opts.hadamard_max_block as f32).to_le_bytes(),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;
    }

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::SmoothQuant { .. } => QuantMethodTag::SmoothQuant,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
    };
    let core_mode = if opts.decode_global4 && opts.core_mode == CoreMode::Global8 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };

    #[allow(clippy::too_many_arguments)]
    let compile_static_proj = |builder: &mut MxqPackBuilder,
                               acc: &mut CompileAcc,
                               proj_name: &str,
                               role: &str,
                               calib_key: &str,
                               mut w_f32: Vec<f32>,
                               oc: usize,
                               ic: usize,
                               bits: u8,
                               explicit_out_scales: Option<&[f32]>,
                               is_lm_head: bool|
     -> Result<()> {
        acc.observed_bits.insert(bits);
        if opts.hadamard_max_block > 1 {
            let hblk = opts.hadamard_max_block;
            w_f32.par_chunks_mut(ic).for_each(|row| {
                fwht_blocks_inplace(row, hblk);
            });
        }
        let (in_act_bits, out_act_bits) = opts.effective_act_bits_for(role);
        if bits == 6 && in_act_bits != 16 {
            return Err(EmitError::Other(format!(
                "projection '{proj_name}' (role '{role}') uses W6 planes, which require A16 inputs"
            )));
        }
        if in_act_bits == 16 || out_act_bits == 16 {
            builder.require_a16_activations();
        }
        if bits == 6 {
            builder.require_w6_planes();
        }
        let per_ch_out = explicit_out_scales.or_else(|| {
            calib
                .and_then(|c| c.out_scales.get(calib_key))
                .filter(|v| v.len() == oc)
                .map(Vec::as_slice)
        });
        let fallback_override = calib
            .and_then(|c| c.out_scales.get(calib_key))
            .and_then(|v| v.first().copied());
        let w_row_rms = matrix_row_rms(&w_f32, oc, ic);
        let in_scale = if bits == 6 {
            1.0f32 / ARIES_W6_A16_CODE_MAX as f32
        } else if in_act_bits == 16 {
            1.0f32 / 32_639.0f32
        } else {
            1.0f32 / 127.0f32
        };
        let scaled_per_ch: Option<Vec<f32>> = if out_act_bits == 16 {
            per_ch_out.map(|v| {
                v.iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect()
            })
        } else {
            None
        };
        let eff_per_ch = scaled_per_ch.as_deref().or(per_ch_out);
        let fallback_out_scale = if out_act_bits == 16 {
            fallback_override
                .map(|s| o16_out_step(s, opts.o16_out_headroom))
                .or_else(|| eff_per_ch.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| o16_fallback_step(w_row_rms, opts.o16_out_headroom))
        } else {
            fallback_override
                .or_else(|| per_ch_out.and_then(|v| v.first().copied()))
                .unwrap_or_else(|| (w_row_rms * 3.0 / 127.0).max(1e-6))
        };

        let qw = quantize_matrix(&w_f32, oc, ic, bits, calib_key, opts, calib);
        drop(w_f32);

        let proj_knobs = opts
            .knobs
            .with_act_bits(in_act_bits, out_act_bits)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let n_shards = compute_shard_count_for_mode_resident_checked(
            oc,
            ic,
            bits,
            oc_shards,
            is_lm_head,
            opts.core_mode,
            &[],
            proj_knobs,
        )?;
        let shard_ranges = partition_oc_shards(oc, n_shards);
        let is_sharded = shard_ranges.len() > 1;
        for (si_idx, &(oc_start, oc_len)) in shard_ranges.iter().enumerate() {
            let shard_name = if is_sharded {
                format!("{proj_name}_s{si_idx}")
            } else {
                proj_name.to_string()
            };
            let w_q_slice = &qw.qdata[oc_start * ic..(oc_start + oc_len) * ic];
            let w_s_slice = &qw.scales[oc_start..oc_start + oc_len];
            let out_s_slice = eff_per_ch.map(|v| &v[oc_start..oc_start + oc_len]);
            let scalar_out = out_s_slice
                .and_then(|v| v.first().copied())
                .unwrap_or(fallback_out_scale);
            let spec = AriesGemmSpec {
                name: &shard_name,
                m: 1,
                k: ic,
                n: oc_len,
                bits,
                w_q: w_q_slice,
                w_scales: w_s_slice,
                bias: None,
                in_scale,
                out_scale: scalar_out,
                out_scales: out_s_slice,
                mxq_version: opts.mxq_version,
                core_mode,
                knobs: proj_knobs,
            };
            let mxq = compile_aries_gemm(&spec)?;
            let rep = validate_container(&mxq);
            if !rep.is_ok() {
                return Err(EmitError::Other(format!(
                    "subgraph '{shard_name}' failed validation: {:?}",
                    rep.errors().collect::<Vec<_>>()
                )));
            }
            let entry_name = format!("{shard_name}.mxq");
            acc.total_npu_weight_bytes += ((oc_len * ic) as u64 * u64::from(bits)) / 8;
            builder
                .add_mxq_subgraph(&entry_name, &mxq.to_bytes())
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.subgraphs_emitted += 1;
            acc.components.push(ArchComponentRef {
                name: entry_name,
                role: role.to_string(),
                input_shape: vec![1, ic as i64],
                output_shape: vec![1, oc_len as i64],
            });
        }
        acc.quant_layers.push(LayerQuantMeta {
            name: proj_name.to_string(),
            weight_bits: bits,
            act_bits: in_act_bits,
            group_size: 0,
            method: method_tag,
            scales: vec![in_scale, fallback_out_scale],
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (bits == 6).then_some(W6PlanesMeta {
                k: ic as u32,
                factor: ARIES_W6_PLANE_FACTOR as u32,
                a16_code_max: ARIES_W6_A16_CODE_MAX as u32,
            }),
        });
        Ok(())
    };

    // 2. Compile layers 0..n_layers.
    for l in 0..n_layers {
        // Optional Layer-1 Host PLE.
        if cfg.is_ple_layer(l) {
            let ple = read_ple_layer_weights(src, l)?;
            let ple_prefix = format!("layer_{l:02}_ple");
            let (total_rows, embedded_bytes) = src.pack_ple_table_int2(l, ple_out_path)?;
            let ple_meta = Qwen4PleMeta {
                version: 1,
                ngram_size: cfg.ngram_size,
                heads_per_ngram: cfg.heads_per_ngram,
                ple_embed_dim: cfg.ple_embed_dim,
                row_dim: cfg.ple_row_dim(),
                conv_kernel_size: cfg.ple_conv_kernel_size,
                conv_dilation: cfg.ple_conv_dilation,
                total_rows,
                embedded_table: embedded_bytes.is_some(),
                layer_multipliers: ple.layer_multipliers,
                ngram_heads_vocab_sizes: ple.ngram_heads_vocab_sizes,
                ngram_heads_offsets: ple.ngram_heads_offsets,
            };
            let meta_bytes = serde_json::to_vec_pretty(&ple_meta)
                .map_err(|e| EmitError::Other(format!("serializing PLE meta: {e}")))?;
            builder
                .add_config(format!("{ple_prefix}_meta.json"), &meta_bytes)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            if let Some(ref tbl_bytes) = embedded_bytes {
                builder
                    .add_host_tensor(
                        format!("{ple_prefix}_ngram_int2"),
                        HostTensorDtype::RawBytes,
                        vec![tbl_bytes.len() as u64],
                        tbl_bytes,
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
            add_host_q8_matrix(
                &mut builder,
                &mut acc,
                &format!("{ple_prefix}_key_proj"),
                &ple.key_proj,
                hc_h,
                cfg.ple_embed_dim,
            )?;
            add_host_q8_matrix(
                &mut builder,
                &mut acc,
                &format!("{ple_prefix}_value_proj"),
                &ple.value_proj,
                h,
                cfg.ple_embed_dim,
            )?;
            for (tag, vec_data) in [
                ("norm_key", &ple.gamma_key),
                ("norm_query", &ple.gamma_query),
                ("norm_conv", &ple.gamma_conv),
            ] {
                builder
                    .add_host_tensor(
                        format!("{ple_prefix}_{tag}"),
                        HostTensorDtype::Fp32,
                        vec![hc_h as u64],
                        &f32_slice_to_le_bytes(vec_data),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
            builder
                .add_host_tensor(
                    format!("{ple_prefix}_conv1d"),
                    HostTensorDtype::Fp32,
                    vec![hc_h as u64, cfg.ple_conv_kernel_size as u64],
                    &f32_slice_to_le_bytes(&ple.conv1d_w),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 1;
        }

        // Attention/GDN hyper-connection (compact host Q8).
        let attn_hc = read_hc_weights(
            src,
            &cfg.tkey(&format!("layers.{l}.attn_hyper_connection")),
            true,
        )?;
        emit_hc_host_tensors(
            &mut builder,
            &mut acc,
            &format!("layer_{l:02}_attn_hc"),
            &attn_hc,
            hc,
            h,
            lr,
        )?;

        // Mixer: GDN (`linear_attention`) or Full Attention (`full_attention`).
        if cfg.is_linear_attn_layer(l) {
            if opts.fuse_qkv_mlp {
                let (_, w_qkv) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                )?;
                let (_, w_z) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                )?;
                let mut w_in = Vec::with_capacity((gdn_conv + gdn_val) * h);
                w_in.extend_from_slice(&w_qkv);
                w_in.extend_from_slice(&w_z);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let qo = c.out_scales.get(&format!("layer_{l:02}_gdn_qkv_proj"))?;
                    let zo = c.out_scales.get(&format!("layer_{l:02}_gdn_z_proj"))?;
                    if qo.len() == gdn_conv && zo.len() == gdn_val {
                        let mut all = Vec::with_capacity(gdn_conv + gdn_val);
                        all.extend_from_slice(qo);
                        all.extend_from_slice(zo);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gdn_in_proj"),
                    "gdn_in_proj",
                    &format!("layer_{l:02}_gdn_qkv_proj"),
                    w_in,
                    gdn_conv + gdn_val,
                    h,
                    opts.effective_bits_for(Some(l), "gdn_in_proj"),
                    fused_out.as_deref(),
                    false,
                )?;
            } else {
                let (_, w_qkv) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_qkv.weight")),
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gdn_qkv_proj"),
                    "gdn_qkv_proj",
                    &format!("layer_{l:02}_gdn_qkv_proj"),
                    w_qkv,
                    gdn_conv,
                    h,
                    opts.effective_bits_for(Some(l), "gdn_qkv_proj"),
                    None,
                    false,
                )?;
                let (_, w_z) = src.read_tensor_f32(
                    &cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_z.weight")),
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gdn_z_proj"),
                    "gdn_z_proj",
                    &format!("layer_{l:02}_gdn_z_proj"),
                    w_z,
                    gdn_val,
                    h,
                    opts.effective_bits_for(Some(l), "gdn_z_proj"),
                    None,
                    false,
                )?;
            }

            let (_, w_a) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_a.weight")))?;
            let (_, w_b) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.in_proj_b.weight")))?;
            let (_, conv_w) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.conv1d.weight")))?;
            let (_, a_log) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.A_log")))?;
            let (_, dt_bias) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.dt_bias")))?;
            // One-centered linear_attn.norm.weight (stored verbatim!).
            let (_, gdn_norm) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.norm.weight")))?;

            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_in_proj_a"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64, h as u64],
                    &f32_slice_to_le_bytes(&w_a),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_in_proj_b"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64, h as u64],
                    &f32_slice_to_le_bytes(&w_b),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_conv1d"),
                    HostTensorDtype::Fp32,
                    vec![gdn_conv as u64, ck as u64],
                    &f32_slice_to_le_bytes(&conv_w),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_a_log"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64],
                    &f32_slice_to_le_bytes(&a_log),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_dt_bias"),
                    HostTensorDtype::Fp32,
                    vec![hv as u64],
                    &f32_slice_to_le_bytes(&dt_bias),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_gdn_norm"),
                    HostTensorDtype::Fp32,
                    vec![dv as u64],
                    &f32_slice_to_le_bytes(&gdn_norm),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            acc.host_tensors_emitted += 6;

            let (_, w_out) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.linear_attn.out_proj.weight")))?;
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_gdn_out_proj"),
                "gdn_out_proj",
                &format!("layer_{l:02}_gdn_out_proj"),
                w_out,
                h,
                gdn_val,
                opts.effective_bits_for(Some(l), "gdn_out_proj"),
                None,
                false,
            )?;
        } else {
            if opts.fuse_qkv_mlp {
                let (_, qw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_proj.weight")))?;
                let (_, kw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_proj.weight")))?;
                let (_, vw) =
                    src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.v_proj.weight")))?;
                let mut w_qkv = Vec::with_capacity((q_out + 2 * kv_dim) * h);
                w_qkv.extend_from_slice(&qw);
                w_qkv.extend_from_slice(&kw);
                w_qkv.extend_from_slice(&vw);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                    let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                    let vo = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
                    if qo.len() == q_out && ko.len() == kv_dim && vo.len() == kv_dim {
                        let mut all = Vec::with_capacity(q_out + 2 * kv_dim);
                        all.extend_from_slice(qo);
                        all.extend_from_slice(ko);
                        all.extend_from_slice(vo);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_qkv_proj"),
                    "qkv_proj",
                    &format!("layer_{l:02}_q_proj"),
                    w_qkv,
                    q_out + 2 * kv_dim,
                    h,
                    opts.effective_bits_for(Some(l), "qkv_proj"),
                    fused_out.as_deref(),
                    false,
                )?;
            } else {
                for (proj, dim) in [("q_proj", q_out), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                    let (_, w) = src
                        .read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.{proj}.weight")))?;
                    compile_static_proj(
                        &mut builder,
                        &mut acc,
                        &format!("layer_{l:02}_{proj}"),
                        proj,
                        &format!("layer_{l:02}_{proj}"),
                        w,
                        dim,
                        h,
                        opts.effective_bits_for(Some(l), proj),
                        None,
                        false,
                    )?;
                }
            }
            // Zero-centered q_norm & k_norm -> pre-bake 1.0 + w.
            if let Some((_, qn)) =
                src.read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.q_norm.weight")))?
            {
                let gamma: Vec<f32> = qn.into_iter().map(|w| 1.0 + w).collect();
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_q_norm"),
                        HostTensorDtype::Fp32,
                        vec![cfg.head_dim as u64],
                        &f32_slice_to_le_bytes(&gamma),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
            if let Some((_, kn)) =
                src.read_optional_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.k_norm.weight")))?
            {
                let gamma: Vec<f32> = kn.into_iter().map(|w| 1.0 + w).collect();
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_k_norm"),
                        HostTensorDtype::Fp32,
                        vec![cfg.head_dim as u64],
                        &f32_slice_to_le_bytes(&gamma),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }

            let (_, ow) =
                src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.self_attn.o_proj.weight")))?;
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_o_proj"),
                "o_proj",
                &format!("layer_{l:02}_o_proj"),
                ow,
                h,
                q_dim,
                opts.effective_bits_for(Some(l), "o_proj"),
                None,
                false,
            )?;
        }

        // MLP hyper-connection (compact host Q8).
        let mlp_hc = read_hc_weights(
            src,
            &cfg.tkey(&format!("layers.{l}.mlp_hyper_connection")),
            true,
        )?;
        emit_hc_host_tensors(
            &mut builder,
            &mut acc,
            &format!("layer_{l:02}_mlp_hc"),
            &mlp_hc,
            hc,
            h,
            lr,
        )?;

        // MoE + gated shared expert.
        let (_, router_w) =
            src.read_tensor_f32(&cfg.tkey(&format!("layers.{l}.mlp.gate.weight")))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_moe_router_w"),
                HostTensorDtype::Fp32,
                vec![cfg.num_experts as u64, h as u64],
                &f32_slice_to_le_bytes(&router_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;

        if si > 0 {
            let (sgw, suw, sdw, sg_gate) = src.read_shared_expert_weights(l)?;
            if let Some(ref sg) = sg_gate {
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_shared_expert_gate"),
                        HostTensorDtype::Fp32,
                        vec![h as u64],
                        &f32_slice_to_le_bytes(sg),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
            }
            if opts.fuse_qkv_mlp {
                let mut sgu = Vec::with_capacity(2 * si * h);
                sgu.extend_from_slice(&sgw);
                sgu.extend_from_slice(&suw);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let go = c.out_scales.get(&format!("layer_{l:02}_shared_gate_proj"))?;
                    let uo = c.out_scales.get(&format!("layer_{l:02}_shared_up_proj"))?;
                    if go.len() == si && uo.len() == si {
                        let mut all = Vec::with_capacity(2 * si);
                        all.extend_from_slice(go);
                        all.extend_from_slice(uo);
                        Some(all)
                    } else {
                        None
                    }
                });
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_shared_gate_up_proj"),
                    "shared_gate_up_proj",
                    &format!("layer_{l:02}_shared_gate_proj"),
                    sgu,
                    2 * si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_gate_up_proj"),
                    fused_out.as_deref(),
                    false,
                )?;
            } else {
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_shared_gate_proj"),
                    "shared_gate_proj",
                    &format!("layer_{l:02}_shared_gate_proj"),
                    sgw,
                    si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_gate_proj"),
                    None,
                    false,
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_shared_up_proj"),
                    "shared_up_proj",
                    &format!("layer_{l:02}_shared_up_proj"),
                    suw,
                    si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_up_proj"),
                    None,
                    false,
                )?;
            }
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_shared_down_proj"),
                "shared_down_proj",
                &format!("layer_{l:02}_shared_down_proj"),
                sdw,
                h,
                si,
                opts.effective_bits_for(Some(l), "shared_down_proj"),
                None,
                false,
            )?;
        }

        let default_gu_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        let (gu_bits_vec, dn_bits_vec) = match expert_bits_map.and_then(|m| m.get(&l)) {
            Some((gb, db)) => {
                if gb.len() != cfg.num_experts || db.len() != cfg.num_experts {
                    return Err(EmitError::Other(format!(
                        "layer {l} expert_bits_map len ({}, {}) != num_experts {}",
                        gb.len(),
                        db.len(),
                        cfg.num_experts
                    )));
                }
                (gb.clone(), db.clone())
            }
            None => (
                vec![default_gu_bits; cfg.num_experts],
                vec![default_dn_bits; cfg.num_experts],
            ),
        };

        let up_bank = compile_moe_expert_bank(
            &mut builder,
            &mut acc,
            l,
            "gate_up",
            "moe_gate_up_proj",
            h,
            2 * mi,
            &gu_bits_vec,
            opts,
            calib,
            core_mode,
            |eid| {
                let (gw, uw, _) = src.read_expert_weights(l, eid)?;
                let mut gu = Vec::with_capacity(2 * mi * h);
                gu.extend_from_slice(&gw);
                gu.extend_from_slice(&uw);
                Ok(gu)
            },
        )?;
        let down_bank = compile_moe_expert_bank(
            &mut builder,
            &mut acc,
            l,
            "down",
            "moe_down_proj",
            mi,
            h,
            &dn_bits_vec,
            opts,
            calib,
            core_mode,
            |eid| src.read_expert_weights(l, eid).map(|(_, _, dw)| dw),
        )?;

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            moe_intermediate_size: mi,
            shared_intermediate_size: si,
            routed_scaling_factor: 1.0,
            norm_topk_prob: cfg.norm_topk_prob,
            scoring: "softmax_top_k".to_string(),
            activation: serde_json::json!({ "kind": "swi_glu" }),
            up_bank,
            down_bank,
        };
        let meta_bytes = serde_json::to_vec_pretty(&moe_meta)
            .map_err(|e| EmitError::Other(format!("serializing MoE meta: {e}")))?;
        builder
            .add_config(format!("layer_{l:02}_moe_meta.json"), &meta_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        let (gu_in_b, _) = opts.effective_act_bits_for("moe_gate_up_proj");
        let (dn_in_b, _) = opts.effective_act_bits_for("moe_down_proj");
        let rep_gu_bits = gu_bits_vec.first().copied().unwrap_or(default_gu_bits);
        let rep_dn_bits = dn_bits_vec.first().copied().unwrap_or(default_dn_bits);
        acc.quant_layers.push(LayerQuantMeta {
            name: format!("layer_{l:02}_moe_gate_up_proj"),
            weight_bits: rep_gu_bits,
            act_bits: gu_in_b,
            group_size: 0,
            method: method_tag,
            scales: Vec::new(),
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (rep_gu_bits == 6).then_some(W6PlanesMeta {
                k: h as u32,
                factor: ARIES_W6_PLANE_FACTOR as u32,
                a16_code_max: ARIES_W6_A16_CODE_MAX as u32,
            }),
        });
        acc.quant_layers.push(LayerQuantMeta {
            name: format!("layer_{l:02}_moe_down_proj"),
            weight_bits: rep_dn_bits,
            act_bits: dn_in_b,
            group_size: 0,
            method: method_tag,
            scales: Vec::new(),
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (rep_dn_bits == 6).then_some(W6PlanesMeta {
                k: mi as u32,
                factor: ARIES_W6_PLANE_FACTOR as u32,
                a16_code_max: ARIES_W6_A16_CODE_MAX as u32,
            }),
        });
    }

    // 3. Final hyper_connection_mixer + lm_head.
    let final_hc = read_hc_weights(src, &cfg.tkey("hyper_connection_mixer"), false)?;
    emit_hc_host_tensors(
        &mut builder,
        &mut acc,
        "final_hc_mixer",
        &final_hc,
        hc,
        h,
        lr,
    )?;

    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32(&cfg.tkey("embed_tokens.weight"))?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };
    compile_static_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        "lm_head",
        lm_w,
        cfg.vocab_size,
        h,
        opts.effective_bits_for(None, "lm_head"),
        None,
        true,
    )?;

    if let Some(tok) = src.read_optional_file("tokenizer.json") {
        builder
            .add_tokenizer("tokenizer.json", &tok)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }
    if let Some(cfg_raw) = src.read_optional_file("config.json") {
        builder
            .add_config("config.json", &cfg_raw)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    } else {
        let cfg_bytes = serde_json::to_vec_pretty(cfg)
            .map_err(|e| EmitError::Other(format!("serializing config: {e}")))?;
        builder
            .add_config("config.json", &cfg_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
    }

    let mut arch = XyloArch::new(ArchFamily::Qwen4MoE);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(mi as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rope_theta = Some(cfg.rope_theta);
    arch.rms_norm_eps = Some(f64::from(cfg.rms_norm_eps));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    arch.num_experts = Some(cfg.num_experts as u32);
    arch.num_experts_per_tok = Some(cfg.num_experts_per_tok as u32);
    arch.components = acc.components;

    let scheme = if acc.observed_bits.len() == 1 {
        match acc.observed_bits.iter().next().copied() {
            Some(4) => QuantScheme::W4A8,
            Some(8) => QuantScheme::W8A8,
            _ => QuantScheme::MixedBit,
        }
    } else {
        QuantScheme::MixedBit
    };

    let xylo_ext = XyloExt {
        xylo_dyn_params: Some(XyloDynParams::aries_mla100_default()),
        xylo_arch: Some(arch),
        xylo_io_hints: Some(XyloIoHints {
            input_layout: TensorLayout::SeqHidden,
            output_layout: TensorLayout::SeqHidden,
            tile_alignment: Some([1, 1, 64]),
            ..XyloIoHints::default()
        }),
        xylo_quant: Some(XyloQuant {
            scheme,
            default_weight_bits: opts.bits,
            default_act_bits: 8,
            default_group_size: 0,
            layers: acc.quant_layers,
            gptq_prior: None,
            imatrix: None,
            bits_map: opts.bits_map_meta.clone(),
        }),
        ..XyloExt::default()
    };

    let pack_bytes = builder
        .with_xylo_ext(xylo_ext)
        .build_bytes()
        .map_err(|e| EmitError::Other(e.to_string()))?;

    let summary = CompileLlmSummary {
        model_name: cfg.model_name.clone(),
        layers_compiled: n_layers,
        subgraphs_emitted: acc.subgraphs_emitted,
        host_tensors_emitted: acc.host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        mxqpack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: opts.lm_head_bits,
    };
    Ok((pack_bytes, summary))
}

// ============================================================================
// Evaluation: FP32 Reference vs Packed ARIES Hardware-Sim
// ============================================================================

fn build_expert_sim_linear(
    tmpl: &MxqFile,
    weg_by_bank: &[Option<&[u8]>; MAX_DDR_BANKS],
    prm_slice: &[u8],
    out_scales: &[f32],
) -> Result<CachedAriesLinear> {
    let mut patched = tmpl.clone();
    let bundle = patched
        .bundles
        .first_mut()
        .ok_or_else(|| EmitError::Other("empty template MXQ bundle".into()))?;
    for blob in &mut bundle.blobs {
        match blob.kind {
            BlobKind::Weights => {
                let addr = blob
                    .locs
                    .first()
                    .map(|l| l.npu_addr)
                    .unwrap_or(ARIES_DRAM_BASE_ADDR);
                let bank = addr
                    .checked_sub(ARIES_DRAM_BASE_ADDR)
                    .map(|r| (r / BANK_STRIDE) as usize)
                    .unwrap_or(0);
                if let Some(Some(slice)) = weg_by_bank.get(bank) {
                    blob.data = slice.to_vec();
                }
            }
            BlobKind::Params => {
                blob.data = prm_slice.to_vec();
            }
            _ => {}
        }
    }
    if let Some(out_t) = bundle.outputs.first_mut() {
        out_t.scales = out_scales.to_vec();
    }
    CachedAriesLinear::from_mxq(&patched).map_err(EmitError::Other)
}

fn load_hc_from_pack(
    reader: &MxqPackReader<'_>,
    prefix: &str,
    hc_count: usize,
    h: usize,
    lowrank: usize,
    with_inject: bool,
) -> Result<HcWeights> {
    let hc_h = hc_count * h;
    let norm_gamma = decode_host_tensor_f32(reader, &format!("{prefix}_norm"))?;
    let w_down = decode_host_q8_or_f32_matrix(reader, &format!("{prefix}_w_down"), lowrank, hc_h)?;
    let w_up = decode_host_q8_or_f32_matrix(reader, &format!("{prefix}_w_up"), hc_h, lowrank)?;
    let block_inject = if with_inject {
        Some(decode_host_tensor_f32(reader, &format!("{prefix}_block_inject"))?)
    } else {
        None
    };
    Ok(HcWeights {
        norm_gamma,
        w_down,
        w_up,
        block_inject,
    })
}

fn gather_ple_int2_rows_from_bytes(
    sidecar: &[u8],
    row_ids: &[usize],
    row_dim: usize,
) -> Result<Vec<f32>> {
    let row_bytes = ple_int2_row_bytes(row_dim);
    let data = if sidecar.len() >= PLE_INT2_SIDECAR_HEADER_BYTES
        && sidecar[..8] == PLE_INT2_SIDECAR_MAGIC
    {
        &sidecar[PLE_INT2_SIDECAR_HEADER_BYTES..]
    } else {
        sidecar
    };
    let mut out = vec![0.0f32; row_ids.len() * row_dim];
    for (i, &rid) in row_ids.iter().enumerate() {
        let off = rid * row_bytes;
        if off + row_bytes > data.len() {
            return Err(EmitError::Other(format!(
                "PLE INT2 row_id {rid} exceeds sidecar length {}",
                data.len()
            )));
        }
        dequant_ple_int2_b32_sym_row(
            &data[off..off + row_bytes],
            row_dim,
            &mut out[i * row_dim..(i + 1) * row_dim],
        )?;
    }
    Ok(out)
}

/// Evaluate a compiled `Qwen4MoE` `.mxqpack` against its exact FP32 reference across one or more
/// causal token chunks. If the PLE table was externalized, pass `ple_file = Some(path)`.
pub fn eval_qwen4_moe_mxqpack_chunks<S: Qwen4MoEWeightSource>(
    src: &S,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
    ple_file: Option<&Path>,
) -> Result<LlmEvalReport> {
    let reader = MxqPackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    MxqPackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;
    let cfg = src.config();
    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("mxqpack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    let h = cfg.hidden_size;
    let hc = cfg.hc_count;
    let lr = cfg.hc_lowrank;
    let hc_h = hc * h;
    let eps = cfg.rms_norm_eps;
    let gdn_conv = cfg.gdn_conv_dim();
    let gdn_val = cfg.gdn_val_dim();
    let hv = cfg.linear_num_value_heads;
    let q_out = cfg.q_proj_out_dim();
    let kv_dim = cfg.kv_dim();
    let rot_dim = cfg.rotary_dim();
    let mi = cfg.moe_intermediate_size;
    let hadamard_blk = decode_optional_host_tensor_f32(&reader, "hadamard_max_block")?
        .and_then(|v| v.first().copied())
        .map(|v| v.round() as usize)
        .unwrap_or(0);

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();

    // Pass 1: exact FP32 reference logits (always retained for all tokens).
    let (fp32_logits_all, _) =
        forward_and_calibrate_qwen4_moe_fp32(src, chunks, Some(n_layers), false, 0, true)?;

    // Pass 2: Packed .mxqpack ARIES hardware-sim forward pass.
    let emb_meta = reader
        .manifest
        .find_entry("embed_tokens")
        .ok_or_else(|| EmitError::Other("pack missing embed_tokens".into()))?;
    let emb_raw = reader
        .read_entry("embed_tokens")
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let emb_scales = decode_optional_host_tensor_f32(&reader, "embed_tokens_scales")?;
    let mut hypers: Vec<Vec<f32>> = Vec::with_capacity(total_tok);
    for ch in chunks {
        for &tid in *ch {
            let row: Vec<f32> = match emb_meta.dtype {
                Some(HostTensorDtype::Q8) => {
                    let sc = emb_scales
                        .as_deref()
                        .and_then(|s| s.get(tid).copied())
                        .unwrap_or(1.0);
                    emb_raw[tid * h..(tid + 1) * h]
                        .iter()
                        .map(|&b| f32::from(b as i8) * sc)
                        .collect()
                }
                _ => decode_raw_host_f32(&emb_raw, emb_meta.dtype)[tid * h..(tid + 1) * h].to_vec(),
            };
            let mut hyp = Vec::with_capacity(hc_h);
            for _ in 0..hc {
                hyp.extend_from_slice(&row);
            }
            hypers.push(hyp);
        }
    }

    let load_proj_shards = |base: &str| -> Result<Vec<SimShard>> {
        let parse_one = |name: &str| -> Result<SimShard> {
            let raw = reader
                .read_entry(name)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            let mxq = MxqFile::parse(&raw)
                .map_err(|e| EmitError::Other(format!("parsing {name}: {e}")))?;
            Ok(match CachedAriesLinear::from_mxq(&mxq) {
                Ok(c) => SimShard::Fast(c),
                Err(_) => SimShard::Fallback(mxq),
            })
        };
        let single = format!("{base}.mxq");
        if reader.manifest.entries.iter().any(|e| e.name == single) {
            return Ok(vec![parse_one(&single)?]);
        }
        let mut out = Vec::new();
        for si_idx in 0..64 {
            let name = format!("{base}_s{si_idx}.mxq");
            if !reader.manifest.entries.iter().any(|e| e.name == name) {
                break;
            }
            out.push(parse_one(&name)?);
        }
        if out.is_empty() {
            return Err(EmitError::Other(format!("projection '{base}' missing")));
        }
        Ok(out)
    };

    for l in 0..n_layers {
        // Optional Host PLE layer.
        let ple_meta_name = format!("layer_{l:02}_ple_meta.json");
        if reader.manifest.find_entry(&ple_meta_name).is_some() {
            let meta_raw = reader
                .read_entry(&ple_meta_name)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            let pmeta: Qwen4PleMeta = serde_json::from_slice(&meta_raw)
                .map_err(|e| EmitError::Other(format!("parsing {ple_meta_name}: {e}")))?;
            let ple_prefix = format!("layer_{l:02}_ple");
            let ple = PleLayerWeights {
                key_proj: decode_host_q8_or_f32_matrix(
                    &reader,
                    &format!("{ple_prefix}_key_proj"),
                    hc_h,
                    pmeta.ple_embed_dim,
                )?,
                value_proj: decode_host_q8_or_f32_matrix(
                    &reader,
                    &format!("{ple_prefix}_value_proj"),
                    h,
                    pmeta.ple_embed_dim,
                )?,
                gamma_key: decode_host_tensor_f32(&reader, &format!("{ple_prefix}_norm_key"))?,
                gamma_query: decode_host_tensor_f32(&reader, &format!("{ple_prefix}_norm_query"))?,
                gamma_conv: decode_host_tensor_f32(&reader, &format!("{ple_prefix}_norm_conv"))?,
                conv1d_w: decode_host_tensor_f32(&reader, &format!("{ple_prefix}_conv1d"))?,
                layer_multipliers: pmeta.layer_multipliers,
                ngram_heads_vocab_sizes: pmeta.ngram_heads_vocab_sizes,
                ngram_heads_offsets: pmeta.ngram_heads_offsets,
            };
            let table_bytes: Vec<u8> = if let Some(path) = ple_file {
                std::fs::read(path)
                    .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?
            } else {
                reader
                    .read_entry(&format!("{ple_prefix}_ngram_int2"))
                    .map_err(|e| EmitError::Other(e.to_string()))?
            };
            let state_len = (pmeta.conv_kernel_size - 1) * pmeta.conv_dilation;
            let mut cursor = 0usize;
            for ch in chunks {
                let (row_ids_seq, _) = qwen4_ngram_row_ids(
                    ch,
                    &ple.layer_multipliers,
                    &ple.ngram_heads_vocab_sizes,
                    &ple.ngram_heads_offsets,
                    cfg.eos_token_id(),
                    pmeta.ngram_size,
                    pmeta.heads_per_ngram,
                    None,
                );
                let mut conv_ring = vec![vec![0.0f32; hc_h]; state_len];
                for (pos, rids) in row_ids_seq.iter().enumerate() {
                    let emb_row = gather_ple_int2_rows_from_bytes(&table_bytes, rids, pmeta.row_dim)?;
                    ple_step_inplace(
                        &mut hypers[cursor + pos],
                        &emb_row,
                        &ple,
                        &mut conv_ring,
                        hc,
                        h,
                        pmeta.ple_embed_dim,
                        pmeta.conv_kernel_size,
                        pmeta.conv_dilation,
                        eps,
                    );
                }
                cursor += ch.len();
            }
        }

        // Attention/GDN HC route.
        let attn_hc = load_hc_from_pack(&reader, &format!("layer_{l:02}_attn_hc"), hc, h, lr, true)?;
        let mut attn_raw = Vec::with_capacity(total_tok);
        let mut attn_injs = Vec::with_capacity(total_tok);
        for hyp in &hypers {
            let (m, inj) = attn_hc.route_one(hyp, hc, h, lr, eps);
            attn_raw.push(m);
            attn_injs.push(inj.expect("attn_hc inject"));
        }
        let mut attn_rot = attn_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut attn_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let attn_outs = if cfg.is_linear_attn_layer(l) {
            let (qkvs, zs) = if let Ok(in_s) = load_proj_shards(&format!("layer_{l:02}_gdn_in_proj"))
            {
                let ins = run_shards_batch(&in_s, &attn_rot)?;
                let mut qkvs = Vec::with_capacity(total_tok);
                let mut zs = Vec::with_capacity(total_tok);
                for row in ins {
                    qkvs.push(row[..gdn_conv].to_vec());
                    zs.push(row[gdn_conv..gdn_conv + gdn_val].to_vec());
                }
                (qkvs, zs)
            } else {
                (
                    run_shards_batch(
                        &load_proj_shards(&format!("layer_{l:02}_gdn_qkv_proj"))?,
                        &attn_rot,
                    )?,
                    run_shards_batch(
                        &load_proj_shards(&format!("layer_{l:02}_gdn_z_proj"))?,
                        &attn_rot,
                    )?,
                )
            };
            let w_a = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_gdn_in_proj_a"))?;
            let w_b = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_gdn_in_proj_b"))?;
            let conv_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_gdn_conv1d"))?;
            let a_log = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_gdn_a_log"))?;
            let dt_bias = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_gdn_dt_bias"))?;
            let gdn_norm = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_gdn_norm"))?;
            let a_vals = matmul_batch_f32(&w_a, hv, h, &attn_raw);
            let b_vals = matmul_batch_f32(&w_b, hv, h, &attn_raw);

            let mut core_all = Vec::with_capacity(total_tok);
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let mut core = qwen4_gdn_chunk_f32(
                    &qkvs[cursor..cursor + clen],
                    &zs[cursor..cursor + clen],
                    &a_vals[cursor..cursor + clen],
                    &b_vals[cursor..cursor + clen],
                    &conv_w,
                    &a_log,
                    &dt_bias,
                    &gdn_norm,
                    cfg.linear_num_key_heads,
                    hv,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                    cfg.linear_conv_kernel_dim,
                    eps,
                    cfg.uses_sigmoid_gdn_gate(),
                );
                if hadamard_blk > 1 {
                    for v in &mut core {
                        fwht_blocks_inplace(v, hadamard_blk);
                    }
                }
                core_all.extend(core);
                cursor += clen;
            }
            run_shards_batch(
                &load_proj_shards(&format!("layer_{l:02}_gdn_out_proj"))?,
                &core_all,
            )?
        } else {
            let (q_raws, k_raws, v_raws) =
                if let Ok(qkv_s) = load_proj_shards(&format!("layer_{l:02}_qkv_proj")) {
                    let qkvs = run_shards_batch(&qkv_s, &attn_rot)?;
                    let mut qs = Vec::with_capacity(total_tok);
                    let mut ks = Vec::with_capacity(total_tok);
                    let mut vs = Vec::with_capacity(total_tok);
                    for row in qkvs {
                        qs.push(row[..q_out].to_vec());
                        ks.push(row[q_out..q_out + kv_dim].to_vec());
                        vs.push(row[q_out + kv_dim..q_out + 2 * kv_dim].to_vec());
                    }
                    (qs, ks, vs)
                } else {
                    (
                        run_shards_batch(
                            &load_proj_shards(&format!("layer_{l:02}_q_proj"))?,
                            &attn_rot,
                        )?,
                        run_shards_batch(
                            &load_proj_shards(&format!("layer_{l:02}_k_proj"))?,
                            &attn_rot,
                        )?,
                        run_shards_batch(
                            &load_proj_shards(&format!("layer_{l:02}_v_proj"))?,
                            &attn_rot,
                        )?,
                    )
                };
            let q_norm = decode_optional_host_tensor_f32(&reader, &format!("layer_{l:02}_q_norm"))?;
            let k_norm = decode_optional_host_tensor_f32(&reader, &format!("layer_{l:02}_k_norm"))?;
            let mut attns = Vec::with_capacity(total_tok);
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let mut kc = Vec::with_capacity(clen);
                let mut vc = Vec::with_capacity(clen);
                for pos in 0..clen {
                    let idx = cursor + pos;
                    let (mut q, q_gate) = if cfg.attn_output_gate {
                        let (q_s, g_s) =
                            split_q_gate_f32(&q_raws[idx], cfg.num_attention_heads, cfg.head_dim);
                        (q_s, Some(g_s))
                    } else {
                        (q_raws[idx].clone(), None)
                    };
                    let mut k = k_raws[idx].clone();
                    if let Some(ref qn) = q_norm {
                        rms_norm_heads_inplace(&mut q, qn, eps);
                    }
                    if let Some(ref kn) = k_norm {
                        rms_norm_heads_inplace(&mut k, kn, eps);
                    }
                    partial_rope_inplace(&mut q, cfg.head_dim, rot_dim, pos, cfg.rope_theta);
                    partial_rope_inplace(&mut k, cfg.head_dim, rot_dim, pos, cfg.rope_theta);
                    kc.push(k);
                    vc.push(v_raws[idx].clone());
                    let mut attn = causal_gqa_step_f32(
                        &q,
                        &kc,
                        &vc,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                    if let Some(ref g) = q_gate {
                        for (a, &gv) in attn.iter_mut().zip(g.iter()) {
                            *a *= sigmoid_f32(gv);
                        }
                    }
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut attn, hadamard_blk);
                    }
                    attns.push(attn);
                }
                cursor += clen;
            }
            run_shards_batch(&load_proj_shards(&format!("layer_{l:02}_o_proj"))?, &attns)?
        };

        for ((hyp, out), inj) in hypers
            .iter_mut()
            .zip(attn_outs.iter())
            .zip(attn_injs.iter())
        {
            HcWeights::inject_one(hyp, out, inj, hc, h);
        }

        // MLP HC route + MoE + gated shared expert.
        let mlp_hc = load_hc_from_pack(&reader, &format!("layer_{l:02}_mlp_hc"), hc, h, lr, true)?;
        let mut mlp_raw = Vec::with_capacity(total_tok);
        let mut mlp_injs = Vec::with_capacity(total_tok);
        for hyp in &hypers {
            let (m, inj) = mlp_hc.route_one(hyp, hc, h, lr, eps);
            mlp_raw.push(m);
            mlp_injs.push(inj.expect("mlp_hc inject"));
        }
        let mut mlp_rot = mlp_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut mlp_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        let meta_raw = reader
            .read_entry(&format!("layer_{l:02}_moe_meta.json"))
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
            .map_err(|e| EmitError::Other(format!("parsing moe meta: {e}")))?;
        let router_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_moe_router_w"))?;
        let mut moe_outs = vec![vec![0.0f32; h]; total_tok];

        if meta.shared_intermediate_size > 0 {
            let si_eff = meta.shared_intermediate_size;
            let sacts: Vec<Vec<f32>> =
                if let Ok(sgu_s) = load_proj_shards(&format!("layer_{l:02}_shared_gate_up_proj")) {
                    let sgus = run_shards_batch(&sgu_s, &mlp_rot)?;
                    sgus.iter()
                        .map(|r| {
                            let mut sw = swiglu_vec(&r[..si_eff], &r[si_eff..2 * si_eff]);
                            if hadamard_blk > 1 {
                                fwht_blocks_inplace(&mut sw, hadamard_blk);
                            }
                            sw
                        })
                        .collect()
                } else {
                    let sgs = run_shards_batch(
                        &load_proj_shards(&format!("layer_{l:02}_shared_gate_proj"))?,
                        &mlp_rot,
                    )?;
                    let sus = run_shards_batch(
                        &load_proj_shards(&format!("layer_{l:02}_shared_up_proj"))?,
                        &mlp_rot,
                    )?;
                    sgs.iter()
                        .zip(sus.iter())
                        .map(|(g, u)| {
                            let mut sw = swiglu_vec(g, u);
                            if hadamard_blk > 1 {
                                fwht_blocks_inplace(&mut sw, hadamard_blk);
                            }
                            sw
                        })
                        .collect()
                };
            let sds = run_shards_batch(
                &load_proj_shards(&format!("layer_{l:02}_shared_down_proj"))?,
                &sacts,
            )?;
            let sg_gate = decode_optional_host_tensor_f32(
                &reader,
                &format!("layer_{l:02}_shared_expert_gate"),
            )?;
            for ((mo, sd), x) in moe_outs.iter_mut().zip(sds.iter()).zip(mlp_raw.iter()) {
                let g_scale = match sg_gate.as_deref() {
                    Some(w) => {
                        let dot: f32 = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
                        sigmoid_f32(dot)
                    }
                    None => 1.0,
                };
                for (a, &b) in mo.iter_mut().zip(sd.iter()) {
                    *a += b * g_scale;
                }
            }
        }

        let load_bank_experts = |bank: &MoeBankMeta| -> Result<Vec<CachedAriesLinear>> {
            let mut experts: Vec<Option<CachedAriesLinear>> =
                (0..meta.num_experts).map(|_| None).collect();
            for g in &bank.groups {
                let tmpl_raw = reader
                    .read_entry(&g.template_mxq)
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                let tmpl = MxqFile::parse(&tmpl_raw)
                    .map_err(|e| EmitError::Other(format!("parsing {}: {e}", g.template_mxq)))?;
                let mut bank_bufs: [Option<Vec<u8>>; MAX_DDR_BANKS] = [None, None, None, None];
                for (buf_slot, ename_opt) in bank_bufs.iter_mut().zip(g.weg_entries.iter()) {
                    if let Some(ename) = ename_opt {
                        *buf_slot = Some(
                            reader
                                .read_entry(ename)
                                .map_err(|e| EmitError::Other(e.to_string()))?,
                        );
                    }
                }
                let prm_all = reader
                    .read_entry(&g.prm_entry)
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                let scales_all = decode_host_tensor_f32(&reader, &g.out_scales_entry)?;
                for (slot, &eid) in g.expert_ids.iter().enumerate() {
                    let mut slices: [Option<&[u8]>; MAX_DDR_BANKS] = [None; MAX_DDR_BANKS];
                    for ((dst, &per), buf_opt) in slices
                        .iter_mut()
                        .zip(g.weg_per_expert_bytes.iter())
                        .zip(bank_bufs.iter())
                    {
                        if per > 0
                            && let Some(buf) = buf_opt
                        {
                            *dst = Some(&buf[slot * per..(slot + 1) * per]);
                        }
                    }
                    let prm_s = &prm_all
                        [slot * g.prm_per_expert_bytes..(slot + 1) * g.prm_per_expert_bytes];
                    let sc_s = &scales_all
                        [slot * g.out_scales_per_expert..(slot + 1) * g.out_scales_per_expert];
                    experts[eid] = Some(build_expert_sim_linear(&tmpl, &slices, prm_s, sc_s)?);
                }
            }
            experts
                .into_iter()
                .enumerate()
                .map(|(eid, e)| {
                    e.ok_or_else(|| EmitError::Other(format!("missing expert {eid}")))
                })
                .collect()
        };

        let up_experts = load_bank_experts(&meta.up_bank)?;
        let dn_experts = load_bank_experts(&meta.down_bank)?;
        for t in 0..total_tok {
            let routed = route_softmax_topk_f32(
                &mlp_raw[t],
                &router_w,
                meta.num_experts,
                meta.top_k,
                meta.norm_topk_prob,
            );
            for (eid, wt) in routed {
                let gu = up_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&mlp_rot[t]))
                    .remove(0);
                let mut act = swiglu_vec(&gu[..mi], &gu[mi..2 * mi]);
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut act, hadamard_blk);
                }
                let d = dn_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&act))
                    .remove(0);
                for (a, &b) in moe_outs[t].iter_mut().zip(d.iter()) {
                    *a += b * wt;
                }
            }
        }

        for ((hyp, out), inj) in hypers
            .iter_mut()
            .zip(moe_outs.iter())
            .zip(mlp_injs.iter())
        {
            HcWeights::inject_one(hyp, out, inj, hc, h);
        }
    }

    // Final hyper_connection_mixer -> lm_head.
    let final_hc = load_hc_from_pack(&reader, "final_hc_mixer", hc, h, lr, false)?;
    let mut sim_xns: Vec<Vec<f32>> = hypers
        .iter()
        .map(|hyp| final_hc.route_one(hyp, hc, h, lr, eps).0)
        .collect();
    if hadamard_blk > 1 {
        for x in &mut sim_xns {
            fwht_blocks_inplace(x, hadamard_blk);
        }
    }
    let sim_logits_all = run_shards_batch(&load_proj_shards("lm_head")?, &sim_xns)?;

    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = f64::INFINITY;
    let mut top1_matches = 0usize;
    let mut sq_err = 0.0f64;
    let mut elem_cnt = 0usize;
    let mut fp32_nll_sum = 0.0f64;
    let mut sim_nll_sum = 0.0f64;
    let mut nll_positions = 0usize;

    let mut cursor = 0usize;
    for ch in chunks {
        for p_idx in 0..ch.len() {
            let ref_l = &fp32_logits_all[cursor + p_idx];
            let sim_l = &sim_logits_all[cursor + p_idx];
            let cos = cosine_f32(ref_l, sim_l);
            let kl = kl_divergence_logits(ref_l, sim_l);
            cos_sum += cos;
            cos_min = cos_min.min(cos);
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if argmax_f32(ref_l) == argmax_f32(sim_l) {
                top1_matches += 1;
            }
            for (&a, &b) in ref_l.iter().zip(sim_l.iter()) {
                let d = f64::from(a - b);
                sq_err += d * d;
                elem_cnt += 1;
            }
            if p_idx + 1 < ch.len() {
                let target = ch[p_idx + 1];
                fp32_nll_sum += nll_for_target(ref_l, target);
                sim_nll_sum += nll_for_target(sim_l, target);
                nll_positions += 1;
            }
        }
        cursor += ch.len();
    }

    let denom = total_tok.max(1) as f64;
    let fp32_ppl = if nll_positions > 0 {
        (fp32_nll_sum / nll_positions as f64).p_exp()
    } else {
        0.0
    };
    let quant_ppl = if nll_positions > 0 {
        (sim_nll_sum / nll_positions as f64).p_exp()
    } else {
        0.0
    };
    let ppl_delta_pct = if fp32_ppl > 0.0 {
        ((quant_ppl - fp32_ppl) / fp32_ppl) * 100.0
    } else {
        0.0
    };
    Ok(LlmEvalReport {
        chunks_checked: chunks.len(),
        tokens_checked: total_tok,
        nll_positions,
        mean_kl_div: kl_sum / denom,
        max_kl_div: kl_max,
        fp32_ppl,
        quant_ppl,
        ppl_delta_pct,
        top1_matches,
        top1_pct: 100.0 * (top1_matches as f64) / denom,
        mean_logit_cosine: cos_sum / denom,
        min_logit_cosine: if total_tok > 0 { cos_min } else { 0.0 },
        rmse: (sq_err / elem_cnt.max(1) as f64).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_target::AriesGemmIsaKnobs;

    #[test]
    fn parses_real_qwen4_35b_a3b_config_fields() {
        // Exact structure and fields from `3_qwen4_35b_config.json`.
        let raw = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "attention_bias": false,
                "bos_token_id": 248044,
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_act": "silu",
                "hidden_size": 2048,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text",
                "moe_intermediate_size": 512,
                "ngram_size": 3,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128,
                "tie_word_embeddings": false,
                "vocab_size": 248320
            }
        }"#;
        let cfg = Qwen4MoEConfig::from_hf_config_str(raw, "Qwen/Qwen4-35B-A3B").unwrap();
        assert_eq!(cfg.tensor_prefix, "model.language_model");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.linear_num_key_heads, 16);
        assert_eq!(cfg.linear_num_value_heads, 32);
        assert_eq!(cfg.linear_key_head_dim, 128);
        assert_eq!(cfg.linear_value_head_dim, 128);
        assert_eq!(cfg.gdn_key_dim(), 2048);
        assert_eq!(cfg.gdn_val_dim(), 4096);
        assert_eq!(cfg.gdn_conv_dim(), 8192);
        assert_eq!(cfg.gdn_in_proj_dim(), 12_288);
        assert!(cfg.uses_sigmoid_gdn_gate());
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.q_dim(), 4096);
        assert_eq!(cfg.q_proj_out_dim(), 8192);
        assert_eq!(cfg.kv_dim(), 512);
        assert_eq!(cfg.rotary_dim(), 64);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.shared_expert_intermediate_size, 512);
        assert_eq!(cfg.ple_layer_ids, vec![2]);
        assert!(!cfg.is_ple_layer(0));
        assert!(cfg.is_ple_layer(1));
        assert!(!cfg.is_ple_layer(2));
        assert_eq!(cfg.ple_num_heads(), 16);
        assert_eq!(cfg.ple_row_dim(), 128);
        assert_eq!(ple_int2_row_bytes(cfg.ple_row_dim()), 40);
        assert_eq!(cfg.eos_token_ids, vec![248_044]);
        let n_lin = (0..40).filter(|&l| cfg.is_linear_attn_layer(l)).count();
        let n_full = (0..40).filter(|&l| !cfg.is_linear_attn_layer(l)).count();
        assert_eq!((n_lin, n_full), (30, 10));
        assert!(!cfg.is_linear_attn_layer(3));
        assert!(!cfg.is_linear_attn_layer(39));
    }

    #[test]
    fn qwen4_ngram_hash_and_int2_ple_roundtrip() {
        // 1. Verify 64-bit integer hash: batch vs step-by-step decode, including negative
        //    signed-i64 products/XORs (requiring rem_euclid) and an EOS reset mid-sequence.
        let eos = 248_044usize;
        let mults: [i64; 3] = [
            -7_046_029_254_386_353_131,
            2_862_933_555_777_941_757,
            3_037_000_493,
        ];
        let vsizes: [i64; 16] = [
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_291, 10_000_303,
        ];
        let mut offs = [0i64; 16];
        let mut acc = 0i64;
        for i in 0..16 {
            offs[i] = acc;
            acc += vsizes[i];
        }

        let seq = [15usize, 42, 999, eos, 7, 12345, 7];
        let (batch_ids, batch_ctx) =
            qwen4_ngram_row_ids(&seq, &mults, &vsizes, &offs, eos, 3, 8, None);
        assert_eq!(batch_ids.len(), seq.len());
        assert_eq!(batch_ctx, vec![12345, 7]);

        let mut step_ctx: Option<Vec<i64>> = None;
        for (pos, &tok) in seq.iter().enumerate() {
            let (one, next) = qwen4_ngram_row_ids(
                &[tok],
                &mults,
                &vsizes,
                &offs,
                eos,
                3,
                8,
                step_ctx.as_deref(),
            );
            assert_eq!(one[0], batch_ids[pos], "mismatch at pos {pos}");
            for (h_idx, &rid) in one[0].iter().enumerate() {
                assert!(
                    (rid as i64) >= offs[h_idx] && (rid as i64) < offs[h_idx] + vsizes[h_idx],
                    "row_id out of head {h_idx} range"
                );
            }
            step_ctx = Some(next);
        }
        assert_eq!(step_ctx.unwrap(), batch_ctx);
        // Position 4 (token `7` right after `eos`) must match a fresh sequence starting at `[7]`.
        let (fresh_7, _) = qwen4_ngram_row_ids(&[7], &mults, &vsizes, &offs, eos, 3, 8, None);
        assert_eq!(batch_ids[4], fresh_7[0]);

        // 2. Verify block-32 symmetric INT2 packing (40 B/row for dim = 128) and dequant parity.
        let row_dim = 128usize;
        let num_rows = 8usize;
        assert_eq!(ple_int2_row_bytes(row_dim), 40);
        let mut orig = vec![0.0f32; num_rows * row_dim];
        for (i, v) in orig.iter_mut().enumerate() {
            // Exact 4-level values {-1.5, -0.5, +0.5, +1.5} * 0.25 on row 0; smooth values on rows 1..8.
            let r = i / row_dim;
            let c = i % row_dim;
            *v = if r == 0 {
                let lvl = match c % 4 {
                    0 => -1.5,
                    1 => -0.5,
                    2 => 0.5,
                    _ => 1.5,
                };
                lvl * 0.25
            } else {
                (((i * 37 + 11) % 97) as f32 - 48.0) * 0.015
            };
        }
        let packed = pack_ple_int2_b32_sym(&orig, num_rows, row_dim).unwrap();
        assert_eq!(packed.len(), num_rows * 40);
        let sidecar = encode_ple_int2_sidecar_bytes(num_rows as u64, row_dim, &packed);
        assert_eq!(sidecar.len(), PLE_INT2_SIDECAR_HEADER_BYTES + num_rows * 40);

        let gathered =
            gather_ple_int2_rows_from_bytes(&sidecar, &(0..num_rows).collect::<Vec<_>>(), row_dim)
                .unwrap();
        // Exact 4-level row 0 must roundtrip almost losslessly (BF16 scale exact for 0.25).
        let max_err_row0 = orig[..row_dim]
            .iter()
            .zip(gathered[..row_dim].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_row0 < 1e-4, "row 0 max_err={max_err_row0}");
        // Smooth rows must have high cosine similarity (> 0.93 for 2-bit Lloyd-Max symmetric).
        let cos = cosine_f32(&orig, &gathered);
        assert!(cos > 0.93, "INT2-b32 PLE cosine too low: {cos:.5}");
    }

    #[test]
    fn qwen4_moe_calibrate_compile_heterogeneous_w4_w2_and_eval_matches_fp32() {
        let cfg = Qwen4MoEConfig::synthetic_tiny();
        let model = SyntheticQwen4MoEModel::generate(cfg.clone(), 0x0435_A3B0);
        let tokens = [3usize, 11, 29, 47, 71, 103];
        let (_ref_logits, calib) =
            calibrate_qwen4_moe_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        // Heterogeneous MoE recipe mirroring Qwen4-35B-A3B on 16 GiB MLA100:
        // - W8 on GDN, FullAttn, Shared expert, and lm_head
        // - Heterogeneous W4 (hot experts 0..4) + W2 (cold experts 4..8) in `moe_gate_up_proj`,
        //   and W4 on all `moe_down_proj` experts!
        let mut expert_bits = Qwen4MoEExpertBitsMap::new();
        for l in 0..cfg.num_hidden_layers {
            let gu_bits = vec![4, 4, 4, 4, 2, 2, 2, 2];
            let dn_bits = vec![4; cfg.num_experts];
            expert_bits.insert(l, (gu_bits, dn_bits));
        }

        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            mxq_version: 8,
            hadamard_max_block: 64,
            knobs: AriesGemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, summary) = compile_qwen4_moe_to_mxqpack_with_expert_bits(
            &model,
            &opts,
            Some(&calib),
            Some(&expert_bits),
            None,
        )
        .unwrap();
        assert_eq!(summary.layers_compiled, 4);

        let reader = MxqPackReader::parse(&pack).unwrap();
        MxqPackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Qwen4MoE);
        assert_eq!(arch.num_experts, Some(8));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        // Verify mHC + PLE (layer 1) + GDN (L0..L2) + FullAttn (L3) + gated shared +
        // heterogeneous W4/W2 MoE groups (g0=W4, g1=W2) + final_hc_mixer entries exist.
        for req in [
            "layer_00_attn_hc_norm",
            "layer_00_attn_hc_w_down",
            "layer_00_attn_hc_w_up",
            "layer_00_attn_hc_block_inject",
            "layer_00_gdn_in_proj.mxq",
            "layer_00_gdn_out_proj.mxq",
            "layer_00_gdn_norm",
            "layer_01_ple_meta.json",
            "layer_01_ple_ngram_int2",
            "layer_01_ple_key_proj",
            "layer_01_ple_value_proj",
            "layer_01_ple_conv1d",
            "layer_03_qkv_proj.mxq",
            "layer_03_q_norm",
            "layer_03_k_norm",
            "layer_03_o_proj.mxq",
            "layer_00_shared_expert_gate",
            "layer_00_shared_gate_up_proj.mxq",
            "layer_00_shared_down_proj.mxq",
            "layer_00_moe_meta.json",
            "layer_00_moe_router_w",
            "layer_00_moe_gate_up_g0_tmpl.mxq",
            "layer_00_moe_gate_up_g1_tmpl.mxq",
            "layer_00_moe_down_g0_tmpl.mxq",
            "final_hc_mixer_norm",
            "final_hc_mixer_w_down",
            "final_hc_mixer_w_up",
            "lm_head.mxq",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected Qwen4-MoE pack entry '{req}'"
            );
        }

        // Verify heterogeneous W4 (experts 0..4) + W2 (experts 4..8) groups in `layer_00_moe_meta.json`.
        let meta_raw = reader.read_entry("layer_00_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "softmax_top_k");
        assert!(meta.norm_topk_prob);
        assert_eq!(meta.up_bank.groups.len(), 2);
        assert_eq!(meta.up_bank.groups[0].bits, 4);
        assert_eq!(meta.up_bank.groups[0].expert_ids, vec![0, 1, 2, 3]);
        assert_eq!(meta.up_bank.groups[1].bits, 2);
        assert_eq!(meta.up_bank.groups[1].expert_ids, vec![4, 5, 6, 7]);
        assert_eq!(meta.down_bank.groups.len(), 1);
        assert_eq!(meta.down_bank.groups[0].bits, 4);

        let eval = eval_qwen4_moe_mxqpack_chunks(&model, &pack, &[&tokens], None).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.95,
            "Qwen4-MoE heterogeneous W4/W2 eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.20,
            "Qwen4-MoE heterogeneous W4/W2 eval KL too high: {:.6}",
            eval.mean_kl_div
        );
        assert!(
            eval.top1_matches >= tokens.len() / 2,
            "Qwen4-MoE top1_matches {}/{} too low",
            eval.top1_matches,
            eval.tokens_checked
        );
    }
}
