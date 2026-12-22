// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `Inkling-2-Mini` (`model_type: "inkling2_loop"` / `"inkling2_loop_text"`) compiler
//! (`mxcc compile-llm`) emitting native ARIES MLA100 `.mxq` subgraphs and 4-bank DDR dynamic
//! MoE expert slabs into a `.mxqpack` (`MXQP` v2) bundle with `ArchFamily::Inkling2Loop`.
//!
//! Architecture summary (`Inkling-2-Mini`):
//! - 24 physical layers (`H = 2304`, `n_heads = 24`, `n_kv = 8`, `head_dim = 128`,
//!   `vocab_size = 201024`, `unpadded_vocab_size = 200058`, `final_logit_softcapping = 30.0`),
//!   compiled ONCE into NPU DDR and executed across 48 logical layer applications via middle-loop
//!   unrolling (`0..6`, `6..18` x 3 passes with low-rank `gate_rank = 64` cross-pass messages,
//!   `18..24`), each application maintaining its own KV cache and short-conv states.
//! - Hybrid sliding/global attention (`local_layer_ids = [i for i in 0..24 if i % 6 != 5]`,
//!   global layers `5, 11, 17, 23`) with L2-clipped Q/K/rel, parameter-free RMS-normed V,
//!   relative-position bias table (`d_rel = 16`, `rel_extent = 1024`), per-head attention sink,
//!   global log scaling (`n_floor = 8192`, `alpha = 0.1`), output sigmoid gate, static 4-tap
//!   `Conv4` on sliding K/V + post-attn + post-MLP, and dynamic `DynConv4` on global K/V.
//! - Block Attention Residuals (`n_layers_per_attn_res_block = 6`, divisor `sqrt(H)`).
//! - Softcapped SwiGLU MoE (`128` routed experts, `top_k = 8`, `I = 1152`, `route_scale = 8.0`,
//!   `softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)`), stored in 4-bank DDR slabs
//!   consumed directly by `aries_ext::moe_dispatch::MoeLayerDispatch`.

use mxcc_quant::PortableMath;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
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
    fwht_blocks_inplace, fwht_vecs, index_safetensors_file, kl_divergence_logits, matrix_row_rms,
    matvec_f32, nll_for_target, o16_fallback_step, o16_out_step, partition_oc_shards, rms_norm_f32,
};
use crate::sim::{CachedAriesLinear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

const BANK_STRIDE: u64 = 0x1_0000_0000;
const MAX_DDR_BANKS: usize = 4;
const CTRL_NAMES: [&str; 4] = ["attn", "k", "v", "mlp"];
const FP4_E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

type ExpertWegPrm = ([Option<Vec<u8>>; MAX_DDR_BANKS], Vec<u8>);
type ExpertWeightsF32 = (Vec<f32>, Vec<f32>, Vec<f32>);
type CtrlTriplet = (Vec<f32>, Vec<f32>, Vec<f32>);
type CrossPassMsgs = Vec<Vec<[Vec<f32>; 4]>>;

// ============================================================================
// Exact FP32 & Compact FP16 / NVFP4 / MXFP8 Helpers
// ============================================================================

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

#[inline]
fn softcap_f32(x: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        (x / cap).p_tanh() * cap
    } else {
        x
    }
}

/// Exact `Inkling2Loop` MoE activation:
/// `softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)`.
/// Note that `sigmoid` is applied to the un-softcapped `gate` values.
fn softcap_swiglu_vec(gate: &[f32], up: &[f32], gate_cap: f32, up_cap: f32) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| softcap_f32(g, gate_cap) * sigmoid_f32(g) * softcap_f32(u, up_cap))
        .collect()
}

fn rms_no_gamma_f32(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (n as f64);
    let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    x.iter().map(|&v| v * inv).collect()
}

fn rms_heads_no_gamma_inplace(x: &mut [f32], head_dim: usize, eps: f32) {
    if head_dim == 0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let mean_sq: f64 = head
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (head_dim as f64);
        let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
        for v in head.iter_mut() {
            *v *= inv;
        }
    }
}

fn l2clip_heads_inplace(x: &mut [f32], head_dim: usize, threshold: f32) {
    if head_dim == 0 || threshold <= 0.0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let sq: f64 = head.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = sq.sqrt() as f32;
        let scale = (threshold / (norm + 1e-6)).min(1.0);
        if scale < 1.0 {
            for v in head.iter_mut() {
                *v *= scale;
            }
        }
    }
}

/// Convert `f32` to IEEE-754 binary16 bits (round-to-nearest-even, finite clamp to +/-65504).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff; // clamp to max finite f16 (65504.0)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let round_bit = mant & ((1u32 << shift) - 1);
        let mut sub = mant >> shift;
        if round_bit > half || (round_bit == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }
    let round_bit = frac & 0x1fff;
    let mut mant = frac >> 13;
    if round_bit > 0x1000 || (round_bit == 0x1000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 0x0400 {
            let bumped = new_exp + 1;
            if bumped >= 31 {
                return sign | 0x7bff;
            }
            return sign | ((bumped as u16) << 10);
        }
    }
    sign | ((new_exp as u16) << 10) | (mant as u16)
}

fn f32_slice_to_f16_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &v in xs {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

/// Decode IEEE FP8 E4M3FN byte (`S=1, E=4, M=3, bias=7`, `0x7f`/`0xff` = NaN -> 0.0).
#[inline]
fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return 0.0;
    }
    if exp == 0 {
        sign * (f32::from(mant) / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + f32::from(mant) / 8.0) * 2.0f32.powi(i32::from(exp) - 7)
    }
}

/// Decode E8M0 unsigned power-of-two scale (`2^(b - 127)`, `0xff` -> 0.0).
#[inline]
fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xff {
        0.0
    } else {
        f32::from_bits(u32::from(b) << 23)
    }
}

/// Decode one signed FP4 E2M1 nibble (`0..16`).
#[inline]
fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    let mag = FP4_E2M1_MAG[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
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

/// Static causal depthwise `Conv4` with residual (`+1` on newest tap) and `1 / sqrt(K + 1)`
/// folded in.
struct Conv4State {
    channels: usize,
    kernel_size: usize,
    w_folded: Vec<f32>, // [channels, kernel_size], oldest first
    state: Vec<Vec<f32>>, // [kernel_size - 1][channels], oldest first
}

impl Conv4State {
    fn new(raw_w: &[f32], channels: usize, kernel_size: usize, extra: f32) -> Self {
        let inv = ((kernel_size + 1) as f64).sqrt().recip() as f32;
        let mut w_folded = vec![0.0f32; channels * kernel_size];
        for c in 0..channels {
            for j in 0..kernel_size {
                let raw = raw_w[c * kernel_size + j];
                let res = if j + 1 == kernel_size { 1.0 } else { 0.0 };
                w_folded[c * kernel_size + j] = (raw + res) * inv * extra;
            }
        }
        Self {
            channels,
            kernel_size,
            w_folded,
            state: vec![vec![0.0f32; channels]; kernel_size.saturating_sub(1)],
        }
    }

    fn step(&mut self, x: &[f32]) -> Vec<f32> {
        let k = self.kernel_size;
        let mut out = vec![0.0f32; self.channels];
        for (c, out_c) in out.iter_mut().enumerate() {
            let base = c * k;
            let mut acc = 0.0f32;
            for (j, st) in self.state.iter().enumerate() {
                acc += st[c] * self.w_folded[base + j];
            }
            acc += x[c] * self.w_folded[base + k - 1];
            *out_c = acc;
        }
        if !self.state.is_empty() {
            self.state.rotate_left(1);
            if let Some(last) = self.state.last_mut() {
                last.copy_from_slice(x);
            }
        }
        out
    }
}

/// Global-layer dynamic K/V `DynConv4`: per-token taps `(static_w + W_p @ h)` shared across each
/// KV head in backward lag order (`lag 0` = current token, `lag 0 += 1`, all `/ 3.0`).
struct DynConv4State {
    channels: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kernel_size: usize,
    static_w: Vec<f32>,    // [kernel_size, channels] (lag 0..kernel_size)
    weight_proj: Vec<f32>, // [n_kv_heads * kernel_size, H]
    state: Vec<Vec<f32>>,  // [kernel_size - 1][channels], oldest first
}

impl DynConv4State {
    fn new(
        static_w: Vec<f32>,
        weight_proj: Vec<f32>,
        channels: usize,
        n_kv_heads: usize,
        kernel_size: usize,
    ) -> Self {
        let head_dim = channels / n_kv_heads.max(1);
        Self {
            channels,
            n_kv_heads,
            head_dim,
            kernel_size,
            static_w,
            weight_proj,
            state: vec![vec![0.0f32; channels]; kernel_size.saturating_sub(1)],
        }
    }

    fn step(&mut self, x: &[f32], h_in: &[f32]) -> Vec<f32> {
        let k = self.kernel_size;
        let dyn_taps = matvec_f32(h_in, &self.weight_proj, self.n_kv_heads * k, h_in.len());
        let mut out = vec![0.0f32; self.channels];
        for kv_h in 0..self.n_kv_heads {
            for d in 0..self.head_dim {
                let ch = kv_h * self.head_dim + d;
                let mut acc = 0.0f32;
                for lag in 0..k {
                    let s_w = self.static_w[lag * self.channels + ch];
                    let d_w = dyn_taps[kv_h * k + lag];
                    let res = if lag == 0 { 1.0 } else { 0.0 };
                    let tap = (s_w + d_w + res) / 3.0;
                    let src = if lag == 0 {
                        x[ch]
                    } else {
                        self.state[k - 1 - lag][ch]
                    };
                    acc += tap * src;
                }
                out[ch] = acc;
            }
        }
        if !self.state.is_empty() {
            self.state.rotate_left(1);
            if let Some(last) = self.state.last_mut() {
                last.copy_from_slice(x);
            }
        }
        out
    }
}

/// Per-(layer, pass) KV cache + attention with relative-position bias and per-head sink slot.
struct InklingAttnState {
    is_global: bool,
    window: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rel_extent: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl InklingAttnState {
    fn new(
        is_global: bool,
        window: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rel_extent: usize,
    ) -> Self {
        let (k_cache, v_cache) = if is_global {
            (Vec::new(), Vec::new())
        } else {
            let kv_dim = n_kv_heads * head_dim;
            (vec![vec![0.0f32; kv_dim]; window], vec![vec![0.0f32; kv_dim]; window])
        };
        Self {
            is_global,
            window,
            n_heads,
            n_kv_heads,
            head_dim,
            rel_extent,
            k_cache,
            v_cache,
        }
    }

    fn step(
        &mut self,
        q: &[f32],
        k: Vec<f32>,
        v: Vec<f32>,
        rel: &[f32],  // [n_heads, rel_extent]
        sink: &[f32], // [n_heads]
        pos: usize,
    ) -> Vec<f32> {
        if self.is_global {
            if pos < self.k_cache.len() {
                self.k_cache[pos] = k;
                self.v_cache[pos] = v;
            } else {
                self.k_cache.push(k);
                self.v_cache.push(v);
            }
        } else {
            let slot = pos % self.window;
            self.k_cache[slot] = k;
            self.v_cache[slot] = v;
        }

        let active = if self.is_global {
            pos + 1
        } else {
            (pos + 1).min(self.window)
        };
        let scale = (self.head_dim as f64).sqrt().recip();
        let gqa = (self.n_heads / self.n_kv_heads.max(1)).max(1);
        let mut out = vec![0.0f32; self.n_heads * self.head_dim];
        let mut scores = Vec::with_capacity(active + 1);

        for h in 0..self.n_heads {
            let kv_h = h / gqa;
            let qh = &q[h * self.head_dim..(h + 1) * self.head_dim];
            let rel_h = &rel[h * self.rel_extent..(h + 1) * self.rel_extent];
            scores.clear();
            let mut max_s = f64::from(sink[h]);

            for s in 0..active {
                let d = if self.is_global {
                    pos - s
                } else {
                    ((pos % self.window) + self.window - s) % self.window
                };
                let kh = &self.k_cache[s][kv_h * self.head_dim..(kv_h + 1) * self.head_dim];
                let dot: f64 = qh
                    .iter()
                    .zip(kh.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let bias = if d < self.rel_extent {
                    f64::from(rel_h[d])
                } else {
                    0.0
                };
                let sc = dot * scale + bias;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            // Extra sink slot with zero K and V.
            scores.push(f64::from(sink[h]));

            let mut sum_e = 0.0f64;
            for sc in &mut scores {
                *sc = (*sc - max_s).p_exp();
                sum_e += *sc;
            }
            let inv = 1.0 / sum_e.max(1e-30);
            let oh = &mut out[h * self.head_dim..(h + 1) * self.head_dim];
            for (s, &w) in scores[..active].iter().enumerate() {
                let p = (w * inv) as f32;
                let vh = &self.v_cache[s][kv_h * self.head_dim..(kv_h + 1) * self.head_dim];
                for (dst, &vv) in oh.iter_mut().zip(vh.iter()) {
                    *dst += p * vv;
                }
            }
        }
        out
    }
}

/// Block Attention Residuals:
/// `softmax((qs @ s^T) / sqrt(H)) @ s` where `s = [blocks..., rms(partial)]`.
fn attn_res_f32(
    qs: &[f32],
    n_q: usize,
    h: usize,
    blocks: &[Vec<f32>],
    partial: &[f32],
    eps: f32,
) -> Vec<Vec<f32>> {
    let p_norm = rms_no_gamma_f32(partial, eps);
    let n_src = blocks.len() + 1;
    let inv_sqrt_h = (h as f64).sqrt().recip();
    let mut outs = Vec::with_capacity(n_q);
    let mut scores = vec![0.0f64; n_src];

    for qi in 0..n_q {
        let q = &qs[qi * h..(qi + 1) * h];
        let mut max_s = f64::NEG_INFINITY;
        for (si, b) in blocks.iter().enumerate() {
            let dot: f64 = q
                .iter()
                .zip(b.iter())
                .map(|(&a, &c)| f64::from(a) * f64::from(c))
                .sum();
            let s = dot * inv_sqrt_h;
            scores[si] = s;
            max_s = max_s.max(s);
        }
        let last_dot: f64 = q
            .iter()
            .zip(p_norm.iter())
            .map(|(&a, &c)| f64::from(a) * f64::from(c))
            .sum();
        let last_s = last_dot * inv_sqrt_h;
        scores[blocks.len()] = last_s;
        max_s = max_s.max(last_s);

        let mut sum_e = 0.0f64;
        for sc in &mut scores {
            *sc = (*sc - max_s).p_exp();
            sum_e += *sc;
        }
        let inv = 1.0 / sum_e.max(1e-30);
        let mut out = vec![0.0f32; h];
        for (si, b) in blocks.iter().enumerate() {
            let p = (scores[si] * inv) as f32;
            for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                *dst += p * bv;
            }
        }
        let p_last = (scores[blocks.len()] * inv) as f32;
        for (dst, &pv) in out.iter_mut().zip(p_norm.iter()) {
            *dst += p_last * pv;
        }
        outs.push(out);
    }
    outs
}

/// Cross-pass loop controller gate:
/// `z = down @ concat(rms(h), rms(m)); (1 - tanh(forget @ z)) * h + tanh(gain @ z) * m`.
fn loop_gate_f32(
    h_vec: &[f32],
    m_vec: &[f32],
    down: &[f32],
    forget: &[f32],
    gain: &[f32],
    gate_rank: usize,
    eps: f32,
) -> Vec<f32> {
    let h = h_vec.len();
    let mut cat = Vec::with_capacity(2 * h);
    cat.extend_from_slice(&rms_no_gamma_f32(h_vec, eps));
    cat.extend_from_slice(&rms_no_gamma_f32(m_vec, eps));
    let z = matvec_f32(&cat, down, gate_rank, 2 * h);
    let fg = matvec_f32(&z, forget, h, gate_rank);
    let gn = matvec_f32(&z, gain, h, gate_rank);
    (0..h)
        .map(|i| (1.0 - fg[i].p_tanh()) * h_vec[i] + gn[i].p_tanh() * m_vec[i])
        .collect()
}

/// Compute all `(core_len, 4)` cross-pass loop messages for one token from `prev = (b_mid, x_end)`.
fn compute_cross_pass_msgs_token(
    msg_q: &[f32], // [core_len * 4, H]
    core_len: usize,
    h: usize,
    prev_block: &[f32],
    prev_x: &[f32],
    eps: f32,
) -> Vec<[Vec<f32>; 4]> {
    let prev_x_norm = rms_no_gamma_f32(prev_x, eps);
    let inv_sqrt_h = (h as f64).sqrt().recip();
    let mut out = Vec::with_capacity(core_len);
    for j in 0..core_len {
        let mut slot_msgs: [Vec<f32>; 4] = Default::default();
        for (k, slot) in slot_msgs.iter_mut().enumerate() {
            let q = &msg_q[(j * 4 + k) * h..(j * 4 + k + 1) * h];
            let s0: f64 = q
                .iter()
                .zip(prev_block.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let s1: f64 = q
                .iter()
                .zip(prev_x_norm.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let m = s0.max(s1);
            let e0 = (s0 - m).p_exp();
            let e1 = (s1 - m).p_exp();
            let inv = 1.0 / (e0 + e1).max(1e-30);
            let p0 = (e0 * inv) as f32;
            let p1 = (e1 * inv) as f32;
            *slot = (0..h)
                .map(|d| p0 * prev_block[d] + p1 * prev_x_norm[d])
                .collect();
        }
        out.push(slot_msgs);
    }
    out
}

/// Deterministic top-k host router matching `Inkling2Loop` and
/// `aries_ext::moe_dispatch::MoeRouter` (`RouterScoring::SigmoidWithBiasTopK`).
fn route_token_f32(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    num_experts: usize,
    top_k: usize,
    route_scale: f32,
) -> Vec<(usize, f32)> {
    let h = x.len();
    let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let row = &router_w[e * h..(e + 1) * h];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        let s = sigmoid_f32(dot);
        let sel = s + router_bias.map_or(0.0, |b| b[e]);
        scored.push((e, sel, s));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    let denom: f32 = scored.iter().map(|(_, _, w)| *w).sum::<f32>() + 1e-20;
    scored
        .into_iter()
        .map(|(eid, _, w)| (eid, (w / denom) * route_scale))
        .collect()
}

// ============================================================================
// Wire-Compatible MoE Slab Metadata (mirrors `aries_ext::moe_dispatch`)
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

// ============================================================================
// Configuration & Detection
// ============================================================================

/// Returns `true` when `config_path` describes an `Inkling2Loop` checkpoint.
pub fn is_inkling2_loop_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    let is_mt = |obj: &serde_json::Value| -> bool {
        let mt = obj
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        matches!(mt.as_str(), "inkling2_loop" | "inkling2_loop_text")
    };
    if is_mt(&v) || v.get("text_config").is_some_and(is_mt) {
        return true;
    }
    v.get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|arr| {
            arr.iter().filter_map(serde_json::Value::as_str).any(|s| {
                let low = s.to_ascii_lowercase();
                low.contains("inkling2loop") || low.contains("inkling2_loop")
            })
        })
}

/// Parsed configuration for `Inkling-2-Mini` (`inkling2_loop` / `inkling2_loop_text`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2LoopConfig {
    pub model_name: String,
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub use_value_norm_no_gamma: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
    pub max_position_embeddings: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl Inkling2LoopConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing Inkling2Loop config: {e}")))?;
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let req_usize = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| {
                    EmitError::Other(format!("Inkling2Loop config missing integer '{k}'"))
                })
        };
        let opt_usize = |k: &str, default: usize| -> usize {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(default)
        };
        let opt_f32 = |k: &str, default: f32| -> f32 {
            v.get(k)
                .and_then(serde_json::Value::as_f64)
                .map(|x| x as f32)
                .unwrap_or(default)
        };
        let opt_bool = |k: &str, default: bool| -> bool {
            v.get(k)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(default)
        };

        let hidden_size = req_usize("hidden_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let vocab_size = req_usize("vocab_size")?;
        let unpadded_vocab_size = opt_usize("unpadded_vocab_size", vocab_size).min(vocab_size);
        let num_attention_heads = req_usize("num_attention_heads")?;
        let num_key_value_heads = opt_usize("num_key_value_heads", num_attention_heads);
        let head_dim = opt_usize("head_dim", hidden_size / num_attention_heads.max(1));
        let rms_norm_eps = opt_f32("rms_norm_eps", 1e-6);
        let final_logit_softcapping = opt_f32("final_logit_softcapping", 30.0);

        let d_rel = opt_usize("d_rel", 16);
        let rel_extent = opt_usize("rel_extent", 1024);
        let sliding_window_size = opt_usize("sliding_window_size", 1024);
        let sconv_kernel_size = opt_usize("sconv_kernel_size", 4);
        let local_layer_ids: Vec<usize> = v
            .get("local_layer_ids")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_else(|| {
                (0..num_hidden_layers)
                    .filter(|&i| i % 6 != 5)
                    .collect()
            });

        let qk_l2_clip_threshold = opt_f32("qk_l2_clip_threshold", 22.627_417);
        let rel_l2_clip_threshold = opt_f32("rel_l2_clip_threshold", 8.0);
        let use_value_norm_no_gamma = opt_bool("use_value_norm_no_gamma", true);
        let log_scaling_n_floor = opt_usize("log_scaling_n_floor", 8192);
        let log_scaling_alpha = opt_f32("log_scaling_alpha", 0.1);
        let n_layers_per_attn_res_block = opt_usize("n_layers_per_attn_res_block", 6).max(1);
        let attn_res_normalize_values = opt_bool("attn_res_normalize_values", true);

        let n_routed_experts = v
            .get("n_routed_experts")
            .or_else(|| v.get("num_experts"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(128);
        let num_experts_per_tok = opt_usize("num_experts_per_tok", 8);
        let n_shared_experts = opt_usize("n_shared_experts", 0);
        let intermediate_size = req_usize("intermediate_size")?;
        let mlp_gate_softcap = opt_f32("mlp_gate_softcap", 4.0);
        let mlp_up_softcap = opt_f32("mlp_up_softcap", 25.0);
        let route_scale = opt_f32("route_scale", 8.0);
        let use_gate_bias = opt_bool("use_gate_bias", true);

        let loop_obj = v.get("loop_config").filter(|x| x.is_object());
        let core_start = loop_obj
            .and_then(|lo| lo.get("core_start"))
            .or_else(|| v.get("core_start"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let core_end = loop_obj
            .and_then(|lo| lo.get("core_end"))
            .or_else(|| v.get("core_end"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let num_passes = loop_obj
            .and_then(|lo| lo.get("num_passes"))
            .or_else(|| v.get("num_passes"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(1)
            .max(1);
        let gate_rank = loop_obj
            .and_then(|lo| lo.get("gate_rank"))
            .or_else(|| v.get("gate_rank"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(64);
        let is_varloop = loop_obj
            .and_then(|lo| lo.get("is_varloop"))
            .or_else(|| v.get("is_varloop"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);

        let max_position_embeddings = opt_usize("max_position_embeddings", 131_072);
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
        let tie_word_embeddings = opt_bool("tie_word_embeddings", false);
        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        Ok(Self {
            model_name,
            model_type: "inkling2_loop".to_string(),
            hidden_size,
            num_hidden_layers,
            vocab_size,
            unpadded_vocab_size,
            rms_norm_eps,
            final_logit_softcapping,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            d_rel,
            rel_extent,
            sliding_window_size,
            sconv_kernel_size,
            local_layer_ids,
            qk_l2_clip_threshold,
            rel_l2_clip_threshold,
            use_value_norm_no_gamma,
            log_scaling_n_floor,
            log_scaling_alpha,
            n_layers_per_attn_res_block,
            attn_res_normalize_values,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            intermediate_size,
            mlp_gate_softcap,
            mlp_up_softcap,
            route_scale,
            use_gate_bias,
            core_start,
            core_end,
            num_passes,
            gate_rank,
            is_varloop,
            max_position_embeddings,
            bos_token_id,
            eos_token_ids,
            tie_word_embeddings,
        })
    }

    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&txt, fallback_name)
    }

    /// Tiny 4-physical-layer looped `Inkling2Loop` (`core = 1..3`, `num_passes = 2` -> 6 logical
    /// applications sharing 4 physical layers; layers `0, 2` local/sliding + `1, 3` global;
    /// `H = 256, I = 256, q_dim = 256` so every projection has `K = 256`, passing Rule-5b).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-inkling2-loop-4L-256".to_string(),
            model_type: "inkling2_loop".to_string(),
            hidden_size: 256,
            num_hidden_layers: 4,
            vocab_size: 256,
            unpadded_vocab_size: 256,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            d_rel: 8,
            rel_extent: 16,
            sliding_window_size: 16,
            sconv_kernel_size: 4,
            local_layer_ids: vec![0, 2],
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            use_value_norm_no_gamma: true,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            n_layers_per_attn_res_block: 2,
            attn_res_normalize_values: true,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 0,
            intermediate_size: 256,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            core_start: 1,
            core_end: 3,
            num_passes: 2,
            gate_rank: 16,
            is_varloop: false,
            max_position_embeddings: 4096,
            bos_token_id: Some(0),
            eos_token_ids: vec![1],
            tie_word_embeddings: false,
        }
    }

    /// Unrolled `(physical_layer_idx, pass_idx)` execution schedule (`48` entries on 24L 3-pass).
    pub fn logical_layer_schedule(&self) -> Vec<(usize, usize)> {
        self.logical_layer_schedule_capped(self.num_hidden_layers)
    }

    pub fn logical_layer_schedule_capped(&self, n_layers: usize) -> Vec<(usize, usize)> {
        let lo = self.core_start.min(n_layers);
        let hi = self.core_end.min(n_layers);
        let mut out = Vec::new();
        if lo < hi {
            for i in 0..lo {
                out.push((i, 0));
            }
            for p in 0..self.num_passes.max(1) {
                for i in lo..hi {
                    out.push((i, p));
                }
            }
            for i in hi..n_layers {
                out.push((i, 0));
            }
        } else {
            for i in 0..n_layers {
                out.push((i, 0));
            }
        }
        out
    }

    pub fn is_local(&self, l: usize) -> bool {
        self.local_layer_ids.contains(&l)
    }

    pub fn is_global(&self, l: usize) -> bool {
        !self.is_local(l)
    }

    pub fn is_in_loop(&self, l: usize) -> bool {
        l >= self.core_start && l < self.core_end
    }

    pub fn core_len(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Q/K/V only share an identical input vector on non-looped local layers (global layers have
    /// distinct Q/K/V attn_res queries & input norms, and looped layers apply distinct per-channel
    /// `attn`/`k`/`v` cross-pass gates on passes `p > 0`).
    pub fn can_fuse_qkv(&self, l: usize, fuse_qkv_mlp: bool) -> bool {
        fuse_qkv_mlp && self.is_local(l) && !self.is_in_loop(l)
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        for role in [
            "qkv_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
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
// Weight Source Trait, Safetensors Loader (FP32/BF16/F16 + NVFP4/MXFP8), Synthetic
// ============================================================================

pub trait Inkling2LoopWeightSource: Send + Sync {
    fn config(&self) -> &Inkling2LoopConfig;
    fn prefix(&self) -> &str;
    fn has_tensor(&self, name: &str) -> bool;
    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;

    fn read_prefixed_f32(&self, rel: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let p = self.prefix();
        if !p.is_empty() {
            let full = format!("{p}{rel}");
            if self.has_tensor(&full) {
                return self.read_tensor_f32(&full);
            }
        }
        self.read_tensor_f32(rel)
    }

    fn read_optional_prefixed_f32(&self, rel: &str) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        let p = self.prefix();
        if !p.is_empty() {
            let full = format!("{p}{rel}");
            if self.has_tensor(&full) {
                return self.read_tensor_f32(&full).map(Some);
            }
        }
        if self.has_tensor(rel) {
            self.read_tensor_f32(rel).map(Some)
        } else {
            Ok(None)
        }
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        let _ = filename;
        None
    }

    fn read_embed_weight(&self) -> Result<(Vec<usize>, Vec<f32>)> {
        for rel in ["embed.weight", "embed_tokens.weight"] {
            if let Some(t) = self.read_optional_prefixed_f32(rel)? {
                return Ok(t);
            }
        }
        Err(EmitError::Other(
            "Inkling2Loop missing embed.weight / embed_tokens.weight".into(),
        ))
    }

    fn read_final_norm_weight(&self) -> Result<Vec<f32>> {
        for rel in ["norm.weight", "final_norm.weight"] {
            if let Some((_, v)) = self.read_optional_prefixed_f32(rel)? {
                return Ok(v);
            }
        }
        Err(EmitError::Other(
            "Inkling2Loop missing norm.weight / final_norm.weight".into(),
        ))
    }

    fn read_unembed_weight(&self) -> Result<(Vec<usize>, Vec<f32>)> {
        let cfg = self.config();
        if cfg.tie_word_embeddings {
            return self.read_embed_weight();
        }
        for rel in ["unembed.weight", "lm_head.weight"] {
            if let Some(t) = self.read_optional_prefixed_f32(rel)? {
                return Ok(t);
            }
        }
        if self.has_tensor("lm_head.weight") {
            return self.read_tensor_f32("lm_head.weight");
        }
        Err(EmitError::Other(
            "Inkling2Loop missing unembed.weight / lm_head.weight".into(),
        ))
    }

    /// Read and interleave `middle_cycle_cross_pass_queries` (`[2*core_len, H]`, `(q, mlp)`) and
    /// `middle_cycle_cross_pass_kv_queries` (`[2*core_len, H]`, `(k, v)`) into `[core_len, 4, H]`
    /// in `(q, k, v, mlp)` order.
    fn read_msg_q(&self) -> Result<Vec<f32>> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let core_len = cfg.core_len();
        if core_len == 0 {
            return Ok(Vec::new());
        }
        let (_, q_raw) = self.read_prefixed_f32("middle_cycle_cross_pass_queries")?;
        let (_, kv_raw) = self.read_prefixed_f32("middle_cycle_cross_pass_kv_queries")?;
        let expected = 2 * core_len * h;
        if q_raw.len() != expected || kv_raw.len() != expected {
            return Err(EmitError::Other(format!(
                "middle_cycle_cross_pass queries len mismatch: got ({}, {}), expected {expected}",
                q_raw.len(),
                kv_raw.len()
            )));
        }
        let mut msg_q = Vec::with_capacity(4 * core_len * h);
        for j in 0..core_len {
            let q_base = j * 2 * h;
            let kv_base = j * 2 * h;
            msg_q.extend_from_slice(&q_raw[q_base..q_base + h]); // q
            msg_q.extend_from_slice(&kv_raw[kv_base..kv_base + h]); // k
            msg_q.extend_from_slice(&kv_raw[kv_base + h..kv_base + 2 * h]); // v
            msg_q.extend_from_slice(&q_raw[q_base + h..q_base + 2 * h]); // mlp
        }
        Ok(msg_q)
    }

    fn read_router_weights(&self, l: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (_, w) = self.read_prefixed_f32(&format!("layers.{l}.mlp.gate.weight"))?;
        let bias = self
            .read_optional_prefixed_f32(&format!("layers.{l}.mlp.gate.bias"))?
            .map(|(_, b)| b);
        Ok((w, bias))
    }

    fn read_controllers(&self, l: usize) -> Result<[CtrlTriplet; 4]> {
        let mut out: [CtrlTriplet; 4] = Default::default();
        for (idx, name) in CTRL_NAMES.iter().enumerate() {
            let (_, down) =
                self.read_prefixed_f32(&format!("layers.{l}.controllers.{name}.down_weight"))?;
            let (_, forget) =
                self.read_prefixed_f32(&format!("layers.{l}.controllers.{name}.forget_weight"))?;
            let (_, gain) =
                self.read_prefixed_f32(&format!("layers.{l}.controllers.{name}.gain_weight"))?;
            out[idx] = (down, forget, gain);
        }
        Ok(out)
    }

    /// Read `(gate [I, H], up [I, H], down [H, I])` for routed expert `e` of physical layer `l`.
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<ExpertWeightsF32> {
        let cfg = self.config();
        let g_rel = format!("layers.{l}.mlp.experts.{e}.gate_proj.weight");
        let u_rel = format!("layers.{l}.mlp.experts.{e}.up_proj.weight");
        let d_rel = format!("layers.{l}.mlp.experts.{e}.down_proj.weight");
        if let (Some((_, gw)), Some((_, uw)), Some((_, dw))) = (
            self.read_optional_prefixed_f32(&g_rel)?,
            self.read_optional_prefixed_f32(&u_rel)?,
            self.read_optional_prefixed_f32(&d_rel)?,
        ) {
            return Ok((gw, uw, dw));
        }
        let h = cfg.hidden_size;
        let mi = cfg.intermediate_size;
        for (gu_rel, dn_rel, interleaved) in [
            (
                format!("layers.{l}.mlp.experts.w13_weight"),
                format!("layers.{l}.mlp.experts.w2_weight"),
                true,
            ),
            (
                format!("layers.{l}.mlp.experts.gate_up_proj"),
                format!("layers.{l}.mlp.experts.down_proj"),
                false,
            ),
        ] {
            if let (Some((_, gu_all)), Some((_, dn_all))) = (
                self.read_optional_prefixed_f32(&gu_rel)?,
                self.read_optional_prefixed_f32(&dn_rel)?,
            ) {
                let gu_stride = 2 * mi * h;
                let dn_stride = h * mi;
                let gu_e = &gu_all[e * gu_stride..(e + 1) * gu_stride];
                let (gw, uw) = if interleaved {
                    deinterleave_w13_rows(gu_e, mi, h)
                } else {
                    (gu_e[..mi * h].to_vec(), gu_e[mi * h..].to_vec())
                };
                let dw = dn_all[e * dn_stride..(e + 1) * dn_stride].to_vec();
                return Ok((gw, uw, dw));
            }
        }
        Err(EmitError::Other(format!(
            "layer {l} expert {e} weights missing from Inkling2Loop source"
        )))
    }
}

/// Split interleaved `[2 * mi, h]` `w13_weight` rows into contiguous `gate` (`2*r`) and `up` (`2*r+1`).
fn deinterleave_w13_rows(w13: &[f32], mi: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gw = Vec::with_capacity(mi * h);
    let mut uw = Vec::with_capacity(mi * h);
    for r in 0..mi {
        let g_off = (2 * r) * h;
        let u_off = (2 * r + 1) * h;
        gw.extend_from_slice(&w13[g_off..g_off + h]);
        uw.extend_from_slice(&w13[u_off..u_off + h]);
    }
    (gw, uw)
}

pub struct Inkling2LoopSafetensorsDir {
    dir: PathBuf,
    config: Inkling2LoopConfig,
    prefix: String,
    index: HashMap<String, SafetensorEntry>,
}

impl Inkling2LoopSafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("inkling2-loop");
        let config = Inkling2LoopConfig::from_hf_config_json(&dir.join("config.json"), fallback)?;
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

        let mut prefix = "model.llm.".to_string();
        for cand in ["model.llm.", "model.language_model.", "model.", ""] {
            if index.contains_key(&format!("{cand}embed.weight"))
                || index.contains_key(&format!("{cand}embed_tokens.weight"))
                || index.contains_key(&format!("{cand}layers.0.attn.wq_du.weight"))
            {
                prefix = cand.to_string();
                break;
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            prefix,
            index,
        })
    }

    fn read_raw_slice(&self, name: &str, byte_offset: usize, byte_len: usize) -> Result<Vec<u8>> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Inkling2Loop safetensors in {}",
                self.dir.display()
            ))
        })?;
        if byte_offset.saturating_add(byte_len) > ent.byte_len {
            return Err(EmitError::Other(format!(
                "slice {byte_offset}..{} out of bounds for '{name}' ({} bytes)",
                byte_offset + byte_len,
                ent.byte_len
            )));
        }
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start + byte_offset as u64))
            .map_err(|e| EmitError::Other(format!("seeking '{name}': {e}")))?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading '{name}': {e}")))?;
        Ok(raw)
    }

    fn decode_float_bytes(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<f32>> {
        match dtype {
            "BF16" => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
                .collect()),
            "F16" => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect()),
            "F32" => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()),
            other => Err(EmitError::Other(format!(
                "unsupported safetensors dtype '{other}' for '{name}'"
            ))),
        }
    }

    /// Read a single expert matrix `[rows, cols]` from a stacked 3D `[E, rows, cols*]` tensor
    /// supporting FP32/BF16/F16, NVFP4 (`*_scale` + `*_amax` + `*_outer_scale_denominator`), and
    /// MXFP8 (`*_scale` E8M0) without loading the entire 3D tensor into host RAM.
    fn read_stacked_expert_matrix(
        &self,
        base_key: &str,
        e: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        let ent = self.index.get(base_key).ok_or_else(|| {
            EmitError::Other(format!("stacked expert tensor '{base_key}' missing"))
        })?;
        let scale_key = format!("{base_key}_scale");
        let amax_key = format!("{base_key}_amax");
        let denom_key = format!("{base_key}_outer_scale_denominator");

        if self.index.contains_key(&amax_key) && self.index.contains_key(&scale_key) {
            // NVFP4: packed U8 [E, rows, cols/2], F8_E4M3 scale [E, rows, cols/16], F32 amax [E].
            let row_packed = cols / 2;
            let row_scales = cols / 16;
            let w_bytes = rows * row_packed;
            let s_bytes = rows * row_scales;
            let w_raw = self.read_raw_slice(base_key, e * w_bytes, w_bytes)?;
            let s_raw = self.read_raw_slice(&scale_key, e * s_bytes, s_bytes)?;
            let (_, amax_all) = self.read_tensor_f32(&amax_key)?;
            let denom = if self.index.contains_key(&denom_key) {
                self.read_tensor_f32(&denom_key)?
                    .1
                    .first()
                    .copied()
                    .unwrap_or(2688.0)
            } else {
                2688.0
            };
            let outer = amax_all.get(e).copied().unwrap_or(0.0) / denom.max(1e-20);
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let w_row = &w_raw[r * row_packed..(r + 1) * row_packed];
                let s_row = &s_raw[r * row_scales..(r + 1) * row_scales];
                let dst = &mut out[r * cols..(r + 1) * cols];
                for (bi, &byte) in w_row.iter().enumerate() {
                    let c0 = bi * 2;
                    let sc = fp8_e4m3fn_to_f32(s_row[c0 / 16]) * outer;
                    dst[c0] = fp4_e2m1_to_f32(byte & 0x0f) * sc;
                    dst[c0 + 1] = fp4_e2m1_to_f32(byte >> 4) * sc;
                }
            }
            return Ok(out);
        }

        if self.index.contains_key(&scale_key) {
            // MXFP8: F8_E4M3 [E, rows, cols], U8 E8M0 scale [E, rows, cols/32].
            let row_scales = cols / 32;
            let w_bytes = rows * cols;
            let s_bytes = rows * row_scales;
            let w_raw = self.read_raw_slice(base_key, e * w_bytes, w_bytes)?;
            let s_raw = self.read_raw_slice(&scale_key, e * s_bytes, s_bytes)?;
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let w_row = &w_raw[r * cols..(r + 1) * cols];
                let s_row = &s_raw[r * row_scales..(r + 1) * row_scales];
                let dst = &mut out[r * cols..(r + 1) * cols];
                for (c, (d, &wb)) in dst.iter_mut().zip(w_row.iter()).enumerate() {
                    let sc = e8m0_to_f32(s_row[c / 32]);
                    *d = fp8_e4m3fn_to_f32(wb) * sc;
                }
            }
            return Ok(out);
        }

        let elem_bytes = match ent.dtype.as_str() {
            "F32" => 4,
            "BF16" | "F16" => 2,
            other => {
                return Err(EmitError::Other(format!(
                    "unsupported stacked expert dtype '{other}' for '{base_key}'"
                )));
            }
        };
        let expert_bytes = rows * cols * elem_bytes;
        let raw = self.read_raw_slice(base_key, e * expert_bytes, expert_bytes)?;
        Self::decode_float_bytes(&ent.dtype, &raw, base_key)
    }
}

impl Inkling2LoopWeightSource for Inkling2LoopSafetensorsDir {
    fn config(&self) -> &Inkling2LoopConfig {
        &self.config
    }

    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Inkling2Loop safetensors in {}",
                self.dir.display()
            ))
        })?;
        let raw = self.read_raw_slice(name, 0, ent.byte_len)?;
        let floats = Self::decode_float_bytes(&ent.dtype, &raw, name)?;
        Ok((ent.shape.clone(), floats))
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(filename)).ok()
    }

    fn read_expert_weights(&self, l: usize, e: usize) -> Result<ExpertWeightsF32> {
        let p = &self.prefix;
        let w13_key = format!("{p}layers.{l}.mlp.experts.w13_weight");
        let w2_key = format!("{p}layers.{l}.mlp.experts.w2_weight");
        if self.index.contains_key(&w13_key) && self.index.contains_key(&w2_key) {
            let h = self.config.hidden_size;
            let mi = self.config.intermediate_size;
            let w13 = self.read_stacked_expert_matrix(&w13_key, e, 2 * mi, h)?;
            let w2 = self.read_stacked_expert_matrix(&w2_key, e, h, mi)?;
            let (gw, uw) = deinterleave_w13_rows(&w13, mi, h);
            return Ok((gw, uw, w2));
        }
        // Fallback to per-expert or standard stacked float keys.
        let g_rel = format!("layers.{l}.mlp.experts.{e}.gate_proj.weight");
        let u_rel = format!("layers.{l}.mlp.experts.{e}.up_proj.weight");
        let d_rel = format!("layers.{l}.mlp.experts.{e}.down_proj.weight");
        if let (Some((_, gw)), Some((_, uw)), Some((_, dw))) = (
            self.read_optional_prefixed_f32(&g_rel)?,
            self.read_optional_prefixed_f32(&u_rel)?,
            self.read_optional_prefixed_f32(&d_rel)?,
        ) {
            return Ok((gw, uw, dw));
        }
        let gu_key = format!("{p}layers.{l}.mlp.experts.gate_up_proj");
        let dn_key = format!("{p}layers.{l}.mlp.experts.down_proj");
        if self.index.contains_key(&gu_key) && self.index.contains_key(&dn_key) {
            let h = self.config.hidden_size;
            let mi = self.config.intermediate_size;
            let gu = self.read_stacked_expert_matrix(&gu_key, e, 2 * mi, h)?;
            let dw = self.read_stacked_expert_matrix(&dn_key, e, h, mi)?;
            return Ok((gu[..mi * h].to_vec(), gu[mi * h..].to_vec(), dw));
        }
        Err(EmitError::Other(format!(
            "layer {l} expert {e} weights missing from {}",
            self.dir.display()
        )))
    }
}

/// Deterministic synthetic `Inkling2Loop` model for fast end-to-end compilation & accuracy tests.
pub struct SyntheticInkling2LoopModel {
    pub config: Inkling2LoopConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticInkling2LoopModel {
    pub fn generate(config: Inkling2LoopConfig, seed: u64) -> Self {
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
        fn make_vec(st: &mut u64, len: usize, bias: f32, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..len).map(|_| bias + next_norm(st) * scale).collect();
            (vec![len], v)
        }

        let p = "model.llm.";
        let h = config.hidden_size;
        let mi = config.intermediate_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let n_heads = config.num_attention_heads;
        let n_kv = config.num_key_value_heads;
        let d_rel = config.d_rel;
        let rel_ext = config.rel_extent;
        let taps = config.sconv_kernel_size;
        let rank = config.gate_rank;
        let inv_h = (h as f32).sqrt().recip() * 0.45;
        let inv_q = (q_dim as f32).sqrt().recip() * 0.45;
        let inv_m = (mi as f32).sqrt().recip() * 0.35;
        let inv_r = (rank as f32).sqrt().recip() * 0.25;
        let mut tensors = BTreeMap::new();

        tensors.insert(
            format!("{p}embed.weight"),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );
        tensors.insert(format!("{p}embed_norm.weight"), make_vec(&mut st, h, 1.0, 0.05));
        tensors.insert(format!("{p}norm.weight"), make_vec(&mut st, h, 1.0, 0.05));
        tensors.insert(
            format!("{p}attn_res.output_query"),
            make_vec(&mut st, h, 0.0, 0.2),
        );
        let core_len = config.core_len();
        if core_len > 0 {
            tensors.insert(
                format!("{p}middle_cycle_cross_pass_queries"),
                make_mat(&mut st, 2 * core_len, h, 0.2),
            );
            tensors.insert(
                format!("{p}middle_cycle_cross_pass_kv_queries"),
                make_mat(&mut st, 2 * core_len, h, 0.2),
            );
        }

        for l in 0..config.num_hidden_layers {
            let is_glob = config.is_global(l);
            if l > 0 {
                let nq = if is_glob { 3 } else { 1 };
                let (shape, data) = if is_glob {
                    make_mat(&mut st, 3, h, 0.2)
                } else {
                    make_vec(&mut st, h, 0.0, 0.2)
                };
                debug_assert_eq!(data.len(), nq * h);
                tensors.insert(format!("{p}attn_res.attn_queries.{}", l - 1), (shape, data));
            }
            tensors.insert(
                format!("{p}attn_res.mlp_queries.{l}"),
                make_vec(&mut st, h, 0.0, 0.2),
            );

            if config.is_in_loop(l) {
                for name in CTRL_NAMES {
                    tensors.insert(
                        format!("{p}layers.{l}.controllers.{name}.down_weight"),
                        make_mat(&mut st, rank, 2 * h, inv_h * 0.5),
                    );
                    tensors.insert(
                        format!("{p}layers.{l}.controllers.{name}.forget_weight"),
                        make_mat(&mut st, h, rank, inv_r),
                    );
                    tensors.insert(
                        format!("{p}layers.{l}.controllers.{name}.gain_weight"),
                        make_mat(&mut st, h, rank, inv_r),
                    );
                }
            }

            if is_glob {
                for ch in ["q", "k", "v"] {
                    tensors.insert(
                        format!("{p}layers.{l}.{ch}_input_norm.weight"),
                        make_vec(&mut st, h, 1.0, 0.05),
                    );
                }
                for ch in ["k", "v"] {
                    tensors.insert(
                        format!("{p}layers.{l}.attn.{ch}_sconv.static_w"),
                        make_mat(&mut st, taps, kv_dim, 0.15),
                    );
                    tensors.insert(
                        format!("{p}layers.{l}.attn.{ch}_sconv.weight_proj"),
                        make_mat(&mut st, n_kv * taps, h, inv_h * 0.5),
                    );
                }
            } else {
                tensors.insert(
                    format!("{p}layers.{l}.attn_norm.weight"),
                    make_vec(&mut st, h, 1.0, 0.05),
                );
                for ch in ["k", "v"] {
                    let (_, w) = make_mat(&mut st, kv_dim, taps, 0.15);
                    tensors.insert(
                        format!("{p}layers.{l}.attn.{ch}_sconv.weight"),
                        (vec![kv_dim, 1, taps], w),
                    );
                }
            }

            tensors.insert(
                format!("{p}layers.{l}.attn.wq_du.weight"),
                make_mat(&mut st, q_dim, h, inv_h),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wk_dv.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wv_dv.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wo_ud.weight"),
                make_mat(&mut st, h, q_dim, inv_q),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.q_l2_clip.scale"),
                (
                    vec![n_heads, config.head_dim],
                    make_vec(&mut st, q_dim, 1.0, 0.05).1,
                ),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.rel_l2_clip.scale"),
                (
                    vec![n_heads, d_rel],
                    make_vec(&mut st, n_heads * d_rel, 1.0, 0.05).1,
                ),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.wr_du.weight"),
                make_mat(&mut st, n_heads * d_rel, h, inv_h * 0.5),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.rel_logits_proj.proj"),
                make_mat(&mut st, d_rel, rel_ext, 0.2),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.attn_sink_proj.weight"),
                make_mat(&mut st, n_heads, h, inv_h * 0.5),
            );
            tensors.insert(
                format!("{p}layers.{l}.attn.gate_attn.weight"),
                make_mat(&mut st, q_dim, h, inv_h),
            );
            let (_, ac_w) = make_mat(&mut st, h, taps, 0.15);
            tensors.insert(
                format!("{p}layers.{l}.attn_sconv.weight"),
                (vec![h, 1, taps], ac_w),
            );

            tensors.insert(
                format!("{p}layers.{l}.mlp_norm.weight"),
                make_vec(&mut st, h, 1.0, 0.05),
            );
            tensors.insert(
                format!("{p}layers.{l}.mlp.gate.weight"),
                make_mat(&mut st, config.n_routed_experts, h, inv_h),
            );
            tensors.insert(
                format!("{p}layers.{l}.mlp.gate.bias"),
                make_vec(&mut st, config.n_routed_experts, 0.0, 0.05),
            );
            for e in 0..config.n_routed_experts {
                tensors.insert(
                    format!("{p}layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    format!("{p}layers.{l}.mlp.experts.{e}.up_proj.weight"),
                    make_mat(&mut st, mi, h, inv_h),
                );
                tensors.insert(
                    format!("{p}layers.{l}.mlp.experts.{e}.down_proj.weight"),
                    make_mat(&mut st, h, mi, inv_m * 0.35),
                );
            }
            let (_, mc_w) = make_mat(&mut st, h, taps, 0.15);
            tensors.insert(
                format!("{p}layers.{l}.mlp_sconv.weight"),
                (vec![h, 1, taps], mc_w),
            );
        }

        if !config.tie_word_embeddings {
            tensors.insert(
                format!("{p}unembed.weight"),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }

        Self { config, tensors }
    }
}

impl Inkling2LoopWeightSource for SyntheticInkling2LoopModel {
    fn config(&self) -> &Inkling2LoopConfig {
        &self.config
    }

    fn prefix(&self) -> &str {
        "model.llm."
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors.get(name).cloned().ok_or_else(|| {
            EmitError::Other(format!("synthetic Inkling2Loop tensor '{name}' missing"))
        })
    }
}

// ============================================================================
// Exact FP32 Forward Pass & Multi-Pass Calibration Collector
// ============================================================================

fn quantize_embed_rows_q8(embed: &[f32], vocab: usize, h: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; vocab * h];
    let mut scales = vec![1.0f32; vocab];
    for r in 0..vocab {
        let row = &embed[r * h..(r + 1) * h];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / sc;
        scales[r] = sc;
        let dst = &mut q8[r * h..(r + 1) * h];
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    (q8, scales)
}

/// Merge per-channel calibration `out_scales` (element-wise max) and optional `calib_inputs`
/// across multiple unrolled loop passes sharing the same physical layer `l`.
fn merge_calib_proj(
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
    calib
        .out_scales
        .entry(proj_name.to_string())
        .and_modify(|existing| {
            if existing.len() == scales.len() {
                for (dst, &s) in existing.iter_mut().zip(scales.iter()) {
                    *dst = dst.max(s);
                }
            } else {
                *existing = scales.clone();
            }
        })
        .or_insert(scales);
    if collect_inputs {
        calib
            .calib_inputs
            .entry(proj_name.to_string())
            .or_default()
            .extend(xs_cal);
    }
}

/// Execute one physical layer `l` across all tokens in `chunks` in exact FP32, updating
/// `(x_states, block_states)` in place and optionally accumulating calibration statistics into
/// `calib`. Because physical layers `core_start..core_end` execute `num_passes` times, calling
/// this per `(layer, pass)` automatically merges calibration across all loop passes.
#[allow(clippy::too_many_arguments)]
fn run_fp32_layer_pass<S: Inkling2LoopWeightSource>(
    src: &S,
    l: usize,
    chunk_lens: &[usize],
    x_states: &mut [Vec<f32>],
    block_states: &mut [Vec<Vec<f32>>],
    pass_msgs: Option<&CrossPassMsgs>,
    msg_slot: usize,
    calib: Option<&mut LlamaCalibData>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<()> {
    let cfg = src.config();
    let h = cfg.hidden_size;
    let mi = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let head_dim = cfg.head_dim;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let taps = cfg.sconv_kernel_size;
    let eps = cfg.rms_norm_eps;
    let is_glob = cfg.is_global(l);
    let total_tok = x_states.len();

    let attn_q = if l > 0 {
        Some(
            src.read_prefixed_f32(&format!("attn_res.attn_queries.{}", l - 1))?
                .1,
        )
    } else {
        None
    };
    let (_, mlp_q) = src.read_prefixed_f32(&format!("attn_res.mlp_queries.{l}"))?;
    let ctrls = if pass_msgs.is_some() {
        Some(src.read_controllers(l)?)
    } else {
        None
    };

    let (attn_norm, qkv_norms) = if is_glob {
        let (_, qn) = src.read_prefixed_f32(&format!("layers.{l}.q_input_norm.weight"))?;
        let (_, kn) = src.read_prefixed_f32(&format!("layers.{l}.k_input_norm.weight"))?;
        let (_, vn) = src.read_prefixed_f32(&format!("layers.{l}.v_input_norm.weight"))?;
        (None, Some([qn, kn, vn]))
    } else {
        let (_, an) = src.read_prefixed_f32(&format!("layers.{l}.attn_norm.weight"))?;
        (Some(an), None)
    };

    let (_, wq) = src.read_prefixed_f32(&format!("layers.{l}.attn.wq_du.weight"))?;
    let (_, wk) = src.read_prefixed_f32(&format!("layers.{l}.attn.wk_dv.weight"))?;
    let (_, wv) = src.read_prefixed_f32(&format!("layers.{l}.attn.wv_dv.weight"))?;
    let (_, wo) = src.read_prefixed_f32(&format!("layers.{l}.attn.wo_ud.weight"))?;
    let (_, q_clip_scale) = src.read_prefixed_f32(&format!("layers.{l}.attn.q_l2_clip.scale"))?;
    let (_, rel_clip_scale) =
        src.read_prefixed_f32(&format!("layers.{l}.attn.rel_l2_clip.scale"))?;
    let (_, wr) = src.read_prefixed_f32(&format!("layers.{l}.attn.wr_du.weight"))?;
    let (_, rel_proj) = src.read_prefixed_f32(&format!("layers.{l}.attn.rel_logits_proj.proj"))?;
    let (_, sink_w) = src.read_prefixed_f32(&format!("layers.{l}.attn.attn_sink_proj.weight"))?;
    let (_, gate_attn_w) = src.read_prefixed_f32(&format!("layers.{l}.attn.gate_attn.weight"))?;
    let (_, attn_sconv_w) = src.read_prefixed_f32(&format!("layers.{l}.attn_sconv.weight"))?;

    let (local_kv_sconv, global_kv_sconv) = if is_glob {
        let (_, ks) = src.read_prefixed_f32(&format!("layers.{l}.attn.k_sconv.static_w"))?;
        let (_, kp) = src.read_prefixed_f32(&format!("layers.{l}.attn.k_sconv.weight_proj"))?;
        let (_, vs) = src.read_prefixed_f32(&format!("layers.{l}.attn.v_sconv.static_w"))?;
        let (_, vp) = src.read_prefixed_f32(&format!("layers.{l}.attn.v_sconv.weight_proj"))?;
        (None, Some((ks, kp, vs, vp)))
    } else {
        let (_, kw_c) = src.read_prefixed_f32(&format!("layers.{l}.attn.k_sconv.weight"))?;
        let (_, vw_c) = src.read_prefixed_f32(&format!("layers.{l}.attn.v_sconv.weight"))?;
        (Some((kw_c, vw_c)), None)
    };

    let (_, mlp_norm) = src.read_prefixed_f32(&format!("layers.{l}.mlp_norm.weight"))?;
    let (router_w, router_bias) = src.read_router_weights(l)?;
    let (_, mlp_sconv_w) = src.read_prefixed_f32(&format!("layers.{l}.mlp_sconv.weight"))?;

    let mut q_xs = Vec::with_capacity(total_tok);
    let mut k_xs = Vec::with_capacity(total_tok);
    let mut v_xs = Vec::with_capacity(total_tok);
    let mut q_ys = Vec::with_capacity(total_tok);
    let mut k_ys = Vec::with_capacity(total_tok);
    let mut v_ys = Vec::with_capacity(total_tok);
    let mut o_xs = Vec::with_capacity(total_tok);
    let mut o_ys = Vec::with_capacity(total_tok);

    // Cache dequantized experts on demand within this layer pass.
    let mut expert_cache: HashMap<usize, ExpertWeightsF32> = HashMap::new();
    let mut exp_up_xs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];
    let mut exp_up_ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];
    let mut exp_dn_xs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];
    let mut exp_dn_ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_routed_experts];

    let boundary = l.is_multiple_of(cfg.n_layers_per_attn_res_block);
    let mut cursor = 0usize;

    for &clen in chunk_lens {
        let mut attn_st = InklingAttnState::new(
            is_glob,
            cfg.sliding_window_size,
            n_heads,
            n_kv,
            head_dim,
            rel_ext,
        );
        let mut k_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(kw_c, _)| Conv4State::new(kw_c, kv_dim, taps, 1.0));
        let mut v_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(_, vw_c)| Conv4State::new(vw_c, kv_dim, taps, 1.0));
        let mut k_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(ks, kp, _, _)| DynConv4State::new(ks.clone(), kp.clone(), kv_dim, n_kv, taps));
        let mut v_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(_, _, vs, vp)| DynConv4State::new(vs.clone(), vp.clone(), kv_dim, n_kv, taps));
        let mut ac = Conv4State::new(&attn_sconv_w, h, taps, 1.0);
        let mut mc = Conv4State::new(&mlp_sconv_w, h, taps, 1.0);

        for pos in 0..clen {
            let t = cursor + pos;
            let x = x_states[t].clone();
            let blocks = &block_states[t];

            let mut ins: [Vec<f32>; 3] = match &attn_q {
                None => [x.clone(), x.clone(), x.clone()],
                Some(aq) => {
                    if is_glob {
                        let mut r = attn_res_f32(aq, 3, h, blocks, &x, eps);
                        let v_in = r.remove(2);
                        let k_in = r.remove(1);
                        let q_in = r.remove(0);
                        [q_in, k_in, v_in]
                    } else {
                        let r0 = attn_res_f32(aq, 1, h, blocks, &x, eps).remove(0);
                        [r0.clone(), r0.clone(), r0]
                    }
                }
            };

            if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
                let m = &all_msgs[t][msg_slot];
                for (slot, (msg, ctrl)) in ins.iter_mut().zip(m.iter().zip(c.iter())) {
                    *slot = loop_gate_f32(slot, msg, &ctrl.0, &ctrl.1, &ctrl.2, cfg.gate_rank, eps);
                }
            }

            let (hq, hk, hv) = if let Some(norms) = &qkv_norms {
                (
                    rms_norm_f32(&ins[0], &norms[0], eps),
                    rms_norm_f32(&ins[1], &norms[1], eps),
                    rms_norm_f32(&ins[2], &norms[2], eps),
                )
            } else {
                let an = attn_norm.as_deref().unwrap_or(&[]);
                (
                    rms_norm_f32(&ins[0], an, eps),
                    rms_norm_f32(&ins[1], an, eps),
                    rms_norm_f32(&ins[2], an, eps),
                )
            };

            let tau = if is_glob {
                let ratio = ((pos + 1) as f64 / (cfg.log_scaling_n_floor.max(1) as f64)).max(1.0);
                1.0 + cfg.log_scaling_alpha * (ratio.p_ln() as f32)
            } else {
                1.0
            };

            let q_raw = matvec_f32(&hq, &wq, q_dim, h);
            let k_raw = matvec_f32(&hk, &wk, kv_dim, h);
            let v_raw = matvec_f32(&hv, &wv, kv_dim, h);

            if calib.is_some() {
                q_xs.push(hq.clone());
                k_xs.push(hk.clone());
                v_xs.push(hv.clone());
                q_ys.push(q_raw.clone());
                k_ys.push(k_raw.clone());
                v_ys.push(v_raw.clone());
            }

            let mut q: Vec<f32> = q_raw
                .iter()
                .zip(q_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut q, head_dim, cfg.qk_l2_clip_threshold);
            if tau != 1.0 {
                for v in &mut q {
                    *v *= tau;
                }
            }

            let mut k = if let Some(kc) = k_conv_glob.as_mut() {
                kc.step(&k_raw, &hk)
            } else {
                k_conv_loc.as_mut().expect("local k_sconv").step(&k_raw)
            };
            let mut v = if let Some(vc) = v_conv_glob.as_mut() {
                vc.step(&v_raw, &hv)
            } else {
                v_conv_loc.as_mut().expect("local v_sconv").step(&v_raw)
            };
            l2clip_heads_inplace(&mut k, head_dim, cfg.qk_l2_clip_threshold);
            if cfg.use_value_norm_no_gamma {
                rms_heads_no_gamma_inplace(&mut v, head_dim, eps);
            }

            let mut rs: Vec<f32> = matvec_f32(&hq, &wr, n_heads * d_rel, h)
                .iter()
                .zip(rel_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut rs, d_rel, cfg.rel_l2_clip_threshold);
            if tau != 1.0 {
                for rv in &mut rs {
                    *rv *= tau;
                }
            }
            let mut rel = vec![0.0f32; n_heads * rel_ext];
            for hi in 0..n_heads {
                let rsh = &rs[hi * d_rel..(hi + 1) * d_rel];
                let dst = &mut rel[hi * rel_ext..(hi + 1) * rel_ext];
                for (di, &rv) in rsh.iter().enumerate() {
                    let row = &rel_proj[di * rel_ext..(di + 1) * rel_ext];
                    for (d, &pv) in dst.iter_mut().zip(row.iter()) {
                        *d += rv * pv;
                    }
                }
            }
            let sink = matvec_f32(&hq, &sink_w, n_heads, h);

            let mut attn_out = attn_st.step(&q, k, v, &rel, &sink, pos);
            let gate_logits = matvec_f32(&hq, &gate_attn_w, q_dim, h);
            for (a, &g) in attn_out.iter_mut().zip(gate_logits.iter()) {
                *a *= sigmoid_f32(g);
            }
            let o_proj = matvec_f32(&attn_out, &wo, h, q_dim);
            if calib.is_some() {
                o_xs.push(attn_out);
                o_ys.push(o_proj.clone());
            }

            let c_out = ac.step(&o_proj);
            if boundary {
                block_states[t].push(rms_no_gamma_f32(&x, eps));
            }
            let res: Vec<f32> = if boundary {
                c_out
            } else {
                x.iter().zip(c_out.iter()).map(|(&a, &b)| a + b).collect()
            };

            let mut mi_in = attn_res_f32(&mlp_q, 1, h, &block_states[t], &res, eps).remove(0);
            if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
                let m3 = &all_msgs[t][msg_slot][3];
                mi_in = loop_gate_f32(&mi_in, m3, &c[3].0, &c[3].1, &c[3].2, cfg.gate_rank, eps);
            }

            let mlp_in = rms_norm_f32(&mi_in, &mlp_norm, eps);
            let routed = route_token_f32(
                &mlp_in,
                &router_w,
                router_bias.as_deref(),
                cfg.n_routed_experts,
                cfg.num_experts_per_tok,
                cfg.route_scale,
            );
            let mut moe_out = vec![0.0f32; h];
            for (eid, wt) in routed {
                if let std::collections::hash_map::Entry::Vacant(e) = expert_cache.entry(eid) {
                    e.insert(src.read_expert_weights(l, eid)?);
                }
                let (gw, uw, dw) = &expert_cache[&eid];
                let g = matvec_f32(&mlp_in, gw, mi, h);
                let u = matvec_f32(&mlp_in, uw, mi, h);
                let act =
                    softcap_swiglu_vec(&g, &u, cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
                let d = matvec_f32(&act, dw, h, mi);
                if calib.is_some() {
                    let mut gu = Vec::with_capacity(2 * mi);
                    gu.extend_from_slice(&g);
                    gu.extend_from_slice(&u);
                    exp_up_xs[eid].push(mlp_in.clone());
                    exp_up_ys[eid].push(gu);
                    exp_dn_xs[eid].push(act);
                    exp_dn_ys[eid].push(d.clone());
                }
                for (dst, &dv) in moe_out.iter_mut().zip(d.iter()) {
                    *dst += dv * wt;
                }
            }
            let mc_out = mc.step(&moe_out);
            x_states[t] = res
                .iter()
                .zip(mc_out.iter())
                .map(|(&a, &b)| a + b)
                .collect();
        }
        cursor += clen;
    }

    if let Some(cal) = calib {
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_q_proj"),
            &q_xs,
            &q_ys,
            q_dim,
            collect_inputs,
            hadamard_max_block,
        );
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_k_proj"),
            &k_xs,
            &k_ys,
            kv_dim,
            collect_inputs && (is_glob || cfg.is_in_loop(l)),
            hadamard_max_block,
        );
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_v_proj"),
            &v_xs,
            &v_ys,
            kv_dim,
            collect_inputs && (is_glob || cfg.is_in_loop(l)),
            hadamard_max_block,
        );
        merge_calib_proj(
            cal,
            &format!("layer_{l:02}_o_proj"),
            &o_xs,
            &o_ys,
            h,
            collect_inputs,
            hadamard_max_block,
        );
        for eid in 0..cfg.n_routed_experts {
            if !exp_up_xs[eid].is_empty() {
                merge_calib_proj(
                    cal,
                    &format!("layer_{l:02}_moe_e{eid:03}_gate_up"),
                    &exp_up_xs[eid],
                    &exp_up_ys[eid],
                    2 * mi,
                    collect_inputs,
                    hadamard_max_block,
                );
                merge_calib_proj(
                    cal,
                    &format!("layer_{l:02}_moe_e{eid:03}_down"),
                    &exp_dn_xs[eid],
                    &exp_dn_ys[eid],
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
            }
        }
    }

    Ok(())
}

/// Run the full unrolled `Inkling2Loop` FP32 forward pass over causal token chunks, returning
/// softcapped logits (retained when `total_tok <= 64`) and merged per-physical-layer calibration
/// data accumulated across ALL loop passes.
pub fn calibrate_inkling2_loop_fp32_chunks_rot<S: Inkling2LoopWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    max_layers: Option<usize>,
    collect_inputs: bool,
    hadamard_max_block: usize,
) -> Result<(Vec<Vec<f32>>, LlamaCalibData)> {
    if chunks.iter().all(|c| c.is_empty()) {
        return Err(EmitError::Other("empty calibration chunks".into()));
    }
    let cfg = src.config();
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let lo = cfg.core_start.min(n_layers);
    let hi = cfg.core_end.min(n_layers);

    let (_, embed) = src.read_embed_weight()?;
    let (_, embed_norm) = src.read_prefixed_f32("embed_norm.weight")?;
    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let mut x_states: Vec<Vec<f32>> = Vec::new();
    for ch in chunks {
        for &tid in *ch {
            if tid >= cfg.vocab_size {
                return Err(EmitError::Other(format!(
                    "token id {tid} out of range for vocab_size {}",
                    cfg.vocab_size
                )));
            }
            let row = &embed[tid * h..(tid + 1) * h];
            x_states.push(rms_norm_f32(row, &embed_norm, eps));
        }
    }
    drop(embed);
    let total_tok = x_states.len();
    let mut block_states: Vec<Vec<Vec<f32>>> = vec![Vec::new(); total_tok];
    let mut calib = LlamaCalibData::default();

    if lo < hi {
        for l in 0..lo {
            run_fp32_layer_pass(
                src,
                l,
                &chunk_lens,
                &mut x_states,
                &mut block_states,
                None,
                0,
                Some(&mut calib),
                collect_inputs,
                hadamard_max_block,
            )?;
        }
        let msg_q = src.read_msg_q()?;
        let core_len = hi - lo;
        let pre_x = x_states.clone();
        let pre_b = block_states.clone();
        let mut prev: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;

        for p in 0..cfg.num_passes.max(1) {
            x_states = pre_x.clone();
            block_states = pre_b.clone();
            let msgs_opt: Option<CrossPassMsgs> = if p > 0 {
                let pv = prev.as_ref().expect("previous pass state");
                Some(
                    pv.iter()
                        .map(|(pb, px)| {
                            compute_cross_pass_msgs_token(&msg_q, core_len, h, pb, px, eps)
                        })
                        .collect(),
                )
            } else {
                None
            };
            for (slot, l) in (lo..hi).enumerate() {
                run_fp32_layer_pass(
                    src,
                    l,
                    &chunk_lens,
                    &mut x_states,
                    &mut block_states,
                    msgs_opt.as_ref(),
                    slot,
                    Some(&mut calib),
                    collect_inputs,
                    hadamard_max_block,
                )?;
            }
            prev = Some(
                (0..total_tok)
                    .map(|t| {
                        let mid_b = block_states[t]
                            .get(pre_b[t].len() + 1)
                            .or_else(|| block_states[t].last())
                            .cloned()
                            .unwrap_or_else(|| rms_no_gamma_f32(&pre_x[t], eps));
                        (mid_b, x_states[t].clone())
                    })
                    .collect(),
            );
        }
        for l in hi..n_layers {
            run_fp32_layer_pass(
                src,
                l,
                &chunk_lens,
                &mut x_states,
                &mut block_states,
                None,
                0,
                Some(&mut calib),
                collect_inputs,
                hadamard_max_block,
            )?;
        }
    } else {
        for l in 0..n_layers {
            run_fp32_layer_pass(
                src,
                l,
                &chunk_lens,
                &mut x_states,
                &mut block_states,
                None,
                0,
                Some(&mut calib),
                collect_inputs,
                hadamard_max_block,
            )?;
        }
    }

    let (_, final_q) = src.read_prefixed_f32("attn_res.output_query")?;
    let final_norm = src.read_final_norm_weight()?;
    let lm_xns: Vec<Vec<f32>> = (0..total_tok)
        .map(|t| {
            let ar = attn_res_f32(&final_q, 1, h, &block_states[t], &x_states[t], eps).remove(0);
            rms_norm_f32(&ar, &final_norm, eps)
        })
        .collect();

    let (_, lm_w_full) = src.read_unembed_weight()?;
    let vocab_out = cfg.unpadded_vocab_size.min(lm_w_full.len() / h.max(1));
    let lm_w = &lm_w_full[..vocab_out * h];

    let retain_logits = total_tok <= 64;
    let mut all_logits = if retain_logits {
        Vec::with_capacity(total_tok)
    } else {
        Vec::new()
    };
    let mut lm_gmax = 1e-6f32;
    for x in &lm_xns {
        let mut y = matvec_f32(x, lm_w, vocab_out, h);
        let x_peak = x.iter().fold(1e-7f32, |m, &v| m.max(v.abs()));
        let y_peak = y.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        lm_gmax = lm_gmax.max(y_peak / x_peak);
        if retain_logits {
            for v in &mut y {
                *v = softcap_f32(*v, cfg.final_logit_softcapping);
            }
            all_logits.push(y);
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
// Compiler: Inkling2Loop -> .mxqpack (24 Physical Layers + 4-Bank DDR MoE Slabs)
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
    let prm = prm.ok_or_else(|| EmitError::Other("compiled expert MXQ missing @PRM blob".into()))?;
    Ok((by_bank, prm))
}

/// Compile an `Inkling2Loop` model into a verified `.mxqpack` (`MXQP` v2) bundle.
/// Physical layers `0..n_layers` are compiled ONCE (weights shared across all middle-loop passes)
/// alongside compact FP16/FP32 host attention auxiliaries and 4-bank DDR MoE expert slabs.
pub fn compile_inkling2_loop_to_mxqpack_calibrated<S: Inkling2LoopWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = src.config();
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let mi = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let taps = cfg.sconv_kernel_size;
    let rank = cfg.gate_rank;
    let oc_shards = opts.oc_shards.max(1);

    let pack_uses_a16 = cfg.emits_any_a16(opts);
    check_a16_calib_entry(pack_uses_a16, opts.allow_uncalibrated_a16, calib)?;

    let mut builder = MxqPackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);

    struct CompileAcc {
        subgraphs_emitted: usize,
        total_npu_weight_bytes: u64,
        components: Vec<ArchComponentRef>,
        quant_layers: Vec<LayerQuantMeta>,
        observed_bits: BTreeSet<u8>,
    }
    let mut acc = CompileAcc {
        subgraphs_emitted: 0,
        total_npu_weight_bytes: 0,
        components: Vec::new(),
        quant_layers: Vec::new(),
        observed_bits: BTreeSet::new(),
    };
    let mut host_tensors_emitted = 0usize;

    // 1. Q8 host embeddings + embed_norm + attn_res output_query + cross-pass msg_q.
    let (_, embed_f32) = src.read_embed_weight()?;
    let (emb_q8, emb_scales) = quantize_embed_rows_q8(&embed_f32, cfg.vocab_size, h);
    drop(embed_f32);
    builder
        .add_host_tensor(
            "embed_tokens",
            HostTensorDtype::Q8,
            vec![cfg.vocab_size as u64, h as u64],
            &emb_q8,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_host_tensor(
            "embed_tokens_scales",
            HostTensorDtype::Fp32,
            vec![cfg.vocab_size as u64],
            &f32_slice_to_le_bytes(&emb_scales),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let (_, embed_norm) = src.read_prefixed_f32("embed_norm.weight")?;
    builder
        .add_host_tensor(
            "embed_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&embed_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let (_, final_q) = src.read_prefixed_f32("attn_res.output_query")?;
    builder
        .add_host_tensor(
            "attn_res_output_query",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_q),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 4;

    let core_len = cfg.core_len();
    if core_len > 0 {
        let msg_q = src.read_msg_q()?;
        builder
            .add_host_tensor(
                "middle_cycle_msg_q",
                HostTensorDtype::Fp32,
                vec![core_len as u64, 4, h as u64],
                &f32_slice_to_le_bytes(&msg_q),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;
    }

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
        host_tensors_emitted += 1;
    }

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::SmoothQuant { .. } => QuantMethodTag::SmoothQuant,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
    };

    let quantize_w = |w_f32: &[f32], oc: usize, ic: usize, bits: u8, calib_key: &str| {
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

        let qw = quantize_w(&w_f32, oc, ic, bits, calib_key);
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
        for (si, &(oc_start, oc_len)) in shard_ranges.iter().enumerate() {
            let shard_name = if is_sharded {
                format!("{proj_name}_s{si}")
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
                core_mode: if opts.decode_global4 && opts.core_mode == CoreMode::Global8 {
                    CoreMode::Global4
                } else {
                    opts.core_mode
                },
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

    let core_mode = if opts.decode_global4 && opts.core_mode == CoreMode::Global8 {
        CoreMode::Global4
    } else {
        opts.core_mode
    };

    // 2. Compile each physical layer ONCE (`0..n_layers`).
    for l in 0..n_layers {
        let is_glob = cfg.is_global(l);

        // Block Attention Residuals queries.
        if l > 0 {
            let (_, aq) = src.read_prefixed_f32(&format!("attn_res.attn_queries.{}", l - 1))?;
            let shape = if is_glob {
                vec![3, h as u64]
            } else {
                vec![h as u64]
            };
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_attn_res_attn_q"),
                    HostTensorDtype::Fp32,
                    shape,
                    &f32_slice_to_le_bytes(&aq),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }
        let (_, mq) = src.read_prefixed_f32(&format!("attn_res.mlp_queries.{l}"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_attn_res_mlp_q"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&mq),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        // Cross-pass loop controllers (compact FP16 host tensors on looped layers).
        if cfg.is_in_loop(l) {
            let ctrls = src.read_controllers(l)?;
            for (idx, cname) in CTRL_NAMES.iter().enumerate() {
                let (down, forget, gain) = &ctrls[idx];
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_ctrl_{cname}_down"),
                        HostTensorDtype::Fp16,
                        vec![rank as u64, (2 * h) as u64],
                        &f32_slice_to_f16_le_bytes(down),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_ctrl_{cname}_forget"),
                        HostTensorDtype::Fp16,
                        vec![h as u64, rank as u64],
                        &f32_slice_to_f16_le_bytes(forget),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_ctrl_{cname}_gain"),
                        HostTensorDtype::Fp16,
                        vec![h as u64, rank as u64],
                        &f32_slice_to_f16_le_bytes(gain),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 3;
            }
        }

        // Pre-attention RMSNorm(s).
        if is_glob {
            for ch in ["q", "k", "v"] {
                let (_, nw) = src.read_prefixed_f32(&format!("layers.{l}.{ch}_input_norm.weight"))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_input_norm"),
                        HostTensorDtype::Fp32,
                        vec![h as u64],
                        &f32_slice_to_le_bytes(&nw),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
        } else {
            let (_, nw) = src.read_prefixed_f32(&format!("layers.{l}.attn_norm.weight"))?;
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_attn_norm"),
                    HostTensorDtype::Fp32,
                    vec![h as u64],
                    &f32_slice_to_le_bytes(&nw),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }

        // Attention NPU projections: fuse QKV only on non-looped local layers when requested.
        if cfg.can_fuse_qkv(l, opts.fuse_qkv_mlp) {
            let (_, qw) = src.read_prefixed_f32(&format!("layers.{l}.attn.wq_du.weight"))?;
            let (_, kw) = src.read_prefixed_f32(&format!("layers.{l}.attn.wk_dv.weight"))?;
            let (_, vw) = src.read_prefixed_f32(&format!("layers.{l}.attn.wv_dv.weight"))?;
            let mut w_qkv = Vec::with_capacity((q_dim + 2 * kv_dim) * h);
            w_qkv.extend_from_slice(&qw);
            w_qkv.extend_from_slice(&kw);
            w_qkv.extend_from_slice(&vw);
            let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                let vo = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
                if qo.len() == q_dim && ko.len() == kv_dim && vo.len() == kv_dim {
                    let mut all = Vec::with_capacity(q_dim + 2 * kv_dim);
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
                q_dim + 2 * kv_dim,
                h,
                opts.effective_bits_for(Some(l), "qkv_proj"),
                fused_out.as_deref(),
                false,
            )?;
        } else {
            for (proj, ckpt_leaf, dim) in [
                ("q_proj", "wq_du", q_dim),
                ("k_proj", "wk_dv", kv_dim),
                ("v_proj", "wv_dv", kv_dim),
            ] {
                let (_, w) = src.read_prefixed_f32(&format!("layers.{l}.attn.{ckpt_leaf}.weight"))?;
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

        // Compact host attention auxiliaries (zero extra NPU DRAM or Rule-5b tuples).
        let (_, q_clip) = src.read_prefixed_f32(&format!("layers.{l}.attn.q_l2_clip.scale"))?;
        let (_, rel_clip) = src.read_prefixed_f32(&format!("layers.{l}.attn.rel_l2_clip.scale"))?;
        let (_, wr) = src.read_prefixed_f32(&format!("layers.{l}.attn.wr_du.weight"))?;
        let (_, rel_proj) = src.read_prefixed_f32(&format!("layers.{l}.attn.rel_logits_proj.proj"))?;
        let (_, sink_w) = src.read_prefixed_f32(&format!("layers.{l}.attn.attn_sink_proj.weight"))?;
        let (_, gate_w) = src.read_prefixed_f32(&format!("layers.{l}.attn.gate_attn.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_q_l2_clip_scale"),
                HostTensorDtype::Fp32,
                vec![n_heads as u64, cfg.head_dim as u64],
                &f32_slice_to_le_bytes(&q_clip),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_rel_l2_clip_scale"),
                HostTensorDtype::Fp32,
                vec![n_heads as u64, d_rel as u64],
                &f32_slice_to_le_bytes(&rel_clip),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_wr_du"),
                HostTensorDtype::Fp16,
                vec![(n_heads * d_rel) as u64, h as u64],
                &f32_slice_to_f16_le_bytes(&wr),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_rel_logits_proj"),
                HostTensorDtype::Fp32,
                vec![d_rel as u64, rel_ext as u64],
                &f32_slice_to_le_bytes(&rel_proj),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_attn_sink_proj"),
                HostTensorDtype::Fp32,
                vec![n_heads as u64, h as u64],
                &f32_slice_to_le_bytes(&sink_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_gate_attn"),
                HostTensorDtype::Fp16,
                vec![q_dim as u64, h as u64],
                &f32_slice_to_f16_le_bytes(&gate_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 6;

        if is_glob {
            for ch in ["k", "v"] {
                let (_, sw) = src.read_prefixed_f32(&format!("layers.{l}.attn.{ch}_sconv.static_w"))?;
                let (_, wp) =
                    src.read_prefixed_f32(&format!("layers.{l}.attn.{ch}_sconv.weight_proj"))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_sconv_static"),
                        HostTensorDtype::Fp32,
                        vec![taps as u64, kv_dim as u64],
                        &f32_slice_to_le_bytes(&sw),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_sconv_proj"),
                        HostTensorDtype::Fp32,
                        vec![(n_kv * taps) as u64, h as u64],
                        &f32_slice_to_le_bytes(&wp),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 2;
            }
        } else {
            for ch in ["k", "v"] {
                let (_, w) = src.read_prefixed_f32(&format!("layers.{l}.attn.{ch}_sconv.weight"))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_{ch}_sconv"),
                        HostTensorDtype::Fp32,
                        vec![kv_dim as u64, taps as u64],
                        &f32_slice_to_le_bytes(&w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
        }

        let (_, ow) = src.read_prefixed_f32(&format!("layers.{l}.attn.wo_ud.weight"))?;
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

        let (_, ac_w) = src.read_prefixed_f32(&format!("layers.{l}.attn_sconv.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_attn_sconv"),
                HostTensorDtype::Fp32,
                vec![h as u64, taps as u64],
                &f32_slice_to_le_bytes(&ac_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let (_, mlp_norm) = src.read_prefixed_f32(&format!("layers.{l}.mlp_norm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_mlp_norm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&mlp_norm),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let (_, mc_w) = src.read_prefixed_f32(&format!("layers.{l}.mlp_sconv.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_mlp_sconv"),
                HostTensorDtype::Fp32,
                vec![h as u64, taps as u64],
                &f32_slice_to_le_bytes(&mc_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 3;

        // MoE router + 4-bank DDR dynamic expert slabs (compiled once per physical layer!).
        let (router_w, router_bias) = src.read_router_weights(l)?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_moe_router_w"),
                HostTensorDtype::Fp32,
                vec![cfg.n_routed_experts as u64, h as u64],
                &f32_slice_to_le_bytes(&router_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;
        if let Some(bias) = &router_bias {
            builder
                .add_host_tensor(
                    format!("layer_{l:02}_moe_router_bias"),
                    HostTensorDtype::Fp32,
                    vec![cfg.n_routed_experts as u64],
                    &f32_slice_to_le_bytes(bias),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            host_tensors_emitted += 1;
        }

        let up_bits = opts.effective_bits_for(Some(l), "moe_gate_up_proj");
        let dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
        acc.observed_bits.insert(up_bits);
        acc.observed_bits.insert(dn_bits);

        let (up_in_b, up_out_b) = opts.effective_act_bits_for("moe_gate_up_proj");
        let (dn_in_b, dn_out_b) = opts.effective_act_bits_for("moe_down_proj");
        if up_bits == 6 && up_in_b != 16 {
            return Err(EmitError::Other(
                "moe_gate_up_proj W6 requires 16-bit input activations".into(),
            ));
        }
        if dn_bits == 6 && dn_in_b != 16 {
            return Err(EmitError::Other(
                "moe_down_proj W6 requires 16-bit input activations".into(),
            ));
        }
        if up_in_b == 16 || up_out_b == 16 || dn_in_b == 16 || dn_out_b == 16 {
            builder.require_a16_activations();
        }
        if up_bits == 6 || dn_bits == 6 {
            builder.require_w6_planes();
        }

        let up_knobs = opts
            .knobs
            .with_act_bits(up_in_b, up_out_b)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());
        let dn_knobs = opts
            .knobs
            .with_act_bits(dn_in_b, dn_out_b)
            .with_o16_headroom_log2(opts.o16_out_headroom.log2());

        let mut up_weg_slabs: [Vec<u8>; MAX_DDR_BANKS] = Default::default();
        let mut up_weg_per = [0usize; MAX_DDR_BANKS];
        let mut up_prm_slab: Vec<u8> = Vec::new();
        let mut up_prm_per = 0usize;
        let mut up_out_scales_all: Vec<f32> = Vec::new();
        let mut up_max_w_l2_all: Vec<f32> = Vec::with_capacity(cfg.n_routed_experts);
        let mut up_tmpl_bytes: Option<Vec<u8>> = None;

        let mut dn_weg_slabs: [Vec<u8>; MAX_DDR_BANKS] = Default::default();
        let mut dn_weg_per = [0usize; MAX_DDR_BANKS];
        let mut dn_prm_slab: Vec<u8> = Vec::new();
        let mut dn_prm_per = 0usize;
        let mut dn_out_scales_all: Vec<f32> = Vec::new();
        let mut dn_max_w_l2_all: Vec<f32> = Vec::with_capacity(cfg.n_routed_experts);
        let mut dn_tmpl_bytes: Option<Vec<u8>> = None;

        for e in 0..cfg.n_routed_experts {
            let (gw, uw, mut dw) = src.read_expert_weights(l, e)?;
            let mut gu_w = Vec::with_capacity(2 * mi * h);
            gu_w.extend_from_slice(&gw);
            gu_w.extend_from_slice(&uw);
            if opts.hadamard_max_block > 1 {
                let hblk = opts.hadamard_max_block;
                gu_w.par_chunks_mut(h)
                    .for_each(|row| fwht_blocks_inplace(row, hblk));
                dw.par_chunks_mut(mi)
                    .for_each(|row| fwht_blocks_inplace(row, hblk));
            }

            // 1) Up (gate_up) expert projection: (2 * mi) x h.
            let up_ckey = format!("layer_{l:02}_moe_e{e:03}_gate_up");
            let up_qw = quantize_w(&gu_w, 2 * mi, h, up_bits, &up_ckey);
            let up_w_rms = matrix_row_rms(&gu_w, 2 * mi, h);
            drop(gu_w);
            let up_in_scale = if up_bits == 6 {
                1.0f32 / ARIES_W6_A16_CODE_MAX as f32
            } else if up_in_b == 16 {
                1.0f32 / 32_639.0f32
            } else {
                1.0f32 / 127.0f32
            };
            let up_raw_scales = calib
                .and_then(|c| c.out_scales.get(&up_ckey))
                .filter(|v| v.len() == 2 * mi);
            let up_eff_scales: Vec<f32> = match up_raw_scales {
                Some(v) if up_out_b == 16 => v
                    .iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect(),
                Some(v) => v.clone(),
                None if up_out_b == 16 => {
                    vec![o16_fallback_step(up_w_rms, opts.o16_out_headroom); 2 * mi]
                }
                None => vec![(up_w_rms * 3.0 / 127.0).max(1e-6); 2 * mi],
            };
            let up_name = format!("layer_{l:02}_moe_gate_up_g0_tmpl");
            let up_spec = AriesGemmSpec {
                name: &up_name,
                m: 1,
                k: h,
                n: 2 * mi,
                bits: up_bits,
                w_q: &up_qw.qdata,
                w_scales: &up_qw.scales,
                bias: None,
                in_scale: up_in_scale,
                out_scale: up_eff_scales[0],
                out_scales: Some(&up_eff_scales),
                mxq_version: opts.mxq_version,
                core_mode,
                knobs: up_knobs,
            };
            let up_mxq = compile_aries_gemm(&up_spec)?;
            if e == 0 {
                let rep = validate_container(&up_mxq);
                if !rep.is_ok() {
                    return Err(EmitError::Other(format!(
                        "MoE template '{up_name}' failed validation: {:?}",
                        rep.errors().collect::<Vec<_>>()
                    )));
                }
                up_tmpl_bytes = Some(up_mxq.to_bytes());
            }
            let up_w_l2 = CachedAriesLinear::from_mxq(&up_mxq)
                .map(|c| c.max_w_l2)
                .unwrap_or(0.0);
            let (banks, prm) = extract_mxq_weg_prm_by_bank(&up_mxq)?;
            for b in 0..MAX_DDR_BANKS {
                if let Some(bytes) = banks[b].as_ref() {
                    if e == 0 {
                        up_weg_per[b] = bytes.len();
                    } else if bytes.len() != up_weg_per[b] {
                        return Err(EmitError::Other(format!(
                            "layer {l} expert {e} up bank {b} @WEG size mismatch"
                        )));
                    }
                    up_weg_slabs[b].extend_from_slice(bytes);
                }
            }
            if e == 0 {
                up_prm_per = prm.len();
            } else if prm.len() != up_prm_per {
                return Err(EmitError::Other(format!(
                    "layer {l} expert {e} up @PRM size mismatch"
                )));
            }
            up_prm_slab.extend_from_slice(&prm);
            up_out_scales_all.extend_from_slice(&up_eff_scales);
            up_max_w_l2_all.push(up_w_l2);
            acc.total_npu_weight_bytes += ((2 * mi * h) as u64 * u64::from(up_bits)) / 8;

            // 2) Down expert projection: h x mi.
            let dn_ckey = format!("layer_{l:02}_moe_e{e:03}_down");
            let dn_qw = quantize_w(&dw, h, mi, dn_bits, &dn_ckey);
            let dn_w_rms = matrix_row_rms(&dw, h, mi);
            drop(dw);
            let dn_in_scale = if dn_bits == 6 {
                1.0f32 / ARIES_W6_A16_CODE_MAX as f32
            } else if dn_in_b == 16 {
                1.0f32 / 32_639.0f32
            } else {
                1.0f32 / 127.0f32
            };
            let dn_raw_scales = calib
                .and_then(|c| c.out_scales.get(&dn_ckey))
                .filter(|v| v.len() == h);
            let dn_eff_scales: Vec<f32> = match dn_raw_scales {
                Some(v) if dn_out_b == 16 => v
                    .iter()
                    .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                    .collect(),
                Some(v) => v.clone(),
                None if dn_out_b == 16 => {
                    vec![o16_fallback_step(dn_w_rms, opts.o16_out_headroom); h]
                }
                None => vec![(dn_w_rms * 3.0 / 127.0).max(1e-6); h],
            };
            let dn_name = format!("layer_{l:02}_moe_down_g0_tmpl");
            let dn_spec = AriesGemmSpec {
                name: &dn_name,
                m: 1,
                k: mi,
                n: h,
                bits: dn_bits,
                w_q: &dn_qw.qdata,
                w_scales: &dn_qw.scales,
                bias: None,
                in_scale: dn_in_scale,
                out_scale: dn_eff_scales[0],
                out_scales: Some(&dn_eff_scales),
                mxq_version: opts.mxq_version,
                core_mode,
                knobs: dn_knobs,
            };
            let dn_mxq = compile_aries_gemm(&dn_spec)?;
            if e == 0 {
                let rep = validate_container(&dn_mxq);
                if !rep.is_ok() {
                    return Err(EmitError::Other(format!(
                        "MoE template '{dn_name}' failed validation: {:?}",
                        rep.errors().collect::<Vec<_>>()
                    )));
                }
                dn_tmpl_bytes = Some(dn_mxq.to_bytes());
            }
            let dn_w_l2 = CachedAriesLinear::from_mxq(&dn_mxq)
                .map(|c| c.max_w_l2)
                .unwrap_or(0.0);
            let (banks, prm) = extract_mxq_weg_prm_by_bank(&dn_mxq)?;
            for b in 0..MAX_DDR_BANKS {
                if let Some(bytes) = banks[b].as_ref() {
                    if e == 0 {
                        dn_weg_per[b] = bytes.len();
                    } else if bytes.len() != dn_weg_per[b] {
                        return Err(EmitError::Other(format!(
                            "layer {l} expert {e} down bank {b} @WEG size mismatch"
                        )));
                    }
                    dn_weg_slabs[b].extend_from_slice(bytes);
                }
            }
            if e == 0 {
                dn_prm_per = prm.len();
            } else if prm.len() != dn_prm_per {
                return Err(EmitError::Other(format!(
                    "layer {l} expert {e} down @PRM size mismatch"
                )));
            }
            dn_prm_slab.extend_from_slice(&prm);
            dn_out_scales_all.extend_from_slice(&dn_eff_scales);
            dn_max_w_l2_all.push(dn_w_l2);
            acc.total_npu_weight_bytes += ((h * mi) as u64 * u64::from(dn_bits)) / 8;
        }

        let expert_ids: Vec<usize> = (0..cfg.n_routed_experts).collect();
        let up_tmpl_entry = format!("layer_{l:02}_moe_gate_up_g0_tmpl.mxq");
        builder
            .add_mxq_subgraph(&up_tmpl_entry, up_tmpl_bytes.as_deref().unwrap_or(&[]))
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.subgraphs_emitted += 1;

        let mut up_weg_entries: [Option<String>; MAX_DDR_BANKS] = [None, None, None, None];
        for b in 0..MAX_DDR_BANKS {
            if up_weg_per[b] > 0 {
                let ename = format!("layer_{l:02}_moe_gate_up_g0_weg_b{b}");
                builder
                    .add_host_tensor(
                        &ename,
                        HostTensorDtype::RawBytes,
                        vec![up_weg_slabs[b].len() as u64],
                        &up_weg_slabs[b],
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
                up_weg_entries[b] = Some(ename);
            }
        }
        let up_prm_entry = format!("layer_{l:02}_moe_gate_up_g0_prm");
        builder
            .add_host_tensor(
                &up_prm_entry,
                HostTensorDtype::RawBytes,
                vec![up_prm_slab.len() as u64],
                &up_prm_slab,
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let up_scales_entry = format!("layer_{l:02}_moe_gate_up_g0_out_scales");
        builder
            .add_host_tensor(
                &up_scales_entry,
                HostTensorDtype::Fp32,
                vec![up_out_scales_all.len() as u64],
                &f32_slice_to_le_bytes(&up_out_scales_all),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let up_l2_entry = format!("layer_{l:02}_moe_gate_up_g0_max_w_l2");
        builder
            .add_host_tensor(
                &up_l2_entry,
                HostTensorDtype::Fp32,
                vec![up_max_w_l2_all.len() as u64],
                &f32_slice_to_le_bytes(&up_max_w_l2_all),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 3;

        let dn_tmpl_entry = format!("layer_{l:02}_moe_down_g0_tmpl.mxq");
        builder
            .add_mxq_subgraph(&dn_tmpl_entry, dn_tmpl_bytes.as_deref().unwrap_or(&[]))
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.subgraphs_emitted += 1;

        let mut dn_weg_entries: [Option<String>; MAX_DDR_BANKS] = [None, None, None, None];
        for b in 0..MAX_DDR_BANKS {
            if dn_weg_per[b] > 0 {
                let ename = format!("layer_{l:02}_moe_down_g0_weg_b{b}");
                builder
                    .add_host_tensor(
                        &ename,
                        HostTensorDtype::RawBytes,
                        vec![dn_weg_slabs[b].len() as u64],
                        &dn_weg_slabs[b],
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
                dn_weg_entries[b] = Some(ename);
            }
        }
        let dn_prm_entry = format!("layer_{l:02}_moe_down_g0_prm");
        builder
            .add_host_tensor(
                &dn_prm_entry,
                HostTensorDtype::RawBytes,
                vec![dn_prm_slab.len() as u64],
                &dn_prm_slab,
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let dn_scales_entry = format!("layer_{l:02}_moe_down_g0_out_scales");
        builder
            .add_host_tensor(
                &dn_scales_entry,
                HostTensorDtype::Fp32,
                vec![dn_out_scales_all.len() as u64],
                &f32_slice_to_le_bytes(&dn_out_scales_all),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let dn_l2_entry = format!("layer_{l:02}_moe_down_g0_max_w_l2");
        builder
            .add_host_tensor(
                &dn_l2_entry,
                HostTensorDtype::Fp32,
                vec![dn_max_w_l2_all.len() as u64],
                &f32_slice_to_le_bytes(&dn_max_w_l2_all),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 3;

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: cfg.n_routed_experts,
            top_k: cfg.num_experts_per_tok,
            moe_intermediate_size: mi,
            shared_intermediate_size: 0,
            routed_scaling_factor: cfg.route_scale,
            norm_topk_prob: true,
            scoring: "sigmoid_with_bias_top_k".to_string(),
            activation: serde_json::json!({
                "kind": "swiglu_softcap",
                "gate_softcap": cfg.mlp_gate_softcap,
                "up_softcap": cfg.mlp_up_softcap,
            }),
            up_bank: MoeBankMeta {
                k: h,
                n: 2 * mi,
                groups: vec![MoeGroupMeta {
                    bits: up_bits,
                    template_mxq: up_tmpl_entry,
                    expert_ids: expert_ids.clone(),
                    weg_entries: up_weg_entries,
                    weg_per_expert_bytes: up_weg_per,
                    prm_entry: up_prm_entry,
                    prm_per_expert_bytes: up_prm_per,
                    out_scales_entry: up_scales_entry,
                    out_scales_per_expert: 2 * mi,
                    max_w_l2_entry: up_l2_entry,
                }],
            },
            down_bank: MoeBankMeta {
                k: mi,
                n: h,
                groups: vec![MoeGroupMeta {
                    bits: dn_bits,
                    template_mxq: dn_tmpl_entry,
                    expert_ids,
                    weg_entries: dn_weg_entries,
                    weg_per_expert_bytes: dn_weg_per,
                    prm_entry: dn_prm_entry,
                    prm_per_expert_bytes: dn_prm_per,
                    out_scales_entry: dn_scales_entry,
                    out_scales_per_expert: h,
                    max_w_l2_entry: dn_l2_entry,
                }],
            },
        };
        let meta_bytes = serde_json::to_vec_pretty(&moe_meta)
            .map_err(|e| EmitError::Other(format!("serializing MoE meta: {e}")))?;
        builder
            .add_config(format!("layer_{l:02}_moe_meta.json"), &meta_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        acc.quant_layers.push(LayerQuantMeta {
            name: format!("layer_{l:02}_moe_gate_up_proj"),
            weight_bits: up_bits,
            act_bits: up_in_b,
            group_size: 0,
            method: method_tag,
            scales: Vec::new(),
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (up_bits == 6).then_some(W6PlanesMeta {
                k: h as u32,
                factor: ARIES_W6_PLANE_FACTOR as u32,
                a16_code_max: ARIES_W6_A16_CODE_MAX as u32,
            }),
        });
        acc.quant_layers.push(LayerQuantMeta {
            name: format!("layer_{l:02}_moe_down_proj"),
            weight_bits: dn_bits,
            act_bits: dn_in_b,
            group_size: 0,
            method: method_tag,
            scales: Vec::new(),
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: (dn_bits == 6).then_some(W6PlanesMeta {
                k: mi as u32,
                factor: ARIES_W6_PLANE_FACTOR as u32,
                a16_code_max: ARIES_W6_A16_CODE_MAX as u32,
            }),
        });
    }

    // 3. Final norm + unpadded lm_head.
    let final_norm = src.read_final_norm_weight()?;
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 1;

    let (_, mut lm_w) = src.read_unembed_weight()?;
    let vocab_out = cfg.unpadded_vocab_size.min(lm_w.len() / h.max(1));
    lm_w.truncate(vocab_out * h);
    compile_static_proj(
        &mut builder,
        &mut acc,
        "lm_head",
        "lm_head",
        "lm_head",
        lm_w,
        vocab_out,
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

    let mut arch = XyloArch::new(ArchFamily::Inkling2Loop);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(mi as u32);
    arch.vocab_size = Some(vocab_out as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(n_heads as u32);
    arch.num_key_value_heads = Some(n_kv as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rms_norm_eps = Some(f64::from(cfg.rms_norm_eps));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    arch.num_experts = Some(cfg.n_routed_experts as u32);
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
        host_tensors_emitted,
        total_npu_weight_bytes: acc.total_npu_weight_bytes,
        mxqpack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: opts.lm_head_bits,
    };
    Ok((pack_bytes, summary))
}

// ============================================================================
// Evaluation: Exact FP32 Reference vs Packed ARIES Hardware-Sim (Full Looped Passes)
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

fn load_pack_proj_shards(reader: &MxqPackReader<'_>, base: &str) -> Result<Vec<SimShard>> {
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
    for si in 0..64 {
        let name = format!("{base}_s{si}.mxq");
        if !reader.manifest.entries.iter().any(|e| e.name == name) {
            break;
        }
        out.push(parse_one(&name)?);
    }
    if out.is_empty() {
        return Err(EmitError::Other(format!("projection '{base}' missing")));
    }
    Ok(out)
}

fn load_pack_bank_experts(
    reader: &MxqPackReader<'_>,
    bank: &MoeBankMeta,
    num_experts: usize,
) -> Result<Vec<CachedAriesLinear>> {
    let mut experts: Vec<Option<CachedAriesLinear>> = (0..num_experts).map(|_| None).collect();
    for g in &bank.groups {
        let tmpl_raw = reader
            .read_entry(&g.template_mxq)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let tmpl = MxqFile::parse(&tmpl_raw)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", g.template_mxq)))?;
        let mut bank_bufs: [Option<Vec<u8>>; MAX_DDR_BANKS] = [None, None, None, None];
        for b in 0..MAX_DDR_BANKS {
            if let Some(ename) = &g.weg_entries[b] {
                bank_bufs[b] = Some(
                    reader
                        .read_entry(ename)
                        .map_err(|e| EmitError::Other(e.to_string()))?,
                );
            }
        }
        let prm_all = reader
            .read_entry(&g.prm_entry)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let scales_all = decode_host_tensor_f32(reader, &g.out_scales_entry)?;
        for (slot, &eid) in g.expert_ids.iter().enumerate() {
            let mut slices: [Option<&[u8]>; MAX_DDR_BANKS] = [None; MAX_DDR_BANKS];
            for b in 0..MAX_DDR_BANKS {
                let per = g.weg_per_expert_bytes[b];
                if per > 0
                    && let Some(buf) = &bank_bufs[b]
                {
                    slices[b] = Some(&buf[slot * per..(slot + 1) * per]);
                }
            }
            let prm_s =
                &prm_all[slot * g.prm_per_expert_bytes..(slot + 1) * g.prm_per_expert_bytes];
            let sc_s =
                &scales_all[slot * g.out_scales_per_expert..(slot + 1) * g.out_scales_per_expert];
            experts[eid] = Some(build_expert_sim_linear(&tmpl, &slices, prm_s, sc_s)?);
        }
    }
    experts
        .into_iter()
        .enumerate()
        .map(|(eid, e)| e.ok_or_else(|| EmitError::Other(format!("missing expert {eid}"))))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_sim_layer_pass(
    reader: &MxqPackReader<'_>,
    cfg: &Inkling2LoopConfig,
    l: usize,
    chunk_lens: &[usize],
    x_states: &mut [Vec<f32>],
    block_states: &mut [Vec<Vec<f32>>],
    pass_msgs: Option<&CrossPassMsgs>,
    msg_slot: usize,
    hadamard_blk: usize,
) -> Result<()> {
    let h = cfg.hidden_size;
    let mi = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let head_dim = cfg.head_dim;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let taps = cfg.sconv_kernel_size;
    let eps = cfg.rms_norm_eps;
    let is_glob = cfg.is_global(l);
    let total_tok = x_states.len();

    let attn_q = if l > 0 {
        Some(decode_host_tensor_f32(
            reader,
            &format!("layer_{l:02}_attn_res_attn_q"),
        )?)
    } else {
        None
    };
    let mlp_q = decode_host_tensor_f32(reader, &format!("layer_{l:02}_attn_res_mlp_q"))?;
    let ctrls: Option<[CtrlTriplet; 4]> = if pass_msgs.is_some() {
        let mut arr: [CtrlTriplet; 4] = Default::default();
        for (idx, cname) in CTRL_NAMES.iter().enumerate() {
            arr[idx] = (
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_ctrl_{cname}_down"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_ctrl_{cname}_forget"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_ctrl_{cname}_gain"))?,
            );
        }
        Some(arr)
    } else {
        None
    };

    let (attn_norm, qkv_norms) = if is_glob {
        (
            None,
            Some([
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_q_input_norm"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_k_input_norm"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_v_input_norm"))?,
            ]),
        )
    } else {
        (
            Some(decode_host_tensor_f32(
                reader,
                &format!("layer_{l:02}_attn_norm"),
            )?),
            None,
        )
    };

    // Build pre-attention normalized inputs across all tokens.
    let mut hq_raw = Vec::with_capacity(total_tok);
    let mut hk_raw = Vec::with_capacity(total_tok);
    let mut hv_raw = Vec::with_capacity(total_tok);
    for t in 0..total_tok {
        let x = &x_states[t];
        let blocks = &block_states[t];
        let mut ins: [Vec<f32>; 3] = match &attn_q {
            None => [x.clone(), x.clone(), x.clone()],
            Some(aq) => {
                if is_glob {
                    let mut r = attn_res_f32(aq, 3, h, blocks, x, eps);
                    let v_in = r.remove(2);
                    let k_in = r.remove(1);
                    let q_in = r.remove(0);
                    [q_in, k_in, v_in]
                } else {
                    let r0 = attn_res_f32(aq, 1, h, blocks, x, eps).remove(0);
                    [r0.clone(), r0.clone(), r0]
                }
            }
        };
        if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
            let m = &all_msgs[t][msg_slot];
            for (slot, (msg, ctrl)) in ins.iter_mut().zip(m.iter().zip(c.iter())) {
                *slot = loop_gate_f32(slot, msg, &ctrl.0, &ctrl.1, &ctrl.2, cfg.gate_rank, eps);
            }
        }
        let (hq, hk, hv) = if let Some(norms) = &qkv_norms {
            (
                rms_norm_f32(&ins[0], &norms[0], eps),
                rms_norm_f32(&ins[1], &norms[1], eps),
                rms_norm_f32(&ins[2], &norms[2], eps),
            )
        } else {
            let an = attn_norm.as_deref().unwrap_or(&[]);
            (
                rms_norm_f32(&ins[0], an, eps),
                rms_norm_f32(&ins[1], an, eps),
                rms_norm_f32(&ins[2], an, eps),
            )
        };
        hq_raw.push(hq);
        hk_raw.push(hk);
        hv_raw.push(hv);
    }

    let hq_rot = if hadamard_blk > 1 {
        fwht_vecs(&hq_raw, hadamard_blk)
    } else {
        hq_raw.clone()
    };
    let hk_rot = if hadamard_blk > 1 {
        fwht_vecs(&hk_raw, hadamard_blk)
    } else {
        hk_raw.clone()
    };
    let hv_rot = if hadamard_blk > 1 {
        fwht_vecs(&hv_raw, hadamard_blk)
    } else {
        hv_raw.clone()
    };

    let (qs, ks, vs) =
        if let Ok(qkv_s) = load_pack_proj_shards(reader, &format!("layer_{l:02}_qkv_proj")) {
            let qkvs = run_shards_batch(&qkv_s, &hq_rot)?;
            let mut qs = Vec::with_capacity(total_tok);
            let mut ks = Vec::with_capacity(total_tok);
            let mut vs = Vec::with_capacity(total_tok);
            for row in qkvs {
                qs.push(row[..q_dim].to_vec());
                ks.push(row[q_dim..q_dim + kv_dim].to_vec());
                vs.push(row[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
            }
            (qs, ks, vs)
        } else {
            (
                run_shards_batch(
                    &load_pack_proj_shards(reader, &format!("layer_{l:02}_q_proj"))?,
                    &hq_rot,
                )?,
                run_shards_batch(
                    &load_pack_proj_shards(reader, &format!("layer_{l:02}_k_proj"))?,
                    &hk_rot,
                )?,
                run_shards_batch(
                    &load_pack_proj_shards(reader, &format!("layer_{l:02}_v_proj"))?,
                    &hv_rot,
                )?,
            )
        };

    let q_clip_scale = decode_host_tensor_f32(reader, &format!("layer_{l:02}_q_l2_clip_scale"))?;
    let rel_clip_scale =
        decode_host_tensor_f32(reader, &format!("layer_{l:02}_rel_l2_clip_scale"))?;
    let wr = decode_host_tensor_f32(reader, &format!("layer_{l:02}_wr_du"))?;
    let rel_proj = decode_host_tensor_f32(reader, &format!("layer_{l:02}_rel_logits_proj"))?;
    let sink_w = decode_host_tensor_f32(reader, &format!("layer_{l:02}_attn_sink_proj"))?;
    let gate_attn_w = decode_host_tensor_f32(reader, &format!("layer_{l:02}_gate_attn"))?;
    let attn_sconv_w = decode_host_tensor_f32(reader, &format!("layer_{l:02}_attn_sconv"))?;

    let (local_kv_sconv, global_kv_sconv) = if is_glob {
        (
            None,
            Some((
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_k_sconv_static"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_k_sconv_proj"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_v_sconv_static"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_v_sconv_proj"))?,
            )),
        )
    } else {
        (
            Some((
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_k_sconv"))?,
                decode_host_tensor_f32(reader, &format!("layer_{l:02}_v_sconv"))?,
            )),
            None,
        )
    };

    let mut attn_gated = Vec::with_capacity(total_tok);
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut attn_st = InklingAttnState::new(
            is_glob,
            cfg.sliding_window_size,
            n_heads,
            n_kv,
            head_dim,
            rel_ext,
        );
        let mut k_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(kw_c, _)| Conv4State::new(kw_c, kv_dim, taps, 1.0));
        let mut v_conv_loc = local_kv_sconv
            .as_ref()
            .map(|(_, vw_c)| Conv4State::new(vw_c, kv_dim, taps, 1.0));
        let mut k_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(ks, kp, _, _)| DynConv4State::new(ks.clone(), kp.clone(), kv_dim, n_kv, taps));
        let mut v_conv_glob = global_kv_sconv
            .as_ref()
            .map(|(_, _, vs, vp)| DynConv4State::new(vs.clone(), vp.clone(), kv_dim, n_kv, taps));

        for pos in 0..clen {
            let t = cursor + pos;
            let tau = if is_glob {
                let ratio = ((pos + 1) as f64 / (cfg.log_scaling_n_floor.max(1) as f64)).max(1.0);
                1.0 + cfg.log_scaling_alpha * (ratio.p_ln() as f32)
            } else {
                1.0
            };
            let mut q: Vec<f32> = qs[t]
                .iter()
                .zip(q_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut q, head_dim, cfg.qk_l2_clip_threshold);
            if tau != 1.0 {
                for v in &mut q {
                    *v *= tau;
                }
            }
            let mut k = if let Some(kc) = k_conv_glob.as_mut() {
                kc.step(&ks[t], &hk_raw[t])
            } else {
                k_conv_loc.as_mut().expect("local k_sconv").step(&ks[t])
            };
            let mut v = if let Some(vc) = v_conv_glob.as_mut() {
                vc.step(&vs[t], &hv_raw[t])
            } else {
                v_conv_loc.as_mut().expect("local v_sconv").step(&vs[t])
            };
            l2clip_heads_inplace(&mut k, head_dim, cfg.qk_l2_clip_threshold);
            if cfg.use_value_norm_no_gamma {
                rms_heads_no_gamma_inplace(&mut v, head_dim, eps);
            }

            let mut rs: Vec<f32> = matvec_f32(&hq_raw[t], &wr, n_heads * d_rel, h)
                .iter()
                .zip(rel_clip_scale.iter())
                .map(|(&a, &s)| a * s)
                .collect();
            l2clip_heads_inplace(&mut rs, d_rel, cfg.rel_l2_clip_threshold);
            if tau != 1.0 {
                for rv in &mut rs {
                    *rv *= tau;
                }
            }
            let mut rel = vec![0.0f32; n_heads * rel_ext];
            for hi in 0..n_heads {
                let rsh = &rs[hi * d_rel..(hi + 1) * d_rel];
                let dst = &mut rel[hi * rel_ext..(hi + 1) * rel_ext];
                for (di, &rv) in rsh.iter().enumerate() {
                    let row = &rel_proj[di * rel_ext..(di + 1) * rel_ext];
                    for (d, &pv) in dst.iter_mut().zip(row.iter()) {
                        *d += rv * pv;
                    }
                }
            }
            let sink = matvec_f32(&hq_raw[t], &sink_w, n_heads, h);
            let mut ao = attn_st.step(&q, k, v, &rel, &sink, pos);
            let gate_logits = matvec_f32(&hq_raw[t], &gate_attn_w, q_dim, h);
            for (a, &g) in ao.iter_mut().zip(gate_logits.iter()) {
                *a *= sigmoid_f32(g);
            }
            if hadamard_blk > 1 {
                fwht_blocks_inplace(&mut ao, hadamard_blk);
            }
            attn_gated.push(ao);
        }
        cursor += clen;
    }

    let o_projs = run_shards_batch(
        &load_pack_proj_shards(reader, &format!("layer_{l:02}_o_proj"))?,
        &attn_gated,
    )?;

    let mlp_norm = decode_host_tensor_f32(reader, &format!("layer_{l:02}_mlp_norm"))?;
    let mlp_sconv_w = decode_host_tensor_f32(reader, &format!("layer_{l:02}_mlp_sconv"))?;
    let router_w = decode_host_tensor_f32(reader, &format!("layer_{l:02}_moe_router_w"))?;
    let router_bias =
        decode_optional_host_tensor_f32(reader, &format!("layer_{l:02}_moe_router_bias"))?;
    let meta_raw = reader
        .read_entry(&format!("layer_{l:02}_moe_meta.json"))
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
        .map_err(|e| EmitError::Other(format!("parsing moe meta: {e}")))?;
    let up_experts = load_pack_bank_experts(reader, &meta.up_bank, meta.num_experts)?;
    let dn_experts = load_pack_bank_experts(reader, &meta.down_bank, meta.num_experts)?;

    let boundary = l.is_multiple_of(cfg.n_layers_per_attn_res_block);
    let mut cursor = 0usize;
    for &clen in chunk_lens {
        let mut ac = Conv4State::new(&attn_sconv_w, h, taps, 1.0);
        let mut mc = Conv4State::new(&mlp_sconv_w, h, taps, 1.0);
        for pos in 0..clen {
            let t = cursor + pos;
            let c_out = ac.step(&o_projs[t]);
            if boundary {
                block_states[t].push(rms_no_gamma_f32(&x_states[t], eps));
            }
            let res: Vec<f32> = if boundary {
                c_out
            } else {
                x_states[t]
                    .iter()
                    .zip(c_out.iter())
                    .map(|(&a, &b)| a + b)
                    .collect()
            };
            let mut mi_in = attn_res_f32(&mlp_q, 1, h, &block_states[t], &res, eps).remove(0);
            if let (Some(all_msgs), Some(c)) = (pass_msgs, &ctrls) {
                let m3 = &all_msgs[t][msg_slot][3];
                mi_in = loop_gate_f32(&mi_in, m3, &c[3].0, &c[3].1, &c[3].2, cfg.gate_rank, eps);
            }
            let mlp_in_raw = rms_norm_f32(&mi_in, &mlp_norm, eps);
            let mut mlp_in_rot = mlp_in_raw.clone();
            if hadamard_blk > 1 {
                fwht_blocks_inplace(&mut mlp_in_rot, hadamard_blk);
            }
            let routed = route_token_f32(
                &mlp_in_raw,
                &router_w,
                router_bias.as_deref(),
                meta.num_experts,
                meta.top_k,
                meta.routed_scaling_factor,
            );
            let mut moe_out = vec![0.0f32; h];
            for (eid, wt) in routed {
                let gu = up_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&mlp_in_rot))
                    .remove(0);
                let mut act = softcap_swiglu_vec(
                    &gu[..mi],
                    &gu[mi..2 * mi],
                    cfg.mlp_gate_softcap,
                    cfg.mlp_up_softcap,
                );
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut act, hadamard_blk);
                }
                let d = dn_experts[eid]
                    .run_batch_dynamic(std::slice::from_ref(&act))
                    .remove(0);
                for (dst, &dv) in moe_out.iter_mut().zip(d.iter()) {
                    *dst += dv * wt;
                }
            }
            let mc_out = mc.step(&moe_out);
            x_states[t] = res
                .iter()
                .zip(mc_out.iter())
                .map(|(&a, &b)| a + b)
                .collect();
        }
        cursor += clen;
    }

    Ok(())
}

/// Evaluate a compiled `Inkling2Loop` `.mxqpack` against its exact FP32 reference across one or
/// more causal token chunks (running the full unrolled loop schedule on both sides).
pub fn eval_inkling2_loop_mxqpack_chunks<S: Inkling2LoopWeightSource>(
    src: &S,
    pack_bytes: &[u8],
    chunks: &[&[usize]],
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
    let eps = cfg.rms_norm_eps;
    let lo = cfg.core_start.min(n_layers);
    let hi = cfg.core_end.min(n_layers);
    let hadamard_blk = decode_optional_host_tensor_f32(&reader, "hadamard_max_block")?
        .and_then(|v| v.first().copied())
        .map(|v| v.round() as usize)
        .unwrap_or(0);

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();

    // Pass 1: exact FP32 reference logits.
    let (fp32_logits_opt, _) =
        calibrate_inkling2_loop_fp32_chunks_rot(src, chunks, Some(n_layers), false, 0)?;
    let fp32_logits_all = if fp32_logits_opt.len() == total_tok {
        fp32_logits_opt
    } else {
        // Compute all logits when total_tok > 64.
        let (_, embed) = src.read_embed_weight()?;
        let (_, embed_norm) = src.read_prefixed_f32("embed_norm.weight")?;
        let mut x_fp32: Vec<Vec<f32>> = Vec::with_capacity(total_tok);
        for ch in chunks {
            for &tid in *ch {
                x_fp32.push(rms_norm_f32(
                    &embed[tid * h..(tid + 1) * h],
                    &embed_norm,
                    eps,
                ));
            }
        }
        drop(embed);
        let mut b_fp32: Vec<Vec<Vec<f32>>> = vec![Vec::new(); total_tok];
        if lo < hi {
            for l in 0..lo {
                run_fp32_layer_pass(
                    src,
                    l,
                    &chunk_lens,
                    &mut x_fp32,
                    &mut b_fp32,
                    None,
                    0,
                    None,
                    false,
                    0,
                )?;
            }
            let msg_q = src.read_msg_q()?;
            let core_len = hi - lo;
            let pre_x = x_fp32.clone();
            let pre_b = b_fp32.clone();
            let mut prev: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;
            for p in 0..cfg.num_passes.max(1) {
                x_fp32 = pre_x.clone();
                b_fp32 = pre_b.clone();
                let msgs_opt: Option<CrossPassMsgs> = if p > 0 {
                    let pv = prev.as_ref().expect("previous pass state");
                    Some(
                        pv.iter()
                            .map(|(pb, px)| {
                                compute_cross_pass_msgs_token(&msg_q, core_len, h, pb, px, eps)
                            })
                            .collect(),
                    )
                } else {
                    None
                };
                for (slot, l) in (lo..hi).enumerate() {
                    run_fp32_layer_pass(
                        src,
                        l,
                        &chunk_lens,
                        &mut x_fp32,
                        &mut b_fp32,
                        msgs_opt.as_ref(),
                        slot,
                        None,
                        false,
                        0,
                    )?;
                }
                prev = Some(
                    (0..total_tok)
                        .map(|t| {
                            let mid_b = b_fp32[t]
                                .get(pre_b[t].len() + 1)
                                .or_else(|| b_fp32[t].last())
                                .cloned()
                                .unwrap_or_else(|| rms_no_gamma_f32(&pre_x[t], eps));
                            (mid_b, x_fp32[t].clone())
                        })
                        .collect(),
                );
            }
            for l in hi..n_layers {
                run_fp32_layer_pass(
                    src,
                    l,
                    &chunk_lens,
                    &mut x_fp32,
                    &mut b_fp32,
                    None,
                    0,
                    None,
                    false,
                    0,
                )?;
            }
        } else {
            for l in 0..n_layers {
                run_fp32_layer_pass(
                    src,
                    l,
                    &chunk_lens,
                    &mut x_fp32,
                    &mut b_fp32,
                    None,
                    0,
                    None,
                    false,
                    0,
                )?;
            }
        }
        let (_, final_q) = src.read_prefixed_f32("attn_res.output_query")?;
        let final_norm = src.read_final_norm_weight()?;
        let (_, lm_w_full) = src.read_unembed_weight()?;
        let vocab_out = cfg.unpadded_vocab_size.min(lm_w_full.len() / h.max(1));
        let lm_w = &lm_w_full[..vocab_out * h];
        (0..total_tok)
            .map(|t| {
                let ar = attn_res_f32(&final_q, 1, h, &b_fp32[t], &x_fp32[t], eps).remove(0);
                let xn = rms_norm_f32(&ar, &final_norm, eps);
                let mut y = matvec_f32(&xn, lm_w, vocab_out, h);
                for v in &mut y {
                    *v = softcap_f32(*v, cfg.final_logit_softcapping);
                }
                y
            })
            .collect()
    };

    // Pass 2: Packed .mxqpack ARIES hardware-sim forward pass.
    let emb_meta = reader
        .manifest
        .find_entry("embed_tokens")
        .ok_or_else(|| EmitError::Other("pack missing embed_tokens".into()))?;
    let emb_raw = reader
        .read_entry("embed_tokens")
        .map_err(|e| EmitError::Other(e.to_string()))?;
    let emb_scales = decode_optional_host_tensor_f32(&reader, "embed_tokens_scales")?;
    let embed_norm = decode_host_tensor_f32(&reader, "embed_norm")?;
    let mut x_sim: Vec<Vec<f32>> = Vec::with_capacity(total_tok);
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
                _ => {
                    decode_raw_host_f32(&emb_raw, emb_meta.dtype)[tid * h..(tid + 1) * h].to_vec()
                }
            };
            x_sim.push(rms_norm_f32(&row, &embed_norm, eps));
        }
    }
    let mut b_sim: Vec<Vec<Vec<f32>>> = vec![Vec::new(); total_tok];

    if lo < hi {
        for l in 0..lo {
            run_sim_layer_pass(
                &reader,
                cfg,
                l,
                &chunk_lens,
                &mut x_sim,
                &mut b_sim,
                None,
                0,
                hadamard_blk,
            )?;
        }
        let msg_q = decode_host_tensor_f32(&reader, "middle_cycle_msg_q")?;
        let core_len = hi - lo;
        let pre_x = x_sim.clone();
        let pre_b = b_sim.clone();
        let mut prev: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;
        for p in 0..cfg.num_passes.max(1) {
            x_sim = pre_x.clone();
            b_sim = pre_b.clone();
            let msgs_opt: Option<CrossPassMsgs> = if p > 0 {
                let pv = prev.as_ref().expect("previous pass state");
                Some(
                    pv.iter()
                        .map(|(pb, px)| {
                            compute_cross_pass_msgs_token(&msg_q, core_len, h, pb, px, eps)
                        })
                        .collect(),
                )
            } else {
                None
            };
            for (slot, l) in (lo..hi).enumerate() {
                run_sim_layer_pass(
                    &reader,
                    cfg,
                    l,
                    &chunk_lens,
                    &mut x_sim,
                    &mut b_sim,
                    msgs_opt.as_ref(),
                    slot,
                    hadamard_blk,
                )?;
            }
            prev = Some(
                (0..total_tok)
                    .map(|t| {
                        let mid_b = b_sim[t]
                            .get(pre_b[t].len() + 1)
                            .or_else(|| b_sim[t].last())
                            .cloned()
                            .unwrap_or_else(|| rms_no_gamma_f32(&pre_x[t], eps));
                        (mid_b, x_sim[t].clone())
                    })
                    .collect(),
            );
        }
        for l in hi..n_layers {
            run_sim_layer_pass(
                &reader,
                cfg,
                l,
                &chunk_lens,
                &mut x_sim,
                &mut b_sim,
                None,
                0,
                hadamard_blk,
            )?;
        }
    } else {
        for l in 0..n_layers {
            run_sim_layer_pass(
                &reader,
                cfg,
                l,
                &chunk_lens,
                &mut x_sim,
                &mut b_sim,
                None,
                0,
                hadamard_blk,
            )?;
        }
    }

    let final_q = decode_host_tensor_f32(&reader, "attn_res_output_query")?;
    let final_norm = decode_host_tensor_f32(&reader, "final_norm")?;
    let mut sim_xns: Vec<Vec<f32>> = (0..total_tok)
        .map(|t| {
            let ar = attn_res_f32(&final_q, 1, h, &b_sim[t], &x_sim[t], eps).remove(0);
            rms_norm_f32(&ar, &final_norm, eps)
        })
        .collect();
    if hadamard_blk > 1 {
        for x in &mut sim_xns {
            fwht_blocks_inplace(x, hadamard_blk);
        }
    }
    let mut sim_logits_all =
        run_shards_batch(&load_pack_proj_shards(&reader, "lm_head")?, &sim_xns)?;
    for row in &mut sim_logits_all {
        if row.len() > cfg.unpadded_vocab_size {
            row.truncate(cfg.unpadded_vocab_size);
        }
        for v in row.iter_mut() {
            *v = softcap_f32(*v, cfg.final_logit_softcapping);
        }
    }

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
    use crate::llm::parse_bits_map;
    use mxcc_target::AriesGemmIsaKnobs;

    #[test]
    fn parses_real_inkling2_mini_config_fields() {
        let raw = r#"{
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 200006,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "use_value_norm_no_gamma": true,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "n_layers_per_attn_res_block": 6,
                "attn_res_normalize_values": true,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "n_shared_experts": 0,
                "intermediate_size": 1152,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            }
        }"#;
        let cfg = Inkling2LoopConfig::from_hf_config_str(raw, "Inkling-2-Mini").unwrap();
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.vocab_size, 201_024);
        assert_eq!(cfg.unpadded_vocab_size, 200_058);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.q_dim(), 3072);
        assert_eq!(cfg.kv_dim(), 1024);
        assert_eq!(cfg.d_rel, 16);
        assert_eq!(cfg.rel_extent, 1024);
        assert_eq!(cfg.sliding_window_size, 1024);
        assert_eq!(cfg.sconv_kernel_size, 4);
        assert_eq!(cfg.n_routed_experts, 128);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.intermediate_size, 1152);
        assert_eq!(cfg.core_start, 6);
        assert_eq!(cfg.core_end, 18);
        assert_eq!(cfg.num_passes, 3);
        assert_eq!(cfg.gate_rank, 64);
        assert!(!cfg.is_varloop);
        assert_eq!(cfg.eos_token_ids, vec![200_006]);
        assert!(cfg.is_global(5));
        assert!(cfg.is_global(11));
        assert!(cfg.is_global(17));
        assert!(cfg.is_global(23));
        assert!(cfg.is_local(0));
        assert!(cfg.can_fuse_qkv(0, true));
        assert!(!cfg.can_fuse_qkv(5, true));
        assert!(!cfg.can_fuse_qkv(6, true));
        let sched = cfg.logical_layer_schedule();
        assert_eq!(sched.len(), 48);
        assert_eq!(sched[0], (0, 0));
        assert_eq!(sched[6], (6, 0));
        assert_eq!(sched[18], (6, 1));
        assert_eq!(sched[30], (6, 2));
        assert_eq!(sched[42], (18, 0));
        assert_eq!(sched[47], (23, 0));
    }

    #[test]
    fn inkling2_loop_conv4_dynconv4_and_softcap_swiglu_math() {
        // 1. Static Conv4 with residual +1 on tap 3 and 1/sqrt(5) scale.
        let w = vec![0.1f32, 0.2, 0.3, 0.4, -0.5, 0.0, 0.25, 0.75];
        let mut c4 = Conv4State::new(&w, 2, 4, 1.0);
        let inv = 5.0f64.sqrt().recip() as f32;
        let y0 = c4.step(&[2.0, -4.0]);
        assert!((y0[0] - 2.0 * (0.4 + 1.0) * inv).abs() < 1e-6);
        assert!((y0[1] - (-4.0) * (0.75 + 1.0) * inv).abs() < 1e-6);
        let y1 = c4.step(&[1.0, 2.0]);
        let exp0 = (2.0 * 0.3 + 1.0 * (0.4 + 1.0)) * inv;
        let exp1 = ((-4.0) * 0.25 + 2.0 * (0.75 + 1.0)) * inv;
        assert!((y1[0] - exp0).abs() < 1e-6);
        assert!((y1[1] - exp1).abs() < 1e-6);

        // 2. Dynamic DynConv4 with backward lag order and (static + dyn + (lag==0)) / 3.
        let static_w = vec![
            0.3f32, 0.6, // lag 0
            0.2, 0.4, // lag 1
            0.1, 0.2, // lag 2
            0.0, 0.0, // lag 3
        ];
        // 1 KV head, 4 lags, H = 2
        let weight_proj = vec![
            0.5f32, 0.0, // lag 0
            0.25, 0.0, // lag 1
            0.0, 0.0, // lag 2
            0.0, 0.0, // lag 3
        ];
        let mut dc4 = DynConv4State::new(static_w, weight_proj, 2, 1, 4);
        let dy0 = dc4.step(&[3.0, 6.0], &[1.0, 0.0]);
        let tap0_c0 = (0.3 + 0.5 + 1.0) / 3.0;
        let tap0_c1 = (0.6 + 0.5 + 1.0) / 3.0;
        assert!((dy0[0] - 3.0 * tap0_c0).abs() < 1e-6);
        assert!((dy0[1] - 6.0 * tap0_c1).abs() < 1e-6);
        let dy1 = dc4.step(&[1.0, 2.0], &[2.0, 0.0]);
        let t0_c0 = (0.3 + 1.0 + 1.0) / 3.0;
        let t1_c0 = (0.2 + 0.5) / 3.0;
        assert!((dy1[0] - (1.0 * t0_c0 + 3.0 * t1_c0)).abs() < 1e-6);

        // 3. Softcapped SwiGLU: softcap(g, 4.0) * sigmoid(g) * softcap(u, 25.0).
        let g = vec![-2.0f32, 0.5, 10.0];
        let u = vec![1.0f32, -5.0, 100.0];
        let act = softcap_swiglu_vec(&g, &u, 4.0, 25.0);
        for ((&gv, &uv), &av) in g.iter().zip(&u).zip(&act) {
            let expected = ((gv / 4.0).p_tanh() * 4.0)
                * (1.0 / (1.0 + (-gv).p_exp()))
                * ((uv / 25.0).p_tanh() * 25.0);
            assert!((av - expected).abs() < 1e-6);
        }
        // Un-softcapped sigmoid differs noticeably from sigmoid(softcap(10.0, 4.0)).
        let wrong = ((10.0f32 / 4.0).p_tanh() * 4.0)
            * (1.0 / (1.0 + (-((10.0f32 / 4.0).p_tanh() * 4.0)).p_exp()))
            * ((100.0f32 / 25.0).p_tanh() * 25.0);
        assert!((act[2] - wrong).abs() > 1.0);
    }

    #[test]
    fn inkling2_loop_calibrate_compile_and_eval_matches_fp32() {
        let cfg = Inkling2LoopConfig::synthetic_tiny();
        assert_eq!(cfg.logical_layer_schedule().len(), 6);
        let model = SyntheticInkling2LoopModel::generate(cfg.clone(), 0x1421_0005);
        let tokens = [3usize, 11, 27, 42, 73, 109];
        let (_ref_logits, calib) =
            calibrate_inkling2_loop_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        // Mixed-precision MLA100 Config 5B recipe: W8 Attn + W4 routed gate_up + W6 routed down
        // + W6 lm_head (with A16/O16 activations and 24->4 physical layers shared across passes).
        let bits_map = parse_bits_map(
            r#"{"rules": [
                {"layers": "*", "role": "moe_gate_up_proj", "bits": 4},
                {"layers": "*", "role": "moe_down_proj", "bits": 6},
                {"layers": "*", "role": "lm_head", "bits": 6}
            ]}"#,
            cfg.num_hidden_layers,
        )
        .unwrap();
        let opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            core_mode: CoreMode::Global8,
            oc_shards: 1,
            fuse_qkv_mlp: true,
            mxq_version: 8,
            hadamard_max_block: 64,
            bits_map,
            knobs: AriesGemmIsaKnobs::default().with_act_bits(16, 16),
            ..Default::default()
        };
        let (pack, summary) =
            compile_inkling2_loop_to_mxqpack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 4);

        let reader = MxqPackReader::parse(&pack).unwrap();
        MxqPackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::Inkling2Loop);
        assert_eq!(arch.num_hidden_layers, Some(4));
        assert_eq!(arch.num_experts, Some(4));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        // Verify physical-layer-once entries, fused QKV only on non-looped local L0,
        // separate Q/K/V on looped L1..L2 and global L3, controllers on L1..L2, and MoE slabs.
        for req in [
            "embed_tokens",
            "embed_norm",
            "attn_res_output_query",
            "middle_cycle_msg_q",
            "layer_00_qkv_proj.mxq",
            "layer_00_k_sconv",
            "layer_01_q_proj.mxq",
            "layer_01_k_proj.mxq",
            "layer_01_v_proj.mxq",
            "layer_01_k_sconv_static",
            "layer_01_k_sconv_proj",
            "layer_01_ctrl_attn_down",
            "layer_01_ctrl_mlp_gain",
            "layer_02_q_proj.mxq",
            "layer_02_ctrl_k_forget",
            "layer_03_q_proj.mxq",
            "layer_03_v_sconv_proj",
            "layer_01_moe_meta.json",
            "layer_01_moe_gate_up_g0_tmpl.mxq",
            "layer_01_moe_down_g0_tmpl.mxq",
            "lm_head.mxq",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected Inkling2Loop pack entry '{req}'"
            );
        }
        assert!(
            !reader
                .manifest
                .entries
                .iter()
                .any(|e| e.name == "layer_01_qkv_proj.mxq"),
            "looped layer 1 must keep separate Q/K/V subgraphs"
        );
        let meta_raw = reader.read_entry("layer_01_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "sigmoid_with_bias_top_k");
        assert_eq!(meta.activation["kind"], "swiglu_softcap");

        let eval = eval_inkling2_loop_mxqpack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.99,
            "Inkling2Loop eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.05,
            "Inkling2Loop eval KL too high: {:.6}",
            eval.mean_kl_div
        );
    }
}
