// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `MiniCPM5-15B-A2.5B` (`MiniCPM5MoEForCausalLM`) compiler (`mxcc compile-llm`) emitting native
//! ARIES MLA100 `.mxq` subgraphs and compact 4-bank DDR dynamic MoE expert slabs into a `.mxqpack`
//! (`MXQP` v2) bundle with `ArchFamily::MiniCpm5MoE`.
//!
//! Architecture summary (`openbmb/MiniCPM5-15B-A2.5B`):
//! - 28 layers: `first_k_dense_replace` (1) dense SwiGLU layer (`H=2048, I=8192`) + 27 MoE layers
//!   (`n_routed_experts=160, num_experts_per_tok=16, moe_intermediate_size=512`,
//!   `routed_scaling_factor=3.66`) + `n_shared_experts=1` (`I_shared=512`).
//! - Gated GQA attention (`32` Q heads, `2` KV heads, `head_dim=128`, `use_gated_attention=true`
//!   -> `a * sigmoid(linear(x, att_gate))` via `self_attn.att_gate.weight` (`[q_dim, H]`) or
//!   legacy fused `q_proj` `[2*q_dim, H]` fallback).
//! - Sigmoid top-k host router (`sigmoid(x @ gate.weight.T)`, `RouterScoring::SigmoidWithBiasTopK`).
//! - Dynamic MoE expert-offset slab format (`layer_{l:02}_moe_meta.json`): one validated template
//!   `.mxq` per `(layer, role, width_group)` plus contiguous per-bank `@WEG` slabs (`b0..b3`),
//!   a Bank-0 `@PRM` slab, per-expert `out_scales`, and Cauchy-Schwarz `max_w_l2` guards —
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
    fwht_blocks_inplace, fwht_vecs, index_safetensors_file, kl_divergence_logits,
    matmul_batch_f32 as llm_matmul_batch_f32, matrix_row_rms, matvec_f32, nll_for_target,
    o16_fallback_step, o16_out_step, partition_oc_shards, rms_norm_f32,
};
use crate::sim::{CachedAriesLinear, SimShard, run_shards_batch};
use crate::{EmitError, Result};

const BANK_STRIDE: u64 = 0x1_0000_0000;
const MAX_DDR_BANKS: usize = 4;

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

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).p_exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).p_exp())
}

fn swiglu_vec(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu_f32(g) * u)
        .collect()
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

fn apply_att_gate_inplace(attn: &mut [f32], gate: &[f32], n_heads: usize, head_dim: usize) {
    if gate.len() == attn.len() {
        for (a, &g) in attn.iter_mut().zip(gate.iter()) {
            *a *= sigmoid_f32(g);
        }
    } else if gate.len() == n_heads {
        for (h_idx, &g_raw) in gate.iter().enumerate() {
            let g = sigmoid_f32(g_raw);
            for a in &mut attn[h_idx * head_dim..(h_idx + 1) * head_dim] {
                *a *= g;
            }
        }
    }
}

fn rms_norm_heads_inplace(x: &mut [f32], gamma: &[f32], eps: f32) {
    let hd = gamma.len();
    for head in x.chunks_exact_mut(hd) {
        let normed = rms_norm_f32(head, gamma, eps);
        head.copy_from_slice(&normed);
    }
}

fn rope_inplace_simple(x: &mut [f32], head_dim: usize, pos: usize, rope_theta: f64) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let inv_freq = rope_theta
            .p_powf(2.0 * (i as f64) / (head_dim as f64))
            .recip();
        let angle = (pos as f64) * inv_freq;
        cos.push(angle.p_cos() as f32);
        sin.push(angle.p_sin() as f32);
    }
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let x1 = head[i];
            let x2 = head[i + half];
            head[i] = x1 * cos[i] - x2 * sin[i];
            head[i + half] = x2 * cos[i] + x1 * sin[i];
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

/// Deterministic top-k host router matching `aries_ext::moe_dispatch::MoeRouter`
/// (`RouterScoring::SigmoidWithBiasTopK`: `sigmoid(x @ gate.weight.T)`, optional bias for
/// top-k selection, normalized sigmoid weights scaled by `routed_scaling_factor`).
fn route_token_f32(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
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
    let denom: f32 = scored.iter().map(|(_, _, w)| *w).sum::<f32>().max(1e-20);
    scored
        .into_iter()
        .map(|(eid, _, w)| (eid, (w / denom) * routed_scaling_factor))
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

/// Returns `true` when `config_path` describes a `MiniCPM5MoEForCausalLM` checkpoint.
pub fn is_minicpm5_moe_config_json(config_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    let mt = v
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if mt == "minicpm5_moe" {
        return true;
    }
    v.get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .any(|s| s.eq_ignore_ascii_case("MiniCPM5MoEForCausalLM"))
        })
}

/// Parsed configuration for `openbmb/MiniCPM5-15B-A2.5B` (`MiniCPM5MoEForCausalLM`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniCpm5MoEConfig {
    pub model_name: String,
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub routed_scaling_factor: f32,
    pub use_gated_attention: bool,
    #[serde(default)]
    pub q_proj_has_gate: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl MiniCpm5MoEConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing MiniCPM5 config: {e}")))?;
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let req_usize = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| {
                    EmitError::Other(format!("MiniCPM5 config missing integer '{k}'"))
                })
        };

        let hidden_size = req_usize("hidden_size")?;
        let intermediate_size = req_usize("intermediate_size")?;
        let moe_intermediate_size = v
            .get("moe_intermediate_size")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(512);
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let first_k_dense_replace = v
            .get("first_k_dense_replace")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(1);
        let n_routed_experts = v
            .get("n_routed_experts")
            .or_else(|| v.get("num_experts"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(160);
        let num_experts_per_tok = v
            .get("num_experts_per_tok")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(16);
        let n_shared_experts = v
            .get("n_shared_experts")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(1);
        let routed_scaling_factor = v
            .get("routed_scaling_factor")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(1.0);
        let use_gated_attention = v
            .get("use_gated_attention")
            .or_else(|| v.get("attn_output_gate"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let q_proj_has_gate = v
            .get("q_proj_has_gate")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let num_attention_heads = req_usize("num_attention_heads")?;
        let num_key_value_heads = v
            .get("num_key_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(num_attention_heads);
        let head_dim = v
            .get("head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let vocab_size = req_usize("vocab_size")?;
        let max_position_embeddings = v
            .get("max_position_embeddings")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(524_288);
        let rope_theta = v
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(5_000_000.0);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(1e-6);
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
        let tie_word_embeddings = v
            .get("tie_word_embeddings")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        Ok(Self {
            model_name,
            model_type: "minicpm5_moe".to_string(),
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            first_k_dense_replace,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            routed_scaling_factor,
            use_gated_attention,
            q_proj_has_gate,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rope_theta,
            rms_norm_eps,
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

    /// Tiny 2-layer synthetic MiniCPM5-MoE (`L0` dense + `L1` MoE with 4 experts / top-2 +
    /// 1 shared expert + gated attention; all projection `K=256` in Rule-5b allowlist).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-minicpm5-moe-2L-256".to_string(),
            model_type: "minicpm5_moe".to_string(),
            hidden_size: 256,
            intermediate_size: 256,
            moe_intermediate_size: 256,
            num_hidden_layers: 2,
            first_k_dense_replace: 1,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 1,
            routed_scaling_factor: 3.66,
            use_gated_attention: true,
            q_proj_has_gate: false,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 256,
            max_position_embeddings: 4096,
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            bos_token_id: Some(0),
            eos_token_ids: vec![1],
            tie_word_embeddings: false,
        }
    }

    pub fn is_dense_layer(&self, l: usize) -> bool {
        l < self.first_k_dense_replace
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn q_proj_out_dim(&self) -> usize {
        if self.q_proj_has_gate {
            2 * self.q_dim()
        } else {
            self.q_dim()
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.moe_intermediate_size
            .saturating_mul(self.n_shared_experts)
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        for role in [
            "qkv_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "attn_gate_proj",
            "o_proj",
            "gate_up_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "shared_gate_up_proj",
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

pub trait MiniCpm5MoEWeightSource: Send + Sync {
    fn config(&self) -> &MiniCpm5MoEConfig;
    fn has_tensor(&self, name: &str) -> bool;
    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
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
    /// tensors (`experts.gate_up_proj` + `experts.down_proj`).
    fn read_expert_weights(
        &self,
        l: usize,
        e: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cfg = self.config();
        let g_key = format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight");
        let u_key = format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight");
        let d_key = format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight");
        if self.has_tensor(&g_key) && self.has_tensor(&u_key) && self.has_tensor(&d_key) {
            let (_, gw) = self.read_tensor_f32(&g_key)?;
            let (_, uw) = self.read_tensor_f32(&u_key)?;
            let (_, dw) = self.read_tensor_f32(&d_key)?;
            return Ok((gw, uw, dw));
        }
        // Fallback: stacked 3D `[E, 2*I_moe, H]` and `[E, H, I_moe]` tensors.
        let gu_key = format!("model.layers.{l}.mlp.experts.gate_up_proj");
        let dn_key = format!("model.layers.{l}.mlp.experts.down_proj");
        let (_, gu_all) = self.read_tensor_f32(&gu_key)?;
        let (_, dn_all) = self.read_tensor_f32(&dn_key)?;
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let gu_stride = 2 * mi * h;
        let dn_stride = h * mi;
        let gu_e = &gu_all[e * gu_stride..(e + 1) * gu_stride];
        let gw = gu_e[..mi * h].to_vec();
        let uw = gu_e[mi * h..].to_vec();
        let dw = dn_all[e * dn_stride..(e + 1) * dn_stride].to_vec();
        Ok((gw, uw, dw))
    }

    fn read_shared_expert_weights(&self, l: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        for stem in ["shared_experts", "shared_expert"] {
            let g_key = format!("model.layers.{l}.mlp.{stem}.gate_proj.weight");
            let u_key = format!("model.layers.{l}.mlp.{stem}.up_proj.weight");
            let d_key = format!("model.layers.{l}.mlp.{stem}.down_proj.weight");
            if self.has_tensor(&g_key) && self.has_tensor(&u_key) && self.has_tensor(&d_key) {
                let (_, gw) = self.read_tensor_f32(&g_key)?;
                let (_, uw) = self.read_tensor_f32(&u_key)?;
                let (_, dw) = self.read_tensor_f32(&d_key)?;
                return Ok((gw, uw, dw));
            }
        }
        Err(EmitError::Other(format!(
            "layer {l} missing shared_experts/shared_expert weights"
        )))
    }

    fn read_router_weights(&self, l: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let w_key = format!("model.layers.{l}.mlp.gate.weight");
        let (_, w) = self.read_tensor_f32(&w_key)?;
        let bias = self
            .read_optional_tensor_f32(&format!("model.layers.{l}.mlp.gate.e_score_correction_bias"))?
            .or(self.read_optional_tensor_f32(&format!("model.layers.{l}.mlp.gate.bias"))?)
            .map(|(_, b)| b);
        Ok((w, bias))
    }

    /// Read optional attention output gate (`att_gate` / `attn_gate` / `g_proj` / `gate_proj`).
    fn read_att_gate_weight(&self, l: usize) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        for stem in ["att_gate", "attn_gate", "g_proj", "gate_proj"] {
            let key = format!("model.layers.{l}.self_attn.{stem}.weight");
            if self.has_tensor(&key) {
                return self.read_tensor_f32(&key).map(Some);
            }
        }
        Ok(None)
    }

    fn read_att_gate_bias(&self, l: usize) -> Result<Option<Vec<f32>>> {
        for stem in ["att_gate", "attn_gate", "g_proj", "gate_proj"] {
            let key = format!("model.layers.{l}.self_attn.{stem}.bias");
            if self.has_tensor(&key) {
                return self.read_tensor_f32(&key).map(|(_, b)| Some(b));
            }
        }
        Ok(None)
    }
}

pub struct MiniCpm5MoESafetensorsDir {
    dir: PathBuf,
    config: MiniCpm5MoEConfig,
    index: HashMap<String, SafetensorEntry>,
}

impl MiniCpm5MoESafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("minicpm5-moe");
        let mut config =
            MiniCpm5MoEConfig::from_hf_config_json(&dir.join("config.json"), fallback)?;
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
        if let Some(q_ent) = index.get("model.layers.0.self_attn.q_proj.weight") {
            let q_dim = config.q_dim();
            if q_ent.shape.first() == Some(&(2 * q_dim)) {
                config.q_proj_has_gate = true;
            } else if q_ent.shape.first() == Some(&q_dim) {
                config.q_proj_has_gate = false;
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
        })
    }
}

impl MiniCpm5MoEWeightSource for MiniCpm5MoESafetensorsDir {
    fn config(&self) -> &MiniCpm5MoEConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from MiniCPM5 safetensors in {}",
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
                    "unsupported safetensors dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((ent.shape.clone(), floats))
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(filename)).ok()
    }
}

/// Deterministic synthetic `MiniCPM5MoE` model for fast end-to-end compilation & accuracy tests.
pub struct SyntheticMiniCpm5MoEModel {
    pub config: MiniCpm5MoEConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticMiniCpm5MoEModel {
    pub fn generate(config: MiniCpm5MoEConfig, seed: u64) -> Self {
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
        fn make_norm(st: &mut u64, dim: usize) -> (Vec<usize>, Vec<f32>) {
            let v: Vec<f32> = (0..dim).map(|_| 1.0 + next_norm(st) * 0.05).collect();
            (vec![dim], v)
        }

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let mi = config.moe_intermediate_size;
        let si = config.shared_intermediate_size();
        let q_proj = config.q_proj_out_dim();
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let inv_h = (h as f32).sqrt().recip() * 0.5;
        let inv_i = (inter as f32).sqrt().recip() * 0.5;
        let inv_m = (mi as f32).sqrt().recip() * 0.5;
        let mut tensors = BTreeMap::new();

        tensors.insert(
            "model.embed_tokens.weight".into(),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );
        for l in 0..config.num_hidden_layers {
            tensors.insert(
                format!("model.layers.{l}.input_layernorm.weight"),
                make_norm(&mut st, h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_proj.weight"),
                make_mat(&mut st, q_proj, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.k_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.v_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            if config.use_gated_attention && !config.q_proj_has_gate {
                tensors.insert(
                    format!("model.layers.{l}.self_attn.att_gate.weight"),
                    make_mat(&mut st, q_dim, h, inv_h),
                );
            }
            tensors.insert(
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                make_mat(&mut st, h, q_dim, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                make_norm(&mut st, h),
            );

            if config.is_dense_layer(l) {
                tensors.insert(
                    format!("model.layers.{l}.mlp.gate_proj.weight"),
                    make_mat(&mut st, inter, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.mlp.up_proj.weight"),
                    make_mat(&mut st, inter, h, inv_h),
                );
                tensors.insert(
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                    make_mat(&mut st, h, inter, inv_i),
                );
            } else {
                tensors.insert(
                    format!("model.layers.{l}.mlp.gate.weight"),
                    make_mat(&mut st, config.n_routed_experts, h, inv_h),
                );
                if si > 0 {
                    tensors.insert(
                        format!("model.layers.{l}.mlp.shared_experts.gate_proj.weight"),
                        make_mat(&mut st, si, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.shared_experts.up_proj.weight"),
                        make_mat(&mut st, si, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.shared_experts.down_proj.weight"),
                        make_mat(&mut st, h, si, inv_m),
                    );
                }
                for e in 0..config.n_routed_experts {
                    tensors.insert(
                        format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                        make_mat(&mut st, mi, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                        make_mat(&mut st, mi, h, inv_h),
                    );
                    tensors.insert(
                        format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                        make_mat(&mut st, h, mi, inv_m * 0.5),
                    );
                }
            }
        }
        tensors.insert("model.norm.weight".into(), make_norm(&mut st, h));
        if !config.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".into(),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }
        Self { config, tensors }
    }
}

impl MiniCpm5MoEWeightSource for SyntheticMiniCpm5MoEModel {
    fn config(&self) -> &MiniCpm5MoEConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic MiniCPM5 tensor '{name}' missing")))
    }
}

// ============================================================================
// FP32 Forward Pass + Per-Expert Calibration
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

/// Run an exact FP32 forward pass over causal token chunks to calibrate attention, dense L0,
/// shared expert, and per-expert MoE output scales (plus optional activation rows for GPTQ).
pub fn calibrate_minicpm5_moe_fp32_chunks_rot<S: MiniCpm5MoEWeightSource>(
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
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let q_proj_dim = cfg.q_proj_out_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();

    let (_, embed) = src.read_tensor_f32("model.embed_tokens.weight")?;
    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let mut h_states: Vec<Vec<f32>> = Vec::new();
    for ch in chunks {
        for &tid in *ch {
            if tid >= cfg.vocab_size {
                return Err(EmitError::Other(format!(
                    "token id {tid} out of range for vocab_size {}",
                    cfg.vocab_size
                )));
            }
            h_states.push(embed[tid * h..(tid + 1) * h].to_vec());
        }
    }
    drop(embed);
    let total_tok = h_states.len();
    let mut calib = LlamaCalibData::default();

    for l in 0..n_layers {
        let (_, in_ln) = src.read_tensor_f32(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let (_, qw) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
        let (_, kw) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
        let (_, vw) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
        let q_norm = src
            .read_optional_tensor_f32(&format!("model.layers.{l}.self_attn.q_norm.weight"))?
            .map(|(_, v)| v);
        let k_norm = src
            .read_optional_tensor_f32(&format!("model.layers.{l}.self_attn.k_norm.weight"))?
            .map(|(_, v)| v);
        let att_gate_w = src.read_att_gate_weight(l)?;
        let att_gate_b = src.read_att_gate_bias(l)?;
        let (_, ow) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;

        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, cfg.rms_norm_eps))
            .collect();
        let qs = matmul_batch_f32(&qw, q_proj_dim, h, &xns);
        let ks = matmul_batch_f32(&kw, kv_dim, h, &xns);
        let vs = matmul_batch_f32(&vw, kv_dim, h, &xns);
        let att_gates: Option<Vec<Vec<f32>>> = if let Some((ref ag_shape, ref ag_w)) = att_gate_w {
            let ag_oc = ag_shape.first().copied().unwrap_or(0);
            let mut ags = matmul_batch_f32(ag_w, ag_oc, h, &xns);
            if let Some(ref b) = att_gate_b {
                for row in &mut ags {
                    for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }
            if ag_oc == q_dim {
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_att_gate"),
                    &xns,
                    &ags,
                    q_dim,
                    collect_inputs,
                    hadamard_max_block,
                );
            }
            Some(ags)
        } else {
            None
        };
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_q_proj"),
            &xns,
            &qs,
            q_proj_dim,
            collect_inputs,
            hadamard_max_block,
        );
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_k_proj"),
            &xns,
            &ks,
            kv_dim,
            false,
            hadamard_max_block,
        );
        record_calib_proj(
            &mut calib,
            &format!("layer_{l:02}_v_proj"),
            &xns,
            &vs,
            kv_dim,
            false,
            hadamard_max_block,
        );

        let mut attns = Vec::with_capacity(total_tok);
        let mut cursor = 0usize;
        for &clen in &chunk_lens {
            let mut k_cache = Vec::with_capacity(clen);
            let mut v_cache = Vec::with_capacity(clen);
            for pos in 0..clen {
                let idx = cursor + pos;
                let (mut q, gate_opt) = if cfg.q_proj_has_gate {
                    let (qq, gg) = split_q_gate_f32(&qs[idx], cfg.num_attention_heads, cfg.head_dim);
                    (qq, Some(gg))
                } else {
                    (qs[idx].clone(), None)
                };
                let mut k = ks[idx].clone();
                let v = vs[idx].clone();
                if let Some(ref qn) = q_norm {
                    rms_norm_heads_inplace(&mut q, qn, cfg.rms_norm_eps);
                }
                if let Some(ref kn) = k_norm {
                    rms_norm_heads_inplace(&mut k, kn, cfg.rms_norm_eps);
                }
                rope_inplace_simple(&mut q, cfg.head_dim, pos, cfg.rope_theta);
                rope_inplace_simple(&mut k, cfg.head_dim, pos, cfg.rope_theta);
                k_cache.push(k);
                v_cache.push(v);
                let mut attn = causal_gqa_step_f32(
                    &q,
                    &k_cache,
                    &v_cache,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                );
                if let Some(ref ags) = att_gates {
                    apply_att_gate_inplace(
                        &mut attn,
                        &ags[idx],
                        cfg.num_attention_heads,
                        cfg.head_dim,
                    );
                } else if let Some(ref gate) = gate_opt {
                    apply_att_gate_inplace(&mut attn, gate, cfg.num_attention_heads, cfg.head_dim);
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
        for (hv, ov) in h_states.iter_mut().zip(os.iter()) {
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }

        let (_, post_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        let xn2s: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &post_ln, cfg.rms_norm_eps))
            .collect();

        if cfg.is_dense_layer(l) {
            let (_, gw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
            let (_, uw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
            let (_, dw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.down_proj.weight"))?;
            let gs = matmul_batch_f32(&gw, inter, h, &xn2s);
            let us = matmul_batch_f32(&uw, inter, h, &xn2s);
            let sws: Vec<Vec<f32>> = gs
                .iter()
                .zip(us.iter())
                .map(|(g, u)| swiglu_vec(g, u))
                .collect();
            let ds = matmul_batch_f32(&dw, h, inter, &sws);
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_gate_proj"),
                &xn2s,
                &gs,
                inter,
                collect_inputs,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_up_proj"),
                &xn2s,
                &us,
                inter,
                false,
                hadamard_max_block,
            );
            record_calib_proj(
                &mut calib,
                &format!("layer_{l:02}_down_proj"),
                &sws,
                &ds,
                h,
                collect_inputs,
                hadamard_max_block,
            );
            for (hv, dv) in h_states.iter_mut().zip(ds.iter()) {
                for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                    *a += b;
                }
            }
        } else {
            let (router_w, router_bias) = src.read_router_weights(l)?;
            let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

            if si > 0 {
                let (sgw, suw, sdw) = src.read_shared_expert_weights(l)?;
                let sgs = matmul_batch_f32(&sgw, si, h, &xn2s);
                let sus = matmul_batch_f32(&suw, si, h, &xn2s);
                let ssws: Vec<Vec<f32>> = sgs
                    .iter()
                    .zip(sus.iter())
                    .map(|(g, u)| swiglu_vec(g, u))
                    .collect();
                let sds = matmul_batch_f32(&sdw, h, si, &ssws);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_shared_gate_proj"),
                    &xn2s,
                    &sgs,
                    si,
                    collect_inputs,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_shared_up_proj"),
                    &xn2s,
                    &sus,
                    si,
                    false,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_shared_down_proj"),
                    &ssws,
                    &sds,
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
                for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                    for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                        *a += b;
                    }
                }
            }

            // Route every token and group active tokens by expert_id for batched calibration.
            let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.n_routed_experts];
            for (t, xn) in xn2s.iter().enumerate() {
                let routed = route_token_f32(
                    xn,
                    &router_w,
                    router_bias.as_deref(),
                    cfg.n_routed_experts,
                    cfg.num_experts_per_tok,
                    cfg.routed_scaling_factor,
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
                let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| xn2s[t].clone()).collect();
                let gs = matmul_batch_f32(&gw, mi, h, &ex_xs);
                let us = matmul_batch_f32(&uw, mi, h, &ex_xs);
                let mut gus = Vec::with_capacity(gs.len());
                let mut sws = Vec::with_capacity(gs.len());
                for (g, u) in gs.iter().zip(us.iter()) {
                    let mut gu = Vec::with_capacity(2 * mi);
                    gu.extend_from_slice(g);
                    gu.extend_from_slice(u);
                    gus.push(gu);
                    sws.push(swiglu_vec(g, u));
                }
                let ds = matmul_batch_f32(&dw, h, mi, &sws);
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
                    &sws,
                    &ds,
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
                for (&(t, wt), dv) in toks.iter().zip(ds.iter()) {
                    for (a, &b) in ffn_outs[t].iter_mut().zip(dv.iter()) {
                        *a += b * wt;
                    }
                }
            }

            for (hv, fo) in h_states.iter_mut().zip(ffn_outs.iter()) {
                for (a, &b) in hv.iter_mut().zip(fo.iter()) {
                    *a += b;
                }
            }
        }
    }

    let (_, final_norm) = src.read_tensor_f32("model.norm.weight")?;
    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("model.embed_tokens.weight")?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };
    let lm_xns: Vec<Vec<f32>> = h_states
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, cfg.rms_norm_eps))
        .collect();
    let retain_logits = total_tok <= 64;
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
// Compiler: MiniCPM5MoE -> .mxqpack (with Dynamic 4-Bank DDR Expert Slabs)
// ============================================================================

/// Per-bank `@WEG` weight slices plus Bank-0 `@PRM` descriptor bytes for one compiled expert.
type ExpertWegPrm = ([Option<Vec<u8>>; MAX_DDR_BANKS], Vec<u8>);

/// Extract per-bank `@WEG` slices (`[Option<Vec<u8>>; 4]`) and Bank-0 `@PRM` slice from a
/// compiled single-subgraph `MxqFile`.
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

/// Compile a `MiniCPM5MoEForCausalLM` model into a verified `.mxqpack` (`MXQP` v2) bundle with
/// compact 4-bank DDR dynamic MoE expert slabs.
pub fn compile_minicpm5_moe_to_mxqpack_calibrated<S: MiniCpm5MoEWeightSource>(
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
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let q_proj_dim = cfg.q_proj_out_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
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

    // 1. Q8 host embed_tokens.
    let (_, embed_f32) = src.read_tensor_f32("model.embed_tokens.weight")?;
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
    host_tensors_emitted += 2;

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

    // Compile all layers (0..n_layers).
    for l in 0..n_layers {
        let (_, in_ln) = src.read_tensor_f32(&format!("model.layers.{l}.input_layernorm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_input_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&in_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        if opts.fuse_qkv_mlp {
            let (_, qw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
            let (_, kw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
            let (_, vw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
            let mut w_qkv = Vec::with_capacity((q_proj_dim + 2 * kv_dim) * h);
            w_qkv.extend_from_slice(&qw);
            w_qkv.extend_from_slice(&kw);
            w_qkv.extend_from_slice(&vw);
            let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                let qo = c.out_scales.get(&format!("layer_{l:02}_q_proj"))?;
                let ko = c.out_scales.get(&format!("layer_{l:02}_k_proj"))?;
                let vo = c.out_scales.get(&format!("layer_{l:02}_v_proj"))?;
                if qo.len() == q_proj_dim && ko.len() == kv_dim && vo.len() == kv_dim {
                    let mut all = Vec::with_capacity(q_proj_dim + 2 * kv_dim);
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
                q_proj_dim + 2 * kv_dim,
                h,
                opts.effective_bits_for(Some(l), "qkv_proj"),
                fused_out.as_deref(),
                false,
            )?;
        } else {
            for (proj, dim) in [
                ("q_proj", q_proj_dim),
                ("k_proj", kv_dim),
                ("v_proj", kv_dim),
            ] {
                let (_, w) =
                    src.read_tensor_f32(&format!("model.layers.{l}.self_attn.{proj}.weight"))?;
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
        if let Some((ag_shape, ag_w)) = src.read_att_gate_weight(l)? {
            let ag_oc = ag_shape.first().copied().unwrap_or(0);
            if ag_oc == q_dim {
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_att_gate"),
                    "attn_gate_proj",
                    &format!("layer_{l:02}_att_gate"),
                    ag_w,
                    q_dim,
                    h,
                    opts.effective_bits_for(Some(l), "attn_gate_proj"),
                    None,
                    false,
                )?;
            } else if ag_oc == cfg.num_attention_heads {
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_att_gate_head"),
                        HostTensorDtype::Fp32,
                        vec![cfg.num_attention_heads as u64, h as u64],
                        &f32_slice_to_le_bytes(&ag_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            } else {
                return Err(EmitError::Other(format!(
                    "layer {l} att_gate unexpected shape {ag_shape:?} (expected [{q_dim}, {h}] or [{}, {h}])",
                    cfg.num_attention_heads
                )));
            }
            if let Some(ag_b) = src.read_att_gate_bias(l)? {
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_att_gate_bias"),
                        HostTensorDtype::Fp32,
                        vec![ag_b.len() as u64],
                        &f32_slice_to_le_bytes(&ag_b),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
        }
        for (src_k, dst_k) in [
            (
                format!("model.layers.{l}.self_attn.q_norm.weight"),
                format!("layer_{l:02}_q_norm"),
            ),
            (
                format!("model.layers.{l}.self_attn.k_norm.weight"),
                format!("layer_{l:02}_k_norm"),
            ),
        ] {
            if let Some((_, norm_w)) = src.read_optional_tensor_f32(&src_k)? {
                builder
                    .add_host_tensor(
                        dst_k,
                        HostTensorDtype::Fp32,
                        vec![norm_w.len() as u64],
                        &f32_slice_to_le_bytes(&norm_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                host_tensors_emitted += 1;
            }
        }
        let (_, ow) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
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

        let (_, post_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_post_attention_layernorm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&post_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        if cfg.is_dense_layer(l) {
            let (_, gw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
            let (_, uw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
            if opts.fuse_qkv_mlp {
                let mut w_gu = Vec::with_capacity(2 * inter * h);
                w_gu.extend_from_slice(&gw);
                w_gu.extend_from_slice(&uw);
                let fused_out: Option<Vec<f32>> = calib.and_then(|c| {
                    let go = c.out_scales.get(&format!("layer_{l:02}_gate_proj"))?;
                    let uo = c.out_scales.get(&format!("layer_{l:02}_up_proj"))?;
                    if go.len() == inter && uo.len() == inter {
                        let mut all = Vec::with_capacity(2 * inter);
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
                    &format!("layer_{l:02}_gate_up_proj"),
                    "gate_up_proj",
                    &format!("layer_{l:02}_gate_proj"),
                    w_gu,
                    2 * inter,
                    h,
                    opts.effective_bits_for(Some(l), "gate_up_proj"),
                    fused_out.as_deref(),
                    false,
                )?;
            } else {
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_gate_proj"),
                    "gate_proj",
                    &format!("layer_{l:02}_gate_proj"),
                    gw,
                    inter,
                    h,
                    opts.effective_bits_for(Some(l), "gate_proj"),
                    None,
                    false,
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_up_proj"),
                    "up_proj",
                    &format!("layer_{l:02}_up_proj"),
                    uw,
                    inter,
                    h,
                    opts.effective_bits_for(Some(l), "up_proj"),
                    None,
                    false,
                )?;
            }
            let (_, dw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.down_proj.weight"))?;
            compile_static_proj(
                &mut builder,
                &mut acc,
                &format!("layer_{l:02}_down_proj"),
                "down_proj",
                &format!("layer_{l:02}_down_proj"),
                dw,
                h,
                inter,
                opts.effective_bits_for(Some(l), "down_proj"),
                None,
                false,
            )?;
        } else {
            // MoE layer: router + optional shared expert + 4-bank DDR dynamic expert slabs.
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
            if let Some(ref bias) = router_bias {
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
            let scoring = "sigmoid_with_bias_top_k".to_string();

            if si > 0 {
                let (sgw, suw, sdw) = src.read_shared_expert_weights(l)?;
                let mut s_gu = Vec::with_capacity(2 * si * h);
                s_gu.extend_from_slice(&sgw);
                s_gu.extend_from_slice(&suw);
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
                    s_gu,
                    2 * si,
                    h,
                    opts.effective_bits_for(Some(l), "shared_gate_up_proj"),
                    fused_out.as_deref(),
                    false,
                )?;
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

            // Compile routed experts into contiguous 4-bank DDR slabs + 1 validated template MXQ per bank.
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
            let core_mode = if opts.decode_global4 && opts.core_mode == CoreMode::Global8 {
                CoreMode::Global4
            } else {
                opts.core_mode
            };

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

                // 1) Up (gate_up) expert projection: (2*mi) x h.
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

            // Write templates, contiguous 4-bank slabs, scales, and layer_{l:02}_moe_meta.json.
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
                shared_intermediate_size: si,
                routed_scaling_factor: cfg.routed_scaling_factor,
                norm_topk_prob: true,
                scoring,
                activation: serde_json::json!({ "kind": "swiglu" }),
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
    }

    // Final norm + lm_head.
    let (_, final_norm) = src.read_tensor_f32("model.norm.weight")?;
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 1;

    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("model.embed_tokens.weight")?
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

    let mut arch = XyloArch::new(ArchFamily::MiniCpm5MoE);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(inter as u32);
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
// Evaluation: FP32 Reference vs Packed ARIES Hardware-Sim
// ============================================================================

/// Patch a template `MxqFile` with one expert's slab `@WEG` bank slices, `@PRM`, and `out_scales`,
/// returning a `CachedAriesLinear` bit-exact with silicon/runtime simulation.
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

/// Evaluate a compiled `MiniCPM5MoE` `.mxqpack` against its exact FP32 reference across one or
/// more causal token chunks.
pub fn eval_minicpm5_moe_mxqpack_chunks<S: MiniCpm5MoEWeightSource>(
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
    let inter = cfg.intermediate_size;
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let q_proj_dim = cfg.q_proj_out_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let eps = cfg.rms_norm_eps;
    let hadamard_blk = decode_optional_host_tensor_f32(&reader, "hadamard_max_block")?
        .and_then(|v| v.first().copied())
        .map(|v| v.round() as usize)
        .unwrap_or(0);

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();

    // Pass 1: exact FP32 reference hidden states.
    let (fp32_logits_opt, _) =
        calibrate_minicpm5_moe_fp32_chunks_rot(src, chunks, Some(n_layers), false, 0)?;

    // If total_tok > 64, compute FP32 logits directly via streaming; for <= 64 reuse fp32_logits_opt.
    let fp32_logits_all = if fp32_logits_opt.len() == total_tok {
        fp32_logits_opt
    } else {
        let mut h_fp32: Vec<Vec<f32>> = Vec::with_capacity(total_tok);
        let (_, embed) = src.read_tensor_f32("model.embed_tokens.weight")?;
        for ch in chunks {
            for &tid in *ch {
                h_fp32.push(embed[tid * h..(tid + 1) * h].to_vec());
            }
        }
        // Re-run FP32 backbone to get final hidden states for > 64 tokens.
        for l in 0..n_layers {
            let (_, in_ln) =
                src.read_tensor_f32(&format!("model.layers.{l}.input_layernorm.weight"))?;
            let (_, qw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
            let (_, kw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
            let (_, vw) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
            let q_norm = src
                .read_optional_tensor_f32(&format!("model.layers.{l}.self_attn.q_norm.weight"))?
                .map(|(_, v)| v);
            let k_norm = src
                .read_optional_tensor_f32(&format!("model.layers.{l}.self_attn.k_norm.weight"))?
                .map(|(_, v)| v);
            let att_gate_w = src.read_att_gate_weight(l)?;
            let att_gate_b = src.read_att_gate_bias(l)?;
            let (_, ow) =
                src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
            let xns: Vec<Vec<f32>> = h_fp32
                .iter()
                .map(|hv| rms_norm_f32(hv, &in_ln, eps))
                .collect();
            let qs = matmul_batch_f32(&qw, q_proj_dim, h, &xns);
            let ks = matmul_batch_f32(&kw, kv_dim, h, &xns);
            let vs = matmul_batch_f32(&vw, kv_dim, h, &xns);
            let att_gates: Option<Vec<Vec<f32>>> =
                if let Some((ref ag_shape, ref ag_w)) = att_gate_w {
                    let ag_oc = ag_shape.first().copied().unwrap_or(0);
                    let mut ags = matmul_batch_f32(ag_w, ag_oc, h, &xns);
                    if let Some(ref b) = att_gate_b {
                        for row in &mut ags {
                            for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                                *dst += bv;
                            }
                        }
                    }
                    Some(ags)
                } else {
                    None
                };
            let mut attns = Vec::with_capacity(total_tok);
            let mut cursor = 0usize;
            for &clen in &chunk_lens {
                let mut kc = Vec::with_capacity(clen);
                let mut vc = Vec::with_capacity(clen);
                for pos in 0..clen {
                    let idx = cursor + pos;
                    let (mut q, gate_opt) = if cfg.q_proj_has_gate {
                        let (qq, gg) =
                            split_q_gate_f32(&qs[idx], cfg.num_attention_heads, cfg.head_dim);
                        (qq, Some(gg))
                    } else {
                        (qs[idx].clone(), None)
                    };
                    let mut k = ks[idx].clone();
                    if let Some(ref qn) = q_norm {
                        rms_norm_heads_inplace(&mut q, qn, eps);
                    }
                    if let Some(ref kn) = k_norm {
                        rms_norm_heads_inplace(&mut k, kn, eps);
                    }
                    rope_inplace_simple(&mut q, cfg.head_dim, pos, cfg.rope_theta);
                    rope_inplace_simple(&mut k, cfg.head_dim, pos, cfg.rope_theta);
                    kc.push(k);
                    vc.push(vs[idx].clone());
                    let mut attn = causal_gqa_step_f32(
                        &q,
                        &kc,
                        &vc,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                    if let Some(ref ags) = att_gates {
                        apply_att_gate_inplace(
                            &mut attn,
                            &ags[idx],
                            cfg.num_attention_heads,
                            cfg.head_dim,
                        );
                    } else if let Some(ref gate) = gate_opt {
                        apply_att_gate_inplace(
                            &mut attn,
                            gate,
                            cfg.num_attention_heads,
                            cfg.head_dim,
                        );
                    }
                    attns.push(attn);
                }
                cursor += clen;
            }
            let os = matmul_batch_f32(&ow, h, q_dim, &attns);
            for (hv, ov) in h_fp32.iter_mut().zip(os.iter()) {
                for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                    *a += b;
                }
            }
            let (_, post_ln) =
                src.read_tensor_f32(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
            let xn2s: Vec<Vec<f32>> = h_fp32
                .iter()
                .map(|hv| rms_norm_f32(hv, &post_ln, eps))
                .collect();
            if cfg.is_dense_layer(l) {
                let (_, gw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
                let (_, uw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
                let (_, dw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.down_proj.weight"))?;
                let gs = matmul_batch_f32(&gw, inter, h, &xn2s);
                let us = matmul_batch_f32(&uw, inter, h, &xn2s);
                let sws: Vec<Vec<f32>> = gs
                    .iter()
                    .zip(us.iter())
                    .map(|(g, u)| swiglu_vec(g, u))
                    .collect();
                let ds = matmul_batch_f32(&dw, h, inter, &sws);
                for (hv, dv) in h_fp32.iter_mut().zip(ds.iter()) {
                    for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                        *a += b;
                    }
                }
            } else {
                let (rw, rb) = src.read_router_weights(l)?;
                let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];
                if si > 0 {
                    let (sgw, suw, sdw) = src.read_shared_expert_weights(l)?;
                    let sgs = matmul_batch_f32(&sgw, si, h, &xn2s);
                    let sus = matmul_batch_f32(&suw, si, h, &xn2s);
                    let ssws: Vec<Vec<f32>> = sgs
                        .iter()
                        .zip(sus.iter())
                        .map(|(g, u)| swiglu_vec(g, u))
                        .collect();
                    let sds = matmul_batch_f32(&sdw, h, si, &ssws);
                    for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                        for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                            *a += b;
                        }
                    }
                }
                for (t, xn) in xn2s.iter().enumerate() {
                    let routed = route_token_f32(
                        xn,
                        &rw,
                        rb.as_deref(),
                        cfg.n_routed_experts,
                        cfg.num_experts_per_tok,
                        cfg.routed_scaling_factor,
                    );
                    for (eid, wt) in routed {
                        let (gw, uw, dw) = src.read_expert_weights(l, eid)?;
                        let g = matvec_f32(xn, &gw, mi, h);
                        let u = matvec_f32(xn, &uw, mi, h);
                        let sw = swiglu_vec(&g, &u);
                        let d = matvec_f32(&sw, &dw, h, mi);
                        for (a, &b) in ffn_outs[t].iter_mut().zip(d.iter()) {
                            *a += b * wt;
                        }
                    }
                }
                for (hv, fo) in h_fp32.iter_mut().zip(ffn_outs.iter()) {
                    for (a, &b) in hv.iter_mut().zip(fo.iter()) {
                        *a += b;
                    }
                }
            }
        }
        let (_, final_norm) = src.read_tensor_f32("model.norm.weight")?;
        let (_, lm_w) = if cfg.tie_word_embeddings {
            src.read_tensor_f32("model.embed_tokens.weight")?
        } else {
            src.read_tensor_f32("lm_head.weight")?
        };
        let lm_xns: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|hv| rms_norm_f32(hv, &final_norm, eps))
            .collect();
        matmul_batch_f32(&lm_w, cfg.vocab_size, h, &lm_xns)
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
    let mut h_sim: Vec<Vec<f32>> = Vec::with_capacity(total_tok);
    for ch in chunks {
        for &tid in *ch {
            let row = match emb_meta.dtype {
                Some(HostTensorDtype::Q8) => {
                    let sc = emb_scales.as_deref().and_then(|s| s.get(tid).copied()).unwrap_or(1.0);
                    emb_raw[tid * h..(tid + 1) * h]
                        .iter()
                        .map(|&b| f32::from(b as i8) * sc)
                        .collect()
                }
                _ => decode_raw_host_f32(&emb_raw, emb_meta.dtype)[tid * h..(tid + 1) * h].to_vec(),
            };
            h_sim.push(row);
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
        let in_ln = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_input_layernorm"))?;
        let xns_raw: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &in_ln, eps))
            .collect();
        let mut xns = xns_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut xns {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }
        let (qs, ks, vs) = if let Ok(qkv_s) = load_proj_shards(&format!("layer_{l:02}_qkv_proj")) {
            let qkvs = run_shards_batch(&qkv_s, &xns)?;
            let mut qs = Vec::with_capacity(total_tok);
            let mut ks = Vec::with_capacity(total_tok);
            let mut vs = Vec::with_capacity(total_tok);
            for row in qkvs {
                qs.push(row[..q_proj_dim].to_vec());
                ks.push(row[q_proj_dim..q_proj_dim + kv_dim].to_vec());
                vs.push(row[q_proj_dim + kv_dim..q_proj_dim + 2 * kv_dim].to_vec());
            }
            (qs, ks, vs)
        } else {
            (
                run_shards_batch(&load_proj_shards(&format!("layer_{l:02}_q_proj"))?, &xns)?,
                run_shards_batch(&load_proj_shards(&format!("layer_{l:02}_k_proj"))?, &xns)?,
                run_shards_batch(&load_proj_shards(&format!("layer_{l:02}_v_proj"))?, &xns)?,
            )
        };
        let att_gate_bias =
            decode_optional_host_tensor_f32(&reader, &format!("layer_{l:02}_att_gate_bias"))?;
        let att_gates: Option<Vec<Vec<f32>>> =
            if let Ok(ag_s) = load_proj_shards(&format!("layer_{l:02}_att_gate")) {
                let mut ags = run_shards_batch(&ag_s, &xns)?;
                if let Some(ref b) = att_gate_bias {
                    for row in &mut ags {
                        for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                            *dst += bv;
                        }
                    }
                }
                Some(ags)
            } else if let Some(ag_head) =
                decode_optional_host_tensor_f32(&reader, &format!("layer_{l:02}_att_gate_head"))?
            {
                let mut ags = matmul_batch_f32(&ag_head, cfg.num_attention_heads, h, &xns_raw);
                if let Some(ref b) = att_gate_bias {
                    for row in &mut ags {
                        for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                            *dst += bv;
                        }
                    }
                }
                Some(ags)
            } else {
                None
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
                let (mut q, gate_opt) = if cfg.q_proj_has_gate {
                    let (qq, gg) =
                        split_q_gate_f32(&qs[idx], cfg.num_attention_heads, cfg.head_dim);
                    (qq, Some(gg))
                } else {
                    (qs[idx].clone(), None)
                };
                let mut k = ks[idx].clone();
                if let Some(ref qn) = q_norm {
                    rms_norm_heads_inplace(&mut q, qn, eps);
                }
                if let Some(ref kn) = k_norm {
                    rms_norm_heads_inplace(&mut k, kn, eps);
                }
                rope_inplace_simple(&mut q, cfg.head_dim, pos, cfg.rope_theta);
                rope_inplace_simple(&mut k, cfg.head_dim, pos, cfg.rope_theta);
                kc.push(k);
                vc.push(vs[idx].clone());
                let mut attn = causal_gqa_step_f32(
                    &q,
                    &kc,
                    &vc,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                );
                if let Some(ref ags) = att_gates {
                    apply_att_gate_inplace(
                        &mut attn,
                        &ags[idx],
                        cfg.num_attention_heads,
                        cfg.head_dim,
                    );
                } else if let Some(ref gate) = gate_opt {
                    apply_att_gate_inplace(&mut attn, gate, cfg.num_attention_heads, cfg.head_dim);
                }
                if hadamard_blk > 1 {
                    fwht_blocks_inplace(&mut attn, hadamard_blk);
                }
                attns.push(attn);
            }
            cursor += clen;
        }
        let os = run_shards_batch(&load_proj_shards(&format!("layer_{l:02}_o_proj"))?, &attns)?;
        for (hv, ov) in h_sim.iter_mut().zip(os.iter()) {
            for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                *a += b;
            }
        }

        let post_ln =
            decode_host_tensor_f32(&reader, &format!("layer_{l:02}_post_attention_layernorm"))?;
        let xn2_raw: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &post_ln, eps))
            .collect();
        let mut xn2_rot = xn2_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut xn2_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        if cfg.is_dense_layer(l) {
            let (gs, us) =
                if let Ok(gu_s) = load_proj_shards(&format!("layer_{l:02}_gate_up_proj")) {
                    let gus = run_shards_batch(&gu_s, &xn2_rot)?;
                    let mut gs = Vec::with_capacity(total_tok);
                    let mut us = Vec::with_capacity(total_tok);
                    for gu in gus {
                        let half = gu.len() / 2;
                        gs.push(gu[..half].to_vec());
                        us.push(gu[half..].to_vec());
                    }
                    (gs, us)
                } else {
                    (
                        run_shards_batch(
                            &load_proj_shards(&format!("layer_{l:02}_gate_proj"))?,
                            &xn2_rot,
                        )?,
                        run_shards_batch(
                            &load_proj_shards(&format!("layer_{l:02}_up_proj"))?,
                            &xn2_rot,
                        )?,
                    )
                };
            let mut sws: Vec<Vec<f32>> = gs
                .iter()
                .zip(us.iter())
                .map(|(g, u)| swiglu_vec(g, u))
                .collect();
            if hadamard_blk > 1 {
                for sw in &mut sws {
                    fwht_blocks_inplace(sw, hadamard_blk);
                }
            }
            let ds =
                run_shards_batch(&load_proj_shards(&format!("layer_{l:02}_down_proj"))?, &sws)?;
            for (hv, dv) in h_sim.iter_mut().zip(ds.iter()) {
                for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                    *a += b;
                }
            }
        } else {
            let meta_raw = reader
                .read_entry(&format!("layer_{l:02}_moe_meta.json"))
                .map_err(|e| EmitError::Other(e.to_string()))?;
            let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
                .map_err(|e| EmitError::Other(format!("parsing moe meta: {e}")))?;
            let router_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_moe_router_w"))?;
            let router_bias =
                decode_optional_host_tensor_f32(&reader, &format!("layer_{l:02}_moe_router_bias"))?;
            let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

            if meta.shared_intermediate_size > 0 {
                let sgu = run_shards_batch(
                    &load_proj_shards(&format!("layer_{l:02}_shared_gate_up_proj"))?,
                    &xn2_rot,
                )?;
                let mut ssw: Vec<Vec<f32>> = sgu
                    .iter()
                    .map(|row| {
                        let half = row.len() / 2;
                        swiglu_vec(&row[..half], &row[half..])
                    })
                    .collect();
                if hadamard_blk > 1 {
                    for sw in &mut ssw {
                        fwht_blocks_inplace(sw, hadamard_blk);
                    }
                }
                let sds = run_shards_batch(
                    &load_proj_shards(&format!("layer_{l:02}_shared_down_proj"))?,
                    &ssw,
                )?;
                for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                    for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                        *a += b;
                    }
                }
            }

            // Load group 0 templates & slabs for up and down banks.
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
                    for b in 0..MAX_DDR_BANKS {
                        if let Some(ref ename) = g.weg_entries[b] {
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
                    let scales_all = decode_host_tensor_f32(&reader, &g.out_scales_entry)?;
                    for (slot, &eid) in g.expert_ids.iter().enumerate() {
                        let mut slices: [Option<&[u8]>; MAX_DDR_BANKS] = [None; MAX_DDR_BANKS];
                        for b in 0..MAX_DDR_BANKS {
                            let per = g.weg_per_expert_bytes[b];
                            if per > 0
                                && let Some(ref buf) = bank_bufs[b]
                            {
                                slices[b] = Some(&buf[slot * per..(slot + 1) * per]);
                            }
                        }
                        let prm_s = &prm_all
                            [slot * g.prm_per_expert_bytes..(slot + 1) * g.prm_per_expert_bytes];
                        let sc_s = &scales_all[slot * g.out_scales_per_expert
                            ..(slot + 1) * g.out_scales_per_expert];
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
                let routed = route_token_f32(
                    &xn2_raw[t],
                    &router_w,
                    router_bias.as_deref(),
                    meta.num_experts,
                    meta.top_k,
                    meta.routed_scaling_factor,
                );
                for (eid, wt) in routed {
                    let gu = up_experts[eid]
                        .run_batch_dynamic(std::slice::from_ref(&xn2_rot[t]))
                        .remove(0);
                    let mut sw = swiglu_vec(&gu[..mi], &gu[mi..2 * mi]);
                    if hadamard_blk > 1 {
                        fwht_blocks_inplace(&mut sw, hadamard_blk);
                    }
                    let d = dn_experts[eid]
                        .run_batch_dynamic(std::slice::from_ref(&sw))
                        .remove(0);
                    for (a, &b) in ffn_outs[t].iter_mut().zip(d.iter()) {
                        *a += b * wt;
                    }
                }
            }
            for (hv, fo) in h_sim.iter_mut().zip(ffn_outs.iter()) {
                for (a, &b) in hv.iter_mut().zip(fo.iter()) {
                    *a += b;
                }
            }
        }
    }

    let final_norm = decode_host_tensor_f32(&reader, "final_norm")?;
    let mut sim_xns: Vec<Vec<f32>> = h_sim
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, eps))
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
    use crate::llm::parse_bits_map;
    use mxcc_target::AriesGemmIsaKnobs;

    #[test]
    fn parses_real_minicpm5_15b_a2_5b_config_fields() {
        let raw = r#"{
            "_name_or_path": "openbmb/MiniCPM5-15B-A2.5B",
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "bos_token_id": 0,
            "eos_token_id": [1, 130073],
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "max_position_embeddings": 524288,
            "model_type": "minicpm5_moe",
            "num_attention_heads": 32,
            "num_hidden_layers": 28,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "tie_word_embeddings": false,
            "vocab_size": 130560,
            "head_dim": 128,
            "moe_intermediate_size": 512,
            "n_routed_experts": 160,
            "n_shared_experts": 1,
            "num_experts_per_tok": 16,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true
        }"#;
        let cfg = MiniCpm5MoEConfig::from_hf_config_str(raw, "fallback").unwrap();
        assert_eq!(cfg.model_name, "openbmb/MiniCPM5-15B-A2.5B");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.intermediate_size, 8192);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.num_hidden_layers, 28);
        assert_eq!(cfg.n_routed_experts, 160);
        assert_eq!(cfg.num_experts_per_tok, 16);
        assert_eq!(cfg.n_shared_experts, 1);
        assert!(cfg.is_dense_layer(0));
        assert!(!cfg.is_dense_layer(1));
        assert!(cfg.use_gated_attention);
        assert!(!cfg.q_proj_has_gate);
        assert_eq!(cfg.q_proj_out_dim(), 4096);
        assert_eq!(cfg.kv_dim(), 256);
        assert!((cfg.routed_scaling_factor - 3.66).abs() < 1e-5);
        assert_eq!(cfg.eos_token_ids, vec![1, 130073]);
    }

    #[test]
    fn minicpm5_moe_calibrate_compile_mixed_w8_w4_and_eval_matches_fp32() {
        let cfg = MiniCpm5MoEConfig::synthetic_tiny();
        let model = SyntheticMiniCpm5MoEModel::generate(cfg.clone(), 0xC505);
        let tokens = [2usize, 7, 13, 29, 53, 97];
        let (_ref_logits, calib) =
            calibrate_minicpm5_moe_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        // Exercise mixed-precision MoE recipe: W8 body/shared/head + W4 routed experts via --bits-map.
        let bits_map = parse_bits_map(
            r#"{"rules": [
                {"layers": "*", "role": "moe_gate_up_proj", "bits": 4},
                {"layers": "*", "role": "moe_down_proj", "bits": 4}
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
            compile_minicpm5_moe_to_mxqpack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 2);

        let reader = MxqPackReader::parse(&pack).unwrap();
        MxqPackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::MiniCpm5MoE);
        assert_eq!(arch.num_experts, Some(4));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        // Verify dense L0 + att_gate + dynamic MoE L1 slab entries exist.
        for req in [
            "layer_00_att_gate.mxq",
            "layer_00_gate_up_proj.mxq",
            "layer_00_down_proj.mxq",
            "layer_01_att_gate.mxq",
            "layer_01_moe_meta.json",
            "layer_01_moe_router_w",
            "layer_01_shared_gate_up_proj.mxq",
            "layer_01_shared_down_proj.mxq",
            "layer_01_moe_gate_up_g0_tmpl.mxq",
            "layer_01_moe_gate_up_g0_prm",
            "layer_01_moe_gate_up_g0_out_scales",
            "layer_01_moe_gate_up_g0_max_w_l2",
            "layer_01_moe_down_g0_tmpl.mxq",
            "layer_01_moe_down_g0_prm",
            "layer_01_moe_down_g0_out_scales",
            "layer_01_moe_down_g0_max_w_l2",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected MiniCPM5-MoE pack entry '{req}'"
            );
        }
        let meta_raw = reader.read_entry("layer_01_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "sigmoid_with_bias_top_k");

        let eval = eval_minicpm5_moe_mxqpack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.99,
            "MiniCPM5-MoE eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.05,
            "MiniCPM5-MoE eval KL too high: {:.6}",
            eval.mean_kl_div
        );
    }
}
