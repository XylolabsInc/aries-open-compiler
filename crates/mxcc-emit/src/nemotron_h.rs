// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `Nemotron-Labs-Cascade-3-30B-A3B` / `NemotronHForCausalLM` (`model_type: "nemotron_h"`)
//! compiler (`mxcc compile-llm`) emitting native ARIES MLA100 `.mxq` subgraphs and compact 4-bank
//! DDR dynamic MoE expert slabs into a `.mxqpack` (`MXQP` v2) bundle with `ArchFamily::NemotronH`.
//!
//! Architecture summary (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, 52 layers):
//! - Hybrid block schedule via `hybrid_override_pattern`:
//!   `"MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"`
//!   (`23` Mamba-2 `'M'`, `6` NoPE GQA Attention `'*'`, `23` `ReLU^2` MoE `'E'`; also supports
//!   `'-'` dense `ReLU^2` MLP blocks for 4B/other Nemotron-H checkpoints).
//! - Pre-norm only (`backbone.layers.{i}.norm.weight`, plain one-centered RMSNorm with
//!   `layer_norm_epsilon = 1e-5`), top-level `backbone.embeddings.weight`, `backbone.norm_f.weight`,
//!   and `lm_head.weight`.
//! - Mamba-2 `'M'`: `in_proj` (`[z | x | B | C | dt]`) + causal 4-tap depthwise `conv1d` + SiLU +
//!   SSM recurrence (`dt = clamp(softplus(dt_raw + dt_bias), dt_min, dt_max)` where Cascade-3 uses
//!   `time_step_limit[0] = 0.0` vs Nano `time_step_min = 0.001`) + gated group RMSNorm
//!   (`norm_before_gate = false`, `n_groups = 8`) + `out_proj`.
//! - Attention `'*'`: NoPE (no RoPE, no q/k norm), GQA (`32` Q / `2` KV heads, `head_dim = 128`),
//!   softmax scale `1 / sqrt(head_dim)`.
//! - MoE `'E'`: 2-projection `ReLU^2` (`up_proj`, `down_proj`, no `gate_proj`), `128` routed
//!   experts (`top-6`, `I_moe = 1856`, `routed_scaling_factor = 2.5`, `SigmoidWithBiasTopK`) +
//!   `1` shared `ReLU^2` expert (`I_shared = 3712`), emitted in the wire-compatible 4-bank DDR
//!   slab format consumed directly by `aries_ext::moe_dispatch::MoeLayerDispatch`.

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

/// Per-bank `@WEG` weight slices plus Bank-0 `@PRM` descriptor bytes for one compiled expert.
type ExpertWegPrm = ([Option<Vec<u8>>; MAX_DDR_BANKS], Vec<u8>);

/// Per-layer `(up_bits_per_expert, down_bits_per_expert)` overrides for heterogeneous MoE expert
/// width groups (e.g., keeping hot experts at W4 and cold experts at W2 inside `MoeExpertBank`).
pub type NemotronHExpertBitsMap = BTreeMap<usize, (Vec<u8>, Vec<u8>)>;

/// Host FP32 vectors for one Mamba-2 `'M'` layer.
struct MambaHostWeights {
    conv_w: Vec<f32>,
    conv_b: Option<Vec<f32>>,
    a_log: Vec<f32>,
    d: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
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

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn relu2_vec(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let r = v.max(0.0);
            r * r
        })
        .collect()
}

/// Exact single-token Mamba-2 recurrence (`conv1d` + SiLU + SSM state update + gated group
/// RMSNorm with `norm_before_gate = false`), returning the `[d_inner]` vector fed to `out_proj`.
fn mamba2_step_f32(
    in_proj_out: &[f32],
    host: &MambaHostWeights,
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    cfg: &NemotronHConfig,
) -> Vec<f32> {
    let d_inner = cfg.d_inner();
    let n_heads = cfg.mamba_num_heads;
    let head_dim = cfg.mamba_head_dim;
    let n_groups = cfg.n_groups;
    let d_state = cfg.ssm_state_size;
    let conv_k = cfg.conv_kernel;
    let conv_dim = cfg.conv_dim();

    let z = &in_proj_out[..d_inner];
    let xbc = &in_proj_out[d_inner..d_inner + conv_dim];
    let dt_raw = &in_proj_out[d_inner + conv_dim..d_inner + conv_dim + n_heads];

    // 1. Causal depthwise conv1d over [x | B | C] + optional bias + SiLU.
    let km1 = conv_k.saturating_sub(1);
    let mut conv_out = vec![0.0f32; conv_dim];
    for (c, out_c) in conv_out.iter_mut().enumerate() {
        let mut acc = host.conv_b.as_deref().map_or(0.0, |b| b[c]);
        let w = &host.conv_w[c * conv_k..(c + 1) * conv_k];
        if km1 > 0 {
            let st = &mut conv_state[c * km1..(c + 1) * km1];
            for (&s_val, &w_val) in st.iter().zip(w[..km1].iter()) {
                acc += s_val * w_val;
            }
            acc += xbc[c] * w[km1];
            if km1 > 1 {
                st.copy_within(1..km1, 0);
            }
            st[km1 - 1] = xbc[c];
        } else {
            acc += xbc[c] * w[0];
        }
        *out_c = silu_f32(acc);
    }

    // 2. Split conv_out into x [n_heads, head_dim], B [n_groups, d_state], C [n_groups, d_state].
    let x_c = &conv_out[..d_inner];
    let b_c = &conv_out[d_inner..d_inner + n_groups * d_state];
    let c_c = &conv_out[d_inner + n_groups * d_state..conv_dim];

    // 3. Per-head SSM recurrence.
    let heads_per_group = (n_heads / n_groups.max(1)).max(1);
    let dt_min = cfg.effective_dt_min();
    let dt_max = cfg.effective_dt_max();
    let mut y = vec![0.0f32; d_inner];
    for h_idx in 0..n_heads {
        let g = h_idx / heads_per_group;
        let mut dt = softplus_f32(dt_raw[h_idx] + host.dt_bias[h_idx]).max(dt_min);
        if let Some(hi) = dt_max {
            dt = dt.min(hi);
        }
        let a_val = -host.a_log[h_idx].exp();
        let d_a = (a_val * dt).exp();
        let d_h = host.d[h_idx];
        let b_g = &b_c[g * d_state..(g + 1) * d_state];
        let c_g = &c_c[g * d_state..(g + 1) * d_state];
        for p in 0..head_dim {
            let hp = h_idx * head_dim + p;
            let x_hp = x_c[hp];
            let dt_x = dt * x_hp;
            let st_row = &mut ssm_state[hp * d_state..(hp + 1) * d_state];
            let mut acc = 0.0f32;
            for ((st_s, &b_s), &c_s) in st_row.iter_mut().zip(b_g.iter()).zip(c_g.iter()) {
                let next = d_a * *st_s + dt_x * b_s;
                *st_s = next;
                acc += next * c_s;
            }
            y[hp] = acc + d_h * x_hp;
        }
    }

    // 4. Gated group RMSNorm (`norm_before_gate = false`): gate first (`y * silu(z)`), then
    //    group-wise RMSNorm across `n_groups` groups of `d_inner / n_groups` channels.
    for (yv, &zv) in y.iter_mut().zip(z.iter()) {
        *yv *= silu_f32(zv);
    }
    let group_ch = d_inner / n_groups.max(1);
    let mut yn = vec![0.0f32; d_inner];
    for g in 0..n_groups {
        let s = g * group_ch;
        let e = s + group_ch;
        let normed = rms_norm_f32(&y[s..e], &host.norm_w[s..e], cfg.layer_norm_epsilon);
        yn[s..e].copy_from_slice(&normed);
    }
    yn
}

/// Causal NoPE GQA attention step (`scale = 1 / sqrt(head_dim)`, no RoPE, no q/k norm).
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
            *s = (*s - max_s).exp();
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
/// (`RouterScoring::SigmoidWithBiasTopK`).
fn route_token_f32(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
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
    let denom: f32 = if norm_topk_prob {
        scored.iter().map(|(_, _, w)| *w).sum::<f32>().max(1e-20)
    } else {
        1.0
    };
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

/// Hybrid layer kind decoded from `hybrid_override_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemotronHBlockKind {
    /// `'M'` — Mamba-2 state-space mixer.
    Mamba,
    /// `'*'` — NoPE causal GQA self-attention.
    Attention,
    /// `'E'` — `ReLU^2` MoE (routed + optional shared expert).
    Moe,
    /// `'-'` — Dense `ReLU^2` MLP (2-projection, used in 4B/dense Nemotron-H checkpoints).
    Mlp,
}

impl NemotronHBlockKind {
    pub fn from_pattern_char(ch: char) -> Result<Self> {
        match ch {
            'M' => Ok(Self::Mamba),
            '*' => Ok(Self::Attention),
            'E' => Ok(Self::Moe),
            '-' => Ok(Self::Mlp),
            other => Err(EmitError::Other(format!(
                "unsupported Nemotron-H hybrid_override_pattern symbol '{other}' (expected M, *, E, or -)"
            ))),
        }
    }
}

/// Returns `true` when `config_path` describes a `NemotronHForCausalLM` (`nemotron_h`) checkpoint.
pub fn is_nemotron_h_config_json(config_path: &Path) -> bool {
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
    if mt == "nemotron_h" {
        return true;
    }
    v.get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .any(|s| s.eq_ignore_ascii_case("NemotronHForCausalLM"))
        })
}

fn parse_time_step_limit(val: Option<&serde_json::Value>) -> Result<Option<(f32, Option<f32>)>> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let arr = v.as_array().ok_or_else(|| {
        EmitError::Other("Nemotron-H config 'time_step_limit' must be a 2-element array".into())
    })?;
    if arr.len() != 2 {
        return Err(EmitError::Other(format!(
            "Nemotron-H config 'time_step_limit' must have 2 elements, got {}",
            arr.len()
        )));
    }
    let lo = arr[0].as_f64().ok_or_else(|| {
        EmitError::Other("Nemotron-H config 'time_step_limit[0]' must be a number".into())
    })? as f32;
    let hi = match &arr[1] {
        serde_json::Value::Null => None,
        serde_json::Value::Number(n) => n.as_f64().map(|x| x as f32).filter(|x| x.is_finite()),
        serde_json::Value::String(s)
            if matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "inf" | "+inf" | "infinity" | "+infinity"
            ) =>
        {
            None
        }
        other => {
            return Err(EmitError::Other(format!(
                "Nemotron-H config 'time_step_limit[1]' invalid value {other}"
            )));
        }
    };
    Ok(Some((lo, hi)))
}

/// Parsed configuration for `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NemotronHConfig {
    pub model_name: String,
    pub model_type: String,
    pub hybrid_override_pattern: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_epsilon: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    // Attention ('*')
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attention_bias: bool,
    // Mamba-2 ('M')
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub n_groups: usize,
    pub ssm_state_size: usize,
    pub conv_kernel: usize,
    pub use_conv_bias: bool,
    pub mamba_hidden_act: String,
    pub time_step_min: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_step_limit: Option<(f32, Option<f32>)>,
    // MoE ('E')
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub n_shared_experts: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub mlp_hidden_act: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
}

impl NemotronHConfig {
    pub fn from_hf_config_str(text: &str, fallback_name: &str) -> Result<Self> {
        let top: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| EmitError::Other(format!("parsing Nemotron-H config: {e}")))?;
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let req_usize = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| {
                    EmitError::Other(format!("Nemotron-H config missing integer '{k}'"))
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
        let hybrid_override_pattern = v
            .get("hybrid_override_pattern")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                EmitError::Other("Nemotron-H config missing 'hybrid_override_pattern'".into())
            })?
            .to_string();
        if hybrid_override_pattern.chars().count() != num_hidden_layers {
            return Err(EmitError::Other(format!(
                "Nemotron-H hybrid_override_pattern length {} != num_hidden_layers {num_hidden_layers}",
                hybrid_override_pattern.chars().count()
            )));
        }
        for ch in hybrid_override_pattern.chars() {
            NemotronHBlockKind::from_pattern_char(ch)?;
        }

        let intermediate_size = opt_usize("intermediate_size", 1856);
        let max_position_embeddings = opt_usize("max_position_embeddings", 1_048_576);
        let layer_norm_epsilon = v
            .get("layer_norm_epsilon")
            .or_else(|| v.get("norm_eps"))
            .or_else(|| v.get("rms_norm_eps"))
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(1e-5);
        let tie_word_embeddings = v
            .get("tie_word_embeddings")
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

        let num_attention_heads = opt_usize("num_attention_heads", 32);
        let num_key_value_heads = opt_usize("num_key_value_heads", num_attention_heads);
        let head_dim = opt_usize("head_dim", hidden_size / num_attention_heads.max(1));
        let attention_bias = v
            .get("attention_bias")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);

        let mamba_num_heads = opt_usize("mamba_num_heads", 64);
        let mamba_head_dim = opt_usize("mamba_head_dim", 64);
        let n_groups = opt_usize("n_groups", 8);
        let ssm_state_size = opt_usize("ssm_state_size", 128);
        let conv_kernel = opt_usize("conv_kernel", 4);
        let use_conv_bias = v
            .get("use_conv_bias")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let mamba_hidden_act = v
            .get("mamba_hidden_act")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("silu")
            .to_string();
        let time_step_min = v
            .get("time_step_min")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(0.001);
        let time_step_limit = parse_time_step_limit(v.get("time_step_limit"))?;

        let n_routed_experts = v
            .get("n_routed_experts")
            .or_else(|| v.get("num_experts"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let num_experts_per_tok = opt_usize("num_experts_per_tok", 6);
        let moe_intermediate_size = opt_usize("moe_intermediate_size", intermediate_size);
        let n_shared_experts = opt_usize("n_shared_experts", 1);
        let moe_shared_expert_intermediate_size = opt_usize(
            "moe_shared_expert_intermediate_size",
            moe_intermediate_size.saturating_mul(n_shared_experts),
        );
        let mlp_hidden_act = v
            .get("mlp_hidden_act")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("relu2")
            .to_string();
        let norm_topk_prob = v
            .get("norm_topk_prob")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let routed_scaling_factor = v
            .get("routed_scaling_factor")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(2.5);

        let model_name = top
            .get("_name_or_path")
            .or_else(|| top.get("model_name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name)
            .to_string();

        Ok(Self {
            model_name,
            model_type: "nemotron_h".to_string(),
            hybrid_override_pattern,
            num_hidden_layers,
            hidden_size,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            layer_norm_epsilon,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attention_bias,
            mamba_num_heads,
            mamba_head_dim,
            n_groups,
            ssm_state_size,
            conv_kernel,
            use_conv_bias,
            mamba_hidden_act,
            time_step_min,
            time_step_limit,
            n_routed_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            n_shared_experts,
            moe_shared_expert_intermediate_size,
            mlp_hidden_act,
            norm_topk_prob,
            routed_scaling_factor,
        })
    }

    pub fn from_hf_config_json(path: &Path, fallback_name: &str) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        Self::from_hf_config_str(&txt, fallback_name)
    }

    /// Tiny 3-layer `"M*E"` synthetic Nemotron-H model (`L0 = Mamba-2`, `L1 = NoPE Attention`,
    /// `L2 = ReLU^2 MoE` with 8 experts / top-2 + 1 shared expert).
    ///
    /// Dimensions (`H = 128, d_inner = 128, q_dim = 128, shared_inter = 128, moe_inter = 256,
    /// vocab_size = 256`) are 64/128-aligned and satisfy MLA100 Rule-5b (`mac_k = 256` for W6 on
    /// `K = 128` Mamba/Attn/Shared/Head and W4 on `K = 256` MoE `down_proj`, plus 1 tile/core
    /// `Global4` on `N = 256` MoE `up_proj`).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-nemotron-h-3L-128".to_string(),
            model_type: "nemotron_h".to_string(),
            hybrid_override_pattern: "M*E".to_string(),
            num_hidden_layers: 3,
            hidden_size: 128,
            intermediate_size: 256,
            vocab_size: 256,
            max_position_embeddings: 4096,
            layer_norm_epsilon: 1e-5,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![11],
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            attention_bias: false,
            mamba_num_heads: 4,
            mamba_head_dim: 32,
            n_groups: 2,
            ssm_state_size: 16,
            conv_kernel: 4,
            use_conv_bias: true,
            mamba_hidden_act: "silu".to_string(),
            time_step_min: 0.001,
            time_step_limit: Some((0.0, None)),
            n_routed_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            n_shared_experts: 1,
            moe_shared_expert_intermediate_size: 128,
            mlp_hidden_act: "relu2".to_string(),
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
        }
    }

    pub fn block_kind(&self, l: usize) -> Result<NemotronHBlockKind> {
        let ch = self
            .hybrid_override_pattern
            .chars()
            .nth(l)
            .ok_or_else(|| {
                EmitError::Other(format!(
                    "layer index {l} out of range for pattern '{}'",
                    self.hybrid_override_pattern
                ))
            })?;
        NemotronHBlockKind::from_pattern_char(ch)
    }

    #[inline]
    pub fn d_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    #[inline]
    pub fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    #[inline]
    pub fn in_proj_dim(&self) -> usize {
        self.d_inner() + self.conv_dim() + self.mamba_num_heads
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn shared_intermediate_size(&self) -> usize {
        if self.n_shared_experts == 0 {
            0
        } else {
            self.moe_shared_expert_intermediate_size
        }
    }

    /// Effective Mamba-2 `dt` floor: `time_step_limit[0]` when present (`0.0` on Cascade-3),
    /// otherwise `time_step_min` (`0.001` on Nano-30B).
    #[inline]
    pub fn effective_dt_min(&self) -> f32 {
        self.time_step_limit
            .map(|(lo, _)| lo)
            .unwrap_or(self.time_step_min)
    }

    /// Effective Mamba-2 `dt` ceiling: `time_step_limit[1]` when present and finite, else `None`.
    #[inline]
    pub fn effective_dt_max(&self) -> Option<f32> {
        self.time_step_limit
            .and_then(|(_, hi)| hi)
            .filter(|v| v.is_finite())
    }

    pub fn emits_any_a16(&self, opts: &CompileLlmOptions) -> bool {
        for role in [
            "mamba_in_proj",
            "mamba_out_proj",
            "qkv_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "shared_up_proj",
            "shared_down_proj",
            "moe_up_proj",
            "moe_down_proj",
            "mlp_up_proj",
            "mlp_down_proj",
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

pub trait NemotronHWeightSource: Send + Sync {
    fn config(&self) -> &NemotronHConfig;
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

    /// Read `(up_w[I_moe, H], down_w[H, I_moe])` for routed `ReLU^2` expert `e` of layer `l`.
    /// Supports both per-expert keys (`backbone.layers.{l}.mixer.experts.{e}.{up,down}_proj.weight`)
    /// and stacked 3D fallback (`experts.up_proj` + `experts.down_proj`).
    fn read_expert_weights(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = self.config();
        let u_key = format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight");
        let d_key = format!("backbone.layers.{l}.mixer.experts.{e}.down_proj.weight");
        if self.has_tensor(&u_key) && self.has_tensor(&d_key) {
            let (_, uw) = self.read_tensor_f32(&u_key)?;
            let (_, dw) = self.read_tensor_f32(&d_key)?;
            return Ok((uw, dw));
        }
        let u_all_key = format!("backbone.layers.{l}.mixer.experts.up_proj");
        let d_all_key = format!("backbone.layers.{l}.mixer.experts.down_proj");
        let (_, u_all) = self.read_tensor_f32(&u_all_key)?;
        let (_, d_all) = self.read_tensor_f32(&d_all_key)?;
        let h = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let stride = mi * h;
        let uw = u_all[e * stride..(e + 1) * stride].to_vec();
        let dw = d_all[e * stride..(e + 1) * stride].to_vec();
        Ok((uw, dw))
    }

    /// Read `(up_w[I_shared, H], down_w[H, I_shared])` for the shared `ReLU^2` expert of layer `l`.
    fn read_shared_expert_weights(&self, l: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        for stem in ["shared_experts", "shared_expert"] {
            let u_key = format!("backbone.layers.{l}.mixer.{stem}.up_proj.weight");
            let d_key = format!("backbone.layers.{l}.mixer.{stem}.down_proj.weight");
            if self.has_tensor(&u_key) && self.has_tensor(&d_key) {
                let (_, uw) = self.read_tensor_f32(&u_key)?;
                let (_, dw) = self.read_tensor_f32(&d_key)?;
                return Ok((uw, dw));
            }
        }
        Err(EmitError::Other(format!(
            "layer {l} missing shared_experts/shared_expert up_proj/down_proj weights"
        )))
    }

    /// Read `(router_w[E, H], optional router_bias[E])` for MoE layer `l`.
    fn read_router_weights(&self, l: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (_, w) = self.read_tensor_f32(&format!("backbone.layers.{l}.mixer.gate.weight"))?;
        let bias = self
            .read_optional_tensor_f32(&format!(
                "backbone.layers.{l}.mixer.gate.e_score_correction_bias"
            ))?
            .or(self.read_optional_tensor_f32(&format!("backbone.layers.{l}.mixer.gate.bias"))?)
            .map(|(_, b)| b);
        Ok((w, bias))
    }
}

fn read_mamba_host_weights<S: NemotronHWeightSource>(src: &S, l: usize) -> Result<MambaHostWeights> {
    let (_, conv_w) =
        src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.conv1d.weight"))?;
    let conv_b = src
        .read_optional_tensor_f32(&format!("backbone.layers.{l}.mixer.conv1d.bias"))?
        .map(|(_, b)| b);
    let (_, a_log) = src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.A_log"))?;
    let (_, d) = src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.D"))?;
    let (_, dt_bias) = src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.dt_bias"))?;
    let (_, norm_w) = src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.norm.weight"))?;
    Ok(MambaHostWeights {
        conv_w,
        conv_b,
        a_log,
        d,
        dt_bias,
        norm_w,
    })
}

pub struct NemotronHSafetensorsDir {
    dir: PathBuf,
    config: NemotronHConfig,
    index: HashMap<String, SafetensorEntry>,
}

impl NemotronHSafetensorsDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("nemotron-h");
        let config = NemotronHConfig::from_hf_config_json(&dir.join("config.json"), fallback)?;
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
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            index,
        })
    }
}

impl NemotronHWeightSource for NemotronHSafetensorsDir {
    fn config(&self) -> &NemotronHConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from Nemotron-H safetensors in {}",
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

/// Deterministic synthetic `NemotronH` model for fast end-to-end compilation & accuracy tests.
pub struct SyntheticNemotronHModel {
    pub config: NemotronHConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticNemotronHModel {
    pub fn generate(config: NemotronHConfig, seed: u64) -> Self {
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
        let d_inner = config.d_inner();
        let conv_dim = config.conv_dim();
        let in_proj_dim = config.in_proj_dim();
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let mi = config.moe_intermediate_size;
        let si = config.shared_intermediate_size();
        let inter = config.intermediate_size;

        let inv_h = (h as f32).sqrt().recip() * 0.5;
        let inv_d = (d_inner as f32).sqrt().recip() * 0.5;
        let inv_q = (q_dim as f32).sqrt().recip() * 0.5;
        let inv_m = (mi as f32).sqrt().recip() * 0.35;
        let inv_s = (si.max(1) as f32).sqrt().recip() * 0.35;
        let inv_i = (inter.max(1) as f32).sqrt().recip() * 0.35;

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "backbone.embeddings.weight".into(),
            make_mat(&mut st, config.vocab_size, h, 0.25),
        );

        for l in 0..config.num_hidden_layers {
            tensors.insert(
                format!("backbone.layers.{l}.norm.weight"),
                make_vec(&mut st, h, 1.0, 0.05),
            );
            let kind = config
                .block_kind(l)
                .expect("synthetic config pattern must be valid");
            match kind {
                NemotronHBlockKind::Mamba => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.in_proj.weight"),
                        make_mat(&mut st, in_proj_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.out_proj.weight"),
                        make_mat(&mut st, h, d_inner, inv_d),
                    );
                    let conv_vals: Vec<f32> = (0..conv_dim * config.conv_kernel)
                        .map(|_| next_norm(&mut st) * 0.25)
                        .collect();
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.conv1d.weight"),
                        (vec![conv_dim, 1, config.conv_kernel], conv_vals),
                    );
                    if config.use_conv_bias {
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.conv1d.bias"),
                            make_vec(&mut st, conv_dim, 0.0, 0.05),
                        );
                    }
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.A_log"),
                        make_vec(&mut st, config.mamba_num_heads, -1.0, 0.25),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.D"),
                        make_vec(&mut st, config.mamba_num_heads, 1.0, 0.1),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.dt_bias"),
                        make_vec(&mut st, config.mamba_num_heads, -2.0, 0.2),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.norm.weight"),
                        make_vec(&mut st, d_inner, 1.0, 0.05),
                    );
                }
                NemotronHBlockKind::Attention => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.q_proj.weight"),
                        make_mat(&mut st, q_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.k_proj.weight"),
                        make_mat(&mut st, kv_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.v_proj.weight"),
                        make_mat(&mut st, kv_dim, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.o_proj.weight"),
                        make_mat(&mut st, h, q_dim, inv_q),
                    );
                }
                NemotronHBlockKind::Moe => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.gate.weight"),
                        make_mat(&mut st, config.n_routed_experts, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.gate.e_score_correction_bias"),
                        make_vec(&mut st, config.n_routed_experts, 0.0, 0.05),
                    );
                    if si > 0 {
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.shared_experts.up_proj.weight"),
                            make_mat(&mut st, si, h, inv_h),
                        );
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.shared_experts.down_proj.weight"),
                            make_mat(&mut st, h, si, inv_s),
                        );
                    }
                    for e in 0..config.n_routed_experts {
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"),
                            make_mat(&mut st, mi, h, inv_h),
                        );
                        tensors.insert(
                            format!("backbone.layers.{l}.mixer.experts.{e}.down_proj.weight"),
                            make_mat(&mut st, h, mi, inv_m),
                        );
                    }
                }
                NemotronHBlockKind::Mlp => {
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.up_proj.weight"),
                        make_mat(&mut st, inter, h, inv_h),
                    );
                    tensors.insert(
                        format!("backbone.layers.{l}.mixer.down_proj.weight"),
                        make_mat(&mut st, h, inter, inv_i),
                    );
                }
            }
        }

        tensors.insert("backbone.norm_f.weight".into(), make_vec(&mut st, h, 1.0, 0.05));
        if !config.tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".into(),
                make_mat(&mut st, config.vocab_size, h, inv_h),
            );
        }
        Self { config, tensors }
    }
}

impl NemotronHWeightSource for SyntheticNemotronHModel {
    fn config(&self) -> &NemotronHConfig {
        &self.config
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic Nemotron-H tensor '{name}' missing")))
    }
}

// ============================================================================
// FP32 Forward Pass + Per-Role & Per-Expert Calibration
// ============================================================================

fn quantize_embed_rows_q8(embed: &[f32], vocab: usize, h: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q8 = vec![0u8; vocab * h];
    let mut scales = vec![1.0f32; vocab];
    for (r, scale_out) in scales.iter_mut().enumerate() {
        let row = &embed[r * h..(r + 1) * h];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / sc;
        *scale_out = sc;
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

/// Run an exact FP32 forward pass over causal token chunks to calibrate Mamba-2, NoPE Attention,
/// shared/routed `ReLU^2` MoE, dense `ReLU^2` MLP, and `lm_head` output scales (plus optional
/// activation rows for GPTQ).
pub fn calibrate_nemotron_h_fp32_chunks_rot<S: NemotronHWeightSource>(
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
    let d_inner = cfg.d_inner();
    let in_proj_dim = cfg.in_proj_dim();
    let conv_dim = cfg.conv_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let inter = cfg.intermediate_size;
    let eps = cfg.layer_norm_epsilon;

    let (_, embed) = src.read_tensor_f32("backbone.embeddings.weight")?;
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
        let (_, norm_w) = src.read_tensor_f32(&format!("backbone.layers.{l}.norm.weight"))?;
        let xns: Vec<Vec<f32>> = h_states
            .iter()
            .map(|hv| rms_norm_f32(hv, &norm_w, eps))
            .collect();

        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let (_, in_w) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.in_proj.weight"))?;
                let (_, out_w) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.out_proj.weight"))?;
                let host = read_mamba_host_weights(src, l)?;

                let proj_outs = matmul_batch_f32(&in_w, in_proj_dim, h, &xns);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mamba_in_proj"),
                    &xns,
                    &proj_outs,
                    in_proj_dim,
                    collect_inputs,
                    hadamard_max_block,
                );

                let km1 = cfg.conv_kernel.saturating_sub(1);
                let mut yns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut conv_state = vec![0.0f32; conv_dim * km1];
                    let mut ssm_state = vec![0.0f32; d_inner * cfg.ssm_state_size];
                    for pos in 0..clen {
                        let yn = mamba2_step_f32(
                            &proj_outs[cursor + pos],
                            &host,
                            &mut conv_state,
                            &mut ssm_state,
                            cfg,
                        );
                        yns.push(yn);
                    }
                    cursor += clen;
                }
                let outs = matmul_batch_f32(&out_w, h, d_inner, &yns);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mamba_out_proj"),
                    &yns,
                    &outs,
                    h,
                    collect_inputs,
                    hadamard_max_block,
                );
                for (hv, ov) in h_states.iter_mut().zip(outs.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Attention => {
                let (_, qw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.q_proj.weight"))?;
                let (_, kw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.k_proj.weight"))?;
                let (_, vw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.v_proj.weight"))?;
                let (_, ow) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.o_proj.weight"))?;

                let qs = matmul_batch_f32(&qw, q_dim, h, &xns);
                let ks = matmul_batch_f32(&kw, kv_dim, h, &xns);
                let vs = matmul_batch_f32(&vw, kv_dim, h, &xns);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_q_proj"),
                    &xns,
                    &qs,
                    q_dim,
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

                // NoPE causal GQA: no RoPE, no q_norm/k_norm.
                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut kc = Vec::with_capacity(clen);
                    let mut vc = Vec::with_capacity(clen);
                    for pos in 0..clen {
                        let idx = cursor + pos;
                        kc.push(ks[idx].clone());
                        vc.push(vs[idx].clone());
                        let attn = causal_gqa_step_f32(
                            &qs[idx],
                            &kc,
                            &vc,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                        );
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
            }
            NemotronHBlockKind::Moe => {
                let (router_w, router_bias) = src.read_router_weights(l)?;
                let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

                if si > 0 {
                    let (suw, sdw) = src.read_shared_expert_weights(l)?;
                    let sus = matmul_batch_f32(&suw, si, h, &xns);
                    let sacts: Vec<Vec<f32>> = sus.iter().map(|u| relu2_vec(u)).collect();
                    let sds = matmul_batch_f32(&sdw, h, si, &sacts);
                    record_calib_proj(
                        &mut calib,
                        &format!("layer_{l:02}_shared_up_proj"),
                        &xns,
                        &sus,
                        si,
                        collect_inputs,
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
                    for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                        for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                            *a += b;
                        }
                    }
                }

                let mut expert_tokens: Vec<Vec<(usize, f32)>> =
                    vec![Vec::new(); cfg.n_routed_experts];
                for (t, xn) in xns.iter().enumerate() {
                    let routed = route_token_f32(
                        xn,
                        &router_w,
                        router_bias.as_deref(),
                        cfg.n_routed_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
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
                    let (uw, dw) = src.read_expert_weights(l, e)?;
                    let ex_xs: Vec<Vec<f32>> = toks.iter().map(|&(t, _)| xns[t].clone()).collect();
                    let us = matmul_batch_f32(&uw, mi, h, &ex_xs);
                    let acts: Vec<Vec<f32>> = us.iter().map(|u| relu2_vec(u)).collect();
                    let ds = matmul_batch_f32(&dw, h, mi, &acts);
                    record_calib_proj(
                        &mut calib,
                        &format!("layer_{l:02}_moe_e{e:03}_up"),
                        &ex_xs,
                        &us,
                        mi,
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
            NemotronHBlockKind::Mlp => {
                let (_, uw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.up_proj.weight"))?;
                let (_, dw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.down_proj.weight"))?;
                let us = matmul_batch_f32(&uw, inter, h, &xns);
                let acts: Vec<Vec<f32>> = us.iter().map(|u| relu2_vec(u)).collect();
                let ds = matmul_batch_f32(&dw, h, inter, &acts);
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mlp_up_proj"),
                    &xns,
                    &us,
                    inter,
                    collect_inputs,
                    hadamard_max_block,
                );
                record_calib_proj(
                    &mut calib,
                    &format!("layer_{l:02}_mlp_down_proj"),
                    &acts,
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
            }
        }
    }

    let (_, final_norm) = src.read_tensor_f32("backbone.norm_f.weight")?;
    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("backbone.embeddings.weight")?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };
    let lm_xns: Vec<Vec<f32>> = h_states
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, eps))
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
// Compiler: NemotronH -> .mxqpack (with Dynamic 4-Bank DDR MoE Expert Slabs)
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

fn quantize_matrix(
    w_f32: &[f32],
    oc: usize,
    ic: usize,
    bits: u8,
    calib_key: &str,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> mxcc_quant::QuantizedWeight {
    match opts.weight_method {
        WeightQuantMethod::MinMax => quantize_per_channel_minmax(w_f32, oc, ic, bits),
        WeightQuantMethod::Gptq {
            damp_percent,
            actorder,
            block_size,
        } => {
            let acts = calib
                .and_then(|c| c.calib_inputs.get(calib_key))
                .map_or(&[][..], Vec::as_slice);
            // Experts that receive no calibration tokens use GPTQ's MSE fallback.
            // That fallback preserves the requested W4 grid.
            quantize_gptq_from_activations_with_options(
                w_f32,
                oc,
                ic,
                acts,
                bits,
                damp_percent,
                actorder,
                block_size,
                opts.w4_gptq_options(ic, acts.len()),
                None,
            )
        }
        _ => quantize_per_channel_mse(w_f32, oc, ic, bits),
    }
}

/// Compile one MoE bank (`up` or `down`) across `0..num_experts` into one or more homogeneous
/// bitwidth groups (`g0`, `g1`, ...) inside `MoeBankMeta` so both uniform and heterogeneous
/// per-expert bitwidth plans (e.g., hot experts W4 + cold experts W2) work seamlessly.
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

    // Group expert IDs deterministically by bitwidth (preserving first-seen width order).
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

/// Compile a `NemotronHForCausalLM` model into a verified `.mxqpack` (`MXQP` v2) bundle with
/// compact 4-bank DDR dynamic MoE expert slabs.
pub fn compile_nemotron_h_to_mxqpack_calibrated<S: NemotronHWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    compile_nemotron_h_to_mxqpack_with_expert_bits(src, opts, calib, None)
}

/// Variant of [`compile_nemotron_h_to_mxqpack_calibrated`] accepting optional per-layer,
/// per-expert bitwidth overrides (`expert_bits_map`) so least-routed experts can be packed into
/// narrower `MoeExpertBank` groups (e.g., W2) alongside wider hot-expert groups (e.g., W4).
pub fn compile_nemotron_h_to_mxqpack_with_expert_bits<S: NemotronHWeightSource>(
    src: &S,
    opts: &CompileLlmOptions,
    calib: Option<&LlamaCalibData>,
    expert_bits_map: Option<&NemotronHExpertBitsMap>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = src.config();
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let h = cfg.hidden_size;
    let d_inner = cfg.d_inner();
    let conv_dim = cfg.conv_dim();
    let in_proj_dim = cfg.in_proj_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let inter = cfg.intermediate_size;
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
    let (_, embed_f32) = src.read_tensor_f32("backbone.embeddings.weight")?;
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
    acc.host_tensors_emitted += 2;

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

    // 2. Compile each hybrid layer 0..n_layers.
    for l in 0..n_layers {
        let (_, norm_w) = src.read_tensor_f32(&format!("backbone.layers.{l}.norm.weight"))?;
        builder
            .add_host_tensor(
                format!("layer_{l:02}_norm"),
                HostTensorDtype::Fp32,
                vec![h as u64],
                &f32_slice_to_le_bytes(&norm_w),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        acc.host_tensors_emitted += 1;

        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let (_, in_w) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.in_proj.weight"))?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mamba_in_proj"),
                    "mamba_in_proj",
                    &format!("layer_{l:02}_mamba_in_proj"),
                    in_w,
                    in_proj_dim,
                    h,
                    opts.effective_bits_for(Some(l), "mamba_in_proj"),
                    None,
                    false,
                )?;

                let host = read_mamba_host_weights(src, l)?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_conv_w"),
                        HostTensorDtype::Fp32,
                        vec![conv_dim as u64, cfg.conv_kernel as u64],
                        &f32_slice_to_le_bytes(&host.conv_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
                if let Some(ref cb) = host.conv_b {
                    builder
                        .add_host_tensor(
                            format!("layer_{l:02}_mamba_conv_b"),
                            HostTensorDtype::Fp32,
                            vec![conv_dim as u64],
                            &f32_slice_to_le_bytes(cb),
                        )
                        .map_err(|e| EmitError::Other(e.to_string()))?;
                    acc.host_tensors_emitted += 1;
                }
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_a_log"),
                        HostTensorDtype::Fp32,
                        vec![cfg.mamba_num_heads as u64],
                        &f32_slice_to_le_bytes(&host.a_log),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_d"),
                        HostTensorDtype::Fp32,
                        vec![cfg.mamba_num_heads as u64],
                        &f32_slice_to_le_bytes(&host.d),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_dt_bias"),
                        HostTensorDtype::Fp32,
                        vec![cfg.mamba_num_heads as u64],
                        &f32_slice_to_le_bytes(&host.dt_bias),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_mamba_norm"),
                        HostTensorDtype::Fp32,
                        vec![d_inner as u64],
                        &f32_slice_to_le_bytes(&host.norm_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 4;

                let (_, out_w) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.out_proj.weight"))?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mamba_out_proj"),
                    "mamba_out_proj",
                    &format!("layer_{l:02}_mamba_out_proj"),
                    out_w,
                    h,
                    d_inner,
                    opts.effective_bits_for(Some(l), "mamba_out_proj"),
                    None,
                    false,
                )?;
            }
            NemotronHBlockKind::Attention => {
                if opts.fuse_qkv_mlp {
                    let (_, qw) =
                        src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.q_proj.weight"))?;
                    let (_, kw) =
                        src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.k_proj.weight"))?;
                    let (_, vw) =
                        src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.v_proj.weight"))?;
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
                    for (proj, dim) in [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                        let (_, w) = src
                            .read_tensor_f32(&format!("backbone.layers.{l}.mixer.{proj}.weight"))?;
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
                let (_, ow) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.o_proj.weight"))?;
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
            NemotronHBlockKind::Moe => {
                let (router_w, router_bias) = src.read_router_weights(l)?;
                builder
                    .add_host_tensor(
                        format!("layer_{l:02}_moe_router_w"),
                        HostTensorDtype::Fp32,
                        vec![cfg.n_routed_experts as u64, h as u64],
                        &f32_slice_to_le_bytes(&router_w),
                    )
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                acc.host_tensors_emitted += 1;
                if let Some(ref bias) = router_bias {
                    builder
                        .add_host_tensor(
                            format!("layer_{l:02}_moe_router_bias"),
                            HostTensorDtype::Fp32,
                            vec![cfg.n_routed_experts as u64],
                            &f32_slice_to_le_bytes(bias),
                        )
                        .map_err(|e| EmitError::Other(e.to_string()))?;
                    acc.host_tensors_emitted += 1;
                }

                if si > 0 {
                    let (suw, sdw) = src.read_shared_expert_weights(l)?;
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

                let default_up_bits = opts.effective_bits_for(Some(l), "moe_up_proj");
                let default_dn_bits = opts.effective_bits_for(Some(l), "moe_down_proj");
                let (up_bits_vec, dn_bits_vec) = match expert_bits_map.and_then(|m| m.get(&l)) {
                    Some((ub, db)) => {
                        if ub.len() != cfg.n_routed_experts || db.len() != cfg.n_routed_experts {
                            return Err(EmitError::Other(format!(
                                "layer {l} expert_bits_map len ({}, {}) != n_routed_experts {}",
                                ub.len(),
                                db.len(),
                                cfg.n_routed_experts
                            )));
                        }
                        (ub.clone(), db.clone())
                    }
                    None => (
                        vec![default_up_bits; cfg.n_routed_experts],
                        vec![default_dn_bits; cfg.n_routed_experts],
                    ),
                };

                let up_bank = compile_moe_expert_bank(
                    &mut builder,
                    &mut acc,
                    l,
                    "up",
                    "moe_up_proj",
                    h,
                    mi,
                    &up_bits_vec,
                    opts,
                    calib,
                    core_mode,
                    |eid| src.read_expert_weights(l, eid).map(|(uw, _)| uw),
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
                    |eid| src.read_expert_weights(l, eid).map(|(_, dw)| dw),
                )?;

                let moe_meta = MoeLayerMeta {
                    version: 1,
                    num_experts: cfg.n_routed_experts,
                    top_k: cfg.num_experts_per_tok,
                    moe_intermediate_size: mi,
                    shared_intermediate_size: si,
                    routed_scaling_factor: cfg.routed_scaling_factor,
                    norm_topk_prob: cfg.norm_topk_prob,
                    scoring: "sigmoid_with_bias_top_k".to_string(),
                    activation: serde_json::json!({ "kind": "relu2" }),
                    up_bank,
                    down_bank,
                };
                let meta_bytes = serde_json::to_vec_pretty(&moe_meta)
                    .map_err(|e| EmitError::Other(format!("serializing MoE meta: {e}")))?;
                builder
                    .add_config(format!("layer_{l:02}_moe_meta.json"), &meta_bytes)
                    .map_err(|e| EmitError::Other(e.to_string()))?;

                let (up_in_b, _) = opts.effective_act_bits_for("moe_up_proj");
                let (dn_in_b, _) = opts.effective_act_bits_for("moe_down_proj");
                let rep_up_bits = up_bits_vec.first().copied().unwrap_or(default_up_bits);
                let rep_dn_bits = dn_bits_vec.first().copied().unwrap_or(default_dn_bits);
                acc.quant_layers.push(LayerQuantMeta {
                    name: format!("layer_{l:02}_moe_up_proj"),
                    weight_bits: rep_up_bits,
                    act_bits: up_in_b,
                    group_size: 0,
                    method: method_tag,
                    scales: Vec::new(),
                    zero_points: Vec::new(),
                    smooth_scales: Vec::new(),
                    outlier_channels: Vec::new(),
                    w6_planes: (rep_up_bits == 6).then_some(W6PlanesMeta {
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
            NemotronHBlockKind::Mlp => {
                let (_, uw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.up_proj.weight"))?;
                let (_, dw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.down_proj.weight"))?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mlp_up_proj"),
                    "mlp_up_proj",
                    &format!("layer_{l:02}_mlp_up_proj"),
                    uw,
                    inter,
                    h,
                    opts.effective_bits_for(Some(l), "mlp_up_proj"),
                    None,
                    false,
                )?;
                compile_static_proj(
                    &mut builder,
                    &mut acc,
                    &format!("layer_{l:02}_mlp_down_proj"),
                    "mlp_down_proj",
                    &format!("layer_{l:02}_mlp_down_proj"),
                    dw,
                    h,
                    inter,
                    opts.effective_bits_for(Some(l), "mlp_down_proj"),
                    None,
                    false,
                )?;
            }
        }
    }

    // 3. Final norm + lm_head.
    let (_, final_norm) = src.read_tensor_f32("backbone.norm_f.weight")?;
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![h as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    acc.host_tensors_emitted += 1;

    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("backbone.embeddings.weight")?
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

    let mut arch = XyloArch::new(ArchFamily::NemotronH);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(h as u32);
    arch.intermediate_size = Some(inter as u32);
    arch.vocab_size = Some(cfg.vocab_size as u32);
    arch.num_hidden_layers = Some(n_layers as u32);
    arch.num_attention_heads = Some(cfg.num_attention_heads as u32);
    arch.num_key_value_heads = Some(cfg.num_key_value_heads as u32);
    arch.head_dim = Some(cfg.head_dim as u32);
    arch.max_position_embeddings = Some(cfg.max_position_embeddings as u32);
    arch.rms_norm_eps = Some(f64::from(cfg.layer_norm_epsilon));
    arch.bos_token_id = cfg.bos_token_id;
    arch.eos_token_ids = cfg.eos_token_ids.clone();
    arch.tie_word_embeddings = cfg.tie_word_embeddings;
    if cfg.n_routed_experts > 0 {
        arch.num_experts = Some(cfg.n_routed_experts as u32);
        arch.num_experts_per_tok = Some(cfg.num_experts_per_tok as u32);
    }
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

/// Exact FP32 logits forward pass for arbitrary token counts (used by `eval_nemotron_h_mxqpack_chunks`
/// when `total_tok > 64`).
fn forward_nemotron_h_fp32_logits<S: NemotronHWeightSource>(
    src: &S,
    chunks: &[&[usize]],
    n_layers: usize,
) -> Result<Vec<Vec<f32>>> {
    let cfg = src.config();
    let h = cfg.hidden_size;
    let d_inner = cfg.d_inner();
    let conv_dim = cfg.conv_dim();
    let in_proj_dim = cfg.in_proj_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let mi = cfg.moe_intermediate_size;
    let si = cfg.shared_intermediate_size();
    let inter = cfg.intermediate_size;
    let eps = cfg.layer_norm_epsilon;

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();
    let (_, embed) = src.read_tensor_f32("backbone.embeddings.weight")?;
    let mut h_fp32: Vec<Vec<f32>> = Vec::with_capacity(total_tok);
    for ch in chunks {
        for &tid in *ch {
            h_fp32.push(embed[tid * h..(tid + 1) * h].to_vec());
        }
    }
    drop(embed);

    for l in 0..n_layers {
        let (_, norm_w) = src.read_tensor_f32(&format!("backbone.layers.{l}.norm.weight"))?;
        let xns: Vec<Vec<f32>> = h_fp32
            .iter()
            .map(|hv| rms_norm_f32(hv, &norm_w, eps))
            .collect();

        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let (_, in_w) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.in_proj.weight"))?;
                let (_, out_w) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.out_proj.weight"))?;
                let host = read_mamba_host_weights(src, l)?;
                let proj_outs = matmul_batch_f32(&in_w, in_proj_dim, h, &xns);
                let km1 = cfg.conv_kernel.saturating_sub(1);
                let mut yns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut conv_state = vec![0.0f32; conv_dim * km1];
                    let mut ssm_state = vec![0.0f32; d_inner * cfg.ssm_state_size];
                    for pos in 0..clen {
                        yns.push(mamba2_step_f32(
                            &proj_outs[cursor + pos],
                            &host,
                            &mut conv_state,
                            &mut ssm_state,
                            cfg,
                        ));
                    }
                    cursor += clen;
                }
                let outs = matmul_batch_f32(&out_w, h, d_inner, &yns);
                for (hv, ov) in h_fp32.iter_mut().zip(outs.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Attention => {
                let (_, qw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.q_proj.weight"))?;
                let (_, kw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.k_proj.weight"))?;
                let (_, vw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.v_proj.weight"))?;
                let (_, ow) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.o_proj.weight"))?;
                let qs = matmul_batch_f32(&qw, q_dim, h, &xns);
                let ks = matmul_batch_f32(&kw, kv_dim, h, &xns);
                let vs = matmul_batch_f32(&vw, kv_dim, h, &xns);
                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut kc = Vec::with_capacity(clen);
                    let mut vc = Vec::with_capacity(clen);
                    for pos in 0..clen {
                        let idx = cursor + pos;
                        kc.push(ks[idx].clone());
                        vc.push(vs[idx].clone());
                        attns.push(causal_gqa_step_f32(
                            &qs[idx],
                            &kc,
                            &vc,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                        ));
                    }
                    cursor += clen;
                }
                let os = matmul_batch_f32(&ow, h, q_dim, &attns);
                for (hv, ov) in h_fp32.iter_mut().zip(os.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Moe => {
                let (rw, rb) = src.read_router_weights(l)?;
                let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];
                if si > 0 {
                    let (suw, sdw) = src.read_shared_expert_weights(l)?;
                    let sus = matmul_batch_f32(&suw, si, h, &xns);
                    let sacts: Vec<Vec<f32>> = sus.iter().map(|u| relu2_vec(u)).collect();
                    let sds = matmul_batch_f32(&sdw, h, si, &sacts);
                    for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                        for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                            *a += b;
                        }
                    }
                }
                for (t, xn) in xns.iter().enumerate() {
                    let routed = route_token_f32(
                        xn,
                        &rw,
                        rb.as_deref(),
                        cfg.n_routed_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                        cfg.routed_scaling_factor,
                    );
                    for (eid, wt) in routed {
                        let (uw, dw) = src.read_expert_weights(l, eid)?;
                        let u = matvec_f32(xn, &uw, mi, h);
                        let act = relu2_vec(&u);
                        let d = matvec_f32(&act, &dw, h, mi);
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
            NemotronHBlockKind::Mlp => {
                let (_, uw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.up_proj.weight"))?;
                let (_, dw) =
                    src.read_tensor_f32(&format!("backbone.layers.{l}.mixer.down_proj.weight"))?;
                let us = matmul_batch_f32(&uw, inter, h, &xns);
                let acts: Vec<Vec<f32>> = us.iter().map(|u| relu2_vec(u)).collect();
                let ds = matmul_batch_f32(&dw, h, inter, &acts);
                for (hv, dv) in h_fp32.iter_mut().zip(ds.iter()) {
                    for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                        *a += b;
                    }
                }
            }
        }
    }

    let (_, final_norm) = src.read_tensor_f32("backbone.norm_f.weight")?;
    let (_, lm_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("backbone.embeddings.weight")?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };
    let lm_xns: Vec<Vec<f32>> = h_fp32
        .iter()
        .map(|hv| rms_norm_f32(hv, &final_norm, eps))
        .collect();
    Ok(matmul_batch_f32(&lm_w, cfg.vocab_size, h, &lm_xns))
}

/// Evaluate a compiled `NemotronH` `.mxqpack` against its exact FP32 reference across one or more
/// causal token chunks.
pub fn eval_nemotron_h_mxqpack_chunks<S: NemotronHWeightSource>(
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
    let d_inner = cfg.d_inner();
    let conv_dim = cfg.conv_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let eps = cfg.layer_norm_epsilon;
    let hadamard_blk = decode_optional_host_tensor_f32(&reader, "hadamard_max_block")?
        .and_then(|v| v.first().copied())
        .map(|v| v.round() as usize)
        .unwrap_or(0);

    let chunk_lens: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
    let total_tok: usize = chunk_lens.iter().sum();

    // Pass 1: exact FP32 reference logits.
    let (fp32_logits_opt, _) =
        calibrate_nemotron_h_fp32_chunks_rot(src, chunks, Some(n_layers), false, 0)?;
    let fp32_logits_all = if fp32_logits_opt.len() == total_tok {
        fp32_logits_opt
    } else {
        forward_nemotron_h_fp32_logits(src, chunks, n_layers)?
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
        let norm_w = decode_host_tensor_f32(&reader, &format!("layer_{l:02}_norm"))?;
        let xn_raw: Vec<Vec<f32>> = h_sim
            .iter()
            .map(|hv| rms_norm_f32(hv, &norm_w, eps))
            .collect();
        let mut xn_rot = xn_raw.clone();
        if hadamard_blk > 1 {
            for x in &mut xn_rot {
                fwht_blocks_inplace(x, hadamard_blk);
            }
        }

        match cfg.block_kind(l)? {
            NemotronHBlockKind::Mamba => {
                let in_s = load_proj_shards(&format!("layer_{l:02}_mamba_in_proj"))?;
                let proj_outs = run_shards_batch(&in_s, &xn_rot)?;
                let host = MambaHostWeights {
                    conv_w: decode_host_tensor_f32(&reader, &format!("layer_{l:02}_mamba_conv_w"))?,
                    conv_b: decode_optional_host_tensor_f32(
                        &reader,
                        &format!("layer_{l:02}_mamba_conv_b"),
                    )?,
                    a_log: decode_host_tensor_f32(&reader, &format!("layer_{l:02}_mamba_a_log"))?,
                    d: decode_host_tensor_f32(&reader, &format!("layer_{l:02}_mamba_d"))?,
                    dt_bias: decode_host_tensor_f32(
                        &reader,
                        &format!("layer_{l:02}_mamba_dt_bias"),
                    )?,
                    norm_w: decode_host_tensor_f32(&reader, &format!("layer_{l:02}_mamba_norm"))?,
                };
                let km1 = cfg.conv_kernel.saturating_sub(1);
                let mut yns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut conv_state = vec![0.0f32; conv_dim * km1];
                    let mut ssm_state = vec![0.0f32; d_inner * cfg.ssm_state_size];
                    for pos in 0..clen {
                        let mut yn = mamba2_step_f32(
                            &proj_outs[cursor + pos],
                            &host,
                            &mut conv_state,
                            &mut ssm_state,
                            cfg,
                        );
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut yn, hadamard_blk);
                        }
                        yns.push(yn);
                    }
                    cursor += clen;
                }
                let out_s = load_proj_shards(&format!("layer_{l:02}_mamba_out_proj"))?;
                let outs = run_shards_batch(&out_s, &yns)?;
                for (hv, ov) in h_sim.iter_mut().zip(outs.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Attention => {
                let (qs, ks, vs) =
                    if let Ok(qkv_s) = load_proj_shards(&format!("layer_{l:02}_qkv_proj")) {
                        let qkvs = run_shards_batch(&qkv_s, &xn_rot)?;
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
                                &load_proj_shards(&format!("layer_{l:02}_q_proj"))?,
                                &xn_rot,
                            )?,
                            run_shards_batch(
                                &load_proj_shards(&format!("layer_{l:02}_k_proj"))?,
                                &xn_rot,
                            )?,
                            run_shards_batch(
                                &load_proj_shards(&format!("layer_{l:02}_v_proj"))?,
                                &xn_rot,
                            )?,
                        )
                    };
                let mut attns = Vec::with_capacity(total_tok);
                let mut cursor = 0usize;
                for &clen in &chunk_lens {
                    let mut kc = Vec::with_capacity(clen);
                    let mut vc = Vec::with_capacity(clen);
                    for pos in 0..clen {
                        let idx = cursor + pos;
                        kc.push(ks[idx].clone());
                        vc.push(vs[idx].clone());
                        let mut attn = causal_gqa_step_f32(
                            &qs[idx],
                            &kc,
                            &vc,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                        );
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut attn, hadamard_blk);
                        }
                        attns.push(attn);
                    }
                    cursor += clen;
                }
                let os =
                    run_shards_batch(&load_proj_shards(&format!("layer_{l:02}_o_proj"))?, &attns)?;
                for (hv, ov) in h_sim.iter_mut().zip(os.iter()) {
                    for (a, &b) in hv.iter_mut().zip(ov.iter()) {
                        *a += b;
                    }
                }
            }
            NemotronHBlockKind::Moe => {
                let meta_raw = reader
                    .read_entry(&format!("layer_{l:02}_moe_meta.json"))
                    .map_err(|e| EmitError::Other(e.to_string()))?;
                let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
                    .map_err(|e| EmitError::Other(format!("parsing moe meta: {e}")))?;
                let router_w =
                    decode_host_tensor_f32(&reader, &format!("layer_{l:02}_moe_router_w"))?;
                let router_bias = decode_optional_host_tensor_f32(
                    &reader,
                    &format!("layer_{l:02}_moe_router_bias"),
                )?;
                let mut ffn_outs = vec![vec![0.0f32; h]; total_tok];

                if meta.shared_intermediate_size > 0 {
                    let sus = run_shards_batch(
                        &load_proj_shards(&format!("layer_{l:02}_shared_up_proj"))?,
                        &xn_rot,
                    )?;
                    let mut sacts: Vec<Vec<f32>> = sus.iter().map(|u| relu2_vec(u)).collect();
                    if hadamard_blk > 1 {
                        for a in &mut sacts {
                            fwht_blocks_inplace(a, hadamard_blk);
                        }
                    }
                    let sds = run_shards_batch(
                        &load_proj_shards(&format!("layer_{l:02}_shared_down_proj"))?,
                        &sacts,
                    )?;
                    for (fo, sd) in ffn_outs.iter_mut().zip(sds.iter()) {
                        for (a, &b) in fo.iter_mut().zip(sd.iter()) {
                            *a += b;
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
                        let tmpl = MxqFile::parse(&tmpl_raw).map_err(|e| {
                            EmitError::Other(format!("parsing {}: {e}", g.template_mxq))
                        })?;
                        let mut bank_bufs: [Option<Vec<u8>>; MAX_DDR_BANKS] =
                            [None, None, None, None];
                        for (buf_slot, ename_opt) in
                            bank_bufs.iter_mut().zip(g.weg_entries.iter())
                        {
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
                            let prm_s = &prm_all[slot * g.prm_per_expert_bytes
                                ..(slot + 1) * g.prm_per_expert_bytes];
                            let sc_s = &scales_all[slot * g.out_scales_per_expert
                                ..(slot + 1) * g.out_scales_per_expert];
                            experts[eid] =
                                Some(build_expert_sim_linear(&tmpl, &slices, prm_s, sc_s)?);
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

                for ((xn_r, xn_q), ffn_out) in
                    xn_raw.iter().zip(xn_rot.iter()).zip(ffn_outs.iter_mut())
                {
                    let routed = route_token_f32(
                        xn_r,
                        &router_w,
                        router_bias.as_deref(),
                        meta.num_experts,
                        meta.top_k,
                        meta.norm_topk_prob,
                        meta.routed_scaling_factor,
                    );
                    for (eid, wt) in routed {
                        let u = up_experts[eid]
                            .run_batch_dynamic(std::slice::from_ref(xn_q))
                            .remove(0);
                        let mut act = relu2_vec(&u);
                        if hadamard_blk > 1 {
                            fwht_blocks_inplace(&mut act, hadamard_blk);
                        }
                        let d = dn_experts[eid]
                            .run_batch_dynamic(std::slice::from_ref(&act))
                            .remove(0);
                        for (a, &b) in ffn_out.iter_mut().zip(d.iter()) {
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
            NemotronHBlockKind::Mlp => {
                let us = run_shards_batch(
                    &load_proj_shards(&format!("layer_{l:02}_mlp_up_proj"))?,
                    &xn_rot,
                )?;
                let mut acts: Vec<Vec<f32>> = us.iter().map(|u| relu2_vec(u)).collect();
                if hadamard_blk > 1 {
                    for a in &mut acts {
                        fwht_blocks_inplace(a, hadamard_blk);
                    }
                }
                let ds = run_shards_batch(
                    &load_proj_shards(&format!("layer_{l:02}_mlp_down_proj"))?,
                    &acts,
                )?;
                for (hv, dv) in h_sim.iter_mut().zip(ds.iter()) {
                    for (a, &b) in hv.iter_mut().zip(dv.iter()) {
                        *a += b;
                    }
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
        (fp32_nll_sum / nll_positions as f64).exp()
    } else {
        0.0
    };
    let quant_ppl = if nll_positions > 0 {
        (sim_nll_sum / nll_positions as f64).exp()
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
    fn uncalibrated_expert_keeps_full_w4_range() {
        let mut opts = CompileLlmOptions {
            w4_full_range: true,
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 32,
            },
            ..CompileLlmOptions::default()
        };
        let weights = [-8.0, 7.0];
        let expert = "layer_01_moe_e127_up";
        let calibration = LlamaCalibData::default();
        let result = quantize_matrix(&weights, 1, 2, 4, expert, &opts, Some(&calibration));
        assert_eq!(result.qdata, [-8, 7]);

        opts.w4_full_range = false;
        let result = quantize_matrix(&weights, 1, 2, 4, expert, &opts, Some(&calibration));
        assert!(result.qdata.iter().all(|code| (-7..=7).contains(code)));
    }

    #[test]
    fn parses_real_cascade3_30b_config_fields() {
        // Exact fields matching `2_cascade3_config.json` (Nano default: no `time_step_limit`,
        // so effective dt floor falls back to `time_step_min = 0.001`).
        let nano_raw = r#"{
            "architectures": ["NemotronHForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 1,
            "chunk_size": 128,
            "conv_kernel": 4,
            "eos_token_id": 11,
            "expand": 2,
            "head_dim": 128,
            "hidden_size": 2688,
            "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
            "intermediate_size": 1856,
            "layer_norm_epsilon": 1e-05,
            "mamba_head_dim": 64,
            "mamba_hidden_act": "silu",
            "mamba_num_heads": 64,
            "mamba_proj_bias": false,
            "max_position_embeddings": 1048576,
            "mlp_bias": false,
            "mlp_hidden_act": "relu2",
            "model_type": "nemotron_h",
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "n_group": 1,
            "n_groups": 8,
            "n_routed_experts": 128,
            "n_shared_experts": 1,
            "norm_eps": 1e-05,
            "norm_topk_prob": true,
            "num_attention_heads": 32,
            "num_experts_per_tok": 6,
            "num_hidden_layers": 52,
            "num_key_value_heads": 2,
            "routed_scaling_factor": 2.5,
            "ssm_state_size": 128,
            "tie_word_embeddings": false,
            "time_step_floor": 0.0001,
            "time_step_max": 0.1,
            "time_step_min": 0.001,
            "topk_group": 1,
            "use_conv_bias": true,
            "vocab_size": 131072
        }"#;
        let nano_cfg =
            NemotronHConfig::from_hf_config_str(nano_raw, "Nemotron-3-Nano-30B").unwrap();
        assert_eq!(nano_cfg.hidden_size, 2688);
        assert_eq!(nano_cfg.vocab_size, 131_072);
        assert_eq!(nano_cfg.num_hidden_layers, 52);
        assert_eq!(nano_cfg.d_inner(), 4096);
        assert_eq!(nano_cfg.conv_dim(), 6144);
        assert_eq!(nano_cfg.in_proj_dim(), 10_304);
        assert_eq!(nano_cfg.q_dim(), 4096);
        assert_eq!(nano_cfg.kv_dim(), 256);
        assert_eq!(nano_cfg.n_groups, 8);
        assert_eq!(nano_cfg.ssm_state_size, 128);
        assert_eq!(nano_cfg.conv_kernel, 4);
        assert_eq!(nano_cfg.n_routed_experts, 128);
        assert_eq!(nano_cfg.num_experts_per_tok, 6);
        assert_eq!(nano_cfg.moe_intermediate_size, 1856);
        assert_eq!(nano_cfg.shared_intermediate_size(), 3712);
        assert!((nano_cfg.routed_scaling_factor - 2.5).abs() < 1e-6);
        assert!((nano_cfg.layer_norm_epsilon - 1e-5).abs() < 1e-10);
        assert_eq!(nano_cfg.bos_token_id, Some(1));
        assert_eq!(nano_cfg.eos_token_ids, vec![11]);
        assert!(!nano_cfg.tie_word_embeddings);

        // Verify 52-layer block counts: 23 Mamba, 6 Attention, 23 MoE.
        let mut n_m = 0usize;
        let mut n_a = 0usize;
        let mut n_e = 0usize;
        for l in 0..nano_cfg.num_hidden_layers {
            match nano_cfg.block_kind(l).unwrap() {
                NemotronHBlockKind::Mamba => n_m += 1,
                NemotronHBlockKind::Attention => n_a += 1,
                NemotronHBlockKind::Moe => n_e += 1,
                NemotronHBlockKind::Mlp => {}
            }
        }
        assert_eq!((n_m, n_a, n_e), (23, 6, 23));

        // Nano (no time_step_limit) -> dt_min = 0.001, dt_max = None.
        assert!((nano_cfg.effective_dt_min() - 0.001).abs() < 1e-7);
        assert_eq!(nano_cfg.effective_dt_max(), None);

        // Cascade-3 sets `time_step_limit = [0.0, null]` -> dt_min = 0.0, dt_max = None.
        let cascade_raw = nano_raw.replace(
            "\"time_step_min\": 0.001,",
            "\"time_step_min\": 0.001, \"time_step_limit\": [0.0, null],",
        );
        let cascade_cfg = NemotronHConfig::from_hf_config_str(
            &cascade_raw,
            "Nemotron-Labs-Cascade-3-30B-A3B",
        )
        .unwrap();
        assert_eq!(cascade_cfg.effective_dt_min(), 0.0);
        assert_eq!(cascade_cfg.effective_dt_max(), None);

        // Finite upper bound `[0.0, 100.0]` is preserved.
        let bounded_raw = nano_raw.replace(
            "\"time_step_min\": 0.001,",
            "\"time_step_min\": 0.001, \"time_step_limit\": [0.0, 100.0],",
        );
        let bounded_cfg = NemotronHConfig::from_hf_config_str(&bounded_raw, "bounded").unwrap();
        assert_eq!(bounded_cfg.effective_dt_min(), 0.0);
        assert_eq!(bounded_cfg.effective_dt_max(), Some(100.0));
    }

    #[test]
    fn nemotron_h_calibrate_compile_mixed_w6_w4_and_eval_matches_fp32() {
        let cfg = NemotronHConfig::synthetic_tiny();
        let model = SyntheticNemotronHModel::generate(cfg.clone(), 0xCA5C_AD33);
        let tokens = [2usize, 7, 13, 29, 53, 97];
        let (_ref_logits, calib) =
            calibrate_nemotron_h_fp32_chunks_rot(&model, &[&tokens], None, false, 64).unwrap();

        // Mixed W6+W4 recipe mirroring Cascade-3 30B-A3B:
        // - W6 on Mamba in/out, Attn qkv/o, Shared up/down, and lm_head (all K=128 % 128 == 0)
        // - W4 on routed MoE up/down experts
        let bits_map = parse_bits_map(
            r#"{"rules": [
                {"layers": "*", "role": "mamba_in_proj", "bits": 6},
                {"layers": "*", "role": "mamba_out_proj", "bits": 6},
                {"layers": "*", "role": "qkv_proj", "bits": 6},
                {"layers": "*", "role": "o_proj", "bits": 6},
                {"layers": "*", "role": "shared_up_proj", "bits": 6},
                {"layers": "*", "role": "shared_down_proj", "bits": 6},
                {"layers": "*", "role": "moe_up_proj", "bits": 4},
                {"layers": "*", "role": "moe_down_proj", "bits": 4},
                {"layers": "*", "role": "lm_head", "bits": 6}
            ]}"#,
            cfg.num_hidden_layers,
        )
        .unwrap();
        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 6,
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
            compile_nemotron_h_to_mxqpack_calibrated(&model, &opts, Some(&calib)).unwrap();
        assert_eq!(summary.layers_compiled, 3);

        let reader = MxqPackReader::parse(&pack).unwrap();
        MxqPackValidator::verify_all(&reader).unwrap();
        let arch = reader.manifest.xylo_ext.xylo_arch.as_ref().unwrap();
        assert_eq!(arch.family, ArchFamily::NemotronH);
        assert_eq!(arch.num_experts, Some(8));
        assert_eq!(arch.num_experts_per_tok, Some(2));

        // Verify Mamba (L0), NoPE Attention (L1), and ReLU^2 MoE (L2) entries exist.
        for req in [
            "layer_00_norm",
            "layer_00_mamba_in_proj.mxq",
            "layer_00_mamba_conv_w",
            "layer_00_mamba_conv_b",
            "layer_00_mamba_a_log",
            "layer_00_mamba_d",
            "layer_00_mamba_dt_bias",
            "layer_00_mamba_norm",
            "layer_00_mamba_out_proj.mxq",
            "layer_01_norm",
            "layer_01_qkv_proj.mxq",
            "layer_01_o_proj.mxq",
            "layer_02_norm",
            "layer_02_moe_meta.json",
            "layer_02_moe_router_w",
            "layer_02_moe_router_bias",
            "layer_02_shared_up_proj.mxq",
            "layer_02_shared_down_proj.mxq",
            "layer_02_moe_up_g0_tmpl.mxq",
            "layer_02_moe_up_g0_prm",
            "layer_02_moe_up_g0_out_scales",
            "layer_02_moe_up_g0_max_w_l2",
            "layer_02_moe_down_g0_tmpl.mxq",
            "layer_02_moe_down_g0_prm",
            "layer_02_moe_down_g0_out_scales",
            "layer_02_moe_down_g0_max_w_l2",
            "final_norm",
            "lm_head.mxq",
        ] {
            assert!(
                reader.manifest.entries.iter().any(|e| e.name == req),
                "missing expected Nemotron-H pack entry '{req}'"
            );
        }

        let meta_raw = reader.read_entry("layer_02_moe_meta.json").unwrap();
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta.scoring, "sigmoid_with_bias_top_k");
        assert_eq!(meta.activation, serde_json::json!({ "kind": "relu2" }));
        assert_eq!(meta.up_bank.k, 128);
        assert_eq!(meta.up_bank.n, 256);
        assert_eq!(meta.down_bank.k, 256);
        assert_eq!(meta.down_bank.n, 128);

        let eval = eval_nemotron_h_mxqpack_chunks(&model, &pack, &[&tokens]).unwrap();
        assert!(
            eval.mean_logit_cosine > 0.99,
            "Nemotron-H eval cosine too low: {:.6}",
            eval.mean_logit_cosine
        );
        assert!(
            eval.mean_kl_div < 0.05,
            "Nemotron-H eval KL too high: {:.6}",
            eval.mean_kl_div
        );
        assert!(
            eval.top1_matches >= tokens.len() - 1,
            "Nemotron-H top1_matches {}/{} too low",
            eval.top1_matches,
            eval.tokens_checked
        );
    }
}
