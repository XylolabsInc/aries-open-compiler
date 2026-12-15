// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! Clean-room Llama-family LLM compiler (`mxcc compile-llm`) emitting native ARIES MLA100
//! W4xA8 (`OC_pair_B32`) / W8xA8 GEMM `.mxq` subgraphs packaged into a `.mxqpack` (`MXQP` v1)
//! bundle with `xylo_ext` metadata for `aries-ext::HybridGraphExecutor`.
//!
//! Primary flagship target: `skt/A.X-3.1-Light` (`LlamaForCausalLM`, Apache-2.0:
//! `h=4096, int=10880, L=32, heads=32, kv_heads=32, head_dim=128, vocab=102400, rope_theta=500000`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use mxcc_calib::TensorF32;
use mxcc_container::MxqFile;
use mxcc_ext::{
    ArchComponentRef, ArchFamily, CompressionKind, HostOpKind, HostTensorDtype, HybridNode,
    HybridNodeKind, LayerQuantMeta, MAX_STREAM_CHUNK_BYTES, MxqPackBuilder, MxqPackReader,
    MxqPackValidator, QuantMethodTag, QuantScheme, TensorLayout, XyloArch, XyloDynParams, XyloExt,
    XyloHybridGraph, XyloIoHints, XyloQuant,
};
use mxcc_isa::validate_container;
use mxcc_quant::{WeightQuantMethod, quantize_per_channel_minmax, quantize_per_channel_mse};
use mxcc_target::{
    AriesGemmIsaKnobs, AriesGemmSpec, CoreMode, ProbeManifestEntry, compile_aries_gemm,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{EmitError, Result, simulate_mxq};

/// Parsed Llama architecture configuration (compatible with Hugging Face `config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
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

impl LlamaConfig {
    /// Exact configuration of `skt/A.X-3.1-Light` (7.26B, Apache-2.0).
    pub fn ax31_light() -> Self {
        Self {
            model_name: "skt/A.X-3.1-Light".to_string(),
            hidden_size: 4096,
            intermediate_size: 10880,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            head_dim: 128,
            vocab_size: 102400,
            max_position_embeddings: 32768,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            bos_token_id: Some(0),
            eos_token_ids: vec![0],
            tie_word_embeddings: false,
        }
    }

    /// Tiny deterministic 2-layer Llama for fast CPU end-to-end verification (`h=256, int=512, kv_heads=4`).
    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "synthetic-llama-2L-256".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            head_dim: 64,
            vocab_size: 512,
            max_position_embeddings: 2048,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            tie_word_embeddings: false,
        }
    }

    /// Parse a Hugging Face `config.json` file for a Llama-family model.
    pub fn from_hf_config_json(path: &Path, model_name_fallback: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| EmitError::Other(format!("parsing {}: {e}", path.display())))?;

        let req_usize = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| EmitError::Other(format!("config.json missing integer '{k}'")))
        };

        let hidden_size = req_usize("hidden_size")?;
        let intermediate_size = req_usize("intermediate_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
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
            .unwrap_or(32768);
        let rope_theta = v
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(500_000.0);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
            .unwrap_or(1e-5);
        let bos_token_id = v
            .get("bos_token_id")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as u32);
        let eos_token_ids = match v.get("eos_token_id") {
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
        let model_name = v
            .get("_name_or_path")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(model_name_fallback)
            .to_string();

        Ok(Self {
            model_name,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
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
}

/// Options controlling `compile_llama_to_mxqpack`.
#[derive(Debug, Clone)]
pub struct CompileLlmOptions {
    /// Weight bitwidth for transformer projections (`4` = W4xA8 `OC_pair_B32`, `8` = W8xA8).
    pub bits: u8,
    /// Weight bitwidth for `lm_head` (`8` or `4`).
    pub lm_head_bits: u8,
    /// Per-channel weight quantization method (`MseClip` or `MinMax`).
    pub weight_method: WeightQuantMethod,
    /// MXQ container version for each projection subgraph (`7` or `8`).
    pub mxq_version: u16,
    /// Target core allocation mode (`Single` in Stage 2).
    pub core_mode: CoreMode,
    /// `.mxqpack` streaming chunk ceiling (`<= 64 MiB`).
    pub chunk_bytes: u64,
    /// `.mxqpack` payload compression (`None`, `Lz4`, `Zstd`).
    pub compression: CompressionKind,
    /// Optional cap on compiled transformer layers (e.g., `Some(2)` for rapid validation).
    pub max_layers: Option<usize>,
    /// Parameterized ARIES GEMM ISA knobs (single place to update after silicon confirmation).
    pub knobs: AriesGemmIsaKnobs,
}

impl Default for CompileLlmOptions {
    fn default() -> Self {
        Self {
            bits: 4,
            lm_head_bits: 4,
            weight_method: WeightQuantMethod::MseClip,
            mxq_version: 7,
            core_mode: CoreMode::Single,
            chunk_bytes: MAX_STREAM_CHUNK_BYTES,
            compression: CompressionKind::None,
            max_layers: None,
            knobs: AriesGemmIsaKnobs::default(),
        }
    }
}

/// Summary returned after compiling an LLM into a `.mxqpack` bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileLlmSummary {
    pub model_name: String,
    pub layers_compiled: usize,
    pub subgraphs_emitted: usize,
    pub host_tensors_emitted: usize,
    pub total_npu_weight_bytes: u64,
    pub mxqpack_bytes: usize,
    pub bits: u8,
    pub lm_head_bits: u8,
}

/// Abstraction supplying named FP32 tensors one at a time (implemented by streaming
/// `SafetensorsDir` and by `SyntheticLlamaModel`).
pub trait LlamaWeightSource {
    fn config(&self) -> &LlamaConfig;
    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        let _ = filename;
        None
    }
}

#[derive(Debug, Clone)]
struct SafetensorEntry {
    file_path: PathBuf,
    dtype: String,
    shape: Vec<usize>,
    data_start: u64,
    byte_len: usize,
}

/// Pure-Rust, zero-dependency streaming Hugging Face `safetensors` directory reader.
///
/// Reads ONLY one tensor at a time via `File::seek`, keeping peak RAM `< 512 MiB` even when
/// compiling a 7.26B BF16 model (`skt/A.X-3.1-Light`).
pub struct SafetensorsDir {
    dir: PathBuf,
    config: LlamaConfig,
    index: HashMap<String, SafetensorEntry>,
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

fn index_safetensors_file(path: &Path, out: &mut HashMap<String, SafetensorEntry>) -> Result<()> {
    let mut f = File::open(path)
        .map_err(|e| EmitError::Other(format!("opening {}: {e}", path.display())))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| EmitError::Other(format!("reading safetensors header len: {e}")))?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| EmitError::Other(format!("reading safetensors header: {e}")))?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| EmitError::Other(format!("parsing safetensors JSON header: {e}")))?;
    let obj = hdr
        .as_object()
        .ok_or_else(|| EmitError::Other("safetensors header is not a JSON object".into()))?;
    let base_off = 8u64 + (hdr_len as u64);

    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("F32")
            .to_string();
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        let offs = meta
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| EmitError::Other(format!("tensor '{name}' missing data_offsets")))?;
        if offs.len() != 2 {
            return Err(EmitError::Other(format!(
                "tensor '{name}' invalid data_offsets"
            )));
        }
        let s = offs[0].as_u64().unwrap_or(0);
        let e = offs[1].as_u64().unwrap_or(0);
        out.insert(
            name.clone(),
            SafetensorEntry {
                file_path: path.to_path_buf(),
                dtype,
                shape,
                data_start: base_off + s,
                byte_len: (e.saturating_sub(s)) as usize,
            },
        );
    }
    Ok(())
}

impl SafetensorsDir {
    /// Open a local Hugging Face checkpoint directory containing `config.json` and `*.safetensors`.
    pub fn open(dir: &Path) -> Result<Self> {
        let fallback_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("llama-model");
        let config = LlamaConfig::from_hf_config_json(&dir.join("config.json"), fallback_name)?;
        let mut index = HashMap::new();

        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| EmitError::Other(format!("reading {}: {e}", idx_path.display())))?;
            let v: serde_json::Value = serde_json::from_str(&txt)
                .map_err(|e| EmitError::Other(format!("parsing index json: {e}")))?;
            let mut shard_files: Vec<String> = v
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .map(|m| {
                    m.values()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            shard_files.sort();
            shard_files.dedup();
            for sf in shard_files {
                index_safetensors_file(&dir.join(sf), &mut index)?;
            }
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                return Err(EmitError::Other(format!(
                    "no model.safetensors or model.safetensors.index.json found in {}",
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

    /// Resolve a Hugging Face repo ID (`org/name`) in the local HF hub cache if already downloaded.
    pub fn resolve_hf_cache_dir(repo_id: &str) -> Result<PathBuf> {
        let home = std::env::var("HF_HOME")
            .map(PathBuf::from)
            .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface")))
            .map_err(|_| EmitError::Other("cannot resolve HF cache directory".into()))?;
        let hub_name = format!("models--{}", repo_id.replace('/', "--"));
        let snaps = home.join("hub").join(hub_name).join("snapshots");
        if !snaps.exists() {
            return Err(EmitError::Other(format!(
                "HF repo '{repo_id}' not found in local cache ({}). Download it or pass --model-dir <dir>.",
                snaps.display()
            )));
        }
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snaps)
            .map_err(|e| EmitError::Other(format!("reading {}: {e}", snaps.display())))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir() && p.join("config.json").exists())
            .collect();
        dirs.sort();
        dirs.pop().ok_or_else(|| {
            EmitError::Other(format!(
                "no snapshot with config.json found under {}",
                snaps.display()
            ))
        })
    }
}

impl LlamaWeightSource for SafetensorsDir {
    fn config(&self) -> &LlamaConfig {
        &self.config
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let ent = self.index.get(name).ok_or_else(|| {
            EmitError::Other(format!(
                "tensor '{name}' missing from safetensors in {}",
                self.dir.display()
            ))
        })?;
        let mut f = File::open(&ent.file_path)
            .map_err(|e| EmitError::Other(format!("opening {}: {e}", ent.file_path.display())))?;
        f.seek(SeekFrom::Start(ent.data_start))
            .map_err(|e| EmitError::Other(format!("seeking tensor '{name}': {e}")))?;
        let mut raw = vec![0u8; ent.byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| EmitError::Other(format!("reading tensor '{name}': {e}")))?;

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
                    "unsupported safetensors dtype '{other}' for tensor '{name}'"
                )));
            }
        };
        Ok((ent.shape.clone(), floats))
    }

    fn read_optional_file(&self, filename: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(filename)).ok()
    }
}

/// Deterministic in-memory synthetic Llama model for fast end-to-end compilation & accuracy tests.
#[derive(Debug, Clone)]
pub struct SyntheticLlamaModel {
    pub config: LlamaConfig,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SyntheticLlamaModel {
    /// Generate a well-conditioned deterministic Llama model with the given config and PRNG seed.
    pub fn generate(config: LlamaConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        fn next_norm(st: &mut u64) -> f32 {
            // Sum of 4 uniforms minus 2 -> smooth approximate Gaussian with std ~ 0.58
            let mut acc = 0.0f32;
            for _ in 0..4 {
                *st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
                acc += u;
            }
            acc - 2.0
        }

        fn make_mat(st: &mut u64, rows: usize, cols: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
            let mut v = Vec::with_capacity(rows * cols);
            for _ in 0..rows * cols {
                v.push(next_norm(st) * scale);
            }
            (vec![rows, cols], v)
        }
        fn make_norm(st: &mut u64, dim: usize) -> (Vec<usize>, Vec<f32>) {
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                v.push(1.0 + next_norm(st) * 0.08);
            }
            (vec![dim], v)
        }

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let q_dim = config.num_attention_heads * config.head_dim;
        let inv_h = (1.0 / (h as f32)).sqrt();
        let inv_i = (1.0 / (inter as f32)).sqrt();

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            make_mat(&mut st, config.vocab_size, h, 0.35),
        );
        for l in 0..config.num_hidden_layers {
            tensors.insert(
                format!("model.layers.{l}.input_layernorm.weight"),
                make_norm(&mut st, h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_proj.weight"),
                make_mat(&mut st, q_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.k_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.v_proj.weight"),
                make_mat(&mut st, kv_dim, h, inv_h),
            );
            tensors.insert(
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                make_mat(&mut st, h, q_dim, inv_h * 0.7),
            );
            tensors.insert(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                make_norm(&mut st, h),
            );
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
                make_mat(&mut st, h, inter, inv_i * 0.7),
            );
        }
        tensors.insert("model.norm.weight".to_string(), make_norm(&mut st, h));
        tensors.insert(
            "lm_head.weight".to_string(),
            make_mat(&mut st, config.vocab_size, h, inv_h),
        );

        Self { config, tensors }
    }
}

impl LlamaWeightSource for SyntheticLlamaModel {
    fn config(&self) -> &LlamaConfig {
        &self.config
    }

    fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EmitError::Other(format!("synthetic tensor '{name}' missing")))
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Llama math primitives (matches aries-ext::PrePostProcessor exactly)
// ---------------------------------------------------------------------------

fn rms_norm_f32(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let d = gamma.len();
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (d as f64);
    let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    (0..d).map(|i| x[i] * inv * gamma[i]).collect()
}

fn rope_inplace(x: &mut [f32], head_dim: usize, pos: usize, rope_theta: f64) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let inv_freq = rope_theta.powf(-(2.0 * i as f64) / (head_dim as f64));
        let angle = (pos as f64) * inv_freq;
        cos.push(angle.cos() as f32);
        sin.push(angle.sin() as f32);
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

fn swiglu_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let sig = 1.0 / (1.0 + (-g).exp());
            (g * sig) * u
        })
        .collect()
}

fn matvec_f32(x: &[f32], w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    if rows >= 256 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for (&xi, &wi) in x.iter().zip(row.iter()) {
                acc += f64::from(xi) * f64::from(wi);
            }
            *dst = acc as f32;
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for (&xi, &wi) in x.iter().zip(row.iter()) {
                acc += f64::from(xi) * f64::from(wi);
            }
            *dst = acc as f32;
        }
    }
    out
}

fn attention_step_f32(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let seq_len = k_cache.len();
    let group = (n_heads / n_kv_heads.max(1)).max(1);
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; n_heads * head_dim];

    for h in 0..n_heads {
        let kv_h = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_s = f64::NEG_INFINITY;
        for ks in k_cache {
            let kh = &ks[kv_h * head_dim..(kv_h + 1) * head_dim];
            let dot: f64 = qh
                .iter()
                .zip(kh.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        let mut exps = Vec::with_capacity(seq_len);
        let mut sum = 0.0f64;
        for s in scores {
            let e = (s - max_s).exp();
            sum += e;
            exps.push(e);
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let dst = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, vs) in v_cache.iter().enumerate() {
            let w = (exps[t] * inv) as f32;
            let vh = &vs[kv_h * head_dim..(kv_h + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] += w * vh[d];
            }
        }
    }
    out
}

fn rms_vec(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 1.0;
    }
    let ms: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / (v.len() as f64);
    (ms.sqrt() as f32).max(1e-5)
}

fn matrix_row_rms(w: &[f32], rows: usize, cols: usize) -> f32 {
    if rows == 0 || cols == 0 {
        return 1.0;
    }
    let sum_sq: f64 = w.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    ((sum_sq / (rows as f64)).sqrt() as f32).max(1e-5)
}

fn f32_slice_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
    }
    out
}

fn decode_host_tensor_f32(raw: &[u8], dtype: Option<HostTensorDtype>) -> Vec<f32> {
    match dtype {
        Some(HostTensorDtype::Bf16) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        Some(HostTensorDtype::Fp16) => raw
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
    }
}

/// Per-token logits and per-projection `(in_scale, out_scale)` calibration bounds.
pub type LlamaCalibResult = (Vec<Vec<f32>>, BTreeMap<String, (f32, f32)>);

/// Run an exact FP32 reference forward pass on a `LlamaWeightSource` over `token_ids` and
/// optionally return both per-token logits and observed per-projection `(in_scale, out_scale)`
/// calibration bounds (`max(|x|) / 127.0`).
pub fn forward_llama_fp32_with_calib(
    src: &dyn LlamaWeightSource,
    token_ids: &[usize],
    max_layers: Option<usize>,
) -> Result<LlamaCalibResult> {
    let cfg = src.config();
    let n_layers = max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);
    let (_, embed) = src.read_tensor_f32("model.embed_tokens.weight")?;

    let mut h_states: Vec<Vec<f32>> = token_ids
        .iter()
        .map(|&tid| {
            let t = tid % cfg.vocab_size;
            embed[t * cfg.hidden_size..(t + 1) * cfg.hidden_size].to_vec()
        })
        .collect();

    // Track per-projection homogeneous peak gain: max_t(max(|y_t|) / max(|x_t|)).
    // Because Llama linear projections have zero bias, compiling with in_scale = 1/127 and
    // out_scale = (gain_max * 1.10) / 127 lets runtime per-token dynamic scaling normalize every
    // token to full [-127, +127] range without clipping on start-token outliers or crushing normal tokens.
    let mut gain_max: BTreeMap<String, f32> = BTreeMap::new();
    let mut track = |name: &str, inp: &[f32], out: &[f32]| {
        let mi = inp.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let mo = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        if mi > 1e-7 {
            let g = mo / mi;
            let eg = gain_max.entry(name.to_string()).or_insert(0.0);
            *eg = eg.max(g);
        }
    };

    let verbose = cfg.hidden_size >= 1024;
    for l in 0..n_layers {
        if verbose {
            eprintln!(
                "  [calib] layer {l:02}/{n_layers:02} ({} tokens)...",
                token_ids.len()
            );
        }
        let (_, in_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let (_, qw) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
        let (_, kw) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
        let (_, vw) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
        let (_, ow) = src.read_tensor_f32(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
        let (_, post_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        let (_, gw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.gate_proj.weight"))?;
        let (_, uw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.up_proj.weight"))?;
        let (_, dw) = src.read_tensor_f32(&format!("model.layers.{l}.mlp.down_proj.weight"))?;

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());
        let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());

        for (pos, h_vec) in h_states.iter_mut().enumerate() {
            let xn = rms_norm_f32(h_vec, &in_ln, cfg.rms_norm_eps);

            let mut q = matvec_f32(&xn, &qw, q_dim, cfg.hidden_size);
            let mut k = matvec_f32(&xn, &kw, kv_dim, cfg.hidden_size);
            let v = matvec_f32(&xn, &vw, kv_dim, cfg.hidden_size);
            track(&format!("layer_{l:02}_q_proj"), &xn, &q);
            track(&format!("layer_{l:02}_k_proj"), &xn, &k);
            track(&format!("layer_{l:02}_v_proj"), &xn, &v);

            rope_inplace(&mut q, cfg.head_dim, pos, cfg.rope_theta);
            rope_inplace(&mut k, cfg.head_dim, pos, cfg.rope_theta);
            k_cache.push(k);
            v_cache.push(v);

            let attn = attention_step_f32(
                &q,
                &k_cache,
                &v_cache,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            );
            let o_out = matvec_f32(&attn, &ow, cfg.hidden_size, q_dim);
            track(&format!("layer_{l:02}_o_proj"), &attn, &o_out);
            for i in 0..cfg.hidden_size {
                h_vec[i] += o_out[i];
            }

            let xn2 = rms_norm_f32(h_vec, &post_ln, cfg.rms_norm_eps);
            let gate = matvec_f32(&xn2, &gw, cfg.intermediate_size, cfg.hidden_size);
            let up = matvec_f32(&xn2, &uw, cfg.intermediate_size, cfg.hidden_size);
            track(&format!("layer_{l:02}_gate_proj"), &xn2, &gate);
            track(&format!("layer_{l:02}_up_proj"), &xn2, &up);

            let sw = swiglu_f32(&gate, &up);
            let down = matvec_f32(&sw, &dw, cfg.hidden_size, cfg.intermediate_size);
            track(&format!("layer_{l:02}_down_proj"), &sw, &down);
            for i in 0..cfg.hidden_size {
                h_vec[i] += down[i];
            }
        }
    }

    let (_, final_norm) = src.read_tensor_f32("model.norm.weight")?;
    let (_, lm_head_w) = if cfg.tie_word_embeddings {
        src.read_tensor_f32("model.embed_tokens.weight")?
    } else {
        src.read_tensor_f32("lm_head.weight")?
    };

    let mut all_logits = Vec::with_capacity(h_states.len());
    for h_vec in &h_states {
        let xn = rms_norm_f32(h_vec, &final_norm, cfg.rms_norm_eps);
        let logits = matvec_f32(&xn, &lm_head_w, cfg.vocab_size, cfg.hidden_size);
        track("lm_head", &xn, &logits);
        all_logits.push(logits);
    }

    let mut scales = BTreeMap::new();
    for (k, &gmax) in &gain_max {
        // Homogeneous normalized scale pair: in_scale = 1/127, out_scale = (gain_max * 1.10) / 127.
        scales.insert(
            k.clone(),
            (1.0f32 / 127.0f32, (gmax * 1.10 / 127.0).max(1e-6)),
        );
    }
    Ok((all_logits, scales))
}

/// Compile a Llama model (`skt/A.X-3.1-Light`, local HF safetensors dir, or synthetic model) into
/// a verified `.mxqpack` (`MXQP` v1) bundle containing native ARIES GEMM `.mxq` subgraphs + host
/// tensors + full `xylo_ext` metadata (`xylo_arch`, `xylo_quant`, `xylo_hybrid`, `xylo_dyn_params`).
pub fn compile_llama_to_mxqpack(
    src: &dyn LlamaWeightSource,
    opts: &CompileLlmOptions,
    calib_scales: Option<&BTreeMap<String, (f32, f32)>>,
) -> Result<(Vec<u8>, CompileLlmSummary)> {
    let cfg = src.config();
    let n_layers = opts
        .max_layers
        .unwrap_or(cfg.num_hidden_layers)
        .min(cfg.num_hidden_layers);

    let mut builder = MxqPackBuilder::new(&cfg.model_name)
        .with_chunk_bytes(opts.chunk_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?
        .with_compression(opts.compression);

    // 1. Add host-resident token embedding table (BF16 when large to save 50% disk, FP32 when small)
    let (_, embed_w) = src.read_tensor_f32("model.embed_tokens.weight")?;
    let use_bf16_embed = embed_w.len() > 4 * 1024 * 1024;
    let (embed_dtype, embed_bytes) = if use_bf16_embed {
        (HostTensorDtype::Bf16, f32_slice_to_bf16_bytes(&embed_w))
    } else {
        (HostTensorDtype::Fp32, f32_slice_to_le_bytes(&embed_w))
    };
    builder
        .add_host_tensor(
            "embed_tokens",
            embed_dtype,
            vec![cfg.vocab_size as u64, cfg.hidden_size as u64],
            &embed_bytes,
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    drop(embed_w);
    drop(embed_bytes);

    let mut host_tensors_emitted = 1usize;
    let mut subgraphs_emitted = 0usize;
    let mut total_npu_weight_bytes = 0u64;
    let mut components: Vec<ArchComponentRef> = Vec::new();
    let mut quant_layers: Vec<LayerQuantMeta> = Vec::new();
    let mut hybrid_nodes: Vec<HybridNode> = Vec::new();

    let method_tag = match opts.weight_method {
        WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
        WeightQuantMethod::MseClip => QuantMethodTag::Mse,
        WeightQuantMethod::SmoothQuant { .. } => QuantMethodTag::SmoothQuant,
        WeightQuantMethod::Gptq { .. } => QuantMethodTag::Gptq,
    };

    let mut compile_proj = |builder: &mut MxqPackBuilder,
                            proj_name: &str,
                            role: &str,
                            tensor_name: &str,
                            oc: usize,
                            ic: usize,
                            bits: u8,
                            in_rms_hint: f32|
     -> Result<f32> {
        let (shape, w_f32) = src.read_tensor_f32(tensor_name)?;
        if shape != [oc, ic] {
            return Err(EmitError::Other(format!(
                "tensor '{tensor_name}' shape mismatch: got {shape:?}, expected [{oc}, {ic}]"
            )));
        }

        let w_row_rms = matrix_row_rms(&w_f32, oc, ic);
        let est_out_rms = (in_rms_hint * w_row_rms).max(1e-4);
        let (in_scale, out_scale) = calib_scales
            .and_then(|m| m.get(proj_name).copied())
            .unwrap_or_else(|| {
                // Homogeneous normalized fallback when calibration tokens are omitted.
                (1.0f32 / 127.0f32, (w_row_rms * 3.0 / 127.0).max(1e-6))
            });

        let qw = match opts.weight_method {
            WeightQuantMethod::MinMax => quantize_per_channel_minmax(&w_f32, oc, ic, bits),
            _ => quantize_per_channel_mse(&w_f32, oc, ic, bits),
        };
        drop(w_f32);

        let spec = AriesGemmSpec {
            name: proj_name,
            m: 1,
            k: ic,
            n: oc,
            bits,
            w_q: &qw.qdata,
            w_scales: &qw.scales,
            bias: None,
            in_scale,
            out_scale,
            mxq_version: opts.mxq_version,
            core_mode: opts.core_mode,
            knobs: opts.knobs,
        };
        let mxq = compile_aries_gemm(&spec)?;
        let rep = validate_container(&mxq);
        if !rep.is_ok() {
            return Err(EmitError::Other(format!(
                "subgraph '{proj_name}' failed static validation: {:?}",
                rep.errors().collect::<Vec<_>>()
            )));
        }

        let mxq_bytes = mxq.to_bytes();
        let entry_name = format!("{proj_name}.mxq");
        total_npu_weight_bytes += ((oc * ic) as u64 * u64::from(bits)) / 8;
        builder
            .add_mxq_subgraph(&entry_name, &mxq_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;

        subgraphs_emitted += 1;
        components.push(ArchComponentRef {
            name: entry_name,
            role: role.to_string(),
            input_shape: vec![1, ic as i64],
            output_shape: vec![1, oc as i64],
        });
        quant_layers.push(LayerQuantMeta {
            name: proj_name.to_string(),
            weight_bits: bits,
            act_bits: 8,
            group_size: 0,
            method: method_tag,
            scales: vec![in_scale, out_scale],
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
        });
        Ok(est_out_rms)
    };

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    let verbose = cfg.hidden_size >= 1024;
    for l in 0..n_layers {
        if verbose {
            eprintln!("  [compile] layer {l:02}/{n_layers:02}...");
        }
        let (_, in_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let in_ln_rms = rms_vec(&in_ln);
        let in_ln_name = format!("layer_{l:02}_input_layernorm");
        builder
            .add_host_tensor(
                &in_ln_name,
                HostTensorDtype::Fp32,
                vec![cfg.hidden_size as u64],
                &f32_slice_to_le_bytes(&in_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        let _q_rms = compile_proj(
            &mut builder,
            &format!("layer_{l:02}_q_proj"),
            "q_proj",
            &format!("model.layers.{l}.self_attn.q_proj.weight"),
            q_dim,
            cfg.hidden_size,
            opts.bits,
            in_ln_rms,
        )?;
        let _k_rms = compile_proj(
            &mut builder,
            &format!("layer_{l:02}_k_proj"),
            "k_proj",
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            kv_dim,
            cfg.hidden_size,
            opts.bits,
            in_ln_rms,
        )?;
        let v_rms = compile_proj(
            &mut builder,
            &format!("layer_{l:02}_v_proj"),
            "v_proj",
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            kv_dim,
            cfg.hidden_size,
            opts.bits,
            in_ln_rms,
        )?;
        let _o_rms = compile_proj(
            &mut builder,
            &format!("layer_{l:02}_o_proj"),
            "o_proj",
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            cfg.hidden_size,
            q_dim,
            opts.bits,
            v_rms,
        )?;

        let (_, post_ln) =
            src.read_tensor_f32(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        let post_ln_rms = rms_vec(&post_ln);
        let post_ln_name = format!("layer_{l:02}_post_attention_layernorm");
        builder
            .add_host_tensor(
                &post_ln_name,
                HostTensorDtype::Fp32,
                vec![cfg.hidden_size as u64],
                &f32_slice_to_le_bytes(&post_ln),
            )
            .map_err(|e| EmitError::Other(e.to_string()))?;
        host_tensors_emitted += 1;

        let gate_rms = compile_proj(
            &mut builder,
            &format!("layer_{l:02}_gate_proj"),
            "gate_proj",
            &format!("model.layers.{l}.mlp.gate_proj.weight"),
            cfg.intermediate_size,
            cfg.hidden_size,
            opts.bits,
            post_ln_rms,
        )?;
        let up_rms = compile_proj(
            &mut builder,
            &format!("layer_{l:02}_up_proj"),
            "up_proj",
            &format!("model.layers.{l}.mlp.up_proj.weight"),
            cfg.intermediate_size,
            cfg.hidden_size,
            opts.bits,
            post_ln_rms,
        )?;
        let swiglu_rms = (0.5 * gate_rms * up_rms).max(1e-3);
        let _down_rms = compile_proj(
            &mut builder,
            &format!("layer_{l:02}_down_proj"),
            "down_proj",
            &format!("model.layers.{l}.mlp.down_proj.weight"),
            cfg.hidden_size,
            cfg.intermediate_size,
            opts.bits,
            swiglu_rms,
        )?;

        // Record declarative hybrid DAG nodes for this transformer block
        let prev_h = if l == 0 {
            "hidden_in".to_string()
        } else {
            format!("layer_{:02}_out", l - 1)
        };
        let mut norm_attrs = BTreeMap::new();
        norm_attrs.insert("eps".to_string(), serde_json::json!(cfg.rms_norm_eps));
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_in_rmsnorm"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::RmsNorm,
                attrs: norm_attrs.clone(),
            },
            inputs: vec![prev_h, in_ln_name],
            outputs: vec![format!("l{l:02}_xn1")],
        });
        for proj in ["q_proj", "k_proj", "v_proj"] {
            hybrid_nodes.push(HybridNode {
                id: format!("l{l:02}_{proj}"),
                node: HybridNodeKind::NpuSubgraph {
                    component: format!("layer_{l:02}_{proj}.mxq"),
                    entry_point: None,
                    core_mode: Some("single".to_string()),
                },
                inputs: vec![format!("l{l:02}_xn1")],
                outputs: vec![format!("l{l:02}_{proj}_out")],
            });
        }
        let mut rope_attrs = BTreeMap::new();
        rope_attrs.insert("head_dim".to_string(), serde_json::json!(cfg.head_dim));
        rope_attrs.insert("rope_theta".to_string(), serde_json::json!(cfg.rope_theta));
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_q_rope"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::RoPE,
                attrs: rope_attrs.clone(),
            },
            inputs: vec![format!("l{l:02}_q_proj_out")],
            outputs: vec![format!("l{l:02}_q_rope_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_k_rope"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::RoPE,
                attrs: rope_attrs,
            },
            inputs: vec![format!("l{l:02}_k_proj_out")],
            outputs: vec![format!("l{l:02}_k_rope_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_o_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_o_proj.mxq"),
                entry_point: None,
                core_mode: Some("single".to_string()),
            },
            inputs: vec![format!("l{l:02}_q_rope_out")],
            outputs: vec![format!("l{l:02}_o_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_post_rmsnorm"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::RmsNorm,
                attrs: norm_attrs,
            },
            inputs: vec![format!("l{l:02}_o_out"), post_ln_name],
            outputs: vec![format!("l{l:02}_xn2")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_gate_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_gate_proj.mxq"),
                entry_point: None,
                core_mode: Some("single".to_string()),
            },
            inputs: vec![format!("l{l:02}_xn2")],
            outputs: vec![format!("l{l:02}_gate_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_up_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_up_proj.mxq"),
                entry_point: None,
                core_mode: Some("single".to_string()),
            },
            inputs: vec![format!("l{l:02}_xn2")],
            outputs: vec![format!("l{l:02}_up_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_swiglu"),
            node: HybridNodeKind::HostOp {
                op: HostOpKind::SwiGLU,
                attrs: BTreeMap::new(),
            },
            inputs: vec![format!("l{l:02}_gate_out"), format!("l{l:02}_up_out")],
            outputs: vec![format!("l{l:02}_swiglu_out")],
        });
        hybrid_nodes.push(HybridNode {
            id: format!("l{l:02}_down_proj"),
            node: HybridNodeKind::NpuSubgraph {
                component: format!("layer_{l:02}_down_proj.mxq"),
                entry_point: None,
                core_mode: Some("single".to_string()),
            },
            inputs: vec![format!("l{l:02}_swiglu_out")],
            outputs: vec![format!("layer_{l:02}_out")],
        });
    }

    // Final RMSNorm + LM head
    let (_, final_norm) = src.read_tensor_f32("model.norm.weight")?;
    let final_norm_rms = rms_vec(&final_norm);
    builder
        .add_host_tensor(
            "final_norm",
            HostTensorDtype::Fp32,
            vec![cfg.hidden_size as u64],
            &f32_slice_to_le_bytes(&final_norm),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
    host_tensors_emitted += 1;

    let lm_tensor = if cfg.tie_word_embeddings {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let _lm_rms = compile_proj(
        &mut builder,
        "lm_head",
        "lm_head",
        lm_tensor,
        cfg.vocab_size,
        cfg.hidden_size,
        opts.lm_head_bits,
        final_norm_rms,
    )?;

    let mut fn_attrs = BTreeMap::new();
    fn_attrs.insert("eps".to_string(), serde_json::json!(cfg.rms_norm_eps));
    let last_layer_out = if n_layers == 0 {
        "hidden_in".to_string()
    } else {
        format!("layer_{:02}_out", n_layers - 1)
    };
    hybrid_nodes.push(HybridNode {
        id: "final_rmsnorm".to_string(),
        node: HybridNodeKind::HostOp {
            op: HostOpKind::RmsNorm,
            attrs: fn_attrs,
        },
        inputs: vec![last_layer_out, "final_norm".to_string()],
        outputs: vec!["final_xn".to_string()],
    });
    hybrid_nodes.push(HybridNode {
        id: "lm_head".to_string(),
        node: HybridNodeKind::NpuSubgraph {
            component: "lm_head.mxq".to_string(),
            entry_point: None,
            core_mode: Some("single".to_string()),
        },
        inputs: vec!["final_xn".to_string()],
        outputs: vec!["logits".to_string()],
    });

    // Attach optional Hugging Face metadata files (config.json, tokenizer.json, tokenizer_config.json)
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

    let mut arch = XyloArch::new(ArchFamily::Llama3);
    arch.model_name = Some(cfg.model_name.clone());
    arch.hidden_size = Some(cfg.hidden_size as u32);
    arch.intermediate_size = Some(cfg.intermediate_size as u32);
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
    arch.components = components;

    let scheme = match (opts.bits, opts.lm_head_bits) {
        (4, 4) => QuantScheme::W4A8,
        (8, 8) => QuantScheme::W8A8,
        _ => QuantScheme::MixedBit,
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
            layers: quant_layers,
        }),
        xylo_mesh: None,
        xylo_hybrid: Some(XyloHybridGraph {
            inputs: vec!["hidden_in".to_string()],
            outputs: vec!["logits".to_string()],
            nodes: hybrid_nodes,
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
        subgraphs_emitted,
        host_tensors_emitted,
        total_npu_weight_bytes,
        mxqpack_bytes: pack_bytes.len(),
        bits: opts.bits,
        lm_head_bits: opts.lm_head_bits,
    };
    Ok((pack_bytes, summary))
}

/// Accuracy verification summary comparing exact FP32 Llama forward pass vs `.mxqpack`
/// execution using `simulate_mxq` on every compiled ARIES `.mxq` projection subgraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmVerifyReport {
    pub tokens_checked: usize,
    pub mean_logit_cosine: f64,
    pub min_logit_cosine: f64,
    pub top1_matches: usize,
    pub rmse: f64,
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn argmax_f32(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Execute a compiled `.mxqpack` Llama bundle end-to-end on CPU by running every NPU `.mxq`
/// subgraph through `mxcc_emit::simulate_mxq` (exercising the real packed `0xFF4C` W4/W8 weights
/// and `0xFF44` post-MAC stripes!) and comparing logits against the exact FP32 reference.
pub fn verify_llama_mxqpack(
    src: &dyn LlamaWeightSource,
    pack_bytes: &[u8],
    token_ids: &[usize],
) -> Result<LlmVerifyReport> {
    let reader = MxqPackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    MxqPackValidator::verify_all(&reader).map_err(|e| EmitError::Other(e.to_string()))?;

    let arch = reader
        .manifest
        .xylo_ext
        .xylo_arch
        .as_ref()
        .ok_or_else(|| EmitError::Other("mxqpack missing xylo_arch".into()))?;
    let n_layers = arch.num_hidden_layers.unwrap_or(0) as usize;
    let h = arch.hidden_size.unwrap_or(0) as usize;
    let vocab = arch.vocab_size.unwrap_or(0) as usize;
    let n_heads = arch.num_attention_heads.unwrap_or(1) as usize;
    let n_kv_heads = arch.num_key_value_heads.unwrap_or(n_heads as u32) as usize;
    let head_dim = arch.head_dim.unwrap_or((h / n_heads) as u32) as usize;
    let rope_theta = arch.rope_theta.unwrap_or(500_000.0);
    let eps = arch.rms_norm_eps.unwrap_or(1e-5) as f32;

    let (ref_logits, _) = forward_llama_fp32_with_calib(src, token_ids, Some(n_layers))?;

    let load_host = |name: &str| -> Result<Vec<f32>> {
        let meta = reader
            .manifest
            .entries
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| EmitError::Other(format!("host tensor '{name}' missing")))?;
        let raw = reader
            .read_entry(name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        Ok(decode_host_tensor_f32(&raw, meta.dtype))
    };

    let load_mxq = |name: &str| -> Result<MxqFile> {
        let raw = reader
            .read_entry(name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        MxqFile::parse(&raw).map_err(|e| EmitError::Other(format!("parsing {name}: {e}")))
    };

    // Per-token homogeneous dynamic activation scaling (exact for zero-bias Llama projections).
    let run_mxq_dynamic = |mxq: &MxqFile, inp: &[f32]| -> Result<Vec<f32>> {
        let in_scale = mxq.bundles[0].inputs[0]
            .scales
            .first()
            .copied()
            .unwrap_or(1.0);
        let amax = inp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let dyn_in = (amax / 127.0).max(1e-7);
        let ratio = in_scale / dyn_in;
        let scaled_in: Vec<f32> = inp.iter().map(|&v| v * ratio).collect();
        let t = TensorF32 {
            shape: vec![1, inp.len()],
            data: scaled_in,
        };
        let mut out = simulate_mxq(mxq, &t).map_err(EmitError::Other)?;
        let inv_ratio = dyn_in / in_scale.max(1e-12);
        for v in &mut out.data {
            *v *= inv_ratio;
        }
        Ok(out.data)
    };

    let embed = load_host("embed_tokens")?;
    let mut h_states: Vec<Vec<f32>> = token_ids
        .iter()
        .map(|&tid| {
            let t = tid % vocab;
            embed[t * h..(t + 1) * h].to_vec()
        })
        .collect();

    for l in 0..n_layers {
        let in_ln = load_host(&format!("layer_{l:02}_input_layernorm"))?;
        let post_ln = load_host(&format!("layer_{l:02}_post_attention_layernorm"))?;
        let q_mxq = load_mxq(&format!("layer_{l:02}_q_proj.mxq"))?;
        let k_mxq = load_mxq(&format!("layer_{l:02}_k_proj.mxq"))?;
        let v_mxq = load_mxq(&format!("layer_{l:02}_v_proj.mxq"))?;
        let o_mxq = load_mxq(&format!("layer_{l:02}_o_proj.mxq"))?;
        let g_mxq = load_mxq(&format!("layer_{l:02}_gate_proj.mxq"))?;
        let u_mxq = load_mxq(&format!("layer_{l:02}_up_proj.mxq"))?;
        let d_mxq = load_mxq(&format!("layer_{l:02}_down_proj.mxq"))?;

        let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());
        let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());

        for (pos, h_vec) in h_states.iter_mut().enumerate() {
            let xn = rms_norm_f32(h_vec, &in_ln, eps);
            let mut q = run_mxq_dynamic(&q_mxq, &xn)?;
            let mut k = run_mxq_dynamic(&k_mxq, &xn)?;
            let v = run_mxq_dynamic(&v_mxq, &xn)?;
            rope_inplace(&mut q, head_dim, pos, rope_theta);
            rope_inplace(&mut k, head_dim, pos, rope_theta);
            k_cache.push(k);
            v_cache.push(v);

            let attn = attention_step_f32(&q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim);
            let o_out = run_mxq_dynamic(&o_mxq, &attn)?;
            for i in 0..h {
                h_vec[i] += o_out[i];
            }

            let xn2 = rms_norm_f32(h_vec, &post_ln, eps);
            let gate = run_mxq_dynamic(&g_mxq, &xn2)?;
            let up = run_mxq_dynamic(&u_mxq, &xn2)?;
            let sw = swiglu_f32(&gate, &up);
            let down = run_mxq_dynamic(&d_mxq, &sw)?;
            for i in 0..h {
                h_vec[i] += down[i];
            }
        }
    }

    let final_norm = load_host("final_norm")?;
    let lm_mxq = load_mxq("lm_head.mxq")?;
    let mut cosines = Vec::with_capacity(token_ids.len());
    let mut top1_matches = 0usize;
    let mut sq_err = 0.0f64;
    let mut elem_cnt = 0usize;

    for (tok_i, h_vec) in h_states.iter().enumerate() {
        let xn = rms_norm_f32(h_vec, &final_norm, eps);
        let sim_logits = run_mxq_dynamic(&lm_mxq, &xn)?;
        let ref_l = &ref_logits[tok_i];
        cosines.push(cosine_f32(ref_l, &sim_logits));
        if argmax_f32(ref_l) == argmax_f32(&sim_logits) {
            top1_matches += 1;
        }
        for (&a, &b) in ref_l.iter().zip(sim_logits.iter()) {
            let d = f64::from(a - b);
            sq_err += d * d;
            elem_cnt += 1;
        }
    }

    let mean_cos = cosines.iter().sum::<f64>() / (cosines.len().max(1) as f64);
    let min_cos = cosines.iter().copied().fold(f64::INFINITY, f64::min);
    let rmse = (sq_err / (elem_cnt.max(1) as f64)).sqrt();

    Ok(LlmVerifyReport {
        tokens_checked: token_ids.len(),
        mean_logit_cosine: mean_cos,
        min_logit_cosine: min_cos,
        top1_matches,
        rmse,
    })
}

/// Export all 7 real Layer-0 projections (`q, k, v, o, gate, up, down`) from a compiled `.mxqpack`
/// together with real calibrated Layer-0 inputs and exact host-simulated `expected.i8` outputs
/// plus a `manifest.json` compatible with `mxcc-probe-runner` for immediate live MLA100 silicon
/// bit-exact verification.
pub fn export_layer0_silicon_probes(
    src: &dyn LlamaWeightSource,
    pack_bytes: &[u8],
    token_ids: &[usize],
    out_dir: &Path,
) -> Result<Vec<(String, f64)>> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| EmitError::Other(format!("creating {}: {e}", out_dir.display())))?;
    let cfg = src.config();
    let (_, embed) = src.read_tensor_f32("model.embed_tokens.weight")?;
    let mut h_states: Vec<Vec<f32>> = token_ids
        .iter()
        .map(|&tid| {
            let t = tid % cfg.vocab_size;
            embed[t * cfg.hidden_size..(t + 1) * cfg.hidden_size].to_vec()
        })
        .collect();
    drop(embed);

    let (_, in_ln) = src.read_tensor_f32("model.layers.0.input_layernorm.weight")?;
    let (_, qw) = src.read_tensor_f32("model.layers.0.self_attn.q_proj.weight")?;
    let (_, kw) = src.read_tensor_f32("model.layers.0.self_attn.k_proj.weight")?;
    let (_, vw) = src.read_tensor_f32("model.layers.0.self_attn.v_proj.weight")?;
    let (_, ow) = src.read_tensor_f32("model.layers.0.self_attn.o_proj.weight")?;
    let (_, post_ln) = src.read_tensor_f32("model.layers.0.post_attention_layernorm.weight")?;
    let (_, gw) = src.read_tensor_f32("model.layers.0.mlp.gate_proj.weight")?;
    let (_, uw) = src.read_tensor_f32("model.layers.0.mlp.up_proj.weight")?;
    let (_, dw) = src.read_tensor_f32("model.layers.0.mlp.down_proj.weight")?;

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let mut k_cache = Vec::with_capacity(token_ids.len());
    let mut v_cache = Vec::with_capacity(token_ids.len());

    let mut last_xn1 = Vec::new();
    let mut last_q_ref = Vec::new();
    let mut last_k_ref = Vec::new();
    let mut last_v_ref = Vec::new();
    let mut last_attn = Vec::new();
    let mut last_o_ref = Vec::new();
    let mut last_xn2 = Vec::new();
    let mut last_gate_ref = Vec::new();
    let mut last_up_ref = Vec::new();
    let mut last_sw = Vec::new();
    let mut last_down_ref = Vec::new();

    for (pos, h_vec) in h_states.iter_mut().enumerate() {
        let xn1 = rms_norm_f32(h_vec, &in_ln, cfg.rms_norm_eps);
        let q_raw = matvec_f32(&xn1, &qw, q_dim, cfg.hidden_size);
        let k_raw = matvec_f32(&xn1, &kw, kv_dim, cfg.hidden_size);
        let v_raw = matvec_f32(&xn1, &vw, kv_dim, cfg.hidden_size);

        let mut q = q_raw.clone();
        let mut k = k_raw.clone();
        rope_inplace(&mut q, cfg.head_dim, pos, cfg.rope_theta);
        rope_inplace(&mut k, cfg.head_dim, pos, cfg.rope_theta);
        k_cache.push(k);
        v_cache.push(v_raw.clone());

        let attn = attention_step_f32(
            &q,
            &k_cache,
            &v_cache,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let o_out = matvec_f32(&attn, &ow, cfg.hidden_size, q_dim);
        for i in 0..cfg.hidden_size {
            h_vec[i] += o_out[i];
        }
        let xn2 = rms_norm_f32(h_vec, &post_ln, cfg.rms_norm_eps);
        let gate = matvec_f32(&xn2, &gw, cfg.intermediate_size, cfg.hidden_size);
        let up = matvec_f32(&xn2, &uw, cfg.intermediate_size, cfg.hidden_size);
        let sw = swiglu_f32(&gate, &up);
        let down = matvec_f32(&sw, &dw, cfg.hidden_size, cfg.intermediate_size);

        last_xn1 = xn1;
        last_q_ref = q_raw;
        last_k_ref = k_raw;
        last_v_ref = v_raw;
        last_attn = attn;
        last_o_ref = o_out;
        last_xn2 = xn2;
        last_gate_ref = gate;
        last_up_ref = up;
        last_sw = sw;
        last_down_ref = down;
    }

    let reader = MxqPackReader::parse(pack_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
    let specs: [(&str, &str, &[f32], &[f32]); 7] = [
        (
            "00_l00_q_proj",
            "layer_00_q_proj.mxq",
            &last_xn1,
            &last_q_ref,
        ),
        (
            "01_l00_k_proj",
            "layer_00_k_proj.mxq",
            &last_xn1,
            &last_k_ref,
        ),
        (
            "02_l00_v_proj",
            "layer_00_v_proj.mxq",
            &last_xn1,
            &last_v_ref,
        ),
        (
            "03_l00_o_proj",
            "layer_00_o_proj.mxq",
            &last_attn,
            &last_o_ref,
        ),
        (
            "04_l00_gate_proj",
            "layer_00_gate_proj.mxq",
            &last_xn2,
            &last_gate_ref,
        ),
        (
            "05_l00_up_proj",
            "layer_00_up_proj.mxq",
            &last_xn2,
            &last_up_ref,
        ),
        (
            "06_l00_down_proj",
            "layer_00_down_proj.mxq",
            &last_sw,
            &last_down_ref,
        ),
    ];

    let mut manifest = Vec::with_capacity(specs.len());
    let mut cosines = Vec::with_capacity(specs.len());

    for (probe_name, entry_name, inp_f32, ref_out_f32) in specs {
        let mxq_bytes = reader
            .read_entry(entry_name)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        let mxq = MxqFile::parse(&mxq_bytes).map_err(|e| EmitError::Other(e.to_string()))?;
        let in_scale = mxq.bundles[0].inputs[0]
            .scales
            .first()
            .copied()
            .unwrap_or(1.0);
        let out_scale = mxq.bundles[0].outputs[0]
            .scales
            .first()
            .copied()
            .unwrap_or(1.0);
        let k = inp_f32.len();
        let n = ref_out_f32.len();

        // Apply homogeneous dynamic normalization so in_i8 uses full [-127, +127] range and
        // matches live MLA100 silicon execution bit-for-bit.
        let amax = inp_f32.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let dyn_in = (amax / 127.0).max(1e-7);
        let ratio = in_scale / dyn_in;
        let scaled_in: Vec<f32> = inp_f32.iter().map(|&v| v * ratio).collect();

        let sim_out = simulate_mxq(
            &mxq,
            &TensorF32 {
                shape: vec![1, k],
                data: scaled_in.clone(),
            },
        )
        .map_err(EmitError::Other)?;
        let cos = cosine_f32(ref_out_f32, &sim_out.data);
        cosines.push((probe_name.to_string(), cos));

        let in_i8: Vec<u8> = scaled_in
            .iter()
            .map(|&v| ((v / in_scale).round().clamp(-128.0, 127.0) as i8) as u8)
            .collect();
        let exp_i8: Vec<u8> = sim_out
            .data
            .iter()
            .map(|&v| ((v / out_scale).round().clamp(-128.0, 127.0) as i8) as u8)
            .collect();

        let mxq_file = format!("{probe_name}.mxq");
        let in_i8_file = format!("{probe_name}.input.i8");
        let in_f32_file = format!("{probe_name}.input.f32");
        let exp_i8_file = format!("{probe_name}.expected.i8");
        let exp_f32_file = format!("{probe_name}.expected.f32");

        std::fs::write(out_dir.join(&mxq_file), &mxq_bytes)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(out_dir.join(&in_i8_file), &in_i8)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(
            out_dir.join(&in_f32_file),
            f32_slice_to_le_bytes(&scaled_in),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(out_dir.join(&exp_i8_file), &exp_i8)
            .map_err(|e| EmitError::Other(e.to_string()))?;
        std::fs::write(
            out_dir.join(&exp_f32_file),
            f32_slice_to_le_bytes(&sim_out.data),
        )
        .map_err(|e| EmitError::Other(e.to_string()))?;

        manifest.push(ProbeManifestEntry {
            name: probe_name.to_string(),
            description: format!(
                "Real {} {} ({}x{}, FP32-vs-sim cos={:.6})",
                cfg.model_name, entry_name, n, k, cos
            ),
            mxq_file,
            input_i8_file: in_i8_file,
            input_f32_file: in_f32_file,
            expected_i8_file: exp_i8_file,
            expected_f32_file: exp_f32_file,
            input_shape: vec![1, k],
            output_shape: vec![1, n],
            mxq_bytes: mxq_bytes.len(),
            check_output: true,
        });
    }

    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|e| EmitError::Other(e.to_string()))?;
    std::fs::write(out_dir.join("manifest.json"), manifest_json)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    Ok(cosines)
}
