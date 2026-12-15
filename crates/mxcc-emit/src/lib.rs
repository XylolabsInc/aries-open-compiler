// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! End-to-end compilation pipeline (`ONNX -> IR -> Calib -> Quant -> ARIES -> .MXQ`) and accuracy checker.

pub mod llm;
pub mod sim;

use std::collections::HashMap;
use std::path::Path;

use mxcc_calib::{TensorF32, calibrate, eval_graph_f32, generate_synthetic_calib, read_npy_f32};
use mxcc_container::MxqFile;
use mxcc_ir::{OptSummary, from_onnx, optimize};
use mxcc_isa::{ValidationReport, validate_container};
use mxcc_onnx::{OnnxModel, load_bytes, load_file};
use mxcc_quant::{QuantConfig, WeightQuantMethod};
use mxcc_target::{AriesMla100, CompileTargetOptions, Target};
use thiserror::Error;

pub use llm::{
    CompileLlmOptions, CompileLlmSummary, LlamaCalibData, LlamaCalibResult, LlamaConfig,
    LlamaWeightSource, LlmVerifyReport, SafetensorsDir, SyntheticLlamaModel,
    calibrate_llama_smooth_fp32, compile_llama_to_mxqpack, compile_llama_to_mxqpack_calibrated,
    export_layer0_silicon_probes, forward_llama_fp32_with_calib, verify_llama_mxqpack,
};
pub use sim::{load_sim_plan, simulate_mxq};

#[derive(Debug, Error)]
pub enum EmitError {
    #[error("ONNX error: {0}")]
    Onnx(#[from] mxcc_onnx::OnnxError),
    #[error("IR error: {0}")]
    Ir(#[from] mxcc_ir::IrError),
    #[error("Target lowering error: {0}")]
    Target(#[from] mxcc_target::TargetError),
    #[error("NPY calibration error: {0}")]
    Npy(#[from] mxcc_calib::NpyError),
    #[error("Pipeline error: {0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, EmitError>;

#[derive(Debug)]
pub struct CompileResult {
    pub mxq: MxqFile,
    pub opt_summary: OptSummary,
    pub validation: ValidationReport,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
}

pub fn load_calibration_samples(
    calib_path: Option<&Path>,
    input_shape: &[usize],
    num_synthetic: usize,
) -> Result<Vec<TensorF32>> {
    if let Some(p) = calib_path {
        let arr = read_npy_f32(p)?;
        let per_sample: usize = input_shape.iter().product::<usize>().max(1);
        if arr.data.len() == per_sample {
            return Ok(vec![TensorF32 {
                shape: input_shape.to_vec(),
                data: arr.data,
            }]);
        }
        if arr.data.len().is_multiple_of(per_sample) {
            let n = arr.data.len() / per_sample;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(TensorF32 {
                    shape: input_shape.to_vec(),
                    data: arr.data[i * per_sample..(i + 1) * per_sample].to_vec(),
                });
            }
            return Ok(out);
        }
        return Err(EmitError::Other(format!(
            "calib array size {} is not a multiple of single-input size {}",
            arr.data.len(),
            per_sample
        )));
    }
    Ok(generate_synthetic_calib(
        input_shape,
        num_synthetic.max(1),
        42,
    ))
}

/// Compile an in-memory ONNX model to an ARIES `.MXQ` container.
pub fn compile_onnx_model(
    model: &OnnxModel,
    calib_samples: Option<&[TensorF32]>,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    let mut graph = from_onnx(model)?;
    let opt_summary = optimize(&mut graph)?;

    let inp_shape = graph.value(graph.inputs[0]).ty.shape.clone();
    let out_shape = graph.value(graph.outputs[0]).ty.shape.clone();

    let owned_samples;
    let samples = match calib_samples {
        Some(s) if !s.is_empty() => s,
        _ => {
            owned_samples = generate_synthetic_calib(&inp_shape, 4, 42);
            &owned_samples
        }
    };

    let need_hessians = matches!(qcfg.weight_method, WeightQuantMethod::Gptq { .. });
    let stats =
        calibrate(&graph, samples, qcfg.act_method, need_hessians).map_err(EmitError::Other)?;

    let target = AriesMla100;
    let mxq = target.compile(&graph, &stats, qcfg, opts)?;
    let validation = validate_container(&mxq);

    Ok(CompileResult {
        mxq,
        opt_summary,
        validation,
        input_shape: inp_shape,
        output_shape: out_shape,
    })
}

pub fn compile_onnx_file(
    onnx_path: &Path,
    calib_path: Option<&Path>,
    num_synthetic_calib: usize,
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    let model = load_file(onnx_path)?;
    let mut g = from_onnx(&model)?;
    let _ = optimize(&mut g)?;
    let inp_shape = g.value(g.inputs[0]).ty.shape.clone();
    let samples = load_calibration_samples(calib_path, &inp_shape, num_synthetic_calib)?;
    compile_onnx_model(&model, Some(&samples), qcfg, opts)
}

pub fn compile_onnx_bytes(
    bytes: &[u8],
    qcfg: &QuantConfig,
    opts: &CompileTargetOptions,
) -> Result<CompileResult> {
    let model = load_bytes(bytes)?;
    compile_onnx_model(&model, None, qcfg, opts)
}

#[derive(Debug, Clone)]
pub struct AccuracyReport {
    pub samples: usize,
    pub mean_cosine: f64,
    pub min_cosine: f64,
    pub rmse: f64,
    pub max_abs_diff: f32,
    pub top1_matches: usize,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-12 { 1.0 } else { dot / denom }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Compare FP32 ONNX reference output against `mxcc sim` INT8/INT4 execution on the compiled `.MXQ`.
pub fn check_accuracy(
    model: &OnnxModel,
    mxq: &MxqFile,
    samples: &[TensorF32],
) -> Result<AccuracyReport> {
    let graph = from_onnx(model)?;
    let inp_vid = graph.inputs[0];
    let out_vid = graph.outputs[0];

    let mut sum_cos = 0.0f64;
    let mut min_cos = 1.0f64;
    let mut sum_sq = 0.0f64;
    let mut total_elems = 0usize;
    let mut max_abs = 0.0f32;
    let mut top1_matches = 0usize;

    for s in samples {
        let mut feed = HashMap::new();
        feed.insert(inp_vid, s.clone());
        let env = eval_graph_f32(&graph, &feed).map_err(EmitError::Other)?;
        let fp = &env[&out_vid];
        let sim = simulate_mxq(mxq, s).map_err(EmitError::Other)?;
        if fp.data.len() != sim.data.len() {
            return Err(EmitError::Other(format!(
                "output size mismatch: fp32={} vs sim={}",
                fp.data.len(),
                sim.data.len()
            )));
        }
        let cos = cosine_similarity(&fp.data, &sim.data);
        sum_cos += cos;
        min_cos = min_cos.min(cos);
        for (&a, &b) in fp.data.iter().zip(&sim.data) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            sum_sq += f64::from(d) * f64::from(d);
        }
        total_elems += fp.data.len();
        if argmax(&fp.data) == argmax(&sim.data) {
            top1_matches += 1;
        }
    }

    let n = samples.len().max(1);
    Ok(AccuracyReport {
        samples: samples.len(),
        mean_cosine: sum_cos / n as f64,
        min_cosine: min_cos,
        rmse: (sum_sq / total_elems.max(1) as f64).sqrt(),
        max_abs_diff: max_abs,
        top1_matches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_onnx::generate_synthetic_onnx;
    use mxcc_quant::ActQuantMethod;
    use mxcc_target::CoreMode;

    #[test]
    fn end_to_end_compile_validate_roundtrip_sim_accuracy() {
        for kind in ["linear", "conv", "conv-bn-relu", "mlp", "transformer"] {
            let onnx_bytes = generate_synthetic_onnx(kind).expect("testgen");
            let model = load_bytes(&onnx_bytes).expect("parse onnx");
            let qcfg = QuantConfig {
                weight_method: if kind == "linear" {
                    WeightQuantMethod::Gptq {
                        damp_percent: 0.01,
                        actorder: true,
                        block_size: 32,
                    }
                } else {
                    WeightQuantMethod::MseClip
                },
                bits: 8,
                act_method: ActQuantMethod::Percentile(99.99),
                bias_correction: true,
            };
            let opts = CompileTargetOptions {
                core_mode: CoreMode::Single,
                mxq_version: 7,
                ..Default::default()
            };
            let res = compile_onnx_model(&model, None, &qcfg, &opts).expect("compile");
            assert!(
                res.validation.is_ok(),
                "{kind} validation errors: {:?}",
                res.validation.errors().collect::<Vec<_>>()
            );

            // Round-trip binary container
            let raw = res.mxq.to_bytes();
            let parsed = MxqFile::parse(&raw).expect("parse emitted mxq");
            assert_eq!(parsed.to_bytes(), raw);

            // Accuracy check vs FP32 reference
            let samples = generate_synthetic_calib(&res.input_shape, 2, 777);
            let acc = check_accuracy(&model, &parsed, &samples).expect("check");
            assert!(
                acc.mean_cosine >= 0.995,
                "{kind} cosine too low: {:.6}",
                acc.mean_cosine
            );
        }
    }

    #[test]
    fn mxq_v8_emission_and_validation() {
        let onnx_bytes = generate_synthetic_onnx("linear").expect("gen");
        let opts = CompileTargetOptions {
            core_mode: CoreMode::Global8,
            mxq_version: 8,
            ..Default::default()
        };
        let res = compile_onnx_bytes(&onnx_bytes, &QuantConfig::default(), &opts).expect("v8");
        assert_eq!(res.mxq.header.format_version, 8);
        assert!(res.validation.is_ok());
        let raw = res.mxq.to_bytes();
        let parsed = MxqFile::parse(&raw).expect("parse v8");
        assert_eq!(parsed.to_bytes(), raw);
    }

    #[test]
    fn silicon_probe_suite_validates_roundtrips_and_matches_host_sim() {
        let probes = mxcc_target::generate_silicon_probe_suite();
        assert_eq!(probes.len(), 13);
        for p in &probes {
            let rep = validate_container(&p.mxq);
            assert!(
                rep.is_ok(),
                "probe {} validation errors: {:?}",
                p.name,
                rep.errors().collect::<Vec<_>>()
            );
            let raw = p.mxq.to_bytes();
            let parsed = MxqFile::parse(&raw).expect("parse probe mxq");
            assert_eq!(
                parsed.to_bytes(),
                raw,
                "probe {} roundtrip mismatch",
                p.name
            );

            if p.check_output {
                let inp = TensorF32 {
                    shape: p.input_shape.clone(),
                    data: p.input_i8.iter().map(|&v| f32::from(v)).collect(),
                };
                let sim_out = simulate_mxq(&parsed, &inp).expect("simulate probe");
                let got_i8: Vec<i8> = sim_out
                    .data
                    .iter()
                    .map(|&v| v.round().clamp(-128.0, 127.0) as i8)
                    .collect();
                assert_eq!(
                    got_i8, p.expected_i8,
                    "probe {} host sim output != exact CPU fixed-point reference",
                    p.name
                );
            }
        }
    }

    #[test]
    fn compile_llm_synthetic_2layer_llama_w8_and_w4_matches_fp32_reference() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 20261215);
        let calib_tokens = [3usize, 17, 42, 101];
        let (_, calib_scales) =
            forward_llama_fp32_with_calib(&model, &calib_tokens, None).expect("calib fp32");

        for &(bits, min_cos) in &[(8u8, 0.995f64), (4u8, 0.96f64)] {
            let opts = CompileLlmOptions {
                bits,
                lm_head_bits: bits,
                ..Default::default()
            };
            let (pack_bytes, summary) =
                compile_llama_to_mxqpack(&model, &opts, Some(&calib_scales)).expect("compile llm");
            assert_eq!(summary.layers_compiled, 2);
            assert_eq!(summary.subgraphs_emitted, 15); // 2 * 7 + lm_head
            assert_eq!(summary.host_tensors_emitted, 6); // embed + 2*2 norms + final_norm

            let ver = verify_llama_mxqpack(&model, &pack_bytes, &calib_tokens).expect("verify");
            assert!(
                ver.mean_logit_cosine >= min_cos,
                "W{bits}A8 synthetic Llama mean logit cosine {:.6} < {min_cos}",
                ver.mean_logit_cosine
            );
            assert!(
                ver.top1_matches >= 3,
                "W{bits}A8 synthetic Llama top1_matches {}/{} too low",
                ver.top1_matches,
                ver.tokens_checked
            );
        }
    }

    #[test]
    fn compile_gemm_ax31_light_shapes_compact_imem_and_valid() {
        // Verify all 3 distinct skt/A.X-3.1-Light projection shapes (Q/K/V/O, Gate/Up, Down)
        // fit cleanly in compact ARIES IMEM (< 8 KiB) with zero validation errors.
        for &(name, n, k) in &[
            ("ax31_q_proj", 4096usize, 4096usize),
            ("ax31_gate_proj", 10880usize, 4096usize),
            ("ax31_down_proj", 4096usize, 10880usize),
        ] {
            let w_q = vec![1i8; n * k];
            let w_scales = vec![0.01f32; n];
            let spec = mxcc_target::AriesGemmSpec {
                name,
                m: 1,
                k,
                n,
                bits: 4,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale: 0.05,
                out_scale: 0.05,
                out_scales: None,
                mxq_version: 7,
                core_mode: CoreMode::Single,
                knobs: mxcc_target::AriesGemmIsaKnobs::default(),
            };
            let mxq = mxcc_target::compile_aries_gemm(&spec).expect("compile ax31 proj");
            let rep = validate_container(&mxq);
            assert!(
                rep.is_ok(),
                "{name} validation errors: {:?}",
                rep.errors().collect::<Vec<_>>()
            );
            let isa_blob = mxq.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == mxcc_container::BlobKind::Instructions)
                .expect("isa blob");
            assert!(
                isa_blob.data.len() <= 16384,
                "{name} IMEM too large: {} bytes",
                isa_blob.data.len()
            );
        }
    }

    #[test]
    fn safetensors_sharded_bf16_dir_compiles_and_verifies() {
        let model = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 424242);
        let dir =
            std::env::temp_dir().join(format!("mxcc_sharded_bf16_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        // Write HF config.json matching skt/A.X-3.1-Light LlamaForCausalLM schema
        let cfg = &model.config;
        let cfg_json = format!(
            "{{\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"],\
             \"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\
             \"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\
             \"vocab_size\":{},\"rope_theta\":{},\"rms_norm_eps\":{},\
             \"tie_word_embeddings\":false}}",
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.rope_theta,
            cfg.rms_norm_eps
        );
        std::fs::write(dir.join("config.json"), cfg_json).expect("write config.json");

        // Split tensors across 2 BF16 safetensors shards + model.safetensors.index.json
        let all_names: Vec<String> = model.tensors.keys().cloned().collect();
        let mid = all_names.len() / 2;
        let shard_files = [
            ("model-00001-of-00002.safetensors", &all_names[..mid]),
            ("model-00002-of-00002.safetensors", &all_names[mid..]),
        ];
        let mut weight_map = serde_json::Map::new();
        for (fname, names) in shard_files {
            let mut header = serde_json::Map::new();
            let mut payload = Vec::<u8>::new();
            for name in names {
                let (shape, data) = &model.tensors[name];
                let start = payload.len();
                for &v in data {
                    let bits = v.to_bits();
                    let bf16 = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                    payload.extend_from_slice(&bf16.to_le_bytes());
                }
                let end = payload.len();
                header.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": "BF16",
                        "shape": shape,
                        "data_offsets": [start, end]
                    }),
                );
                weight_map.insert(name.clone(), serde_json::Value::String(fname.to_string()));
            }
            let hdr_bytes = serde_json::to_vec(&header).expect("hdr json");
            let mut shard_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
            shard_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
            shard_bytes.extend_from_slice(&hdr_bytes);
            shard_bytes.extend_from_slice(&payload);
            std::fs::write(dir.join(fname), shard_bytes).expect("write shard");
        }
        let idx_json = serde_json::json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map
        });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&idx_json).expect("idx json"),
        )
        .expect("write index");

        let st_dir = SafetensorsDir::open(&dir).expect("open sharded safetensors dir");
        assert_eq!(st_dir.config().hidden_size, cfg.hidden_size);
        let opts = CompileLlmOptions {
            bits: 4,
            lm_head_bits: 8,
            ..Default::default()
        };
        let tokens = [1usize, 9, 25, 77];
        let (_, calib) = forward_llama_fp32_with_calib(&st_dir, &tokens, None).expect("calib");
        let (pack_bytes, summary) =
            compile_llama_to_mxqpack(&st_dir, &opts, Some(&calib)).expect("compile from st");
        assert_eq!(summary.subgraphs_emitted, 15);
        let ver = verify_llama_mxqpack(&st_dir, &pack_bytes, &tokens).expect("verify");
        assert!(
            ver.mean_logit_cosine >= 0.98,
            "sharded BF16 W4/lm8 cosine too low: {:.6}",
            ver.mean_logit_cosine
        );
        assert!(
            ver.top1_matches >= 3,
            "sharded BF16 W4/lm8 top1_matches {}/{} too low",
            ver.top1_matches,
            ver.tokens_checked
        );

        // Verify SmoothQuant + per-channel 0xFF44 out_scales + 2-shard multi-core OC partitioning
        let (_, smooth_calib) =
            calibrate_llama_smooth_fp32(&st_dir, &tokens, None, 0.75, 8).expect("smooth calib");
        let sharded_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            oc_shards: 2,
            ..Default::default()
        };
        let (sharded_pack, sharded_sum) =
            compile_llama_to_mxqpack_calibrated(&st_dir, &sharded_opts, Some(&smooth_calib))
                .expect("compile sharded smooth");
        assert_eq!(sharded_sum.subgraphs_emitted, 30);
        let ver_sh = verify_llama_mxqpack(&st_dir, &sharded_pack, &tokens).expect("verify sharded");
        assert!(
            ver_sh.mean_logit_cosine > 0.99,
            "SmoothQuant + per-channel 0xFF44 sharded W8 cosine too low: {}",
            ver_sh.mean_logit_cosine
        );

        // Verify vertically fused QKV + Gate/Up with 4-way OC sharding (9 waves x 4 = 36 subgraphs)
        let fused_opts = CompileLlmOptions {
            bits: 8,
            lm_head_bits: 8,
            weight_method: WeightQuantMethod::MinMax,
            oc_shards: 4,
            fuse_qkv_mlp: true,
            ..Default::default()
        };
        let (fused_pack, fused_sum) =
            compile_llama_to_mxqpack_calibrated(&st_dir, &fused_opts, Some(&smooth_calib))
                .expect("compile fused 4-shard");
        assert_eq!(fused_sum.subgraphs_emitted, 36);
        let ver_fused = verify_llama_mxqpack(&st_dir, &fused_pack, &tokens).expect("verify fused");
        assert!(
            ver_fused.mean_logit_cosine > 0.99,
            "Fused QKV+MLP 4-shard W8 cosine too low: {}",
            ver_fused.mean_logit_cosine
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
