// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! End-to-end compilation pipeline (`ONNX -> IR -> Calib -> Quant -> ARIES -> .MXQ`) and accuracy checker.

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
        assert_eq!(probes.len(), 8);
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
}
