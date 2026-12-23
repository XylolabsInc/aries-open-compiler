// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! One-operator ONNX models against outputs recorded from onnxruntime.
//!
//! Each case runs through the FP32 evaluator and through a compiled pack with every op on the
//! host. A case without outputs is a form that must be refused.

use std::collections::HashMap;

use mxcc_calib::{TensorF32, eval_graph_f32};
use mxcc_emit::{
    CompileOnnxPackOptions, ONNX_PACK_PLAN_ENTRY, OnnxPackPlan, compile_onnx_to_mxqpack,
    eval_onnx_pack_bytes,
};
use mxcc_ext::{FEATURE_ONNX_PLAN_V2, MxqPackReader};
use serde_json::Value;

fn unhex(v: &Value) -> Vec<u8> {
    v.as_str()
        .unwrap()
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect()
}

fn tensors(v: &Value) -> Vec<TensorF32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| TensorF32 {
            shape: serde_json::from_value(t["shape"].clone()).unwrap(),
            data: unhex(&t["data"])
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        })
        .collect()
}

fn check(what: &str, got: &[TensorF32], want: &[TensorF32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.shape, w.shape, "{what}");
        for (i, (&a, &b)) in g.data.iter().zip(&w.data).enumerate() {
            let close = a == b
                || (a.is_nan() && b.is_nan())
                || (a.is_finite() && (a - b).abs() <= 2e-5 * b.abs().max(1.0));
            assert!(close, "{what}: value {i} is {a}, onnxruntime has {b}");
        }
    }
}

fn host_only() -> CompileOnnxPackOptions {
    CompileOnnxPackOptions {
        min_npu_macs: u64::MAX,
        ..Default::default()
    }
}

fn run(fixture: &str) {
    let cases: Vec<Value> = serde_json::from_str(fixture).unwrap();
    assert!(!cases.is_empty());
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let model = mxcc_onnx::load_bytes(&unhex(&case["onnx"])).unwrap();
        let graph = mxcc_ir::from_onnx(&model);
        if case["outputs"].is_null() {
            assert!(graph.is_err(), "{name} must be refused");
            continue;
        }
        let graph = graph.unwrap_or_else(|e| panic!("{name}: {e}"));
        let (inputs, want) = (tensors(&case["inputs"]), tensors(&case["outputs"]));
        let feed: HashMap<_, _> = graph
            .inputs
            .iter()
            .copied()
            .zip(inputs.iter().cloned())
            .collect();
        let env = eval_graph_f32(&graph, &feed).unwrap();
        let got: Vec<_> = graph.outputs.iter().map(|v| env[v].clone()).collect();
        check(&format!("{name}, FP32"), &got, &want);

        let calib = [inputs.clone()];
        let (pack, _) = compile_onnx_to_mxqpack(&model, Some(&calib), &host_only())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let got = eval_onnx_pack_bytes(&pack, &inputs).unwrap();
        check(&format!("{name}, pack"), &got, &want);
    }
}

#[test]
fn corrected_operators_match_onnxruntime() {
    run(include_str!("data/onnx_ops.json"));
}

/// Packs without new ops keep plan version 1 and need no feature, so released runtimes run them.
#[test]
fn only_packs_with_new_ops_need_a_new_runtime() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("data/onnx_ops.json")).unwrap();
    for (name, version) in [
        ("Gelu: approximate none", 2),
        ("Gelu: approximate tanh", 1),
        ("Resize: defaults down", 1),
        ("ir:Cast: INT64 index to INT32", 1),
        ("Softmax: axis 1 opset 11 rank 3", 1),
    ] {
        let case = cases.iter().find(|c| c["name"] == name).expect(name);
        let model = mxcc_onnx::load_bytes(&unhex(&case["onnx"])).unwrap();
        let calib = [tensors(&case["inputs"])];
        let (pack, _) = compile_onnx_to_mxqpack(&model, Some(&calib), &host_only()).unwrap();
        let reader = MxqPackReader::parse(&pack).unwrap();
        let plan: OnnxPackPlan =
            serde_json::from_slice(&reader.read_entry(ONNX_PACK_PLAN_ENTRY).unwrap()).unwrap();
        assert_eq!(plan.version, version, "{name}");
        let declared = reader
            .manifest
            .required_features
            .iter()
            .any(|f| f == FEATURE_ONNX_PLAN_V2);
        assert_eq!(declared, version > 1, "{name}");
    }
}
