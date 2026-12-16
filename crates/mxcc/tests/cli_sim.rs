// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end CLI tests for `mxcc sim`.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use mxcc_sim::{LoadedTensor, parse_npy_bytes, write_npy_i8};

static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

fn unique_temp_dir(label: &str) -> PathBuf {
    let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("mxcc_cli_sim_{label}_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn mxcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mxcc")
}

#[test]
fn cli_sim_probe_inputs_outputs_latency_json_trace_and_stdin() {
    let root = unique_temp_dir("probe_e2e");
    let probes_dir = root.join("probes");

    // 1. Emit the 13 base silicon micro-probes via `mxcc probe-suite`
    let status = Command::new(mxcc_bin())
        .args(["probe-suite", "--out"])
        .arg(&probes_dir)
        .status()
        .expect("run mxcc probe-suite");
    assert!(status.success(), "mxcc probe-suite failed");

    let probe_mxq = probes_dir.join("04_gemm_64x64_w4_known.mxq");
    let probe_in_i8 = probes_dir.join("04_gemm_64x64_w4_known.input.i8");
    let probe_exp_i8 = probes_dir.join("04_gemm_64x64_w4_known.expected.i8");
    let expected_bytes = std::fs::read(&probe_exp_i8).unwrap();

    // 2. Run `mxcc sim` with raw .i8 input, --outputs dir, --latency, --json, --warm, --trace
    let out_dir = root.join("outs");
    let trace_path = root.join("trace.json");
    let out = Command::new(mxcc_bin())
        .arg("sim")
        .arg(&probe_mxq)
        .arg("--inputs")
        .arg(&probe_in_i8)
        .arg("--outputs")
        .arg(&out_dir)
        .args(["--latency", "--json", "--warm", "--trace"])
        .arg(&trace_path)
        .output()
        .expect("run mxcc sim");
    assert!(
        out.status.success(),
        "mxcc sim failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("stdout must be valid JSON");
    assert_eq!(json["engine"], "aries-isa-vm");
    assert_eq!(json["mode"], "Single");
    assert_eq!(
        json["approximate_latency"]["approximate"],
        serde_json::Value::Bool(true)
    );
    assert!(
        json["approximate_latency"]["disclaimer"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("approximate")
    );
    assert_eq!(
        json["approximate_latency_warm"]["cold_start"],
        serde_json::Value::Bool(false)
    );

    // Check raw .bin and .i8.npy outputs match silicon expected bytes bit-exact (`max_err == 0`)
    let got_bin = std::fs::read(out_dir.join("output.bin")).unwrap();
    assert_eq!(got_bin, expected_bytes, "output.bin max_err != 0");

    let got_npy_bytes = std::fs::read(out_dir.join("output.i8.npy")).unwrap();
    match parse_npy_bytes(&got_npy_bytes).unwrap() {
        LoadedTensor::I8 { data, .. } => {
            let as_u8: Vec<u8> = data.into_iter().map(|v| v as u8).collect();
            assert_eq!(as_u8, expected_bytes, "output.i8.npy max_err != 0");
        }
        other => panic!("expected I8 .npy, got {other:?}"),
    }

    // Check Chrome Trace JSON export
    let trace_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
    assert_eq!(trace_val["approximate"], serde_json::Value::Bool(true));
    assert!(!trace_val["traceEvents"].as_array().unwrap().is_empty());

    // 3. Feed .npy input via --inputs <file.npy> and verify identical output
    let in_raw = std::fs::read(&probe_in_i8).unwrap();
    let in_i8: Vec<i8> = in_raw.iter().map(|&b| b as i8).collect();
    let in_npy = root.join("input.i8.npy");
    write_npy_i8(&in_npy, &[1, 1, in_i8.len()], &in_i8).unwrap();
    let raw_out_npy_run = root.join("from_npy.bin");
    let status = Command::new(mxcc_bin())
        .arg("sim")
        .arg(&probe_mxq)
        .arg("--inputs")
        .arg(&in_npy)
        .arg("--raw-output")
        .arg(&raw_out_npy_run)
        .status()
        .expect("run mxcc sim with .npy");
    assert!(status.success());
    assert_eq!(std::fs::read(&raw_out_npy_run).unwrap(), expected_bytes);

    // 4. Feed raw bytes over stdin (`--inputs -`) and verify bit-exact output
    let raw_out_stdin = root.join("from_stdin.bin");
    let mut child = Command::new(mxcc_bin())
        .arg("sim")
        .arg(&probe_mxq)
        .args(["--inputs", "-", "--raw-i8", "--raw-output"])
        .arg(&raw_out_stdin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mxcc sim stdin");
    child.stdin.as_mut().unwrap().write_all(&in_raw).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stdin mxcc sim failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read(&raw_out_stdin).unwrap(), expected_bytes);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_sim_host_reference_only_auto_vs_vm_loud_error() {
    let root = unique_temp_dir("host_ref_only");
    let onnx_path = root.join("conv.onnx");
    let mxq_path = root.join("conv.mxq");

    // Generate synthetic ONNX conv model and compile to host-reference-only .mxq
    let st = Command::new(mxcc_bin())
        .args(["testgen", "conv", "-o"])
        .arg(&onnx_path)
        .status()
        .expect("run mxcc testgen");
    assert!(st.success());

    let st = Command::new(mxcc_bin())
        .arg("compile")
        .arg(&onnx_path)
        .arg("-o")
        .arg(&mxq_path)
        .status()
        .expect("run mxcc compile");
    assert!(st.success());

    // `--engine auto` falls back cleanly to graph-level SimPlan
    let out_auto = Command::new(mxcc_bin())
        .arg("sim")
        .arg(&mxq_path)
        .arg("--json")
        .output()
        .expect("run mxcc sim auto");
    assert!(
        out_auto.status.success(),
        "auto fallback failed: {}",
        String::from_utf8_lossy(&out_auto.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out_auto.stdout).unwrap();
    assert_eq!(parsed["engine"], "sim-plan (host-reference-only)");

    // `--engine vm` MUST fail loudly rather than silently returning zeros
    let out_vm = Command::new(mxcc_bin())
        .arg("sim")
        .arg(&mxq_path)
        .args(["--engine", "vm"])
        .output()
        .expect("run mxcc sim --engine vm");
    assert!(
        !out_vm.status.success(),
        "expected --engine vm to fail loudly on host-reference-only .mxq"
    );
    let stderr = String::from_utf8_lossy(&out_vm.stderr);
    assert!(
        stderr.contains("host-reference-only") || stderr.contains("HostReferenceOnly"),
        "unexpected stderr: {stderr}"
    );

    let _ = std::fs::remove_dir_all(&root);
}
