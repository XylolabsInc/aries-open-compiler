// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end CLI tests for `mxcc sim`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use mxcc_calib::{generate_synthetic_calib, write_npy_f32};
use mxcc_container::MxqFile;
use mxcc_quant::{decode_a16_s8s8_vec, encode_a16_s8s8_vec};
use mxcc_sim::{AriesVm, LoadedTensor, VmConfig, parse_npy_bytes, write_npy_i8, write_npy_i16};
use mxcc_target::{AriesGemmIsaKnobs, AriesGemmSpec, CoreMode, compile_aries_gemm};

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

const GEMM_DIM: usize = 256;
const GEMM_SHAPE: [usize; 3] = [1, 1, GEMM_DIM];

fn compile_width_gemm(in_bits: u8, out_bits: u8) -> MxqFile {
    let mut weights = vec![0; GEMM_DIM * GEMM_DIM];
    for (i, row) in weights.as_chunks_mut::<GEMM_DIM>().0.iter_mut().enumerate() {
        row[i] = 1;
    }
    let in_scale = if in_bits == 16 {
        1.0 / 2048.0
    } else {
        1.0 / 64.0
    };
    let out_scale = if out_bits == 16 {
        1.0 / 2048.0
    } else {
        1.0 / 64.0
    };
    let out_scales: Vec<f32> = (0..GEMM_DIM)
        .map(|channel| out_scale * (1 + channel % 2) as f32)
        .collect();
    compile_aries_gemm(&AriesGemmSpec {
        name: "cli_sim_widths",
        m: 1,
        k: GEMM_DIM,
        n: GEMM_DIM,
        bits: 8,
        w_q: &weights,
        w_scales: &[1.0; GEMM_DIM],
        bias: None,
        in_scale,
        out_scale,
        out_scales: Some(&out_scales),
        mxq_version: 7,
        core_mode: CoreMode::Single,
        knobs: AriesGemmIsaKnobs::default().with_act_bits(in_bits, out_bits),
    })
    .unwrap()
}

fn vm_output_bytes(mxq: &MxqFile, raw: &[i8]) -> Vec<u8> {
    let mut vm = AriesVm::new(VmConfig::default()).unwrap();
    let result = vm.run_mxq_i8(mxq, &[raw]).unwrap();
    result.outputs[0].data_i8.iter().map(|&v| v as u8).collect()
}

fn read_gemm_output_npy(path: &Path, dtype: &str, payload_len: usize) -> LoadedTensor {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    let data_start = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let header = std::str::from_utf8(&bytes[10..data_start]).unwrap();
    assert!(header.contains(&format!("'descr': '{dtype}'")), "{header}");
    assert_eq!(bytes.len() - data_start, payload_len);
    let tensor = parse_npy_bytes(&bytes).unwrap();
    assert_eq!(tensor.shape(), GEMM_SHAPE);
    tensor
}

#[test]
fn cli_sim_synthetic_input_and_output_files_for_all_widths() {
    let root = unique_temp_dir("widths");
    let synthetic = generate_synthetic_calib(&GEMM_SHAPE, 1, 101).pop().unwrap();
    for (in_bits, out_bits) in [(8, 8), (8, 16), (16, 8), (16, 16)] {
        let label = format!("a{in_bits}o{out_bits}");
        let mxq = compile_width_gemm(in_bits, out_bits);
        let mxq_path = root.join(format!("{label}.mxq"));
        std::fs::write(&mxq_path, mxq.to_bytes()).unwrap();
        let out_dir = root.join(&label);
        let result = Command::new(mxcc_bin())
            .arg("sim")
            .arg(&mxq_path)
            .arg("--outputs")
            .arg(&out_dir)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{label}: {}",
            String::from_utf8_lossy(&result.stderr)
        );

        let bundle = &mxq.bundles[0];
        let in_scale = bundle.inputs[0].scales[0];
        let input: Vec<i8> = if in_bits == 16 {
            let quantized: Vec<i32> = synthetic
                .data
                .iter()
                .map(|&v| (v / in_scale).round() as i32)
                .collect();
            encode_a16_s8s8_vec(&quantized)
                .into_iter()
                .map(|v| v as i8)
                .collect()
        } else {
            synthetic
                .data
                .iter()
                .map(|&v| (v / in_scale).round().clamp(-128.0, 127.0) as i8)
                .collect()
        };
        let raw = std::fs::read(out_dir.join("output.bin")).unwrap();
        assert_eq!(raw, vm_output_bytes(&mxq, &input), "{label}");

        let i8_path = out_dir.join("output.i8.npy");
        let i16_path = out_dir.join("output.i16.npy");
        let values: Vec<i16> = if out_bits == 16 {
            assert!(!i8_path.exists(), "{label}");
            assert_eq!(raw.len(), 2 * GEMM_DIM);
            let LoadedTensor::I16 { data, .. } =
                read_gemm_output_npy(&i16_path, "<i2", 2 * GEMM_DIM)
            else {
                panic!("{label}: expected INT16 output");
            };
            let decoded: Vec<_> = decode_a16_s8s8_vec(&raw, GEMM_DIM)
                .into_iter()
                .map(|v| v as i16)
                .collect();
            assert_eq!(data, decoded, "{label}");
            data
        } else {
            assert!(!i16_path.exists(), "{label}");
            let LoadedTensor::I8 { data, .. } = read_gemm_output_npy(&i8_path, "|i1", GEMM_DIM)
            else {
                panic!("{label}: expected INT8 output");
            };
            assert!(data.iter().map(|&v| v as u8).eq(raw), "{label}");
            data.into_iter().map(i16::from).collect()
        };

        let LoadedTensor::F32 { data, .. } =
            read_gemm_output_npy(&out_dir.join("output.npy"), "<f4", 4 * GEMM_DIM)
        else {
            panic!("{label}: expected FP32 output");
        };
        let expected: Vec<_> = values
            .iter()
            .zip(&bundle.outputs[0].scales)
            .map(|(&value, &scale)| f32::from(value) * scale)
            .collect();
        assert_eq!(data, expected, "{label}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_sim_a16o16_inputs_match_vm_for_float_int16_and_prepacked_bytes() {
    let root = unique_temp_dir("a16o16_inputs");
    let mxq = compile_width_gemm(16, 16);
    let mxq_path = root.join("a16o16.mxq");
    std::fs::write(&mxq_path, mxq.to_bytes()).unwrap();

    let mut integers: Vec<i16> = (0..GEMM_DIM)
        .map(|i| (i as i32 * 997 - 129) as i16)
        .collect();
    integers[..4].copy_from_slice(&[i16::MIN, i16::MAX, 128, -129]);
    let scale = mxq.bundles[0].inputs[0].scales[0];
    let floats: Vec<f32> = integers.iter().map(|&v| f32::from(v) * scale).collect();
    let vals: Vec<i32> = integers.iter().copied().map(i32::from).collect();
    let packed = encode_a16_s8s8_vec(&vals);
    assert_eq!(packed.len(), 512);
    let input: Vec<i8> = packed.iter().map(|&v| v as i8).collect();
    let expected = vm_output_bytes(&mxq, &input);
    assert!(expected.iter().any(|&v| v != 0));

    write_npy_f32(root.join("float.npy"), &GEMM_SHAPE, &floats).unwrap();
    write_npy_i16(root.join("int16.npy"), &GEMM_SHAPE, &integers).unwrap();
    let int16_bytes: Vec<u8> = integers.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(root.join("int16.i16"), int16_bytes).unwrap();
    std::fs::write(root.join("packed.bin"), packed).unwrap();

    for (file, option) in [
        ("float.npy", "--input"),
        ("int16.npy", "--inputs"),
        ("int16.i16", "--inputs"),
        ("packed.bin", "--inputs"),
    ] {
        let raw_path = root.join(format!("{file}.out"));
        let runtime_path = root.join("runtime_input.f32");
        let mut cmd = Command::new(mxcc_bin());
        cmd.arg("sim")
            .arg(&mxq_path)
            .arg(option)
            .arg(root.join(file))
            .arg("--raw-output")
            .arg(&raw_path);
        if file == "packed.bin" {
            cmd.args(["--raw-i8", "--runtime-input"]).arg(&runtime_path);
        }
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{file}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(std::fs::read(raw_path).unwrap(), expected, "{file}");
        if file == "packed.bin" {
            let expected_input: Vec<u8> = vals
                .iter()
                .flat_map(|&v| (v.clamp(-32_768, 32_639) as f32 * scale).to_le_bytes())
                .collect();
            assert_eq!(std::fs::read(runtime_path).unwrap(), expected_input);
        }
    }

    let short = root.join("short.i8");
    std::fs::write(&short, [1; GEMM_DIM]).unwrap();
    let result = Command::new(mxcc_bin())
        .arg("sim")
        .arg(&mxq_path)
        .args(["--raw-i8", "--inputs"])
        .arg(short)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("expected 512 PL_HL_S8S8 bytes"));
    let _ = std::fs::remove_dir_all(&root);
}
