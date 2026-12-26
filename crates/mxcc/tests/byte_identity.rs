// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Byte identity of every build without W6 planes. The synthetic Llama packs and real-shaped
//! W8/W4/W2 projections must keep their hashes, and a
//! `--bits-map` that restates the default widths must change nothing but the
//! `xylo_quant.bits_map` record of that map. Regenerate the table with
//! `MXCC_BYTE_IDENTITY_PRINT=1` on the reference commit (the `--bits-map` cases are skipped there).

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use mxcc_ext::{MxqPackReader, hex_encode, sha256_bytes};
use mxcc_target::{
    AriesGemmIsaKnobs, AriesGemmSpec, BatchedGemmKnobs, CoreMode, compile_aries_gemm,
    compile_aries_gemm_batched, compile_aries_gemm_variants,
};

/// SHA-256 of each build with the matrix registers of 2026-12-24.
const GOLDEN: &[(&str, &str)] = &[
    (
        "pack/g8a16fm64/w2",
        "f52ddee8fde7b55fb4c668665e58483163a78e3a962ea75b3a31a5b83dcf8ef9",
    ),
    (
        "pack/g8a16fm64/w4",
        "3ef2dee7bb6ad3ae021cafebebb820197c6336a655897f13f624677a65d2bb2c",
    ),
    (
        "pack/g8a16fm64/w8",
        "b9f42683d8f52321be3ec81c8dbc5c82976f2aee25fb3b4eafb71096cdddfb55",
    ),
    (
        "pack/g8a16m32/w2",
        "3e99d90d01e1193ac7364cc5b5febc4da0b69b4cdc31f4edf26d59404794f62f",
    ),
    (
        "pack/g8a16m32/w4",
        "6e174a8a73a79380e2038f777a36e9e0f77f1f43685e26be4bf675d73f689838",
    ),
    (
        "pack/g8a16m32/w8",
        "fa8b371c171a2e8d3f7ed8b8e90cc06cc64e99b6dbe032e86d1ac7f4bcb1c6ba",
    ),
    (
        "pack/g8a16/w2",
        "6b5352d130740ca188a33e586cecba8db8a77560ac6406ce7bd4e9001c4f3f17",
    ),
    (
        "pack/g8a16/w4",
        "a84423c946b9a049044aa13a2b91cad00ce08afd7046aab10be08e53820c27c9",
    ),
    (
        "pack/g8a16/w8",
        "d14da69a8f6088ee79ce95198c3ddeb5f21d8d00feee533faadb3810671a8573",
    ),
    (
        "pack/g8a8/w2",
        "aa9bdb33bf531cb6a905ce800ee3b231a65777e656f64efb1a0a147a7e282e0d",
    ),
    (
        "pack/g8a8/w4",
        "0923271e2467a12b551d5ba0a11b18f1bac0203e28926473962362e018ab0657",
    ),
    (
        "pack/g8a8/w8",
        "00f667a5780c1ce0efee1496ccc3ab6077eda753f7aa3f81c2509c14166f0eed",
    ),
    (
        "pack/s4a16/w2",
        "73c8e5a0ca5110c18d8ba8e63238c98c0cdd6d9e372f7a6e6d31fd99f90cde43",
    ),
    (
        "pack/s4a16/w4",
        "8fda1e1aba09f6042968bb80bf16873404092ad01333a1a288b77924de898d31",
    ),
    (
        "pack/s4a16/w8",
        "783af7384c14ba155acb36037365819e8405b13fa6d58a91269ee0a072b99417",
    ),
    (
        "pack/s4a8/w2",
        "1af2264012920e4d24340d597a642fe22e284d21e832afa7b249d055535f4bff",
    ),
    (
        "pack/s4a8/w4",
        "a39f811e8bcba8703658a0d514d923be912efd3746fe1004e43c98beeddc67b0",
    ),
    (
        "pack/s4a8/w8",
        "c6f664928d8b5367456a3ae1014d0e1686ea74dd123ce24cb5c347946d012ccd",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w2",
        "cc5a8ba3754975d74e2e7ba686f0e0a3e08d0a911c2225bd61aacaacc4172099",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w4",
        "4bcdbcffd67fe1feabdeeedd8bb5d225e9bd05b72af33460b99fdc5d88a34dd9",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w8",
        "26efb588b9143c899683f6077713eb80e54f54fdbd6b318afa587fdf82e2a41d",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w2",
        "20808c7c57f48dcfe7fa1e8c7206e214c61bc37ac79ea3f5b7edc5a33613e788",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w4",
        "5e0904e541b5ecc8ddd39a080ffdb6a3728e3b89432f65046fdf96ee68490001",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w8",
        "e19f16bc4f2d350b4c5101f83dfb114698a70aa2aa8710504b8ef4dce458f45e",
    ),
    (
        "proj/single_a8_k6144_n2048/w2",
        "49fc96c6d1268e8d3a111a0f18faf4386f7b851873afa3d830a1cd520c0e6705",
    ),
    (
        "proj/single_a8_k6144_n2048/w4",
        "e096ebfac88ad05d43ef2eca146609d6a24ec56ec057f705b5a77f9adf8e112d",
    ),
    (
        "proj/single_a8_k6144_n2048/w8",
        "73bb80e71fea5e86476d8679570cac8751f97a157111526169a80aa2560a945c",
    ),
];

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn printing() -> bool {
    std::env::var_os("MXCC_BYTE_IDENTITY_PRINT").is_some()
}

fn check(name: &str, bytes: &[u8]) {
    let hash = hex_encode(&sha256_bytes(bytes));
    if printing() {
        println!("    (\"{name}\", \"{hash}\"),");
        return;
    }
    let want = GOLDEN
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no golden hash for {name}"))
        .1;
    assert_eq!(hash, want, "{name} changed bytes");
}

/// Synthetic Llama configurations whose subgraphs all pass rule 5 on the reference commit.
const PACK_CONFIGS: &[(&str, &[&str])] = &[
    (
        "s4a16",
        &[
            "--core-mode",
            "single",
            "--oc-shards",
            "4",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
        ],
    ),
    ("s4a8", &["--core-mode", "single", "--oc-shards", "4"]),
    (
        "g8a16",
        &[
            "--core-mode",
            "global8",
            "--mxq-version",
            "8",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
        ],
    ),
    (
        "g8a16m32",
        &[
            "--core-mode",
            "global8",
            "--mxq-version",
            "8",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
            "--prefill-batch",
            "32",
        ],
    ),
    (
        "g8a16fm64",
        &[
            "--core-mode",
            "global8",
            "--fuse-qkv-mlp",
            "--mxq-version",
            "8",
            "--act-bits",
            "16",
            "--out-bits",
            "16",
            "--prefill-batch",
            "64",
            "--hadamard",
        ],
    ),
    ("g8a8", &["--core-mode", "global8", "--mxq-version", "8"]),
];

fn compile_pack(bits: u8, args: &[&str], bits_map: Option<&str>) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!(
        "mxcc_byte_identity_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("pack.mxqpack");
    let b = bits.to_string();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mxcc"));
    // The synthetic shapes have no card precedent in these modes and widths.
    cmd.env("MXCC_ALLOW_NEW_RULE5B", "1");
    cmd.args([
        "compile-llm",
        "--synthetic-llama",
        "--bits",
        &b,
        "--lm-head-bits",
        &b,
    ])
    .args(args)
    .arg("-o")
    .arg(&out);
    if let Some(json) = bits_map {
        let map = dir.join("bits.json");
        std::fs::write(&map, json).unwrap();
        cmd.arg("--bits-map").arg(&map);
    }
    let res = cmd.output().expect("run mxcc compile-llm");
    assert!(
        res.status.success(),
        "compile-llm {args:?} bits={bits} failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

/// A bits map giving every projection role the width the global options already give it.
fn restating_bits_map(bits: u8) -> String {
    let rules: Vec<String> = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
    ]
    .iter()
    .map(|role| format!(r#"{{"layers": "*", "role": "{role}", "bits": {bits}}}"#))
    .collect();
    format!(r#"{{"rules": [{}]}}"#, rules.join(", "))
}

/// The pack built with the restating `map` differs from `plain` only by the
/// `xylo_quant.bits_map` record of `map`: every entry keeps its bytes and the rest of the
/// manifest is equal.
fn assert_only_bits_map_added(name: &str, plain: &[u8], with_map: &[u8], map: &str, bits: u8) {
    let a = MxqPackReader::parse(plain).unwrap();
    let b = MxqPackReader::parse(with_map).unwrap();
    let names = |r: &MxqPackReader<'_>| -> Vec<String> {
        r.manifest.entries.iter().map(|e| e.name.clone()).collect()
    };
    assert_eq!(names(&a), names(&b), "{name}: entries");
    for e in &a.manifest.entries {
        assert_eq!(
            a.read_entry(&e.name).unwrap(),
            b.read_entry(&e.name).unwrap(),
            "{name}: entry {} changed bytes",
            e.name
        );
    }
    let mut ext = b.manifest.xylo_ext.clone();
    let meta = ext
        .xylo_quant
        .as_mut()
        .and_then(|q| q.bits_map.take())
        .unwrap_or_else(|| panic!("{name}: no xylo_quant.bits_map"));
    assert_eq!(
        meta.sha256,
        hex_encode(&sha256_bytes(map.as_bytes())),
        "{name}"
    );
    assert_eq!(meta.rules.len(), 8, "{name}");
    assert!(
        meta.rules.iter().all(|r| r.layers == "*" && r.bits == bits),
        "{name}: {:?}",
        meta.rules
    );
    assert_eq!(ext, a.manifest.xylo_ext, "{name}: xylo_ext");
    assert_eq!(
        a.manifest.required_features, b.manifest.required_features,
        "{name}: required_features"
    );
}

#[test]
fn synthetic_llama_packs_keep_their_bytes() {
    for &(tag, args) in PACK_CONFIGS {
        for bits in [8u8, 4, 2] {
            let name = format!("pack/{tag}/w{bits}");
            let plain = compile_pack(bits, args, None);
            check(&name, &plain);
            if !printing() {
                let map = restating_bits_map(bits);
                let with_map = compile_pack(bits, args, Some(&map));
                assert_only_bits_map_added(&name, &plain, &with_map, &map, bits);
            }
        }
    }
}

fn weights(n: usize, k: usize, bits: u8) -> Vec<i8> {
    let (lo, span) = match bits {
        2 => (-2i32, 4i32),
        4 => (-8, 16),
        _ => (-127, 255),
    };
    (0..n * k)
        .map(|i| (lo + ((i * 31 + i / 7 + 3) % span as usize) as i32) as i8)
        .collect()
}

#[test]
fn real_shaped_projections_keep_their_bytes() {
    for bits in [8u8, 4, 2] {
        // Qwen3-1.7B qkv_proj shape, Global8 A16/O16 with an M=64 prefill variant.
        let (k, n) = (2048usize, 3072usize);
        let w = weights(n, k, bits);
        let ws: Vec<f32> = (0..n).map(|o| 0.01 + 0.0001 * (o % 13) as f32).collect();
        let os: Vec<f32> = (0..n).map(|o| 0.02 + 0.0002 * (o % 11) as f32).collect();
        let spec = AriesGemmSpec {
            name: "qkv",
            m: 1,
            k,
            n,
            bits,
            w_q: &w,
            w_scales: &ws,
            bias: None,
            in_scale: 1.0 / 32_639.0,
            out_scale: os[0],
            out_scales: Some(&os),
            mxq_version: 8,
            core_mode: CoreMode::Global8,
            knobs: AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        };
        let mxq = compile_aries_gemm_variants(&spec, &[64], BatchedGemmKnobs::default()).unwrap();
        check(
            &format!("proj/g8_a16o16_k2048_n3072_m64/w{bits}"),
            &mxq.to_bytes(),
        );

        // Qwen3-1.7B down_proj shape, Single A8/O8 decode.
        let (k, n) = (6144usize, 2048usize);
        let w = weights(n, k, bits);
        let ws = vec![0.01f32; n];
        let spec = AriesGemmSpec {
            name: "down",
            m: 1,
            k,
            n,
            bits,
            w_q: &w,
            w_scales: &ws,
            bias: None,
            in_scale: 1.0 / 127.0,
            out_scale: 0.05,
            out_scales: None,
            mxq_version: 7,
            core_mode: CoreMode::Single,
            knobs: AriesGemmIsaKnobs::default(),
        };
        check(
            &format!("proj/single_a8_k6144_n2048/w{bits}"),
            &compile_aries_gemm(&spec).unwrap().to_bytes(),
        );

        // Standalone batched M=128 A16/O16 (single-parity sub-passes).
        let (k, n) = (2048usize, 128usize);
        let w = weights(n, k, bits);
        let ws = vec![0.01f32; n];
        let os = vec![0.03f32; n];
        let spec = AriesGemmSpec {
            name: "batched",
            m: 128,
            k,
            n,
            bits,
            w_q: &w,
            w_scales: &ws,
            bias: None,
            in_scale: 1.0 / 32_639.0,
            out_scale: 0.03,
            out_scales: Some(&os),
            mxq_version: 8,
            core_mode: CoreMode::Single,
            knobs: AriesGemmIsaKnobs::default().with_act_bits(16, 16),
        };
        check(
            &format!("proj/single_a16o16_k2048_n128_m128/w{bits}"),
            &compile_aries_gemm_batched(&spec, &BatchedGemmKnobs::default())
                .unwrap()
                .to_bytes(),
        );
    }
}
