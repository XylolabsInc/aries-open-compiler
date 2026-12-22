// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Byte identity of every build without W6 planes. The synthetic Llama packs and real-shaped
//! W8/W4/W2 projections must hash exactly as the compiler before per-projection widths and W6
//! planes built them (`f60f173`, the same bytes as `1538462`, `ce5b43b` and `deb5722`), and a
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

/// SHA-256 of each build at `f60f173` (also `1538462`, `ce5b43b` and `deb5722`).
const GOLDEN: &[(&str, &str)] = &[
    (
        "pack/g8a16fm64/w2",
        "31338e86711f882264ae8c84efe67e724245e16e4a916b45c6f1b6d9776706e2",
    ),
    (
        "pack/g8a16fm64/w4",
        "a8b1bfcd303402e5401ae9fbf26f5b0606fa2d6452344972b715c2b085ec11d3",
    ),
    (
        "pack/g8a16fm64/w8",
        "6c57eccfd6f39a9e88716ebf1d6645aecf2fcebf320363ad5847c6cc50113f9e",
    ),
    (
        "pack/g8a16m32/w2",
        "6d9f7548aaaddc129e340257d2d007d4d85501bc43e4af09235bb911ce79c368",
    ),
    (
        "pack/g8a16m32/w4",
        "85a1109c6bc4bb60995f6f30de9a81b4e73f90fa4fd0f3f91a9547b759902490",
    ),
    (
        "pack/g8a16m32/w8",
        "9f737253eec0474f2de10ffbef0c0b50901cb95ec764f723b81e2b6f65a66672",
    ),
    (
        "pack/g8a16/w2",
        "338eecee6f589a28a7c58e95727fe499d690b0fd0bf610d9a7c7cd61ff451ec5",
    ),
    (
        "pack/g8a16/w4",
        "9d145b8bfdce4cbfb1c204cb1ad6d3891eed8881cd0728cabeca9031f11f4000",
    ),
    (
        "pack/g8a16/w8",
        "f70dd779a1e43b112fb0c7179f8530835542064450bd16e299ffae88522cdd99",
    ),
    (
        "pack/g8a8/w2",
        "4c295f06353e2d72b922ab7c88712a2d5efc8a26ffe54d6b5659731725f291fc",
    ),
    (
        "pack/g8a8/w4",
        "9488f6edb3f9bab48aa0865a54a4142e43e20cb3eb9d7b2b0e7011b389fe9c74",
    ),
    (
        "pack/g8a8/w8",
        "b47661b21cb1773afac019c368b4330b4026880b6ce1de7bd17263df9a6afc93",
    ),
    (
        "pack/s4a16/w2",
        "f04d675c0405c5323b7f4f7ccce7e910005f6f1984389d32872ab5cea3a352e7",
    ),
    (
        "pack/s4a16/w4",
        "efdd55abeadf15499292a41dc1e74975aa793a4862f751bce7a244c10ab31de7",
    ),
    (
        "pack/s4a16/w8",
        "2f907033a3e1ece1df7843b8444d36915e1fde6f1c836642740eb36712d0689c",
    ),
    (
        "pack/s4a8/w2",
        "672c323282841d2ec6fefa444a2a9f74a9632157561f5f0d3a8b7117770ad92d",
    ),
    (
        "pack/s4a8/w4",
        "c1753aadc581818bee1d8054e1f07fd7bbf786f1938d5873c8c4cfa9cdc0876e",
    ),
    (
        "pack/s4a8/w8",
        "faed015e7ad9a3abcf063088d639e73ed5f87d06f2734cc1b99fe96261f63997",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w2",
        "9de7a66fa94976f64a71e68db83f46f143ca79f39fd487e2705fb11af4c396d0",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w4",
        "9944623cd50ea70515474b78839271bddc16d506b24218bdbd7d5b96c3d7a97d",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w8",
        "0b28f0f50871647e4bb2e8139818631859a374a6dbb97403e406be68252dc522",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w2",
        "2cee92fdbd57a33bdad411910e00d75099e5d5a98827d3d3a78b7b287f811a75",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w4",
        "3c0a06a0a89beca7f33865258db03cfc20b0a8fb0e7afd44e1748e0eb96cef11",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w8",
        "7579150570c9c0dc98cbdfec45d745b8f64b0f5b75d5e2f16f18c6c23938e48e",
    ),
    (
        "proj/single_a8_k6144_n2048/w2",
        "843004c8563bdf6ab5025e0b9e66e3285be598d5a37230d9a6126fd1a8408ace",
    ),
    (
        "proj/single_a8_k6144_n2048/w4",
        "2a5caa4f154fc7d2939d0d4fddfd06197efbc887cca62bf0260de90d90e1307d",
    ),
    (
        "proj/single_a8_k6144_n2048/w8",
        "6cf53981c991584a6ce5f8729874e097cf654f4f3881085300c6df973667bdcd",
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
