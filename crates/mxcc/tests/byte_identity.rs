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

/// SHA-256 of each build with the program openings of 2026-12-23.
const GOLDEN: &[(&str, &str)] = &[
    (
        "pack/g8a16fm64/w2",
        "9cc1207efb15f1380541bb54249103719e2bc0874d9dc8c93d8acdc4ea2e49b5",
    ),
    (
        "pack/g8a16fm64/w4",
        "b78272bdf86d8aad7c2380b8206822ef051a95c1193ead8ceb75ffee04fca795",
    ),
    (
        "pack/g8a16fm64/w8",
        "badb8f68a3f8ed0e7f7ab3c7314c5c03b4a62f52d6f65d5353fc4b6d9407fd45",
    ),
    (
        "pack/g8a16m32/w2",
        "2c8d832a94f522e4760d2d1ffdd97734d7145c2862e147da185529f85a0d020b",
    ),
    (
        "pack/g8a16m32/w4",
        "c74d15921b5000ff0e045c81cc0ff15a382d8f6600a5053c08d3da77b64f5226",
    ),
    (
        "pack/g8a16m32/w8",
        "a225460e6f111bc5351c5d7bd33827fccbef809392ced5493fe9d06eb51a0377",
    ),
    (
        "pack/g8a16/w2",
        "1d934a857c097a897826556ef0c7054688f0e99f1993369c6e18106e027226b1",
    ),
    (
        "pack/g8a16/w4",
        "600918c61ebc322c1917f8a76da1a934632879dd7b554e99e9d36078046a8388",
    ),
    (
        "pack/g8a16/w8",
        "d9f86b97219ffb2f79371c0f11d33f33f81a91ce8983eb963e1fb28f16bd8893",
    ),
    (
        "pack/g8a8/w2",
        "0e167e2f94f6959f15d7b019e2a645740115df5738b9783d1342a6cda82637fd",
    ),
    (
        "pack/g8a8/w4",
        "11f662dd8ed066d039e43107af54af80283112be03b06ab541b13e7cd0758bb4",
    ),
    (
        "pack/g8a8/w8",
        "954ddc7382109b3328c2127532748b99839da90ecac9f48ad269456dd3bf78f6",
    ),
    (
        "pack/s4a16/w2",
        "30cfefc45c2fa059dc2832ab8032a3110b19036fbe0269b8a1bac749fc4e4085",
    ),
    (
        "pack/s4a16/w4",
        "0fea131d016a7e37fdaae160593f9a38fd25273c06900ced4799aa8b4bbf64ff",
    ),
    (
        "pack/s4a16/w8",
        "4267051c65051a3e571dabcb4e175a458f31026285011ba72229810cf644206e",
    ),
    (
        "pack/s4a8/w2",
        "1d0a7eacc20f47a1fed4d33ebb6b3b765bf140820c8d02a35c6ff4557b4bce58",
    ),
    (
        "pack/s4a8/w4",
        "9cf6e3bcccea5013fd7c38c54e7d1a3c7ccf84695c178ec36fc19a25c31c58a0",
    ),
    (
        "pack/s4a8/w8",
        "8f6ffb6df064da32458f33535f413291d57659c21a41e928d12622e3fdc9b39c",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w2",
        "780429c668dc60a5b50eb1fe6a9eb09960bc3147cfada3d9e511f8da0baef309",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w4",
        "1bcefa08e2a64d0eae69cb2929e8b57efeb3e08b50fc8c5d5200a9d7ab78c3d4",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w8",
        "5d0e918c418e26600a430686db279841dd8282f7578cb462472ea2bc1ab854c3",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w2",
        "4b799d76b3936ed76c22c520215d1777eba22706ecaee9758143839f5ce6dc5d",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w4",
        "af9aa6b233c4b9f32eb7ad2a311efb5e20d7d4fc528d298542bf0b3e2916dd57",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w8",
        "2809b5e466a93613b111d6b9325a6a599e62f7c3f1d187d76350f026b42093de",
    ),
    (
        "proj/single_a8_k6144_n2048/w2",
        "a45f6c29a374f100e37d0cc8024f6550788eac956387dc29f8ff981056205b47",
    ),
    (
        "proj/single_a8_k6144_n2048/w4",
        "f193eacc0dca69944b847f1933cd4b277e05dcc9b03dba93903f829670fd7e4e",
    ),
    (
        "proj/single_a8_k6144_n2048/w8",
        "ccde97f407d55bf76b2733fd567ac3f72cf17f58ec59c3be244609c998b15b60",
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
