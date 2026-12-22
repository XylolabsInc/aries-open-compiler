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
        "91a0ff7932caa829a1a219d009c70d79cb7d936c92653dd5c0b9b55dfb30761f",
    ),
    (
        "pack/g8a16fm64/w4",
        "cec0a8dd33eb9847bbd9a5554b5b07ffc1b8ee54b1940f51cd4a27b1ca796a36",
    ),
    (
        "pack/g8a16fm64/w8",
        "c1839977223fb973268e21822d5a9b53e4cbb9117f1d2d374e3a9f54611201e4",
    ),
    (
        "pack/g8a16m32/w2",
        "3daf5e19dc51d6c53357e9f80a16e87cc206334895ef2082a7912e5e27d15bf5",
    ),
    (
        "pack/g8a16m32/w4",
        "84051bca670c0ee7d021ce0ee16efdfa10b55d1805f302900e108c71358bf96f",
    ),
    (
        "pack/g8a16m32/w8",
        "8db622c2388e0cba9810488c34d49bdb1b3fb5b7b4c627e7d82f635b28b3c941",
    ),
    (
        "pack/g8a16/w2",
        "5499ef355cc79b05f31a490cadac41ec150c4e78d6bec10093f926900e4e67ad",
    ),
    (
        "pack/g8a16/w4",
        "0cc715779c20731a767e5aad49f2286d5f34d85734b1c153ca02ff5fb1f5ac84",
    ),
    (
        "pack/g8a16/w8",
        "06258a176ef48132258efa511dd289e7e15b106dec8dfb03b2e6b0ca0f00580c",
    ),
    (
        "pack/g8a8/w2",
        "c63e747d5126a0565645f446b157792e6c385fa2c06162a02f40d04def394cb4",
    ),
    (
        "pack/g8a8/w4",
        "748c724d5721546650598c2bb06a591ddf8b13a1bb28c92a7abf5e37c102e05e",
    ),
    (
        "pack/g8a8/w8",
        "7f0fce69123dff6fe770fb64e5ec05b618a9099ddce97335f3335c98de6a69ac",
    ),
    (
        "pack/s4a16/w2",
        "f81adc85917455d5bbf0f18f94dab78f105fd0c641b91cc790322cab84188ae5",
    ),
    (
        "pack/s4a16/w4",
        "cbf30b5fd3f47fb1e43e6c19a695865b19a990fef409bd827b2ce93e52ea087a",
    ),
    (
        "pack/s4a16/w8",
        "d4dd0a6b633a25371edc47e2d59a6afd40f7f36c6a8d50795234b629c03beee0",
    ),
    (
        "pack/s4a8/w2",
        "7d3cac9592f1a258d4a2f95585b0f6ca458c77fe37aa762e59a34be34670da09",
    ),
    (
        "pack/s4a8/w4",
        "e04113d0148c650eb8c168897f7145e183ae18c310e537688e60a4b864cd9ecc",
    ),
    (
        "pack/s4a8/w8",
        "e7623461b31f8c095fe146cf78de626a7df92bb2955ce69ed9020b78aae0a016",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w2",
        "ba95e35488eb9b38c2ea8d9fc046edd76873e5aebaf84993bad183f1e8317271",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w4",
        "849fa326b384b87fabfb6730d90ae30c3f04b2c32564f01555e2e9334fdc771b",
    ),
    (
        "proj/g8_a16o16_k2048_n3072_m64/w8",
        "107ff3dd462edbf443a432fcc2347269809c3374cb986a5820612eb819ea609e",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w2",
        "7be01525eb065ef339e57e0ccacb65a62ab26c625c31dea515b45015922225e8",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w4",
        "cb43963ad39856fc7d6c503a84b059a9fec58391fd3949922729eb979a80270d",
    ),
    (
        "proj/single_a16o16_k2048_n128_m128/w8",
        "b09017aba5d84e9704012ef483d368f3df1620dc17ee145c63c04c232b38cb0d",
    ),
    (
        "proj/single_a8_k6144_n2048/w2",
        "84801bdbaf53bd3e76dee1ee75bef3c0c030a1e8266393eb967f7656db119d52",
    ),
    (
        "proj/single_a8_k6144_n2048/w4",
        "6e5a362de241530b22215a273df78278012dd139f5af6895f9ea4771e6b9d8bc",
    ),
    (
        "proj/single_a8_k6144_n2048/w8",
        "ae41e07bf4902c99864e1fb7d66cbdee2a1e42036388f0edebf8717db582cd82",
    ),
];

// The same f60f173 builds on Apple silicon. Calibration uses expf and powf,
// whose rounding depends on the platform. Projection-only hashes are shared.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const APPLE_PACKS: &[(&str, &str)] = &[
    (
        "pack/g8a16/w2",
        "53862f2cd4e94dac6461828a023b8f2240aef9c132ec3d3f24da37b49895f59d",
    ),
    (
        "pack/g8a16/w4",
        "e5ea12ef20ec5dd1ae05b2594b3450363d7b3dd1a10a657a9fa3538f0269608b",
    ),
    (
        "pack/g8a16/w8",
        "7e239fccb60330fad36a90c16966d306914923fca863a0016bc023d7af8bc787",
    ),
    (
        "pack/g8a16fm64/w2",
        "165ef0ca0084fd95c0bd8cdc25b8c74227e36c8c34d7bc8145205e8b3f521a3b",
    ),
    (
        "pack/g8a16fm64/w4",
        "4feb27708a4c6c7fb76468fa162ef347bf51f05fb54fb89e0f585ef87aad9685",
    ),
    (
        "pack/g8a16fm64/w8",
        "2654856d0d9310244e5587ae3da5bc272657957bdf95931b651383556784c53a",
    ),
    (
        "pack/g8a16m32/w2",
        "131e7b96dfa4293e84435a4cb029c2e1dd8828b57f9c17c93b1ed6be28f37ccb",
    ),
    (
        "pack/g8a16m32/w4",
        "3a1c46df9ac64e00fb71f9e1e3076143d54c86c21dc5b6329c52fe12d1fbe9bf",
    ),
    (
        "pack/g8a16m32/w8",
        "d5572ffa781c6462e9b8a1ddcbb9215aa6b687c546ce216725030e306519aedd",
    ),
    (
        "pack/g8a8/w2",
        "086c57f540ffdc32dc7d786d099140dcbc59162af8c162b4d610a809b15d9804",
    ),
    (
        "pack/g8a8/w4",
        "cf183f210ec3e5ee27d3fab458224475383857331badc17cec74400dc08de833",
    ),
    (
        "pack/g8a8/w8",
        "9ccb0be0376926f234519615e210b7c7d9fccef747671f746d86279c037707c3",
    ),
    (
        "pack/s4a16/w2",
        "ab82b41ed4abe1dd14a2bbb9fef0b2e727bacc601fa6c7e287c0bb7d520ea4c3",
    ),
    (
        "pack/s4a16/w4",
        "c0380079f813394f25fe85dce3370bb2579555a0185c35b6aa3ba85a8284dce0",
    ),
    (
        "pack/s4a16/w8",
        "a33c094ff996ef9812ff31e066d9cb1bcdbcd6a60b56e2b3833b426353927e61",
    ),
    (
        "pack/s4a8/w2",
        "e13fbb88f8bb99f31a3a4f7ff74e3b9f1540f57535b48ae24e331d732ea32eb7",
    ),
    (
        "pack/s4a8/w4",
        "2d64231de28de26b5bdeb739dbd586946529f603e4c84b5a1cbfd1bebbdaa604",
    ),
    (
        "pack/s4a8/w8",
        "010b93ab9d9265c6da77e466764b671ccc9ec49b67852406fe4616d5c8fdff16",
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
    let golden = GOLDEN;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let golden = if name.starts_with("pack/") {
        APPLE_PACKS
    } else {
        golden
    };
    let want = golden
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
