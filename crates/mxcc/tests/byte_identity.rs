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
        "b46ac6ce2f0ef5a7ca5d13354a3111a5471454e1e4b15fd3c95169eb82663419",
    ),
    (
        "pack/g8a16fm64/w4",
        "95f9ed789b859cccb7e40cedcd2e5b4406d1b5407da4f66377f3fa0ddbdd8324",
    ),
    (
        "pack/g8a16fm64/w8",
        "7751d16ad448b9595b4a18b9aa48dc3fbeb6d7a8b31681594fac006fc7721768",
    ),
    (
        "pack/g8a16m32/w2",
        "1d60bd64145ab055f8aa3d857ae5e861bb416c57e8a4efc9287ad48304b87793",
    ),
    (
        "pack/g8a16m32/w4",
        "5b4ba498c4e4ea855bd2180524cd72a400f1b251419613f0efc6bb412904fe89",
    ),
    (
        "pack/g8a16m32/w8",
        "7a7d6e936c682c34c0802e36322d9f8291318a22b11d1cd5d19314583ae38274",
    ),
    (
        "pack/g8a16/w2",
        "5e1580fa6816d8cc649bd036c4bdc17c23a934a6ec6804cc648cf554f7d5f2c9",
    ),
    (
        "pack/g8a16/w4",
        "b2726e39eacc56750b57cc619d2de0172cdfc8883b966da90e64c6bda55d69b6",
    ),
    (
        "pack/g8a16/w8",
        "89baa3dd31595d4fe6d43283007ccc214556ee34c8c7f4b9d250bb37200ddc32",
    ),
    (
        "pack/g8a8/w2",
        "6f7c27ab0a8d5e105e10bc443953d8efae5de7a469189daff0545432c9c7f6cd",
    ),
    (
        "pack/g8a8/w4",
        "c07859f61560f5a66755a20d1b8442d54e77229e55375768b950cf0168e306e5",
    ),
    (
        "pack/g8a8/w8",
        "3538c375b1d4785aa85a1d17811cd1a692286404ef4dabd88c2260bfe3d5dcc4",
    ),
    (
        "pack/s4a16/w2",
        "b328d7a864e5a81fb8ac112a1b5e10c4455c861f5f1fd4fd895f613774f6f7c2",
    ),
    (
        "pack/s4a16/w4",
        "712c2db36f67a7ec2298513ae422489cb75f4464aaadd720546705d339bf7d2e",
    ),
    (
        "pack/s4a16/w8",
        "1ae7a61ac677c9c0efad7e6c6404c465ddd08a3f42b7b472770b476df9a6e59f",
    ),
    (
        "pack/s4a8/w2",
        "110d0da2f2c180434abae909b20e8033f2c14b9090bec8b77078a5a54833ba24",
    ),
    (
        "pack/s4a8/w4",
        "d55551d344546cd817c94b5943abb8a06c5f4f17bd6db08794e679b0555888e4",
    ),
    (
        "pack/s4a8/w8",
        "a7f17d84dafe5a60923ac7cf7f6758ad9f546c63fed36b77eabf62ca72357708",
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
