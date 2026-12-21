// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! The six `SFU fl=0xF3` tables the NPU offload chains
//! need (SiLU, GELU-tanh, exp, rsqrt, reciprocal, square), each as a
//! data-only twin of the P2-14 carrier that ran clean in W1 and W5b2.
//! Only the FF48 record changes: line 1 (the carrier's X high offset of
//! -128 becomes 0), line 7 (Mx = 1) and lines 11-16 (the table).
//! Expected outputs come from AriesVm, which the table model must match
//! exactly; the PyTorch FP32 comparison is in the tests.

use super::*;
use mxcc_ext::{hex_encode, sha256_bytes};
use mxcc_isa::{decode_stream, encode_stream};
use mxcc_sim::{AriesVm, VmConfig};
use mxcc_target::offload::{
    BINARY_RECORD_LINES, BinaryLane, F3_RECORD_LINES, F3Function, F3Table, SFU_E0, SFU_E8,
    a16_codes, a16_planes, binary_lane_ref, binary_record, f3_identity_table, f3_output, f3_record,
};

/// SHA-256 of `p2_14_sfu_lut_flf3.mxq` in the W1 and W5b2 stages
/// (`probes/p2/` and `probes/w5b2/w5b_14_base.mxq`), both clean on silicon.
const P2_14_SILICON_SHA256: &str =
    "8068e7681a27b3ea2e2d51c0258fe5d03be67155402a8cf10685d156164ed931";
/// Input vectors per table: 16 x 64 lanes spread over the table's domain.
const VECTORS: usize = 16;

fn carrier() -> Result<Phase2Probe> {
    let bases = generate_phase2_wave1_probes();
    let p = w1(&bases, "14")?.clone();
    ensure!(
        hex_encode(&sha256_bytes(&p.probe.mxq.to_bytes())) == P2_14_SILICON_SHA256,
        "in-tree P2-14 differs from the silicon-run carrier"
    );
    Ok(p)
}

/// Replace the FF48 record and prove nothing else changed.
fn twin(base: &Phase2Probe, table: &F3Table) -> Result<Vec<u8>> {
    twin_record(base, &table.record())
}

fn twin_record(base: &Phase2Probe, record: &[u8]) -> Result<Vec<u8>> {
    let mut mxq = base.probe.mxq.clone();
    let lut = mxq.bundles[0]
        .blobs
        .iter_mut()
        .find(|b| b.kind == BlobKind::Lut)
        .context("missing P2-14 FF48")?;
    ensure!(
        lut.data.len() == F3_RECORD_LINES * 64,
        "changed FF48 length"
    );
    lut.data.copy_from_slice(record);
    lut.recompute_checksum();
    let bytes = mxq.to_bytes();

    let parsed = MxqFile::parse(&bytes)?;
    let (a, b) = (&base.probe.mxq.bundles[0], &parsed.bundles[0]);
    ensure!(a.tail == b.tail && a.blobs.len() == b.blobs.len());
    for (old, new) in a.blobs.iter().zip(&b.blobs) {
        ensure!(old.kind == new.kind && old.data.len() == new.data.len());
        if old.kind != BlobKind::Lut {
            ensure!(old == new, "{} changed", old.kind.label());
        }
    }
    let mut allowed = base.probe.mxq.clone();
    for blob in &mut allowed.bundles[0].blobs {
        if blob.kind == BlobKind::Lut {
            blob.data.copy_from_slice(record);
            blob.recompute_checksum();
        }
    }
    ensure!(
        allowed.to_bytes() == bytes,
        "deviation from P2-14 outside FF48"
    );
    Ok(bytes)
}

/// Input codes over the table's domain, `lo + k * (hi - lo) / 1023`.
pub(crate) fn domain_codes(f: F3Function) -> Vec<i32> {
    let (in_scale, _) = f.scales();
    let (dlo, dhi) = f.domain();
    let lo = ((dlo / in_scale).ceil() as i32).max(mxcc_quant::ARIES_A16_MIN);
    let hi = ((dhi / in_scale).floor() as i32).min(mxcc_quant::ARIES_A16_MAX);
    let n = (VECTORS * 64) as i64;
    (0..n)
        .map(|k| lo + (k * i64::from(hi - lo) / (n - 1)) as i32)
        .collect()
}

fn vectors(codes: &[i32]) -> Vec<[i32; 64]> {
    codes
        .chunks(64)
        .map(|c| {
            let mut v = [0; 64];
            v[..c.len()].copy_from_slice(c);
            v
        })
        .collect()
}

pub(crate) fn run_vm(mxq: &MxqFile, input: &[u8]) -> Result<Vec<u8>> {
    let mut vm = AriesVm::new(VmConfig::default())?;
    let mut prog = vm.load_mxq(mxq)?;
    let input: Vec<i8> = input.iter().map(|&b| b as i8).collect();
    let cold = vm.execute_loaded(&mut prog, &[&input])?;
    let warm = vm.execute_loaded(&mut prog, &[&input])?;
    ensure!(
        cold.outputs[0].data_i8 == warm.outputs[0].data_i8,
        "F3 output changed between cold and warm calls"
    );
    Ok(cold.outputs[0].data_i8.iter().map(|&v| v as u8).collect())
}

/// The F3 suite for `functions`, in [`F3Function::ALL`] order; an empty or
/// duplicated selection is refused.
pub(super) fn build(functions: &[F3Function]) -> Result<Suite> {
    ensure!(!functions.is_empty(), "no F3 table selected");
    for (i, f) in functions.iter().enumerate() {
        ensure!(!functions[..i].contains(f), "{} selected twice", f.name());
    }
    let base = carrier()?;
    let bases = generate_phase2_wave1_probes();
    let mut s = Suite::new("Offf3");
    // The unchanged carrier first, byte-identical to W1 and W5b2.
    s.program(&bases, "14", Edit::Base)?;
    let mut expected = Vec::new();
    for f in F3Function::ALL
        .into_iter()
        .filter(|f| functions.contains(f))
    {
        let table = F3Table::fit(f);
        let bytes = twin(&base, &table)?;
        let mxq = MxqFile::parse(&bytes)?;
        let (in_scale, out_scale) = f.scales();
        let lut = |m: &MxqFile| -> Result<Vec<u8>> {
            Ok(m.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Lut)
                .context("missing FF48")?
                .data
                .clone())
        };
        let (old, new) = (lut(&base.probe.mxq)?, lut(&mxq)?);
        let lines: Vec<usize> = (0..F3_RECORD_LINES)
            .filter(|&l| old[l * 64..(l + 1) * 64] != new[l * 64..(l + 1) * 64])
            .collect();
        let change = json!({
            "blob": "lut",
            "lines": lines,
            "function": f.name(),
            "in_scale": in_scale,
            "out_scale": out_scale,
            "domain": f.domain(),
            "max_fit_error_codes": table.max_fit_error_codes,
        });
        let p = s.register(&base, format!("offf3_14_{}", f.name()), change, bytes)?;
        for (k, v) in vectors(&domain_codes(f)).iter().enumerate() {
            let input = a16_planes(v);
            let out = run_vm(&mxq, &input)?;
            let model: [i32; 64] = std::array::from_fn(|j| f3_output(&table.table, v[j]));
            ensure!(
                a16_codes(&out) == model,
                "{}: AriesVm differs from the table model",
                f.name()
            );
            let name = format!("{}_v{k:02}", f.name());
            if k == 0 {
                s.sample(&p, "canary", &name, &input);
            }
            s.sample(&p, "f3", &name, &input);
            expected.push((
                s.measurements.len() - 1,
                format!("{name}.expected.bin"),
                out,
            ));
        }
    }
    for (index, file, out) in expected {
        s.measurements[index].expected = Some(file.clone());
        ensure!(s.files.insert(file, out).is_none());
    }
    Ok(s)
}

/// SHA-256 of `p2_16c_sfu_llm_fl68.mxq` in the W1 and W5b2 stages, clean on
/// silicon. It loads 128 B into ACT2A (X, two planes), runs one SFU op with
/// Y = destination = ACT1A and r63 = 0x10001, and stores 128 B of ACT1A.
const P2_16C_SILICON_SHA256: &str =
    "d2a3beec4a34b56544fc22fbf513c367cf1ecef656bf981871cfab29fea41760";
/// The P2-16c SFU word and record pointer this suite changes.
const P2_16C_SFU_REGS: [u8; 10] = [31, 1, 1, 25, 30, 1, 1, 30, 1, 0];
const P2_16C_RECORD_LINE: u32 = 7;

fn carrier_16c() -> Result<Phase2Probe> {
    let bases = generate_phase2_wave1_probes();
    let p = w1(&bases, "16c")?.clone();
    ensure!(
        hex_encode(&sha256_bytes(&p.probe.mxq.to_bytes())) == P2_16C_SILICON_SHA256,
        "in-tree P2-16c differs from the silicon-run carrier"
    );
    Ok(p)
}

/// P2-16c with its SFU flag changed from 0x68 to `flag` (a new instruction
/// word, so a new stream for rule purposes), the record pointer r31 moved
/// from line 7 to line 0 (a MOVI value; W5b2 ran r31 = 5) and the 11-line
/// two-plane record at lines 0-10 of its FF48 load.
fn binary_program(
    base: &Phase2Probe,
    flag: u8,
    rec: &[[u8; 64]; BINARY_RECORD_LINES],
) -> Result<Vec<u8>> {
    let mut mxq = base.probe.mxq.clone();
    let swaps = [
        (
            Instruction::sfu_exec_10(P2_16C_SFU_REGS, 0x68),
            Instruction::sfu_exec_10(P2_16C_SFU_REGS, flag),
        ),
        (
            Instruction::movi(31, P2_16C_RECORD_LINE),
            Instruction::movi(31, 0),
        ),
    ];
    {
        let blob = mxq.bundles[0]
            .blobs
            .iter_mut()
            .find(|b| b.kind == BlobKind::Instructions)
            .context("missing P2-16c instructions")?;
        let mut words = decode_stream(&blob.data).map_err(|e| anyhow::anyhow!("{e}"))?;
        for (from, to) in swaps {
            let sites: Vec<usize> = (0..words.len()).filter(|&i| words[i] == from).collect();
            ensure!(
                sites.len() == 1,
                "expected one {from:?}, found {}",
                sites.len()
            );
            words[sites[0]] = to;
        }
        blob.data = encode_stream(&words);
        blob.recompute_checksum();
    }
    {
        let lut = mxq.bundles[0]
            .blobs
            .iter_mut()
            .find(|b| b.kind == BlobKind::Lut)
            .context("missing P2-16c FF48")?;
        ensure!(lut.data.len() == 16 * 64, "changed P2-16c FF48 length");
        lut.data.fill(0);
        lut.data[..BINARY_RECORD_LINES * 64].copy_from_slice(rec.as_flattened());
        lut.recompute_checksum();
    }
    let bytes = mxq.to_bytes();
    let parsed = MxqFile::parse(&bytes)?;
    let (a, b) = (&base.probe.mxq.bundles[0], &parsed.bundles[0]);
    ensure!(a.tail == b.tail && a.blobs.len() == b.blobs.len());
    for (old, new) in a.blobs.iter().zip(&b.blobs) {
        ensure!(old.kind == new.kind && old.data.len() == new.data.len());
        match old.kind {
            BlobKind::Lut => {}
            BlobKind::Instructions => {
                let changed = old
                    .data
                    .chunks(8)
                    .zip(new.data.chunks(8))
                    .filter(|(x, y)| x != y)
                    .count();
                ensure!(changed == 2, "{changed} instruction words changed");
            }
            _ => ensure!(old == new, "{} changed", old.kind.label()),
        }
    }
    Ok(bytes)
}

fn lanes(f: impl Fn(usize) -> BinaryLane) -> [BinaryLane; 64] {
    std::array::from_fn(f)
}

/// Records for one flag: label and lane fields.
fn binary_records(flag: u8) -> Vec<(&'static str, [BinaryLane; 64])> {
    let unit = |shift: u8| BinaryLane {
        shift,
        mx: 1,
        my: 1,
        bias: 0,
    };
    if flag == SFU_E8 {
        vec![
            ("s15_unit", lanes(|_| unit(15))),
            ("s8_unit", lanes(|_| unit(8))),
            ("s12_unit", lanes(|_| unit(12))),
            ("s16_unit", lanes(|_| unit(16))),
            ("s20_unit", lanes(|_| unit(20))),
            (
                "s15_signs",
                lanes(|j| BinaryLane {
                    mx: if j % 2 == 0 { -1 } else { 1 },
                    my: if j % 4 < 2 { 1 } else { -1 },
                    ..unit(15)
                }),
            ),
            (
                "gains_nibbles",
                lanes(|j| BinaryLane {
                    shift: 15 + (j % 8) as u8,
                    mx: 1 << (j % 8),
                    my: 1 + (j / 8) as i16,
                    bias: (j as i32 - 32) * 7,
                }),
            ),
        ]
    } else {
        vec![
            ("s0_add", lanes(|_| unit(0))),
            ("s1_mean", lanes(|_| unit(1))),
            ("s0_sub", lanes(|_| BinaryLane { my: -1, ..unit(0) })),
            (
                "s8_rescale",
                lanes(|j| BinaryLane {
                    mx: 64 + 3 * j as i16,
                    my: 256,
                    ..unit(8)
                }),
            ),
            (
                "s0_bias",
                lanes(|j| BinaryLane {
                    bias: (j as i32 - 32) * 511,
                    ..unit(0)
                }),
            ),
            (
                "gains_nibbles",
                lanes(|j| BinaryLane {
                    shift: 4 + (j % 8) as u8,
                    mx: 1 + j as i16,
                    my: -(1 << (j % 8)),
                    bias: 0,
                }),
            ),
        ]
    }
}

/// (X, Y) code pairs: a ramp, full-range pseudo-random codes, small codes
/// and values next to the rails.
fn binary_pairs() -> Vec<(&'static str, [i32; 64], [i32; 64])> {
    let mut state: u32 = 0x2026_1221;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) as i32 - 32768
    };
    let rand_x: [i32; 64] = std::array::from_fn(|_| next().min(32639));
    let rand_y: [i32; 64] = std::array::from_fn(|_| next().min(32639));
    let rails = [
        -32768, -32767, -256, -129, -128, -1, 0, 1, 127, 128, 255, 256, 32511, 32639,
    ];
    vec![
        (
            "ramp",
            std::array::from_fn(|j| (j as i32 - 32) * 1000),
            std::array::from_fn(|j| (31 - j as i32) * 997),
        ),
        ("random", rand_x, rand_y),
        (
            "small",
            std::array::from_fn(|j| j as i32 - 32),
            std::array::from_fn(|j| 3 * (j as i32 - 32)),
        ),
        (
            "rails",
            std::array::from_fn(|j| rails[j % rails.len()]),
            std::array::from_fn(|j| rails[(j * 5 + 3) % rails.len()]),
        ),
    ]
}

/// Cold-call prediction: the seed writes Y into both ACT1A planes, then the
/// binary op reads X from its input and Y from ACT1A.
pub(crate) fn predict_binary(seed: &MxqFile, op: &MxqFile, x: &[u8], y: &[u8]) -> Result<Vec<u8>> {
    let mut vm = AriesVm::new(VmConfig {
        allow_experimental_e8: true,
        ..VmConfig::default()
    })?;
    let mut seed = vm.load_mxq(seed)?;
    let y: Vec<i8> = y.iter().map(|&b| b as i8).collect();
    let seeded = vm.execute_loaded(&mut seed, &[&y])?;
    ensure!(
        seeded.outputs[0].data_i8 == y,
        "identity seed did not return its input"
    );
    let mut op = vm.load_mxq(op)?;
    let x: Vec<i8> = x.iter().map(|&b| b as i8).collect();
    let out = vm.execute_loaded(&mut op, &[&x])?;
    Ok(out.outputs[0].data_i8.iter().map(|&v| v as u8).collect())
}

/// aries-offload-sfu2 E8 or E0: canaries (unchanged P2-16c, the identity
/// seed, then each new program), then seed -> op pairs. The op's Y is its
/// destination, so warm calls form a recurrence on the previous output; the
/// cold-call prediction is in each entry's params.
pub(super) fn build_binary(flag: u8) -> Result<Suite> {
    ensure!(
        matches!(flag, SFU_E8 | SFU_E0),
        "unsupported flag {flag:#x}"
    );
    let (b14, b16) = (carrier()?, carrier_16c()?);
    let bases = generate_phase2_wave1_probes();
    let family = if flag == SFU_E8 { "Offe8" } else { "Offe0" };
    let lower = family.to_ascii_lowercase();
    let mut s = Suite::new(family);
    s.program(&bases, "16c", Edit::Base)?;
    let seed_bytes = twin_record(&b14, &f3_record(&f3_identity_table()))?;
    let seed_mxq = MxqFile::parse(&seed_bytes)?;
    let seed = s.register(
        &b14,
        format!("{lower}_14_identity"),
        json!({"blob":"lut","table":"identity"}),
        seed_bytes,
    )?;
    let pairs = binary_pairs();
    s.sample(
        &seed,
        "canary",
        &format!("y_{}", pairs[0].0),
        &a16_planes(&pairs[0].2),
    );
    for (label, lane_fields) in binary_records(flag) {
        let rec = binary_record(&lane_fields).map_err(|e| anyhow::anyhow!("{label}: {e}"))?;
        let bytes = binary_program(&b16, flag, &rec)?;
        let op_mxq = MxqFile::parse(&bytes)?;
        let change = json!({
            "sfu_flag": format!("{:#04x}", flag),
            "r31": [P2_16C_RECORD_LINE, 0],
            "record": label,
        });
        let p = s.register(&b16, format!("{lower}_16c_{label}"), change, bytes)?;
        s.sample(
            &p,
            "canary",
            &format!("x_{}", pairs[0].0),
            &a16_planes(&pairs[0].1),
        );
        for (name, x, y) in &pairs {
            let (xb, yb) = (a16_planes(x), a16_planes(y));
            let predicted = predict_binary(&seed_mxq, &op_mxq, &xb, &yb)?;
            let model: [i32; 64] =
                std::array::from_fn(|j| binary_lane_ref(flag, x[j], y[j], lane_fields[j]));
            ensure!(
                a16_codes(&predicted) == model,
                "{label}/{name}: AriesVm differs from the lane model"
            );
            s.sample(&seed, "seed", &format!("y_{name}"), &yb);
            s.sample(&p, "op", &format!("x_{name}"), &xb);
            let last = s.measurements.last_mut().context("missing op entry")?;
            last.params["predicted_cold_hex"] = json!(hex_encode(&predicted));
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn offload_f3_suite_is_data_only_and_vm_exact() -> Result<()> {
        let s = build(&F3Function::ALL)?;
        assert_eq!(s.canaries.len(), 1 + F3Function::ALL.len());
        assert_eq!(s.measurements.len(), F3Function::ALL.len() * VECTORS);
        let base = carrier()?;
        for e in &s.measurements {
            let mxq = MxqFile::parse(&s.files[&e.mxq])?;
            for (old, new) in base.probe.mxq.bundles[0]
                .blobs
                .iter()
                .zip(&mxq.bundles[0].blobs)
            {
                if old.kind == BlobKind::Lut {
                    let changed: Vec<_> = (0..F3_RECORD_LINES)
                        .filter(|&l| {
                            old.data[l * 64..(l + 1) * 64] != new.data[l * 64..(l + 1) * 64]
                        })
                        .collect();
                    assert!(
                        changed
                            .iter()
                            .all(|l| [1, 7].contains(l) || (11..17).contains(l)),
                        "{changed:?}"
                    );
                } else {
                    assert_eq!(old, new);
                }
            }
            let out = run_vm(&mxq, &s.files[&e.input])?;
            assert_eq!(&out, &s.files[e.expected.as_ref().unwrap()]);
        }
        Ok(())
    }

    /// A subset keeps the carrier canary and the selected tables' files
    /// byte-identical to the full suite.
    #[test]
    fn offload_f3_subset_matches_full_suite() -> Result<()> {
        let full = build(&F3Function::ALL)?;
        let sub = build(&[F3Function::Reciprocal, F3Function::Exp])?;
        assert_eq!(sub.canaries.len(), 3);
        assert_eq!(sub.measurements.len(), 2 * VECTORS);
        for (name, bytes) in &sub.files {
            assert_eq!(full.files.get(name), Some(bytes), "{name}");
        }
        assert!(
            sub.files
                .keys()
                .all(|n| !n.contains("silu") && !n.contains("square"))
        );
        assert!(build(&[]).is_err());
        assert!(build(&[F3Function::Exp, F3Function::Exp]).is_err());
        Ok(())
    }

    #[test]
    fn offload_binary_suites_change_one_sfu_word_and_one_movi() -> Result<()> {
        for (flag, records) in [(SFU_E8, 7usize), (SFU_E0, 6)] {
            let s = build_binary(flag)?;
            let pairs = binary_pairs().len();
            assert_eq!(s.canaries.len(), 2 + records);
            assert_eq!(s.measurements.len(), 2 * records * pairs);
            let ops = s
                .measurements
                .iter()
                .filter(|e| e.params["role"] == "op")
                .count();
            assert_eq!(ops, records * pairs);
            assert!(
                s.measurements
                    .iter()
                    .filter(|e| e.params["role"] == "op")
                    .all(|e| e.params["predicted_cold_hex"].as_str().map(str::len) == Some(256))
            );
        }
        Ok(())
    }

    /// The E8 and E0 lane model against exact arithmetic where no rail or
    /// 17-bit plane clip is hit: a product rounds `x * y * mx * my / 2^s`,
    /// a sum rounds `(mx * x + my * y) / 2^s`, half up.
    #[test]
    fn binary_lane_model_matches_exact_arithmetic() {
        let unit = BinaryLane {
            shift: 15,
            mx: 1,
            my: 1,
            bias: 0,
        };
        for (_, x, y) in binary_pairs() {
            for j in 0..64 {
                let exact = (f64::from(x[j]) * f64::from(y[j]) / 32768.0 + 0.5).floor();
                if exact.abs() < 32000.0 {
                    assert_eq!(f64::from(binary_lane_ref(SFU_E8, x[j], y[j], unit)), exact);
                }
                let add = BinaryLane { shift: 1, ..unit };
                let exact = ((f64::from(x[j]) + f64::from(y[j])) / 2.0 + 0.5).floor();
                assert_eq!(f64::from(binary_lane_ref(SFU_E0, x[j], y[j], add)), exact);
            }
        }
    }

    /// Reference values from `scripts/offload_f3_ref.py` (PyTorch FP32).
    #[test]
    fn offload_f3_tables_track_pytorch_fp32() -> Result<()> {
        let fixture: Value =
            serde_json::from_str(include_str!("../../tests/data/offload_f3_torch.json"))?;
        let base = carrier()?;
        for f in F3Function::ALL {
            let entry = &fixture["functions"][f.name()];
            let codes: Vec<i32> = serde_json::from_value(entry["codes"].clone())?;
            let torch: Vec<f32> = serde_json::from_value(entry["torch_fp32"].clone())?;
            assert_eq!(codes, domain_codes(f), "{}: fixture codes", f.name());
            let (in_scale, out_scale) = f.scales();
            assert_eq!(entry["in_scale"].as_f64(), Some(in_scale));
            assert_eq!(entry["out_scale"].as_f64(), Some(out_scale));
            let table = F3Table::fit(f);
            let mxq = MxqFile::parse(&twin(&base, &table)?)?;
            let mut worst = 0.0f64;
            for (v, refs) in vectors(&codes).iter().zip(torch.chunks(64)) {
                let out = a16_codes(&run_vm(&mxq, &a16_planes(v))?);
                for (code, r) in out.iter().zip(refs) {
                    worst = worst.max((f64::from(*code) * out_scale - f64::from(*r)).abs());
                }
            }
            // Fit error plus one output code of rounding and the FP32 gap.
            let bound = (table.max_fit_error_codes + 1.0) * out_scale + 1e-5;
            assert!(worst <= bound, "{}: {worst} > {bound}", f.name());
            let rel = worst
                / f.reference(f.domain().0)
                    .abs()
                    .max(f.reference(f.domain().1).abs());
            let limit = match f {
                F3Function::Silu | F3Function::GeluTanh | F3Function::Square => 5e-4,
                F3Function::Exp => 5e-3,
                F3Function::Rsqrt | F3Function::Reciprocal => 2e-2,
            };
            assert!(rel <= limit, "{}: relative {rel}", f.name());
        }
        Ok(())
    }
}
