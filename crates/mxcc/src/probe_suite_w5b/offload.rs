// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! aries-offload-f3: the six `SFU fl=0xF3` tables the NPU offload chains
//! need (SiLU, GELU-tanh, exp, rsqrt, reciprocal, square), each as a
//! data-only twin of the P2-14 carrier that ran clean in W1 and W5b2.
//! Only the FF48 record changes: line 1 (the carrier's X high offset of
//! -128 becomes 0), line 7 (Mx = 1) and lines 11-16 (the table).
//! Expected outputs come from AriesVm, which the table model must match
//! exactly; the PyTorch FP32 comparison is in the tests.

use super::*;
use mxcc_ext::{hex_encode, sha256_bytes};
use mxcc_sim::{AriesVm, VmConfig};
use mxcc_target::offload::{
    F3_RECORD_LINES, F3Function, F3Table, a16_codes, a16_planes, f3_output,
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
    let record = table.record();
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
    lut.data.copy_from_slice(&record);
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
            blob.data.copy_from_slice(&record);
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

pub(super) fn build() -> Result<Suite> {
    let base = carrier()?;
    let bases = generate_phase2_wave1_probes();
    let mut s = Suite::new("Offf3");
    // The unchanged carrier first, byte-identical to W1 and W5b2.
    s.program(&bases, "14", Edit::Base)?;
    let mut expected = Vec::new();
    for f in F3Function::ALL {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn offload_f3_suite_is_data_only_and_vm_exact() -> Result<()> {
        let s = build()?;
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
