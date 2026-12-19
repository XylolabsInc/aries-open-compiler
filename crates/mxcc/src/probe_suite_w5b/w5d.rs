// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! W5b2 A 0099 -> 0100 -> 0101. E0 and E8 share the first eleven FF48
//! lines. Every measurement starts by clearing ACT1 and ends by reading it.

use super::*;
use mxcc_ext::{hex_encode, sha256_bytes};
use mxcc_sim::{AriesVm, VmConfig};

type Record = [Line; 11];

fn ff48(mxq: &MxqFile) -> Result<&[Line]> {
    let lut = mxq
        .bundles
        .first()
        .context("missing W5b2 bundle")?
        .blobs
        .iter()
        .find(|b| b.kind == BlobKind::Lut)
        .context("missing FF48")?;
    ensure!(lut.data.len() == 2048, "changed FF48 length");
    Ok(lut.data.as_chunks::<64>().0)
}

// SHA-256 of the complete W5b2 stage files, before changing any data. Pin
// the W1 derivation too, so a future emitter change cannot move the baseline.
fn carriers() -> Result<[Phase2Probe; 3]> {
    let bases = generate_phase2_wave1_probes();
    let clean = |code: &str, mutation: Edit, sha: &str| -> Result<Phase2Probe> {
        let mut p = w1(&bases, code)?.clone();
        let (label, _) = edit(&mut p.probe.mxq, mutation)?;
        ensure!(
            hex_encode(&sha256_bytes(&p.probe.mxq.to_bytes())) == sha,
            "W1 derivation differs from archived w5b_{code}_{label}.mxq"
        );
        Ok(p)
    };
    Ok([
        clean(
            "08a",
            Edit::Base,
            "94e93c5418b554819358d7cd4ee3a42ee7a1220fc2918f4a9a62460a9bbc9a82",
        )?,
        clean(
            "15",
            PIPELINE_H0,
            "0dd3cc6905c100cee9e485a05fc7a3f4f181e801bd47f4e93082e61219dc089e",
        )?,
        clean(
            "08a",
            READ_E0,
            "17947c2ac975b35738a6b13845d0d8d41ca4a0210aa306459ba6af2a57a09b43",
        )?,
    ])
}

// Compare the entire serialized file, including every FF40/FF14 in @BIN
// and @INB, MOVI immediates, DMA extents and relocations. Only the listed
// FF48 lines and their checksums may differ from the pinned carrier.
fn check_data_only(clean: &MxqFile, bytes: &[u8]) -> Result<()> {
    let mut allowed = clean.clone();
    if let Some(lut) = allowed
        .bundles
        .first_mut()
        .context("missing reference bundle")?
        .blobs
        .iter_mut()
        .find(|b| b.kind == BlobKind::Lut)
    {
        let parsed = MxqFile::parse(bytes)?;
        let lines = ff48(&parsed)?;
        ensure!(lut.data.len() == 2048, "changed reference FF48 length");
        let dst = lut.data.as_chunks_mut::<64>().0;
        for line in [0, 1, 2, 5, 7, 8, 9, 10] {
            dst[line] = lines[line];
        }
        lut.recompute_checksum();
    }
    ensure!(
        allowed.to_bytes() == bytes,
        "deviation from clean W5b2 carrier outside FF48 data"
    );
    Ok(())
}

fn program(
    s: &mut Suite,
    base: &Phase2Probe,
    label: &str,
    record: Option<&Record>,
    change: Value,
) -> Result<Program> {
    let mut mxq = base.probe.mxq.clone();
    if let Some(record) = record {
        let lut = mxq
            .bundles
            .first_mut()
            .context("missing pipeline bundle")?
            .blobs
            .iter_mut()
            .find(|b| b.kind == BlobKind::Lut)
            .context("missing pipeline FF48")?;
        ensure!(lut.data.len() == 2048, "changed pipeline FF48 length");
        lut.data[..11 * 64].copy_from_slice(record.as_flattened());
        lut.recompute_checksum();
    }
    let bytes = mxq.to_bytes();
    check_data_only(&base.probe.mxq, &bytes).with_context(|| label.to_owned())?;
    s.register(base, format!("w5d_{label}"), change, bytes)
}

fn arithmetic() -> (Record, Line) {
    let mut rec = [[0; 64]; 11];
    rec[0][48] = 22; // original s=6
    let mut input = [0; 64];
    for (j, y) in input.iter_mut().enumerate() {
        // X high offset cancels ACT0 in E0. Its low residual is within
        // half an LSB, so VEC sees zero even on warm re-entry.
        let (act0, lo, mx, my): (i8, i8, i16, i16) = match j % 8 {
            0 => (1, -32, 1, 1),  // negative tie
            1 => (1, -32, -1, 1), // positive tie via Mx
            2 => (1, -32, 1, -1), // positive tie via My
            3 => (6, -6, 1, 1),   // negative rail
            4 => (6, -6, -1, 1),  // positive rail
            5 => (1, -32, 0, 1),  // mask X
            6 => (1, -32, 1, 0),  // mask Y
            _ => (1, -1, 1, 1),   // unsaturated product
        };
        *y = act0 as u8;
        rec[1][j] = -act0 as u8;
        rec[2][j] = lo as u8;
        [rec[7][j], rec[8][j]] = mx.to_le_bytes();
        [rec[9][j], rec[10][j]] = my.to_le_bytes();
    }
    (rec, input)
}

pub(super) fn build() -> Result<Suite> {
    let [clear, pipeline, observer] = carriers()?;
    let mut s = Suite::new("W5d");
    let seed = program(&mut s, &clear, "08a_base", None, Value::Null)?;
    let read = program(&mut s, &observer, "08a_r30_100000", None, Value::Null)?;
    for p in [&seed, &read] {
        s.sample(p, "canary", "zero64", &[0; 64]);
    }

    // One canary per distinct MXQ, then one ascending round of triples.
    let mut measure = |label: &str,
                       rec: &Record,
                       change: Value,
                       lane: Option<usize>,
                       inputs: &[(&str, Line)]|
     -> Result<()> {
        let p = program(
            &mut s,
            &pipeline,
            &format!("15_r25_0_{label}"),
            Some(rec),
            change,
        )?;
        let (name, first) = inputs.first().context("missing canary input")?;
        s.sample(&p, "canary", name, first);
        for (name, input) in inputs {
            s.sample(&seed, "seed", "zero64", &[0; 64]);
            s.record_input(
                &p,
                "pipeline",
                lane,
                format!("{name}.in.bin"),
                input.to_vec(),
            );
            s.sample(&read, "read_e0", "zero64", &[0; 64]);
        }
        Ok(())
    };
    let (mixed, input) = arithmetic();
    measure(
        "arithmetic",
        &mixed,
        json!({"group":"arithmetic","shift":6}),
        None,
        &[("mixed", input)],
    )?;

    let mut unit = [[0; 64]; 11];
    unit[0][..32].fill(0x88);
    unit[0][48] = 31; // s=23
    unit[7].fill(1);
    unit[9].fill(1);
    let mut clip = unit;
    clip[1].fill((-6i8) as u8);
    clip[2].fill((-6i8) as u8);
    clip[7].fill(0);
    clip[8].fill(64); // Mx=16384
    measure(
        "clip",
        &clip,
        json!({"group":"clip","shift":23}),
        None,
        &[("y6", [6; 64])],
    )?;

    // At unit gain E0 rounds to B. With z=VEC(B), ACT0 exposes B-z
    // in negative lanes and B+z in positive lanes, modulo 256.
    let inputs = [
        ("y-127", [(-127i8) as u8; 64]),
        (
            "alternating",
            std::array::from_fn(|j| if j % 2 == 0 { (-127i8) as u8 } else { 127 }),
        ),
    ];
    for bias in [0, 127] {
        for lane in (0..64).map(Some).chain([None]) {
            let mut rec = unit;
            rec[5].fill(bias);
            let label = if let Some(j) = lane {
                rec[5][j] ^= 127;
                format!("b{bias}_flip{j:02}")
            } else {
                format!("b{bias}_base")
            };
            measure(
                &label,
                &rec,
                json!({"group":"observe","shift":23,"bias":bias,"flip":lane}),
                lane,
                &inputs,
            )?;
        }
    }
    qualify(&mut s)?;
    Ok(s)
}

fn qualify(s: &mut Suite) -> Result<()> {
    // Preserve SRAM across both phases. Reload once per entry and re-enter
    // that same image 30 times, just as in the capture runner.
    let mut vm = AriesVm::new(VmConfig::default())?;
    let mut e0 = [0; 64];
    for e in s.canaries.iter_mut().chain(&mut s.measurements) {
        let mxq = MxqFile::parse(&s.files[&e.mxq])?;
        let mut loaded = vm.load_mxq(&mxq)?;
        let input: Vec<_> = s.files[&e.input].iter().map(|&v| v as i8).collect();
        let mut run = || -> Result<Vec<u8>> {
            let result = vm.execute_loaded(&mut loaded, &[&input])?;
            let [out] = result.outputs.as_slice() else {
                anyhow::bail!("{}: expected one output", e.id);
            };
            ensure!(out.data_i8.len() == 64);
            Ok(out.data_i8.iter().map(|&v| v as u8).collect())
        };
        let cold = run().with_context(|| format!("{} cold", e.id))?;
        for i in 1..=e.warm_iters {
            let warm = run().with_context(|| format!("{} warm {i}", e.id))?;
            ensure!(warm == cold, "{}: output changed at warm {i}", e.id);
        }
        match e.params["role"].as_str() {
            Some("seed") => ensure!(cold == [0; 64], "{}: seed", e.id),
            Some("read_e0") => ensure!(cold == e0, "{}: E0 readback", e.id),
            Some("pipeline") => {
                e0 = ff48(&mxq)?[5];
                let name = format!("{}.exp.bin", e.id);
                ensure!(s.files.insert(name.clone(), cold).is_none());
                e.expected = Some(name);
            }
            Some("canary") => {}
            _ => anyhow::bail!("{}: unexpected role", e.id),
        }
    }
    let programs = s.files.keys().filter(|f| f.ends_with(".mxq")).count();
    ensure!(programs == s.canaries.len() && s.measurements.len() == 262 * 3);
    let entries = s.canaries.len() + s.measurements.len();
    println!(
        "{programs}/{programs} MXQs match W5b2 streams (FF40 + FF14, @BIN and @INB). Rules 1-5 and cold/warm scoreboards passed."
    );
    println!(
        "{entries} AriesVm entries, 1 cold + 30 warm each. Run C then A, --rounds 1 --first-round-ascending."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_container::{InbEntry, TailSection};
    use std::collections::BTreeSet;

    #[test]
    fn malformed_reference_returns_an_error() -> Result<()> {
        let [_, mut pipeline, _] = carriers()?;
        let bytes = pipeline.probe.mxq.to_bytes();
        let lut = pipeline.probe.mxq.bundles[0]
            .blobs
            .iter_mut()
            .find(|b| b.kind == BlobKind::Lut)
            .unwrap();
        lut.data.truncate(64);
        for missing in [false, true] {
            if missing {
                pipeline.probe.mxq.bundles.clear();
            }
            assert!(check_data_only(&pipeline.probe.mxq, &bytes).is_err());
            assert!(
                program(
                    &mut Suite::new("W5d"),
                    &pipeline,
                    "bad",
                    Some(&arithmetic().0),
                    Value::Null
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn every_image_matches_the_w5b2_triple() -> Result<()> {
        let b = super::super::build()?;
        let d = build()?;
        let canaries: BTreeSet<_> = d.canaries.iter().map(|e| &e.mxq).collect();
        let main: BTreeSet<_> = d.measurements.iter().map(|e| &e.mxq).collect();
        assert_eq!(canaries, main);
        assert_eq!((canaries.len(), d.canaries.len()), (134, 134));
        assert_eq!(d.files.keys().filter(|f| f.ends_with(".mxq")).count(), 134);
        // Select the original W5b2 images by capture order, independently
        // of the W5d constructor. Compare whole blobs and the entire tail.
        for (i, e) in d.measurements.iter().enumerate() {
            let old = &b.measurements[99 + i % 3];
            assert_eq!(e.params["role"], old.params["role"]);
            let reference = MxqFile::parse(&b.files[&old.mxq])?;
            let actual = MxqFile::parse(&d.files[&e.mxq])?;
            assert_eq!(actual.bundles.len(), 1);
            let a = &actual.bundles[0];
            let r = &reference.bundles[0];
            assert_eq!(a.tail, r.tail);
            assert_eq!(a.blobs.len(), r.blobs.len());
            for (blob, clean) in a.blobs.iter().zip(&r.blobs) {
                if clean.kind == BlobKind::Lut {
                    assert_eq!(blob.kind, clean.kind);
                    assert_eq!(blob.locs, clean.locs);
                    assert_eq!(blob.data[11 * 64..], clean.data[11 * 64..]);
                } else {
                    assert_eq!(blob, clean, "{}", e.id);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn guard_rejects_movi_bootstrap_and_inline_changes() -> Result<()> {
        let [_, pipeline, _] = carriers()?;
        let clean = pipeline.probe.mxq;
        let bases = generate_phase2_wave1_probes();
        // The ordinary W1 image differs only in MOVI r25 and checksums.
        let original = w1(&bases, "15")?.probe.mxq.to_bytes();
        assert!(check_data_only(&clean, &original).is_err());
        for kind in [BlobKind::Instructions, BlobKind::Bootstrap] {
            let mut changed = clean.clone();
            let blob = changed.bundles[0]
                .blobs
                .iter_mut()
                .find(|b| b.kind == kind)
                .unwrap();
            let mut inline = clean.clone();
            inline.header.format_version = 8;
            inline.gcx = Some([0; 20]);
            inline.bundles[0].tail = TailSection::V8InbIvg {
                inb: vec![InbEntry {
                    blob: blob.clone(),
                    regions: vec![],
                    patches: vec![],
                    variant_id: 0,
                }],
                ivg: vec![],
            };
            blob.data[0] ^= 1;
            blob.recompute_checksum();
            assert!(check_data_only(&clean, &changed.to_bytes()).is_err());
            check_data_only(&inline, &inline.to_bytes())?;
            assert!(check_data_only(&clean, &inline.to_bytes()).is_err());
            let mut changed = inline.clone();
            let TailSection::V8InbIvg { inb, .. } = &mut changed.bundles[0].tail else {
                unreachable!()
            };
            inb[0].blob.data[0] ^= 1;
            inb[0].blob.recompute_checksum();
            assert!(check_data_only(&inline, &changed.to_bytes()).is_err());
        }
        Ok(())
    }

    #[test]
    fn ascending_capture_covers_controls_and_both_bias_polarities() -> Result<()> {
        let s = build()?;
        assert_eq!(s.measurements.len(), 262 * 3);
        for phase in [&s.canaries, &s.measurements] {
            for (i, e) in phase.iter().enumerate() {
                assert!(e.id.starts_with(&format!("w5d_{i:04}_")));
                assert!(e.diagnostic && e.params.get("n").is_none());
                assert_eq!(
                    (e.warm_iters, e.est_device_us, e.stream_bytes),
                    (30, 0.0, 128)
                );
                assert_eq!(e.expected.is_some(), e.params["role"] == "pipeline");
                assert_eq!(s.files[&e.input].len(), 64);
            }
        }
        for (i, [seed, p, read]) in s.measurements.as_chunks::<3>().0.iter().enumerate() {
            assert_eq!(s.files[&seed.input], [0; 64]);
            assert_eq!(s.files[&read.input], [0; 64]);
            let y = &s.files[&p.input];
            let expected = &s.files[p.expected.as_ref().unwrap()];
            let mxq = MxqFile::parse(&s.files[&p.mxq])?;
            let lut = ff48(&mxq)?;
            match i {
                0 => {
                    assert_eq!(y, &[1, 1, 1, 6, 6, 1, 1, 1].repeat(8));
                    let row = [124i8, -123, -123, 0, 127, 0, 0, -8];
                    assert_eq!(expected, &row.map(|v| v as u8).repeat(8));
                }
                1 => {
                    assert_eq!(y, &[6; 64]);
                    assert_eq!(expected, &[(-24i8) as u8; 64]);
                }
                _ => {
                    let row = (i - 2) / 2;
                    let mut bias = [if row < 65 { 0 } else { 127 }; 64];
                    if row % 65 < 64 {
                        bias[row % 65] ^= 127;
                    }
                    assert_eq!(lut[0][..32], [0x88; 32]);
                    assert_eq!(lut[0][48], 31);
                    assert_eq!(lut[5], bias);
                    assert_eq!(lut[7..11], [[1; 64], [0; 64], [1; 64], [0; 64]]);
                    assert_eq!(expected, &bias);
                    for (j, &v) in y.iter().enumerate() {
                        assert_eq!(v as i8, if i % 2 == 1 && j % 2 == 1 { 127 } else { -127 });
                    }
                }
            }
        }
        Ok(())
    }
}
