// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Ordered W5b, W5c and W5d diagnostics. Each carrier starts from an in-tree
//! W1 program. W5b/c use single edits. W5d reuses three fixed W5b2 streams.

mod offload;
mod w5c;
mod w5d;

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, ensure};
use mxcc_container::{BlobKind, MxqFile};
use mxcc_isa::{Instruction, SRAM_ACT_1A, SRAM_ACT_2A};
use mxcc_target::{
    CharManifestEntry, CharMode, CharSuiteManifest, Phase2Probe, generate_phase2_wave1_probes,
    validate_char_probe,
};
use serde_json::{Value, json};

type Entry = CharManifestEntry<&'static str>;
type Line = [u8; 64];

enum Edit {
    Base,
    Line(BlobKind, usize, Line),
    Movi(u8, u32, u32),
}

// W5b2 main orders 0100 and 0101, respectively.
const PIPELINE_H0: Edit = Edit::Movi(25, 27, 0);
const READ_E0: Edit = Edit::Movi(30, SRAM_ACT_2A, SRAM_ACT_1A);

fn w1<'a>(bases: &'a [Phase2Probe], code: &str) -> Result<&'a Phase2Probe> {
    let prefix = format!("p2_{code}_");
    bases
        .iter()
        .find(|p| p.probe.name.starts_with(&prefix))
        .context("missing W1 probe")
}

fn edit(mxq: &mut MxqFile, edit: Edit) -> Result<(String, Value)> {
    let kind = match edit {
        Edit::Base => return Ok(("base".into(), Value::Null)),
        Edit::Line(kind, ..) => kind,
        Edit::Movi(..) => BlobKind::Instructions,
    };
    let mut blobs = mxq.bundles[0].blobs.iter_mut().filter(|b| b.kind == kind);
    let blob = blobs.next().context("missing W1 blob")?;
    ensure!(blobs.next().is_none(), "ambiguous W1 blob");
    let result = match edit {
        Edit::Base => unreachable!(),
        Edit::Line(_, line, data) => {
            ensure!(matches!(kind, BlobKind::Lut | BlobKind::Weights));
            let dst = blob
                .data
                .get_mut(line * 64..(line + 1) * 64)
                .context("line outside W1 record")?;
            ensure!(*dst != data, "unchanged line {line}");
            dst.copy_from_slice(&data);
            (
                format!("line{line}"),
                json!({"blob":kind.label(),"line":line}),
            )
        }
        Edit::Movi(reg, old, new) => {
            // Keep the complete opcode/register word and all relocations.
            let instr = Instruction::movi(reg, old);
            let word = blob
                .data
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .rev()
                .find(|w| w[..4] == old.to_le_bytes() && w[4..] == instr.hi.to_le_bytes())
                .with_context(|| format!("missing MOVI r{reg}={old:#x}"))?;
            word[..4].copy_from_slice(&new.to_le_bytes());
            (
                format!("r{reg}_{new:x}"),
                json!({"movi":reg,"from":old,"to":new}),
            )
        }
    };
    blob.recompute_checksum();
    Ok(result)
}

struct Program {
    name: String,
    carrier: String,
    change: Value,
    input: Vec<u8>,
    output_size: usize,
    timeout_ms: usize,
}

struct Suite {
    family: &'static str,
    files: BTreeMap<String, Vec<u8>>,
    canaries: Vec<Entry>,
    measurements: Vec<Entry>,
}

impl Suite {
    fn new(family: &'static str) -> Self {
        Self {
            family,
            files: BTreeMap::new(),
            canaries: Vec::new(),
            measurements: Vec::new(),
        }
    }

    fn program(&mut self, bases: &[Phase2Probe], code: &str, mutation: Edit) -> Result<Program> {
        self.variant(bases, code, mutation, "")
    }

    fn variant(
        &mut self,
        bases: &[Phase2Probe],
        code: &str,
        mutation: Edit,
        suffix: &str,
    ) -> Result<Program> {
        let base = w1(bases, code)?;
        let mut mxq = base.probe.mxq.clone();
        let (label, change) = edit(&mut mxq, mutation)?;
        let name = format!(
            "{}_{code}_{label}{suffix}",
            self.family.to_ascii_lowercase()
        );
        let p = self.register(base, name, change, mxq.to_bytes())?;
        self.record(&p, "canary", None);
        Ok(p)
    }

    fn register(
        &mut self,
        base: &Phase2Probe,
        name: String,
        change: Value,
        bytes: Vec<u8>,
    ) -> Result<Program> {
        let parsed = MxqFile::parse(&bytes)?;
        validate_char_probe(&parsed, None).map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
        let b = &parsed.bundles[0];
        ensure!(b.inputs.len() == 1 && b.outputs.len() == 1);
        let input: Vec<_> = base.probe.input_i8.iter().map(|&v| v as u8).collect();
        ensure!(input.len() == b.inputs[0].orig_shape.iter().product::<u32>() as usize);
        let p = Program {
            name,
            carrier: base.probe.name.clone(),
            change,
            input,
            output_size: b.outputs[0].orig_shape.iter().product::<u32>() as usize,
            timeout_ms: base.timeout_ms as usize,
        };
        ensure!(
            self.files
                .insert(format!("{}.mxq", p.name), bytes)
                .is_none()
        );
        Ok(p)
    }

    fn record(&mut self, p: &Program, role: &'static str, lane: Option<usize>) {
        let (input, data) = match (role, lane) {
            ("mac", Some(j)) => {
                let mut x = vec![0; 64];
                x[j] = 4;
                (format!("ic{j:02}.in.bin"), x)
            }
            (_, None) => (format!("{}.in.bin", p.carrier), p.input.clone()),
            _ => unreachable!(),
        };
        self.record_input(p, role, lane, input, data);
    }

    fn sample(&mut self, p: &Program, role: &str, name: &str, data: &[u8]) {
        self.record_input(p, role, None, format!("{name}.in.bin"), data.to_vec());
    }

    fn record_input(
        &mut self,
        p: &Program,
        role: &str,
        lane: Option<usize>,
        input: String,
        data: Vec<u8>,
    ) {
        let entries = if role == "canary" {
            &mut self.canaries
        } else {
            &mut self.measurements
        };
        // The runner sorts round zero by (n, est_device_us, id).
        let (prefix, label) = p.name.split_once('_').unwrap();
        let id = format!("{prefix}_{:04}_{role}_{label}", entries.len());
        assert_eq!(data.len(), p.input.len(), "{id}");
        let stream_bytes = data.len() + p.output_size;
        self.files
            .entry(input.clone())
            .and_modify(|old| assert_eq!(old, &data, "{input}"))
            .or_insert(data);
        entries.push(Entry {
            id,
            suite: self.family,
            family: self.family,
            mode: CharMode::Single,
            diagnostic: true,
            input,
            mxq: format!("{}.mxq", p.name),
            expected: None,
            warm_iters: 30,
            timeout_ms: p.timeout_ms,
            stream_bytes,
            est_device_us: 0.0,
            params: json!({"carrier":p.carrier,"change":p.change,"role":role,"lane":lane}),
        });
    }
}

fn lut_line(line: usize, anchor: Option<u8>) -> Edit {
    let data = if let Some(shift) = anchor {
        let mut header = [0; 64];
        header[48] = shift;
        header
    } else {
        std::array::from_fn(|i| (i as i8 % 5 - 2) as u8)
    };
    Edit::Line(BlobKind::Lut, line, data)
}

fn build() -> Result<Suite> {
    let bases = generate_phase2_wave1_probes();
    let mut s = Suite::new("W5b");
    let seed = s.program(&bases, "08a", Edit::Base)?;
    // The first pair of canaries is an independent readback control. W5b's second pair (P2-14,
    // then P2-08a reading ACT2+64) already ran in the W5b canary phase and is not repeated.
    let e0 = s.program(&bases, "08a", READ_E0)?;
    let f3 = s.program(&bases, "14", Edit::Base)?;
    let pipeline = std::iter::once(Edit::Base)
        .chain((0..32).map(|i| {
            lut_line(
                i,
                match i {
                    0 | 27 => Some(31),
                    11 => Some(16),
                    _ => None,
                },
            )
        }))
        .chain([PIPELINE_H0, Edit::Movi(25, 27, 3)]);
    for change in pipeline {
        let producer = s.program(&bases, "15", change)?;
        s.record(&seed, "seed", None);
        s.record(&producer, "pipeline", None);
        s.record(&e0, "read_e0", None);
    }
    // No relocated VEC intermediate: SRAM_08 regions off a 1 MiB slot base hung the card in W5b
    // (w5b_0039_canary_15_r28_200040), and ch 5 has no sub-slot region precedent.

    let clear = s.program(&bases, "11", Edit::Base)?;
    s.record(&clear, "vec", None);
    for change in (0..4)
        .map(|i| lut_line(i, (i == 0).then_some(16)))
        .chain([Edit::Movi(30, 0x0a00_0001, 0x0a60_0001)])
    {
        let p = s.program(&bases, "11", change)?;
        s.record(&p, "vec", None);
    }
    let tagged = s.program(&bases, "14", lut_line(16, None))?;
    s.record(&f3, "pwl", None);
    s.record(&tagged, "pwl", None);
    for line in [7, 8, 11] {
        let p = s.program(&bases, "14", lut_line(line, None))?;
        s.record(&p, "pwl", None);
    }
    for code in ["16a", "16b", "16c"] {
        let split = code == "16c";
        let variants = std::iter::once(Edit::Base)
            .chain((7..16).map(|i| lut_line(i, (i == 7).then_some(31))))
            // Line 5 is all zero in P2-16c, so the moved header keeps byte 48 and its tail
            // at zero (line 6 holds the 0x80 negative-gain plane).
            .chain(split.then_some(Edit::Movi(31, 7, 5)));
        for change in variants {
            let product = s.program(&bases, code, change)?;
            // P2-11 clears both planes. P2-08a overwrites only the high
            // plane. Both leave the P2-14 preload of LUT line 16 intact.
            let mut sample = |load: Option<&Program>| {
                if let Some(preload) = load {
                    s.record(preload, "preload", None);
                }
                s.record(&clear, "clear", None);
                s.record(&seed, "seed", None);
                s.record(&product, "multiply", None);
            };
            if split {
                sample(Some(&f3));
                sample(Some(&tagged));
            } else {
                sample(None);
            }
        }
    }

    let c = s.program(&bases, "03e", Edit::Base)?;
    let e = s.program(&bases, "03e", Edit::Movi(26, 0xc000, 0xe000))?;
    let tag = std::array::from_fn(|j| (j as u8).wrapping_mul(13).wrapping_add(1));
    for change in
        std::iter::once(Edit::Base).chain((96..128).map(|i| Edit::Line(BlobKind::Weights, i, tag)))
    {
        let load = s.program(&bases, "05b", change)?;
        s.record(&load, "weight", None);
        for mode in [&c, &e] {
            for lane in 0..64 {
                s.record(mode, "mac", Some(lane));
            }
        }
    }
    Ok(s)
}

pub(crate) fn run(out: &Path) -> Result<()> {
    write(out, build()?)
}

pub(crate) fn run_w5c(out: &Path) -> Result<()> {
    write(out, w5c::build()?)
}

pub(crate) fn run_w5d(out: &Path) -> Result<()> {
    write(out, w5d::build()?)
}

pub(crate) fn run_offload_f3(
    out: &Path,
    functions: &[mxcc_target::offload::F3Function],
) -> Result<()> {
    write(out, offload::build(functions)?)
}

pub(crate) fn run_offload_sfu2(out: &Path, flag: u8) -> Result<()> {
    write(out, offload::build_binary(flag)?)
}

fn write(out: &Path, suite: Suite) -> Result<()> {
    let Suite {
        family,
        files,
        canaries,
        measurements,
    } = suite;
    fs::create_dir_all(out)?;
    ensure!(
        fs::read_dir(out)?.next().is_none(),
        "output directory must be empty"
    );
    for (name, data) in files {
        fs::write(out.join(name), data)?;
    }
    for (phase, entries) in [("c", canaries), ("a", measurements)] {
        let manifest = CharSuiteManifest {
            suite: format!("mla100-{}-v1", family.to_ascii_lowercase()),
            compiler_rev: env!("MXCC_COMPILER_REV").into(),
            entries,
        };
        let name = format!("manifest_{phase}.json");
        fs::write(out.join(&name), serde_json::to_vec_pretty(&manifest)?)?;
        println!("{} entries in {name}", manifest.entries.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn w5b_observers_return_the_preceding_activation() -> Result<()> {
        use mxcc_sim::{AriesVm, VmConfig};
        let s = build()?;
        let mut vm = AriesVm::new(VmConfig::default())?;
        for (i, e) in s.canaries[..2].iter().enumerate() {
            let mxq = MxqFile::parse(&s.files[&e.mxq])?;
            let mut prog = vm.load_mxq(&mxq)?;
            let input: Vec<_> = s.files[&e.input].iter().map(|&x| x as i8).collect();
            for _ in 0..=e.warm_iters {
                let result = vm.execute_loaded(&mut prog, &[&input])?;
                if i % 2 == 1 {
                    let prior = &s.files[&s.canaries[i - 1].input];
                    assert!(
                        result.outputs[0]
                            .data_i8
                            .iter()
                            .map(|&v| v as u8)
                            .eq(prior[prior.len() - 64..].iter().copied())
                    );
                }
            }
        }
        for (role, addr) in [("read_e0", SRAM_ACT_1A)] {
            let e = s
                .measurements
                .iter()
                .find(|e| e.params["role"] == role)
                .unwrap();
            let mxq = MxqFile::parse(&s.files[&e.mxq])?;
            let mut vm = AriesVm::new(VmConfig::default())?;
            vm.local_sram_mut(0, 0)
                .unwrap()
                .write("test", addr, &[37; 64])?;
            let mut program = vm.load_mxq(&mxq)?;
            for _ in 0..2 {
                let run = vm.execute_loaded(&mut program, &[&[13; 64]])?;
                assert_eq!(run.outputs[0].data_i8, [37; 64], "{role}");
            }
        }
        Ok(())
    }

    fn check_edits(s: &Suite) -> Result<()> {
        let bases = generate_phase2_wave1_probes();
        for e in &s.canaries {
            let w1 = bases
                .iter()
                .find(|p| e.params["carrier"] == p.probe.name)
                .unwrap();
            let a = &w1.probe.mxq.bundles[0];
            let mxq = MxqFile::parse(&s.files[&e.mxq])?;
            let b = &mxq.bundles[0];
            assert_eq!(a.tail, b.tail);
            assert_eq!(a.blobs.len(), b.blobs.len());
            let mut changes = 0;
            for (old, new) in a.blobs.iter().zip(&b.blobs) {
                assert_eq!(old.kind, new.kind);
                assert_eq!(old.data.len(), new.data.len());
                if old.data == new.data {
                    continue;
                }
                let width = match old.kind {
                    BlobKind::Lut => 64,
                    BlobKind::Weights if s.family == "W5b" => 64,
                    BlobKind::Instructions => 8,
                    _ => panic!("{} changed another blob", e.id),
                };
                for (x, y) in old.data.chunks(width).zip(new.data.chunks(width)) {
                    if x != y {
                        changes += 1;
                        if width == 8 {
                            assert_eq!(x[4..], y[4..]);
                            assert_eq!(x[7], 0x20);
                        }
                    }
                }
            }
            assert_eq!(
                changes,
                usize::from(!e.params["change"].is_null()),
                "{}",
                e.id
            );
        }
        Ok(())
    }

    fn check_order(s: &Suite) {
        let canaries: BTreeSet<_> = s.canaries.iter().map(|e| &e.mxq).collect();
        assert_eq!(canaries.len(), s.canaries.len());
        for phase in [&s.canaries, &s.measurements] {
            assert!(phase.windows(2).all(|pair| pair[0].id < pair[1].id));
            for e in phase {
                assert!(canaries.contains(&e.mxq));
                assert!(s.files.contains_key(&e.input));
                assert!(e.expected.is_none());
                assert_eq!(e.warm_iters, 30);
                assert_eq!(e.est_device_us, 0.0);
            }
        }
    }

    #[test]
    fn w5b_covers_all_single_edit_programs() -> Result<()> {
        let s = build()?;
        // W5b2 drops the relocated VEC intermediate (2 programs, 99 measurements).
        assert_eq!(s.canaries.len(), 114);
        assert_eq!(s.measurements.len(), 4521);
        check_order(&s);
        check_edits(&s)
    }

    #[test]
    fn w5c_covers_all_single_edit_programs() -> Result<()> {
        let s = w5c::build()?;
        assert_eq!(s.canaries.len(), 58);
        assert_eq!(s.measurements.len(), 2538);
        check_order(&s);
        check_edits(&s)
    }
}
