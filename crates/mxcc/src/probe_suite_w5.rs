// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Silicon-only VEC, SFU and weight-mode measurement inputs.

mod carriers;
mod vendor;

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use mxcc_container::{BlobKind, MxqFile};
use mxcc_target::{CharManifestEntry, CharMode, CharSuiteManifest, validate_char_probe};
use serde_json::{Value, json};

use self::carriers::{Carriers, replace_data, verify_data_only};
use self::vendor::{Engine, Record};

const SUITE: &str = "mla100-w5-v1";
const LINE_BYTES: usize = 64;
const WIDTHS: [usize; 6] = [128, 256, 512, 1024, 1536, 2048];
const MAX_PROGRAMS: usize = 400;
const MAX_BYTES: usize = 100_000_000;

const F3: &str = "p2_14_sfu_lut_flf3";
const PIPELINE: &str = "p2_15_sfu_norm_fle0_vec30_fle8";

struct RecordSpec {
    name: &'static str,
    engine: Engine,
    flag: u8,
    carrier: &'static str,
    lines: usize,
    // Position of regs[0]'s line inside the carrier LUT. For interior pointers the
    // same prefix must precede the pointer in the vendor's load.
    anchor: usize,
    ordinary_lines: Range<usize>,
    multiplier_high_lines: &'static [usize],
}

const RECORD_SPECS: [RecordSpec; 7] = [
    RecordSpec {
        name: "sfu_f3",
        engine: Engine::Sfu,
        flag: 0xf3,
        carrier: F3,
        lines: 17,
        anchor: 0,
        ordinary_lines: 0..14,
        multiplier_high_lines: &[15],
    },
    RecordSpec {
        name: "sfu_e0",
        engine: Engine::Sfu,
        flag: 0xe0,
        carrier: PIPELINE,
        lines: 32,
        anchor: 0,
        ordinary_lines: 0..7,
        multiplier_high_lines: &[8, 10],
    },
    RecordSpec {
        name: "vec_30",
        engine: Engine::Vec,
        flag: 0x30,
        carrier: PIPELINE,
        lines: 32,
        anchor: 11,
        ordinary_lines: 11..25,
        multiplier_high_lines: &[26],
    },
    RecordSpec {
        name: "sfu_e8",
        engine: Engine::Sfu,
        flag: 0xe8,
        carrier: PIPELINE,
        lines: 32,
        anchor: 27,
        ordinary_lines: 27..32,
        multiplier_high_lines: &[26],
    },
    RecordSpec {
        name: "sfu_08",
        engine: Engine::Sfu,
        flag: 0x08,
        carrier: "p2_16a_sfu_llm_fl08",
        lines: 16,
        anchor: 7,
        ordinary_lines: 7..16,
        multiplier_high_lines: &[4, 6],
    },
    RecordSpec {
        name: "sfu_48",
        engine: Engine::Sfu,
        flag: 0x48,
        carrier: "p2_16b_sfu_llm_fl48",
        lines: 16,
        anchor: 7,
        ordinary_lines: 7..16,
        multiplier_high_lines: &[4, 6],
    },
    RecordSpec {
        name: "sfu_68",
        engine: Engine::Sfu,
        flag: 0x68,
        carrier: "p2_16c_sfu_llm_fl68",
        lines: 16,
        anchor: 7,
        ordinary_lines: 7..16,
        multiplier_high_lines: &[4, 6],
    },
];

struct Stimulus {
    label: String,
    bytes: Vec<u8>,
    params: Value,
}

fn domain(width: usize) -> Vec<Stimulus> {
    (0..256)
        .step_by(width)
        .map(|offset| Stimulus {
            label: format!("domain{}", offset / width),
            bytes: (0..width)
                .map(|column| (offset + column + 128) as u8)
                .collect(),
            params: json!({
                "pattern": "signed_byte_domain",
                "first_value": offset as i32 - 128,
                "distinct_values": width.min(256),
            }),
        })
        .collect()
}

fn order_inputs(width: usize) -> Vec<Stimulus> {
    let mut spike = vec![0; width];
    spike[width / 2] = 127;
    [
        ("large_equal", vec![96; width]),
        (
            "alternating_signs",
            (0..width)
                .map(|i| if i % 2 == 0 { 96 } else { (-96i8) as u8 })
                .collect(),
        ),
        ("single_spike", spike),
        ("all_neg128", vec![128; width]),
        ("all_pos127", vec![127; width]),
    ]
    .into_iter()
    .map(|(label, bytes)| Stimulus {
        label: label.into(),
        bytes,
        params: json!({ "pattern": label }),
    })
    .collect()
}

struct Variant {
    label: String,
    data: Vec<u8>,
    perturbation: Value,
}

fn line(data: &[u8], number: usize) -> &[u8] {
    &data[number * LINE_BYTES..(number + 1) * LINE_BYTES]
}

fn variants(spec: &RecordSpec, records: &[Record], index: usize) -> Vec<Variant> {
    let base = &records[index].bytes;
    let ramp = std::array::from_fn::<_, LINE_BYTES, _>(|i| i as u8);
    let mut variants = Vec::new();
    let mut replace = |number, label, pattern, bytes: &[u8], detail: Value| {
        let mut data = base.clone();
        data[number * LINE_BYTES..(number + 1) * LINE_BYTES].copy_from_slice(bytes);
        let perturbation = json!({
            "line": number, "pattern": pattern, "detail": detail,
            "changed": line(base, number) != bytes,
        });
        variants.push(Variant {
            label,
            data,
            perturbation,
        });
    };

    // The anchor line holds the record's shift/flag byte (byte 48) and bytes 49-63 that no vendor
    // record sets; zero/ramp/swap stay off it so every control byte keeps a vendor value.
    let mut ordinary: Vec<_> = spec
        .ordinary_lines
        .clone()
        .filter(|&number| number != spec.anchor)
        .collect();
    let start = index % ordinary.len();
    ordinary.rotate_left(start);
    let selected = ordinary
        .into_iter()
        .map(|number| {
            let donor = records
                .iter()
                .find(|record| line(&record.bytes, number) != line(base, number));
            let original = line(base, number);
            let changed = original.iter().any(|&b| b != 0) && original != ramp;
            (number, donor, changed)
        })
        .max_by_key(|(_, donor, changed)| (donor.is_some(), *changed))
        .unwrap();
    let (number, donor, _) = selected;
    replace(
        number,
        "zero".into(),
        "zeros",
        &[0; LINE_BYTES],
        Value::Null,
    );
    replace(number, "ramp".into(), "ramp_0_63", &ramp, Value::Null);
    if let Some(donor) = donor.or_else(|| {
        records
            .get((index + 1) % records.len())
            .filter(|_| records.len() > 1)
    }) {
        replace(
            number,
            "swap".into(),
            "other_record_line",
            line(&donor.bytes, number),
            donor.origin.params(donor.bytes.len()),
        );
    }

    // These multipliers are planar. Write the high byte of the requested word
    // on one line and leave the low-byte line as supplied by the vendor.
    for word in [0x0000u16, 0x4000, 0x8000, 0xffff] {
        let high = word.to_le_bytes()[1];
        let planes = spec.multiplier_high_lines;
        let number = planes
            .iter()
            .copied()
            .cycle()
            .skip(index % planes.len())
            .take(planes.len())
            .find(|&number| line(base, number).iter().any(|&b| b != high))
            .unwrap_or(planes[index % planes.len()]);
        replace(
            number,
            format!("mult_{word:04x}"),
            "multiplier_word",
            &[high; LINE_BYTES],
            json!({ "word": word, "byte_plane": "high", "paired_line": number - 1 }),
        );
    }
    variants
}

struct Suite {
    manifest: CharSuiteManifest<&'static str>,
    files: BTreeMap<String, Vec<u8>>,
    counts: BTreeMap<(&'static str, &'static str), usize>,
}

impl Suite {
    fn new() -> Self {
        Self {
            manifest: CharSuiteManifest {
                suite: SUITE.into(),
                compiler_rev: env!("MXCC_COMPILER_REV").into(),
                entries: Vec::new(),
            },
            files: BTreeMap::new(),
            counts: BTreeMap::new(),
        }
    }

    fn add(
        &mut self,
        (family, flag): (&'static str, &'static str),
        name: &str,
        mxq: &MxqFile,
        timeout_ms: usize,
        params: Value,
        inputs: Vec<Stimulus>,
    ) -> Result<()> {
        let bytes = mxq.to_bytes();
        let checked = MxqFile::parse(&bytes).with_context(|| format!("reading back {name}"))?;
        validate_char_probe(&checked, None).map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
        let bundle = &checked.bundles[0];
        let input_bytes = bundle.inputs[0].orig_shape.iter().product::<u32>() as usize;
        let output_bytes = bundle.outputs[0].orig_shape.iter().product::<u32>() as usize;
        let mxq_name = format!("{name}.mxq");
        ensure!(
            !self.files.contains_key(&mxq_name),
            "duplicate carrier {name}"
        );
        self.files.insert(mxq_name.clone(), bytes);
        *self.counts.entry((family, flag)).or_default() += 1;
        for stimulus in inputs {
            ensure!(
                stimulus.bytes.len() == input_bytes,
                "{name} input width mismatch"
            );
            let id = format!("{name}_{}", stimulus.label);
            let input = format!("{id}.in.bin");
            ensure!(!self.files.contains_key(&input), "duplicate input {id}");
            self.files.insert(input.clone(), stimulus.bytes);
            let mut params = params.clone();
            params["input"] = stimulus.params;
            params["input_bytes"] = json!(input_bytes);
            params["output_bytes"] = json!(output_bytes);
            self.manifest.entries.push(CharManifestEntry {
                id,
                suite: family,
                mxq: mxq_name.clone(),
                input,
                expected: None,
                mode: CharMode::Single,
                diagnostic: true,
                warm_iters: 30,
                timeout_ms,
                stream_bytes: input_bytes + output_bytes,
                family,
                params,
                est_device_us: 0.0,
            });
        }
        Ok(())
    }

    fn publish(self, out: &Path) -> Result<()> {
        let programs = self.counts.values().sum::<usize>();
        ensure!(
            programs < MAX_PROGRAMS,
            "W5 exceeds the program budget ({programs})"
        );
        let manifest = serde_json::to_vec_pretty(&self.manifest)?;
        let bytes = self.files.values().map(Vec::len).sum::<usize>() + manifest.len();
        ensure!(bytes < MAX_BYTES, "W5 exceeds the byte budget ({bytes})");

        check_output_path(out)?;
        std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
        for item in std::fs::read_dir(out)? {
            let item = item?;
            let name = item.file_name();
            ensure!(
                !item.file_type()?.is_symlink(),
                "symlink at {}",
                item.path().display()
            );
            ensure!(
                !item.path().extension().is_some_and(|ext| ext == "mxq")
                    || self.files.contains_key(&*name.to_string_lossy()),
                "found an unrelated MXQ in {}",
                out.display()
            );
        }
        for (name, data) in self.files {
            std::fs::write(out.join(&name), data).with_context(|| format!("writing {name}"))?;
        }
        std::fs::write(out.join("char_manifest.json"), manifest)?;
        for ((family, flag), count) in self.counts {
            println!("{family} {flag}: {count} programs");
        }
        println!(
            "{programs} programs, {} manifest entries, {bytes} bytes in {}",
            self.manifest.entries.len(),
            out.display()
        );
        println!(
            "{programs}/{programs} passed static validation and cold/warm scoreboard verification"
        );
        Ok(())
    }
}

fn check_output_path(out: &Path) -> Result<()> {
    let absolute = std::path::absolute(out)?;
    let parent = absolute
        .ancestors()
        .find_map(|path| path.canonicalize().ok())
        .context("finding the output directory's existing parent")?;
    ensure!(
        !parent
            .ancestors()
            .any(|path| path.join("crates/mxcc-target/src/probes_p2.rs").is_file()),
        "W5 output must be outside the compiler source checkout"
    );
    Ok(())
}

/// Lines of the shared P2-15 LUT that each pipeline unit owns. The other two units keep the W1
/// carrier bytes, so they never read a foreign vendor record.
fn pipeline_owned_lines(spec: &RecordSpec) -> Option<std::ops::Range<usize>> {
    (spec.carrier == PIPELINE).then(|| match spec.name {
        "sfu_e0" => 0..11,
        "vec_30" => 11..27,
        "sfu_e8" => 26..32,
        other => unreachable!("{other} is not a pipeline unit"),
    })
}

/// Copies only the anchored unit's lines from `record` into the carrier LUT for pipeline carriers;
/// other carriers take the whole record. Checks the unowned lines against the carrier.
fn owned_data(spec: &RecordSpec, carrier_lut: &[u8], record: &[u8]) -> Result<Vec<u8>> {
    ensure!(
        carrier_lut.len() == record.len(),
        "{}: LUT length",
        spec.name
    );
    let Some(owned) = pipeline_owned_lines(spec) else {
        return Ok(record.to_vec());
    };
    let mut data = carrier_lut.to_vec();
    data[owned.start * LINE_BYTES..owned.end * LINE_BYTES]
        .copy_from_slice(&record[owned.start * LINE_BYTES..owned.end * LINE_BYTES]);
    for number in (0..data.len() / LINE_BYTES).filter(|n| !owned.contains(n)) {
        ensure!(
            line(&data, number) == line(carrier_lut, number),
            "{}: line {number} outside the owned lines differs from the W1 carrier",
            spec.name
        );
    }
    Ok(data)
}

fn record_params(spec: &RecordSpec, record: &Record, tier: &str, perturbation: Value) -> Value {
    let mut params = record.origin.params(record.bytes.len());
    params["tier"] = json!(tier);
    params["flag"] = json!(spec.name);
    params["carrier"] = json!(spec.carrier);
    params["anchor_line"] = json!(spec.anchor);
    params["perturbation"] = perturbation;
    params
}

fn tier_a(
    suite: &mut Suite,
    carriers: &Carriers,
    spec: &RecordSpec,
    records: &[Record],
) -> Result<()> {
    let carrier = carriers.get(spec.carrier)?;
    let width = carrier.probe.input_i8.len();
    let base = &carrier.probe.mxq;
    let carrier_lut = carriers::blob(base, BlobKind::Lut)?.data.clone();
    for (index, record) in records.iter().enumerate() {
        let name = format!("w5a_{}_r{index:02}", spec.name);
        let mut mxq = base.clone();
        replace_data(
            &mut mxq,
            BlobKind::Lut,
            &owned_data(spec, &carrier_lut, &record.bytes)?,
        )?;
        verify_data_only(base, &mxq)?;
        let mut inputs = domain(width);
        if spec.carrier == PIPELINE {
            inputs.extend(order_inputs(width));
        }
        let timeout = carrier.timeout_ms as usize;
        suite.add(
            ("W5A", spec.name),
            &name,
            &mxq,
            timeout,
            record_params(spec, record, "A", Value::Null),
            inputs,
        )?;
        if index < 4 {
            for variant in variants(spec, records, index) {
                replace_data(
                    &mut mxq,
                    BlobKind::Lut,
                    &owned_data(spec, &carrier_lut, &variant.data)?,
                )?;
                verify_data_only(base, &mxq)?;
                let mut params = record_params(spec, record, "A", variant.perturbation);
                params["baseline_mxq"] = json!(format!("{name}.mxq"));
                suite.add(
                    ("W5A", spec.name),
                    &format!("{name}_{}", variant.label),
                    &mxq,
                    timeout,
                    params,
                    domain(width),
                )?;
            }
        }
    }
    Ok(())
}

fn tier_b(
    suite: &mut Suite,
    carriers: &Carriers,
    spec: &RecordSpec,
    record: &Record,
) -> Result<()> {
    let carrier = carriers.get(spec.carrier)?;
    for width in WIDTHS {
        let name = format!("w5b_{}_row{width}", spec.name);
        let Some((mut mxq, r63)) = carriers::wide_row(carrier, width)? else {
            println!("{name} skipped: row is outside the carrier's immediate or SRAM capacity");
            continue;
        };
        replace_data(&mut mxq, BlobKind::Lut, &record.bytes)?;
        let mut params = record_params(spec, record, "B", Value::Null);
        params["row_bytes"] = json!(width);
        params["r63"] = json!(r63);
        suite.add(
            ("W5B", spec.name),
            &name,
            &mxq,
            carrier.timeout_ms as usize,
            params,
            domain(width),
        )?;
    }
    Ok(())
}

fn weight_modes(suite: &mut Suite, carriers: &Carriers) -> Result<()> {
    for mode in [0, 0x2000, 0x4000, 0x6000, 0x8000, 0xa000, 0xc000, 0xe000] {
        let (template, layouts): (&str, &[u32]) = match mode {
            0 | 0x2000 => (carriers::MAC_A, &[8]),
            0x4000 | 0x6000 => (carriers::MAC_C, &[4]),
            0x8000 => (carriers::MAC_F, &[2]),
            0xa000 => (carriers::MAC_B, &[2]),
            _ => (carriers::MAC_E, &[1, 2, 4, 8]),
        };
        let carrier = carriers.get(template)?;
        for &bits in layouts {
            let name = format!("w5w_r6_{mode:04x}_fields{bits}");
            let mxq = carriers.weight_mode(carrier, mode, bits as usize)?;
            let width = carrier.probe.input_i8.len();
            let inputs = (0..width).map(|lane| {
                let mut bytes = vec![0; width];
                bytes[lane] = 4; // The p2_03a parameter table scales accumulators by 1/4.
                Stimulus {
                    label: format!("lane{lane:02}"), bytes,
                    params: json!({ "pattern": "activation_one_hot", "lane": lane, "value": 4 }),
                }
            }).collect();
            suite.add(("W5W", "mac"), &name, &mxq, carrier.timeout_ms as usize, json!({
                "tier": "W5W", "carrier": template, "mode_bits": mode, "field_bits": bits,
                "weight_lane_for_oc": "oc", "weight_bit_for_oc": "(oc / (8 / field_bits)) % field_bits",
                "perturbation": null,
            }), inputs)?;
        }
    }
    Ok(())
}

pub(crate) fn run(vendor_dir: &Path, out: &Path) -> Result<()> {
    check_output_path(out)?;
    let carriers = Carriers::new();
    let contracts = RECORD_SPECS
        .iter()
        .map(|spec| vendor::Contract::carrier(spec, &carriers.words(spec.carrier)?))
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .unwrap();
    let records = vendor::collect(vendor_dir, &contracts)?;
    let mut suite = Suite::new();
    for (spec, records) in RECORD_SPECS.iter().zip(&records) {
        tier_a(&mut suite, &carriers, spec, records)?;
        if matches!(spec.name, "sfu_f3" | "sfu_e0")
            && let Some(record) = records.first()
        {
            tier_b(&mut suite, &carriers, spec, record)?;
        }
    }
    weight_modes(&mut suite, &carriers)?;
    suite.publish(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_isa::{DecodedOp, decode_stream};

    #[test]
    fn tier_a_every_program_preserves_all_isa_and_imem_bytes() {
        let carriers = Carriers::new();
        let records = vendor::synthetic_records(&carriers);
        let mut suite = Suite::new();
        for (spec, records) in RECORD_SPECS.iter().zip(&records) {
            assert_eq!(records.len(), 4, "{}", spec.name);
            tier_a(&mut suite, &carriers, spec, records).unwrap();
        }
        assert_eq!(suite.counts.values().sum::<usize>(), 7 * 4 * 8);
        for entry in &suite.manifest.entries {
            assert!(entry.expected.is_none() && entry.diagnostic);
            let name = entry.params["carrier"].as_str().unwrap();
            let p2 = &carriers.get(name).unwrap().probe.mxq;
            let emitted = MxqFile::parse(&suite.files[&entry.mxq]).unwrap();
            verify_data_only(p2, &emitted).unwrap();
            let params = &entry.params["perturbation"];
            if let Some(n) = params["line"].as_u64() {
                let base_name = entry.params["baseline_mxq"].as_str().unwrap();
                let base = MxqFile::parse(&suite.files[base_name]).unwrap();
                let a = &carriers::blob(&base, BlobKind::Lut).unwrap().data;
                let b = &carriers::blob(&emitted, BlobKind::Lut).unwrap().data;
                let changed: Vec<_> = a
                    .as_chunks::<LINE_BYTES>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<LINE_BYTES>().0.iter())
                    .enumerate()
                    .filter_map(|(i, (old, new))| (old != new).then_some(i))
                    .collect();
                assert_eq!(changed, [n as usize], "{}", entry.id);
            }
        }
    }

    #[test]
    fn domain_uses_each_signed_byte_in_carrier_width_calls() {
        for width in [64, 128, 256] {
            let inputs = domain(width);
            assert_eq!(inputs.len(), 256 / width);
            let bytes: Vec<_> = inputs
                .into_iter()
                .flat_map(|input| input.bytes)
                .map(|v| v as i8)
                .collect();
            assert_eq!(bytes, (i8::MIN..=i8::MAX).collect::<Vec<_>>());
        }
    }

    #[test]
    fn tier_b_admits_f3_rows_and_preserves_instruction_encodings() {
        let carriers = Carriers::new();
        let base = carriers.get(F3).unwrap();
        let old = carriers.words(F3).unwrap();
        for width in WIDTHS {
            let (mxq, r63) = carriers::wide_row(base, width).unwrap().unwrap();
            let words =
                decode_stream(&carriers::blob(&mxq, BlobKind::Instructions).unwrap().data).unwrap();
            assert_eq!(old.len(), words.len());
            for (a, b) in old.iter().zip(words) {
                assert_eq!(a.hi, b.hi);
                if *a != b {
                    assert!(
                        matches!(b.decode(), DecodedOp::Movi { reg: 31 | 56 | 57, imm, .. } if imm as usize == width)
                            || matches!(b.decode(), DecodedOp::Movi { reg: 63, imm, .. } if imm == r63)
                    );
                }
            }
            assert_eq!(
                mxq.bundles[0].outputs[0].orig_shape,
                [1, (width / 64) as u32, 64]
            );
            assert!(
                carriers::wide_row(carriers.get(PIPELINE).unwrap(), width)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn weight_modes_change_only_the_mode_immediate_and_sweep_the_activation_lanes() {
        let carriers = Carriers::new();
        let mut suite = Suite::new();
        weight_modes(&mut suite, &carriers).unwrap();
        assert_eq!(suite.counts.values().sum::<usize>(), 14);
        assert_eq!(suite.manifest.entries.len(), 14 * 64);
        for case in suite.manifest.entries.as_chunks::<64>().0 {
            let first = &case[0];
            let template = first.params["carrier"].as_str().unwrap();
            let mode = first.params["mode_bits"].as_u64().unwrap() as u32;
            let bits = first.params["field_bits"].as_u64().unwrap() as usize;
            let base = &carriers.get(template).unwrap().probe.mxq;
            let old = carriers.words(template).unwrap();
            let mxq = MxqFile::parse(&suite.files[&first.mxq]).unwrap();
            let words =
                decode_stream(&carriers::blob(&mxq, BlobKind::Instructions).unwrap().data).unwrap();
            assert_eq!(old.len(), words.len());
            let mac = words
                .iter()
                .position(|w| matches!(w.decode(), DecodedOp::MacExec { flags: 0, .. }))
                .unwrap();
            let DecodedOp::MacExec { regs, .. } = words[mac].decode() else {
                unreachable!()
            };
            let mode_word = words[..mac]
                .iter()
                .rposition(|w| matches!(w.decode(), DecodedOp::Movi { reg, .. } if reg == regs[6]))
                .unwrap();
            assert_eq!(words[mode_word].lo & 0xe000, mode);
            for (i, (a, b)) in old.iter().zip(words).enumerate() {
                assert_eq!(a.hi, b.hi);
                assert_eq!(
                    a.lo & if i == mode_word { !0xe000 } else { u32::MAX },
                    b.lo & if i == mode_word { !0xe000 } else { u32::MAX }
                );
            }
            assert_eq!(
                carriers::blob(base, BlobKind::Bootstrap).unwrap(),
                carriers::blob(&mxq, BlobKind::Bootstrap).unwrap()
            );
            let weights = &carriers::blob(&mxq, BlobKind::Weights).unwrap().data;
            let fields = 8 / bits;
            let stride = 64 / fields;
            for oc in 0..64 {
                for lane in 0..64 {
                    let value = (weights[lane * stride + oc / fields] >> (oc % fields * bits))
                        as usize
                        & ((1 << bits) - 1);
                    assert_eq!(
                        value,
                        if oc == lane {
                            1 << (oc / fields % bits)
                        } else {
                            0
                        }
                    );
                }
            }
            for (lane, entry) in case.iter().enumerate() {
                assert_eq!(entry.mxq, first.mxq);
                assert_eq!(entry.expected, None);
                let input = &suite.files[&entry.input];
                assert_eq!(input[lane], 4);
                assert_eq!(input.iter().copied().sum::<u8>(), 4);
            }
        }
    }
}
