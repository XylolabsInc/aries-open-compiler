// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Safety regression for the compiled LLM packs used as rule 5 precedent.
//! See docs/simulator.md for the required private pack inventory.

use std::collections::BTreeSet;
use std::fs::File;
use std::path::Path;

use mxcc_container::{BlobKind, IvgCond, MxqFile, TailSection};
use mxcc_ext::mxqpack::MxqPackReader;
use mxcc_sim::{AriesVm, VmConfig, VmMode};
use rayon::prelude::*;

#[path = "support/paths.rs"]
mod paths;
#[path = "support/rule5_packs.rs"]
mod support;
use support::{Result, pack_paths, ran_subgraphs, read_subgraph};

/// Totals for the reviewed 25-pack inventory. Every variant that ran must run cold
/// and then warm.
const EXPECTED_SUBGRAPHS: usize = 2341;
const EXPECTED_VARIANTS: usize = 3974;

/// Variants and the cold and warm dispatches that completed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    variants: usize,
    cold: usize,
    warm: usize,
}

impl std::ops::Add for Counts {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            variants: self.variants + other.variants,
            cold: self.cold + other.cold,
            warm: self.warm + other.warm,
        }
    }
}

fn vm_mode(mode_id: u32) -> Result<VmMode> {
    match mode_id {
        0x80 => Ok(VmMode::Single),
        0x83 => Ok(VmMode::Global4),
        0x84 => Ok(VmMode::Global8),
        _ => Err(format!("unsupported VM mode {mode_id:#x}").into()),
    }
}

fn run_variant(
    mxq: &MxqFile,
    mode: VmMode,
    variant_id: Option<u32>,
    rows: Option<usize>,
) -> Result<Counts> {
    let mut vm = AriesVm::new(VmConfig {
        mode,
        ..VmConfig::default()
    })?;
    let mut program = if let Some(rows) = rows {
        vm.load_mxq_variant(mxq, rows)?
    } else {
        vm.load_mxq(mxq)?
    };
    if program.selected_variant != variant_id {
        return Err(format!(
            "selected variant {:?}, expected {variant_id:?}",
            program.selected_variant
        )
        .into());
    }
    let inputs = program
        .inputs
        .iter()
        .map(|(desc, _)| {
            let len = desc
                .padded_shape
                .into_iter()
                .try_fold(1usize, |len, dim| len.checked_mul(dim as usize))
                .ok_or_else(|| format!("input {:?} padded shape overflows", desc.name))?;
            Ok(vec![0; len])
        })
        .collect::<Result<Vec<_>>>()?;
    let inputs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
    let mut counts = Counts {
        variants: 1,
        ..Counts::default()
    };
    for (phase, count) in [("cold", &mut counts.cold), ("warm", &mut counts.warm)] {
        vm.execute_loaded(&mut program, &inputs)
            .map_err(|err| format!("{phase}: {err}"))?;
        *count += 1;
    }
    Ok(counts)
}

fn verify_subgraph(mxq: &MxqFile) -> Result<Counts> {
    let [bundle] = mxq.bundles.as_slice() else {
        return Err("expected one bundle per MxqSubgraph".into());
    };
    match &bundle.tail {
        TailSection::V8InbIvg { inb, ivg } => {
            let mut covered = BTreeSet::new();
            let mut counts = Counts::default();
            for dispatch in ivg {
                let mode = vm_mode(dispatch.mode_id)?;
                for variant in &dispatch.variants {
                    let id = variant.variant_idx;
                    let rows = match variant.conds.as_slice() {
                        [] if id == 0 => None,
                        [
                            IvgCond {
                                cond_type: 3,
                                axis: 8193,
                                op: 5,
                                value,
                            },
                        ] if *value > 0 => Some(usize::try_from(*value)?),
                        _ => {
                            return Err(
                                format!("{} has unsupported conditions", variant.name).into()
                            );
                        }
                    };
                    if !covered.insert((dispatch.mode_id, id)) {
                        return Err(format!("duplicate {mode:?} variant {id}").into());
                    }
                    counts = counts
                        + run_variant(mxq, mode, Some(id), rows)
                            .map_err(|err| format!("{mode:?} {} ({id}): {err}", variant.name))?;
                }
            }
            for entry in inb {
                if entry.blob.locs.is_empty() {
                    return Err(
                        format!("@INB variant {} has no locations", entry.variant_id).into(),
                    );
                }
                for loc in &entry.blob.locs {
                    let mode_id = 0x80 | (loc.mode_mask & 0xf);
                    if !covered.contains(&(mode_id, entry.variant_id)) {
                        return Err(format!(
                            "@INB variant {} in mode {mode_id:#x} has no executed @IVG variant",
                            entry.variant_id
                        )
                        .into());
                    }
                }
            }
            if covered.is_empty() {
                return Err("no @IVG variants".into());
            }
            Ok(counts)
        }
        TailSection::V7Rlc(_) => {
            let modes: BTreeSet<_> = bundle
                .blobs
                .iter()
                .filter(|blob| blob.kind == BlobKind::Bootstrap)
                .flat_map(|blob| blob.locs.iter().map(|loc| 0x80 | (loc.mode_mask & 0xf)))
                .collect();
            if modes.is_empty() {
                return Err("no MXQv7 bootstraps".into());
            }
            let mut counts = Counts::default();
            for &id in &modes {
                let mode = vm_mode(id)?;
                counts = counts
                    + run_variant(mxq, mode, None, None)
                        .map_err(|err| format!("{mode:?}: {err}"))?;
            }
            Ok(counts)
        }
    }
}

fn verify_pack(path: &Path) -> Result<(usize, Counts)> {
    let pack = MxqPackReader::from_file(File::open(path)?)?;
    let names = ran_subgraphs(path, &pack)?;
    let counts = names
        .par_iter()
        .map(|&(name, ran)| -> Result<Counts> {
            let mxq = read_subgraph(&pack, name, ran)?;
            verify_subgraph(&mxq).map_err(|err| format!("{name}: {err}").into())
        })
        .try_reduce(Counts::default, |a, b| Ok(a + b))?;
    println!(
        "{}: subgraphs={} variants={} cold={} warm={}",
        path.display(),
        names.len(),
        counts.variants,
        counts.cold,
        counts.warm
    );
    Ok((names.len(), counts))
}

#[test]
fn compiled_packs_cold_and_warm() -> Result<()> {
    let Some(paths) = pack_paths()? else {
        use std::io::Write;
        writeln!(
            std::io::stderr().lock(),
            "SKIP MLA100 rule 5 pack gate: MLA100_RULE5_PACKS is unset"
        )?;
        return Ok(());
    };
    let mut subgraphs = 0;
    let mut total = Counts::default();
    for path in &paths {
        let (graphs, counts) =
            verify_pack(path).map_err(|err| format!("{}: {err}", path.display()))?;
        subgraphs += graphs;
        total = total + counts;
    }
    println!(
        "PACKS={} subgraphs={subgraphs} variants={} cold={} warm={} faults=0",
        paths.len(),
        total.variants,
        total.cold,
        total.warm
    );
    let expected = Counts {
        variants: EXPECTED_VARIANTS,
        cold: EXPECTED_VARIANTS,
        warm: EXPECTED_VARIANTS,
    };
    if (subgraphs, total) != (EXPECTED_SUBGRAPHS, expected) {
        return Err(format!(
            "pack gate ran {subgraphs} subgraphs and {total:?}, expected \
             {EXPECTED_SUBGRAPHS} subgraphs and {expected:?}"
        )
        .into());
    }
    Ok(())
}

#[test]
fn pack_gate_rejects_short_and_repeated_lists() -> Result<()> {
    use std::ffi::OsStr;
    use support::{REQUIRED_PACKS, parse_pack_paths};

    assert!(parse_pack_paths(OsStr::new("one.mxqpack")).is_err());
    let repeated = std::env::join_paths(["one.mxqpack"; REQUIRED_PACKS])?;
    assert!(parse_pack_paths(&repeated).is_err());
    let complete = std::env::join_paths((0..REQUIRED_PACKS).map(|i| format!("pack-{i}.mxqpack")))?;
    assert_eq!(parse_pack_paths(&complete)?.len(), REQUIRED_PACKS);
    Ok(())
}

#[test]
#[ignore = "requires the full rule 5 pack inventory"]
fn compiled_packs_cold_and_warm_required() -> Result<()> {
    std::env::var_os("MLA100_RULE5_PACKS").ok_or("set MLA100_RULE5_PACKS")?;
    compiled_packs_cold_and_warm()
}
