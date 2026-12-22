// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! MLA100 rule 5 for u1 weight fills and replayed MACs.

use std::collections::BTreeSet;
use std::io::{self, Write};
use std::sync::LazyLock;

use mxcc_container::{BinBlob, BlobKind, Bundle, MxqFile, TailSection};
use mxcc_isa::{
    DEP_DMA_SYS_LOAD, Instruction, SRAM_GLOBAL_IMEM_BASE, SRAM_IMEM_BASE, decode_stream, silicon,
};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::dma::{DmaDecoded, DmaGeometry, DmaRegisters, decode_dma_op};
use crate::sram::{LOCAL_WEIGHT_END, LOCAL_WEIGHT_START, LocalSram};
use crate::timing::decode::decode_10_regs;

use super::{VmConfig, enforce_hardwired_regs, execute_branch_op, execute_scalar_op};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) enum Context {
    Straight,
    Target,
    Loop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
struct Fill {
    chunk: u32,
    lines: u32,
    src_stride: u32,
    dst_stride: u32,
    dst: u32,
    context: Context,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
struct Mac {
    opcode: u8,
    flags: u8,
    operands: [u32; 10],
    r48_to_r63: [u32; 16],
    context: Context,
}

type Pair = (Fill, Mac);
type ReplayGeometry = [u32; 8];

fn canonical_probe_geometry([op, m, k, r52, r53, r56, r60, r61]: ReplayGeometry) -> bool {
    // M=1 A16 loads alternating 64-channel tiles into two banks. With an odd tile
    // count the second bank contains one fewer 128-byte tile, so r56 holds K - 64.
    let odd_tile_bank = m == 1 && k % 128 == 64 && r56 == k - 64;
    op == 19
        && matches!(m, 1 | 32 | 64 | 128)
        && k >= 64
        && k.is_multiple_of(64)
        && r52 == 0
        && r60 == 64 * m
        && r61 == 64 * m
        && (r53 == 0 || r53 == 64 * m || r53 == 128 * m)
        && (r56 == 64 * m
            || r56 == 128 * m
            || r56 == m.saturating_mul(k)
            || r56 == m.saturating_mul(k) / 2
            || odd_tile_bank)
}

#[derive(Deserialize)]
struct CleanData {
    independent_pair: Pair,
    replay_geometries: BTreeSet<ReplayGeometry>,
}

static CLEAN: LazyLock<CleanData> = LazyLock::new(|| {
    let (_, data) = include_str!("../rule5_clean.txt")
        .split_once("\n\n")
        .expect("rule 5 clean data header");
    serde_json::from_str(data).expect("rule 5 clean data")
});

fn branch_contexts(insts: &[Instruction]) -> Vec<Context> {
    let mut contexts = vec![Context::Straight; insts.len()];
    let mut loops = Vec::new();
    for (i, word) in insts.iter().enumerate() {
        if !(word.hi == 0x6800_0000 || matches!(word.major_opcode(), 0x6a | 0x6b))
            || !word.lo.is_multiple_of(8)
        {
            continue;
        }
        let target = (word.lo / 8) as usize;
        if target < contexts.len() {
            contexts[target..(target + 2).min(insts.len())].fill(Context::Target);
        }
        if target < i {
            loops.push(target..=i);
        }
    }
    for interval in loops {
        contexts[interval].fill(Context::Loop);
    }
    contexts
}

/// Cache branch contexts while the core's instruction memory is resident.
#[derive(Clone, Debug, Default)]
pub(super) struct ImemContexts {
    generation: u64,
    contexts: Vec<Context>,
}

impl ImemContexts {
    pub(super) fn at(
        &mut self,
        sram: &LocalSram,
        core: &str,
        pc: u32,
    ) -> Result<Context, SimError> {
        let generation = sram.native_imem_generation(core, pc)?;
        if self.generation != generation {
            let insts: Vec<_> = (0..sram.imem_end_pc())
                .step_by(8)
                .map_while(|pc| sram.fetch_imem_word(core, pc).ok())
                .map(Instruction::from_le_bytes)
                .collect();
            self.contexts = branch_contexts(&insts);
            self.generation = generation;
        }
        Ok(self
            .contexts
            .get((pc / 8) as usize)
            .copied()
            .unwrap_or(Context::Straight))
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct State {
    open: Vec<Fill>,
    // A wait affects every earlier fill. Only the suffix can be independent.
    waited: usize,
}

impl State {
    pub(super) fn reset(&mut self) {
        self.open.clear();
        self.waited = 0;
    }

    pub(super) fn observe(
        &mut self,
        core: &str,
        pc: u32,
        word: Instruction,
        regs: &[u32; 64],
        context: impl FnOnce() -> Result<Context, SimError>,
        census: Option<&mut Census>,
    ) -> Result<(), SimError> {
        let Instruction { hi, lo } = word;
        let opcode = word.major_opcode();
        match opcode {
            0x00 | 0x02 | 0x04..=0x06 => {
                let wait = if matches!(opcode, 0x00 | 0x02) {
                    regs[(lo & 63) as usize] as u16
                } else {
                    lo as u16
                };
                if wait & DEP_DMA_SYS_LOAD != 0 {
                    self.waited = self.open.len();
                }
            }
            0x0c if (hi >> 21) & 7 == 1 => match decode_dma_op(core, pc, hi, lo, regs, false)? {
                DmaDecoded::Sync { .. } => self.reset(),
                DmaDecoded::Transfer2d {
                    bank_src, bank_dst, ..
                } if bank_src >= 8 && bank_dst < 8 => {
                    let dma = DmaGeometry::resolve(DmaRegisters::decode(hi, lo), regs);
                    if dma.lines != 0 && dma.dst < LOCAL_WEIGHT_END {
                        let extent = u64::from(dma.lines - 1) * u64::from(dma.dst_stride)
                            + u64::from(dma.len);
                        if extent != 0
                            && u64::from(dma.dst) + extent > u64::from(LOCAL_WEIGHT_START)
                        {
                            self.open.push(Fill {
                                chunk: dma.len,
                                lines: dma.lines,
                                src_stride: dma.src_stride,
                                dst_stride: dma.dst_stride,
                                dst: dma.dst,
                                context: context()?,
                            });
                        }
                    }
                }
                _ => {}
            },
            0x6c => self.reset(),
            0x10..=0x13 => {
                let independent = &self.open[self.waited..];
                let replayed = regs[51] == 0;
                if !replayed && independent.is_empty() && census.is_none() {
                    return Ok(());
                }
                let (operands, flags) = decode_10_regs(hi, lo);
                let operands = operands.map(|index| regs[index]);
                let geometry = [
                    u32::from(opcode),
                    operands[1],
                    operands[5],
                    regs[52],
                    regs[53],
                    regs[56],
                    regs[60],
                    regs[61],
                ];
                let unsupported = |detail| SimError::UnsupportedSubOp {
                    core: core.into(),
                    pc,
                    unit: "MAC",
                    detail,
                    raw_hi: hi,
                    raw_lo: lo,
                };
                let allow_canonical_new = std::env::var_os("MXCC_ALLOW_NEW_RULE5B")
                    .is_some_and(|v| v == "1")
                    && canonical_probe_geometry(geometry);
                if census.is_none()
                    && replayed
                    && !CLEAN.replay_geometries.contains(&geometry)
                    && !allow_canonical_new
                {
                    return Err(unsupported(format!(
                        "rule 5b replay geometry {geometry:x?} has no clean silicon precedent"
                    )));
                }
                if census.is_some() || !independent.is_empty() {
                    let mac = Mac {
                        opcode,
                        flags,
                        operands,
                        r48_to_r63: std::array::from_fn(|i| regs[i + 48]),
                        context: context()?,
                    };
                    if let Some(census) = census {
                        census.macs.insert(mac);
                        if replayed {
                            census.replay_geometries.insert(geometry);
                        }
                        census
                            .pairs
                            .extend(self.open.iter().map(|&fill| (fill, mac)));
                        census
                            .independent_pairs
                            .extend(independent.iter().map(|&fill| (fill, mac)));
                    } else if let Some(&fill) = independent
                        .iter()
                        .find(|&&fill| (fill, mac) != CLEAN.independent_pair)
                    {
                        return Err(unsupported(format!(
                            "rule 5a independent u1 weight fill {fill:x?} at MAC {mac:x?} has no clean silicon precedent"
                        )));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn blobs(bundle: &Bundle) -> impl Iterator<Item = (&BinBlob, Option<u32>, String)> {
    let inb = match &bundle.tail {
        TailSection::V7Rlc(_) => &[][..],
        TailSection::V8InbIvg { inb, .. } => inb.as_slice(),
    };
    bundle
        .blobs
        .iter()
        .enumerate()
        .map(|(i, blob)| (blob, None, format!("@BIN[{i}]")))
        .chain(
            inb.iter()
                .enumerate()
                .map(|(i, entry)| (&entry.blob, Some(entry.variant_id), format!("@INB[{i}]"))),
        )
}

/// Instruction streams in both v7 bundles and v8 inline variants.
pub fn instruction_blobs(mxq: &MxqFile) -> impl Iterator<Item = &BinBlob> {
    mxq.bundles
        .iter()
        .flat_map(blobs)
        .map(|(blob, _, _)| blob)
        .filter(|blob| blob.kind == BlobKind::Instructions)
}

#[derive(Clone)]
struct Entry {
    pc: u32,
    regs: [u32; 64],
    state: State,
    unresolved: u64,
}

impl Entry {
    fn reset() -> Self {
        let mut regs = [0; 64];
        enforce_hardwired_regs(&mut regs);
        Self {
            pc: 0,
            regs,
            state: State::default(),
            unresolved: 0,
        }
    }

    fn standalone(global: bool) -> Self {
        // Without the FF14, the DDR offset and page count are unknown.
        // Do not follow branches or construct descriptors from reset values.
        Self {
            pc: 56,
            unresolved: if global { 0xf << 2 } else { 0xf << 6 },
            ..Self::reset()
        }
    }
}

struct Load {
    address: u64,
    bytes: u64,
    entry: Entry,
}

/// Check rule 5 for a standalone FF40 using the standard entry points.
/// Use `crate::validate_container` to resolve the actual bootstrap state.
pub fn validate_stream(insts: &[Instruction]) -> Result<(), String> {
    if silicon::has_cold_entry(insts) {
        inspect_entry(
            insts,
            Entry::standalone(silicon::is_controller(insts)),
            None,
            None,
        )
        .map_err(|e| format!("cold entry: {e}"))?;
    }
    inspect_entry(insts, Entry::reset(), None, None).map_err(|e| format!("warm entry: {e}"))?;
    Ok(())
}

/// Trace each FF14 until it replaces IMEM. Match the DDR source within the same
/// bundle and variant. A controller starts its local workers at word zero.
pub(crate) fn inspect_bundle(
    bundle: &Bundle,
    mut census: Option<&mut Census>,
    mut error: impl FnMut(String, String),
) {
    let mut loads = Vec::new();
    for (blob, variant, location) in blobs(bundle).filter(|(b, _, _)| b.kind == BlobKind::Bootstrap)
    {
        let Ok(words) = decode_stream(&blob.data) else {
            error(location, "invalid bootstrap stream".into());
            continue;
        };
        let global = blob
            .locs
            .iter()
            .any(|loc| loc.npu_addr as u32 & 0x0fff_ffff == SRAM_GLOBAL_IMEM_BASE);
        if census.is_none() {
            silicon::validate_stream(&words, true, global, |i, msg| {
                error(format!("{location}[word {i}]"), msg)
            });
        }
        match inspect_entry(&words, Entry::reset(), Some(global), census.as_deref_mut()) {
            Ok(Some(load)) => loads.push((variant, location, load, false)),
            Ok(None) => error(location, "bootstrap did not load IMEM".into()),
            Err(e) => error(location, format!("bootstrap entry: {e}")),
        }
    }
    for (blob, variant, location) in
        blobs(bundle).filter(|(b, _, _)| b.kind == BlobKind::Instructions)
    {
        let Ok(words) = decode_stream(&blob.data) else {
            error(location, "invalid instruction stream".into());
            continue;
        };
        let global = silicon::is_controller(&words);
        let mut check = |label: &str, entry: Entry| {
            if census.is_none() {
                silicon::validate_entry(
                    &words,
                    (entry.pc / 8) as usize,
                    (entry.unresolved == 0).then_some(&entry.regs),
                    global,
                    |i, msg| {
                        error(
                            format!("{location}[word {i}]"),
                            format!("{label} entry: {msg}"),
                        )
                    },
                );
            }
            if let Err(e) = inspect_entry(&words, entry, None, census.as_deref_mut()) {
                error(location.clone(), format!("{label} entry: {e}"));
            }
        };
        let mut has_bootstrap = false;
        for (boot_variant, _, load, matched) in &mut loads {
            if (boot_variant.is_none() || variant.is_none() || *boot_variant == variant)
                && blob.locs.iter().any(|loc| loc.npu_addr == load.address)
                && load.bytes >= blob.data.len() as u64
                && (load.entry.pc as usize) < blob.data.len()
            {
                *matched = true;
                has_bootstrap = true;
                check("cold", load.entry.clone());
            }
        }
        if !has_bootstrap && silicon::has_cold_entry(&words) {
            check("cold", Entry::standalone(global));
        }
        check("warm", Entry::reset());
    }
    for (_, location, load, matched) in loads {
        if !matched {
            error(
                location,
                format!(
                    "no complete instruction stream for IMEM load at {:#x}, entry PC {:#x}",
                    load.address, load.entry.pc
                ),
            );
        }
    }
}

fn inspect_entry(
    insts: &[Instruction],
    entry: Entry,
    bootstrap: Option<bool>,
    mut census: Option<&mut Census>,
) -> Result<Option<Load>, SimError> {
    if bootstrap.is_none()
        && !insts
            .iter()
            .any(|word| matches!(word.major_opcode(), 0x10..=0x13))
    {
        return Ok(None);
    }
    let core = if bootstrap.is_some() {
        "FF14 bootstrap"
    } else {
        "FF40 stream"
    };
    let contexts = branch_contexts(insts);
    let Entry {
        mut pc,
        mut regs,
        mut state,
        mut unresolved,
    } = entry;
    // Stop malformed bootstraps that loop forever before loading the program.
    let mut boot_states = std::collections::BTreeMap::new();
    let limit = VmConfig::default().max_steps_per_core;
    for _ in 0..limit {
        if bootstrap.is_some() && boot_states.insert(pc, regs) == Some(regs) {
            return Err(SimError::MalformedDescriptor {
                core: core.into(),
                pc,
                message: "bootstrap execution repeats without loading IMEM".into(),
            });
        }
        let i = (pc / 8) as usize;
        let &word = insts.get(i).ok_or_else(|| SimError::InvalidPc {
            core: core.into(),
            pc,
        })?;
        let Instruction { hi, lo } = word;
        let op = word.major_opcode();
        if unresolved != 0 {
            use mxcc_isa::scalar::{ScalarRegisters, branch_registers};
            let scalar = ScalarRegisters::decode(op, hi, lo);
            let unknown = |r: usize| unresolved & (1 << r) != 0;
            let invalid = match op {
                0x00 | 0x02 => unknown((lo & 63) as usize),
                0x0c if (hi >> 21) & 7 == 1 => DmaRegisters::decode(hi, lo)
                    .indices()
                    .into_iter()
                    .any(unknown),
                0x10..=0x13 => decode_10_regs(hi, lo).0.into_iter().any(unknown),
                0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d => {
                    unknown(scalar.src) || unknown(scalar.src2)
                }
                0x6a | 0x6b => branch_registers(hi).into_iter().any(unknown),
                _ => false,
            };
            if invalid {
                return Err(SimError::MalformedDescriptor {
                    core: core.into(),
                    pc,
                    message: "rule 5 needs the bootstrap register values".into(),
                });
            }
            if matches!(op, 0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d) {
                unresolved &= !(1 << scalar.dst);
                if matches!(op, 0x24 | 0x2c) {
                    unresolved &= !(1 << scalar.dst_hi);
                }
            }
        }
        state.observe(
            core,
            pc,
            word,
            &regs,
            || Ok(contexts[i]),
            census.as_deref_mut(),
        )?;
        match op {
            0x7c => return Ok(None),
            0x0c if bootstrap.is_some() => {
                let global = bootstrap == Some(true);
                if let DmaDecoded::Transfer2d {
                    bank_src, bank_dst, ..
                } = decode_dma_op(core, pc, hi, lo, &regs, global)?
                {
                    let dma = DmaGeometry::resolve(DmaRegisters::decode(hi, lo), &regs);
                    let imem = if global {
                        SRAM_GLOBAL_IMEM_BASE
                    } else {
                        SRAM_IMEM_BASE
                    };
                    if bank_src < 8
                        || bank_dst != u8::from(global)
                        || dma.dst != imem
                        || dma.lines == 0
                        || dma.len == 0
                        || (dma.lines > 1
                            && (dma.src_stride != dma.len || dma.dst_stride != dma.len))
                    {
                        return Err(SimError::MalformedDescriptor {
                            core: core.into(),
                            pc,
                            message: "expected contiguous DDR to IMEM bootstrap load".into(),
                        });
                    }
                    return Ok(Some(Load {
                        address: (u64::from(bank_src) << 32) | u64::from(dma.src),
                        bytes: u64::from(dma.len) * u64::from(dma.lines),
                        entry: Entry {
                            pc: pc + 8,
                            regs,
                            state,
                            unresolved,
                        },
                    }));
                }
            }
            0x68 | 0x6a | 0x6b => {
                pc = execute_branch_op(core, pc, op, hi, lo, &regs)?;
                continue;
            }
            0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d => {
                execute_scalar_op(core, pc, op, hi, lo, &mut regs)?;
                enforce_hardwired_regs(&mut regs);
            }
            0x00 if hi == 0 && lo == 0 => {
                return Err(SimError::ZeroPadExecuted {
                    core: core.into(),
                    pc,
                });
            }
            0x00 | 0x02 | 0x04..=0x06 | 0x08 | 0x0c | 0x10..=0x1b | 0x6c | 0x70 | 0x77 => {}
            _ => {
                return Err(SimError::UnknownOpcode {
                    core: core.into(),
                    pc,
                    opcode: op,
                    raw_words: [lo, hi],
                });
            }
        }
        pc += 8;
    }
    Err(SimError::StepLimitExceeded {
        core: core.into(),
        pc,
        limit,
    })
}

/// Rule 5 keys observed together in an executed stream, for corpus audits.
#[derive(Default)]
pub struct Census {
    macs: BTreeSet<Mac>,
    pairs: BTreeSet<Pair>,
    independent_pairs: BTreeSet<Pair>,
    replay_geometries: BTreeSet<ReplayGeometry>,
}

impl Census {
    pub fn inspect(&mut self, mxq: &MxqFile) -> Result<(), String> {
        if instruction_blobs(mxq).next().is_none() {
            return Err("missing instruction streams".into());
        }
        for bundle in &mxq.bundles {
            let mut errors = Vec::new();
            inspect_bundle(bundle, Some(self), |loc, err| {
                errors.push(format!("{loc}: {err}"))
            });
            if !errors.is_empty() {
                return Err(errors.join(", "));
            }
        }
        Ok(())
    }

    pub fn summary(&self) -> String {
        format!(
            "{} independent pairs, {} replay geometries, {} MAC keys, {} open-fill pairs",
            self.independent_pairs.len(),
            self.replay_geometries.len(),
            self.macs.len(),
            self.pairs.len()
        )
    }

    fn require_superset(&self, previous: &CleanData) -> io::Result<()> {
        let mut dropped = Vec::new();
        if !self.independent_pairs.contains(&previous.independent_pair) {
            dropped.push(format!("independent pair {:?}", previous.independent_pair));
        }
        for geometry in previous
            .replay_geometries
            .difference(&self.replay_geometries)
        {
            dropped.push(format!("replay geometry {geometry:?}"));
        }
        if !dropped.is_empty() {
            return Err(io::Error::other(format!(
                "refusing to shrink clean data, would drop {}",
                dropped.join(", ")
            )));
        }
        Ok(())
    }

    /// Reject a replacement that drops keys from an existing output file.
    pub fn check_existing(&self, previous: &str) -> io::Result<()> {
        let data = previous
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n");
        self.require_superset(&serde_json::from_str(&data)?)
    }

    pub fn write_clean_data(&self, mut out: impl Write) -> io::Result<()> {
        self.require_superset(&CLEAN)?;
        if self.independent_pairs.len() != 1 {
            return Err(io::Error::other(format!(
                "expected the single clean W3b2 pair, observed {} independent pairs",
                self.independent_pairs.len()
            )));
        }
        let (fill, mac) = self.independent_pairs.first().unwrap();
        writeln!(out, "{{\n  \"independent_pair\": [")?;
        writeln!(out, "    {},", serde_json::to_string(fill)?)?;
        writeln!(out, "    {}\n  ],", serde_json::to_string(mac)?)?;
        writeln!(out, "  \"replay_geometries\": [")?;
        let mut geometries = self.replay_geometries.iter().peekable();
        while let Some(geometry) = geometries.next() {
            let comma = if geometries.peek().is_some() { "," } else { "" };
            writeln!(out, "    {}{comma}", serde_json::to_string(geometry)?)?;
        }
        writeln!(out, "  ]\n}}")
    }

    pub fn write_unseen(&self, clean: &Self, mut out: impl Write) -> io::Result<usize> {
        let mut count = 0;
        for mac in self.macs.difference(&clean.macs) {
            writeln!(out, "UNSEEN R5c MAC {mac:x?}")?;
            count += 1;
        }
        for pair in self.pairs.difference(&clean.pairs) {
            writeln!(out, "UNSEEN R5c (fill, MAC) {pair:x?}")?;
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_geometry_accepts_odd_a16_bank_length() {
        let geometry = [19, 1, 1856, 0, 0, 1792, 64, 64];
        assert!(canonical_probe_geometry(geometry));
        assert!(!CLEAN.replay_geometries.contains(&geometry));
        assert!(!canonical_probe_geometry([19, 1, 1856, 0, 0, 1728, 64, 64]));
        assert!(!canonical_probe_geometry([19, 1, 1920, 0, 0, 1856, 64, 64]));
        assert!(!canonical_probe_geometry([
            19, 64, 1856, 0, 0, 1792, 4096, 4096
        ]));
    }

    #[test]
    fn standalone_cold_branch_needs_the_bootstrap_registers() {
        let mut words = [Instruction::halt(); 10];
        words[0] = Instruction::branch(0, 8);
        words[6] = Instruction::branch_eq(1, 1, 8);
        words[7] = Instruction::branch_eq(6, 0, 8);
        words[8] = Instruction::mac_exec_10([0; 10], 0);
        assert!(
            validate_stream(&words)
                .unwrap_err()
                .contains("bootstrap register")
        );
        words[7] = Instruction::movi(6, 1);
        assert!(validate_stream(&words).unwrap_err().contains("rule 5b"));
    }

    #[test]
    fn clean_data_cannot_drop_or_replace_keys() {
        let mut census = Census::default();
        let mut bytes = Vec::new();
        let err = census.write_clean_data(&mut bytes).unwrap_err().to_string();
        assert!(err.contains("independent pair") && err.contains("replay geometry [19, 1, 256,"));
        assert!(bytes.is_empty());
        census.independent_pairs.insert(CLEAN.independent_pair);
        census.replay_geometries = CLEAN.replay_geometries.clone();
        census.write_clean_data(&mut bytes).unwrap();
        let mut existing: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        existing["replay_geometries"][0] = serde_json::json!([19, 1, 999, 0, 0, 128, 64, 64]);
        let err = census
            .check_existing(&existing.to_string())
            .unwrap_err()
            .to_string();
        assert!(err.contains("would drop replay geometry [19, 1, 999,"));
        assert!(census.check_existing("{").is_err());
    }
}
