// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! MLA100 rule 5 for u1 weight fills and replayed MACs.

use std::collections::BTreeSet;
use std::io::{self, Write};
use std::sync::{LazyLock, Mutex, PoisonError};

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
/// `[opcode, M, K, r52, r53, r56, r60, r61]` of a replayed MAC.
pub type ReplayGeometry = [u32; 8];

/// Core mode a stream ran in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplayMode {
    Single,
    Global4,
    Global8,
    /// The receipt does not name the mode. An entry like this clears no program.
    Unknown,
}

impl ReplayMode {
    /// Mode nibble of a container location.
    fn from_mask(mode_mask: u32) -> Self {
        match mode_mask & 0xf {
            0 => Self::Single,
            3 => Self::Global4,
            4 => Self::Global8,
            _ => Self::Unknown,
        }
    }
}

/// What rule 5b needs a silicon precedent for. A clean run in one core mode or width says nothing
/// about another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(from = "ReplayTuple", into = "ReplayTuple")]
pub struct ReplayKey {
    pub mode: ReplayMode,
    /// Weight, input and output bits. 0 means the receipt does not name the width, or, for the
    /// weights, the resident `regs[6]` code 11.
    pub widths: [u8; 3],
    pub geometry: ReplayGeometry,
}

/// `[mode, weight bits, input bits, output bits, geometry]`, the form in `rule5_clean.txt`.
type ReplayTuple = (ReplayMode, u8, u8, u8, ReplayGeometry);

impl From<ReplayTuple> for ReplayKey {
    fn from((mode, w, a, o, geometry): ReplayTuple) -> Self {
        Self {
            mode,
            widths: [w, a, o],
            geometry,
        }
    }
}

impl From<ReplayKey> for ReplayTuple {
    fn from(key: ReplayKey) -> Self {
        let [w, a, o] = key.widths;
        (key.mode, w, a, o, key.geometry)
    }
}

/// Activation widths from the plane distances in r63: input in the low half, output in the high.
fn activation_bits(r63: u32) -> [u8; 2] {
    [r63 & 0xffff, r63 >> 16].map(|distance| if distance == 0 { 8 } else { 16 })
}

fn weight_bits(reg6: u32) -> u8 {
    [8, 4, 2, 0][(reg6 >> 14 & 3) as usize]
}

#[derive(Deserialize)]
struct CleanData {
    independent_pair: Pair,
    replays: BTreeSet<ReplayKey>,
}

static CLEAN: LazyLock<CleanData> = LazyLock::new(|| {
    let (_, data) = include_str!("../rule5_clean.txt")
        .split_once("\n\n")
        .expect("rule 5 clean data header");
    serde_json::from_str(data).expect("rule 5 clean data")
});

/// Replays from card runs of whole packs and later probes, which the census does not read.
static CARD_RUNS: LazyLock<BTreeSet<ReplayKey>> = LazyLock::new(|| {
    let (_, data) = include_str!("../rule5_card_runs.txt")
        .split_once("\n\n")
        .expect("rule 5 card run header");
    serde_json::from_str(data).expect("rule 5 card run data")
});

/// Whether this replay has a clean card run with an exactly compared output.
fn has_precedent(key: &ReplayKey) -> bool {
    CLEAN.replays.contains(key) || CARD_RUNS.contains(key)
}

/// Say once per shape that a replay let through by `MXCC_ALLOW_NEW_RULE5B=1` is unproven.
fn warn_unproven(key: ReplayKey) {
    static WARNED: Mutex<BTreeSet<ReplayKey>> = Mutex::new(BTreeSet::new());
    let mut warned = WARNED.lock().unwrap_or_else(PoisonError::into_inner);
    if warned.insert(key) {
        eprintln!("{}", unproven_message(&key));
    }
}

fn unproven_message(key: &ReplayKey) -> String {
    let [w, a, o] = key.widths;
    let [_, rows, inputs, ..] = key.geometry;
    let mode = match key.mode {
        ReplayMode::Unknown => "an unnamed core mode".into(),
        mode => format!("{mode:?}"),
    };
    format!(
        "warning: a multiply with M={rows}, K={inputs}, W{w} A{a} O{o} in {mode} has no recorded clean run on an MLA100. It can hang the card until a power cycle (MXCC_ALLOW_NEW_RULE5B=1, replay {:?})",
        key.geometry
    )
}

/// Let every test of this process compile and run replays without a card precedent. Only for tests
/// of quantization, packing and numerics on small synthetic shapes.
#[cfg(any(test, feature = "test-numerics"))]
#[doc(hidden)]
pub fn allow_unproven_replays_in_tests() {
    UNPROVEN_REPLAYS.store(true, std::sync::atomic::Ordering::Relaxed);
}

static UNPROVEN_REPLAYS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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
    /// The stream itself has written `r54`.
    region_written: bool,
}

/// Where a word sits: the core modes its stream runs in, its core and its address. An empty mode
/// list means the caller has only the instruction words; such a stream needs a precedent in any
/// known mode.
#[derive(Clone, Copy)]
pub(super) struct Site<'a> {
    pub modes: &'a [ReplayMode],
    pub core: &'a str,
    pub pc: u32,
}

impl State {
    pub(super) fn reset(&mut self) {
        self.open.clear();
        self.waited = 0;
    }

    /// `r54` names the SRAM region of a DMA and keeps its value into the next warm call. In every
    /// program that ran, a stream that wrote `r54` had it outside activation SRAM again when it
    /// drained the stores (`u5` sync) and rang the doorbell. One that did not is unproven.
    pub(super) fn check_region(
        &mut self,
        core: &str,
        pc: u32,
        word: Instruction,
        regs: &[u32; 64],
    ) -> Result<(), SimError> {
        const ACTIVATION_END: u32 = 0x0060_0000;
        let Instruction { hi, lo } = word;
        let op = word.major_opcode();
        let scalar = mxcc_isa::scalar::ScalarRegisters::decode(op, hi, lo);
        match op {
            0x24 | 0x2c if scalar.dst_hi == 54 => self.region_written = true,
            0x20 | 0x24 | 0x2c | 0x2e | 0x48 | 0x49 | 0x4c | 0x4d if scalar.dst == 54 => {
                self.region_written = true;
            }
            0x0c if self.region_written && regs[54] < ACTIVATION_END => {
                let doorbell = (hi >> 21) & 7 == 1
                    && regs[usize::from(DmaRegisters::decode(hi, lo).dst)]
                        == mxcc_isa::SRAM_DONE_DOORBELL;
                if doorbell || word == Instruction::dma_sync(5) {
                    return Err(SimError::MalformedDescriptor {
                        core: core.into(),
                        pc,
                        message: format!(
                            "{} with r54=0x{:08x} in activation SRAM never ran on the card",
                            if doorbell { "doorbell" } else { "u5 sync" },
                            regs[54]
                        ),
                    });
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn observe(
        &mut self,
        Site { modes, core, pc }: Site<'_>,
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
                // The low two bits belong to the first register's number and say nothing about the
                // shape. The recorded replays have both set.
                let opcode = opcode | 3;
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
                // Both the runtime width bits and r63 name the activation widths, so a replay whose two
                // disagree has no key.
                let [a, o] = activation_bits(regs[63]);
                if census.is_none() && replayed {
                    let width_bits = u32::from(o == 16) << 12 | u32::from(a == 16) << 13;
                    if operands[0] & 0xb000 != width_bits {
                        return Err(unsupported(format!(
                            "rule 5b replay with regs[0]=0x{:08x} and r63=0x{:08x} disagreeing on the activation widths",
                            operands[0], regs[63]
                        )));
                    }
                    // Only the A8 input shifts ran on a replay, single-core (b14s, b14p, b14x, a8s),
                    // so no other shifted replay may borrow a plain replay's precedent.
                    let shifts = (operands[0] & 0x4000 != 0, operands[9] & 0xf800 != 0);
                    let ran = match (shifts, [weight_bits(operands[6]), a, o]) {
                        ((false, false), _) => true,
                        ((true, false), [4, 8, 16]) => geometry[1..3] == [8, 64],
                        ((false, true), [2, 8, 8]) => geometry[1..3] == [1, 256],
                        _ => false,
                    };
                    let single = modes.iter().all(|&mode| mode == ReplayMode::Single);
                    if !ran || (shifts != (false, false) && !single) {
                        return Err(unsupported(
                            "rule 5b replay with an input shift has no clean silicon precedent"
                                .into(),
                        ));
                    }
                }
                let widths = [weight_bits(operands[6]), a, o];
                let allow_canonical_new = widths[0] != 0
                    && !modes.contains(&ReplayMode::Unknown)
                    && std::env::var_os("MXCC_ALLOW_NEW_RULE5B").is_some_and(|v| v == "1")
                    && {
                        let [op, m, k, r52, r53, r56, r60, r61] = geometry;
                        op == 19
                            && matches!(m, 1 | 32 | 64 | 128)
                            && k >= 64
                            && k % 64 == 0
                            && r52 == 0
                            && r60 == 64 * m
                            && r61 == 64 * m
                            && (r53 == 0 || r53 == 64 * m || r53 == 128 * m)
                            && (r56 == 64 * m
                                || r56 == 128 * m
                                || r56 == m.saturating_mul(k)
                                || r56 == m.saturating_mul(k) / 2
                                // An odd tile count leaves its last tile to a pass of its own.
                                || (k % 128 == 64 && r56 == m.saturating_mul(k - 64)))
                    };
                let key = |mode| ReplayKey {
                    mode,
                    widths,
                    geometry,
                };
                let unproven_ok = UNPROVEN_REPLAYS.load(std::sync::atomic::Ordering::Relaxed);
                if census.is_none() && replayed && !unproven_ok {
                    let clean = |mode| has_precedent(&key(mode));
                    let known = [ReplayMode::Single, ReplayMode::Global4, ReplayMode::Global8];
                    let precedent = if modes.is_empty() {
                        known.into_iter().any(clean)
                    } else {
                        modes.iter().all(|&m| m != ReplayMode::Unknown && clean(m))
                    };
                    if !precedent && allow_canonical_new {
                        // Bare instruction words name no mode.
                        let named = if modes.is_empty() {
                            &[ReplayMode::Unknown]
                        } else {
                            modes
                        };
                        for &mode in named.iter().filter(|&&mode| !clean(mode)) {
                            warn_unproven(key(mode));
                        }
                    } else if !precedent {
                        return Err(unsupported(format!(
                            "rule 5b replay geometry {geometry:x?} with W/A/O bits {widths:?} in {modes:?} has no clean silicon precedent"
                        )));
                    }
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
                            census.replays.extend(modes.iter().map(|&m| key(m)));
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

/// Check rule 5 for a standalone FF40 using the standard entry points. The words alone do not name
/// the core mode, so a replay passes with a precedent in any mode: this is not a card safety check.
/// Use `crate::validate_container` to resolve the actual bootstrap state.
pub fn validate_stream(insts: &[Instruction]) -> Result<(), String> {
    if silicon::has_cold_entry(insts) {
        inspect_entry(
            insts,
            Entry::standalone(silicon::is_controller(insts)),
            &[],
            None,
            None,
        )
        .map_err(|e| format!("cold entry: {e}"))?;
    }
    inspect_entry(insts, Entry::reset(), &[], None, None)
        .map_err(|e| format!("warm entry: {e}"))?;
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
        match inspect_entry(
            &words,
            Entry::reset(),
            &blob_modes(blob),
            Some(global),
            census.as_deref_mut(),
        ) {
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
        let modes = blob_modes(blob);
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
            if let Err(e) = inspect_entry(&words, entry, &modes, None, census.as_deref_mut()) {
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

/// Core modes a blob is placed for, without repeats. A blob without a location is unknown.
fn blob_modes(blob: &BinBlob) -> Vec<ReplayMode> {
    let modes: BTreeSet<_> = blob
        .locs
        .iter()
        .map(|loc| ReplayMode::from_mask(loc.mode_mask))
        .collect();
    if modes.is_empty() {
        return vec![ReplayMode::Unknown];
    }
    modes.into_iter().collect()
}

fn inspect_entry(
    insts: &[Instruction],
    entry: Entry,
    modes: &[ReplayMode],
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
        if census.is_none() {
            state.check_region(core, pc, word, &regs)?;
        }
        state.observe(
            Site { modes, core, pc },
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
    replays: BTreeSet<ReplayKey>,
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

    /// Replayed MACs seen here.
    pub fn replays(&self) -> &BTreeSet<ReplayKey> {
        &self.replays
    }

    /// Replayed MACs seen here that the compiled clean data does not clear.
    pub fn replays_without_precedent(&self) -> impl Iterator<Item = &ReplayKey> {
        self.replays.iter().filter(|key| !has_precedent(key))
    }

    pub fn summary(&self) -> String {
        format!(
            "{} independent pairs, {} replay keys, {} MAC keys, {} open-fill pairs",
            self.independent_pairs.len(),
            self.replays.len(),
            self.macs.len(),
            self.pairs.len()
        )
    }

    fn require_superset(&self, previous: &CleanData) -> io::Result<()> {
        let mut dropped = Vec::new();
        if !self.independent_pairs.contains(&previous.independent_pair) {
            dropped.push(format!("independent pair {:?}", previous.independent_pair));
        }
        for key in previous.replays.difference(&self.replays) {
            // A receipt that names the mode and widths replaces an unknown entry.
            let named = key.mode == ReplayMode::Unknown
                && self
                    .replays
                    .iter()
                    .any(|k| k.mode != ReplayMode::Unknown && k.geometry == key.geometry);
            if !named {
                dropped.push(format!("replay {key:?}"));
            }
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
        writeln!(out, "  \"replays\": [")?;
        let mut keys = self.replays.iter().peekable();
        while let Some(key) = keys.next() {
            let comma = if keys.peek().is_some() { "," } else { "" };
            writeln!(out, "    {}{comma}", serde_json::to_string(key)?)?;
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
    fn card_runs_name_their_mode_and_add_to_the_census() {
        assert!(!CARD_RUNS.is_empty());
        for key in &*CARD_RUNS {
            assert_ne!(key.mode, ReplayMode::Unknown, "{key:?}");
            assert!(!CLEAN.replays.contains(key), "listed twice: {key:?}");
        }
    }

    #[test]
    fn unproven_replays_name_their_shape_and_the_risk() {
        for (mode, named) in [
            (ReplayMode::Global8, "Global8"),
            (ReplayMode::Unknown, "an unnamed core mode"),
        ] {
            let message = unproven_message(&ReplayKey {
                mode,
                widths: [4, 16, 16],
                geometry: [19, 1, 22_016, 0, 128, 128, 64, 64],
            });
            assert!(message.contains(&format!(
                "M=1, K=22016, W4 A16 O16 in {named} has no recorded clean run on an MLA100"
            )));
            assert!(message.contains("can hang the card"));
        }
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
    fn a_precedent_clears_only_its_own_mode_and_widths() {
        let clean = CLEAN
            .replays
            .iter()
            .find(|k| k.mode != ReplayMode::Unknown && k.widths[0] == 8)
            .expect("a known replay");
        let [opcode, m, k, r52, r53, r56, r60, r61] = clean.geometry;
        let check = |modes: &[ReplayMode], [w, a, o]: [u8; 3]| {
            let mut regs = [0; 64];
            (regs[2], regs[3]) = (m, k);
            regs[4] = if w == 4 { 0x4000 } else { 0 };
            [regs[52], regs[53], regs[56], regs[60], regs[61]] = [r52, r53, r56, r60, r61];
            regs[63] = u32::from(a == 16) | u32::from(o == 16) << 16;
            regs[5] = u32::from(o == 16) << 12 | u32::from(a == 16) << 13;
            let mut word = Instruction::mac_exec_10([5, 2, 0, 0, 0, 3, 4, 0, 0, 0], 0);
            word.hi = word.hi & 0x00ff_ffff | opcode << 24;
            let straight = || Ok(Context::Straight);
            let site = Site {
                modes,
                core: "test",
                pc: 0,
            };
            State::default().observe(site, word, &regs, straight, None)
        };
        let mut refused = 0;
        for mode in [
            ReplayMode::Single,
            ReplayMode::Global4,
            ReplayMode::Global8,
            ReplayMode::Unknown,
        ] {
            for widths in [[8, 8, 8], [8, 8, 16], [8, 16, 16], [4, 8, 8], [4, 16, 16]] {
                let key = ReplayKey {
                    mode,
                    widths,
                    geometry: clean.geometry,
                };
                let expected = mode != ReplayMode::Unknown && has_precedent(&key);
                refused += usize::from(!expected);
                assert_eq!(check(&[mode], widths).is_ok(), expected, "{key:?}");
            }
        }
        assert!(refused > 0);
        assert!(check(&[clean.mode], clean.widths).is_ok());
        assert!(check(&[], clean.widths).is_ok());
        assert!(check(&[clean.mode, ReplayMode::Unknown], clean.widths).is_err());
    }

    #[test]
    fn the_done_region_must_leave_activation_sram() {
        let run = |region: Option<u32>, last: Instruction| {
            let mut state = State::default();
            let mut regs = [0; 64];
            regs[2] = mxcc_isa::SRAM_DONE_DOORBELL;
            let load = region.map(|value| Instruction::movi(54, value));
            for word in load.into_iter().chain([last]) {
                state.check_region("test", 0, word, &regs)?;
                if word.major_opcode() == 0x20 {
                    regs[54] = word.lo;
                }
            }
            Ok::<_, SimError>(())
        };
        let doorbell = mxcc_isa::finish_single()[5];
        for last in [Instruction::dma_sync(5), doorbell] {
            run(None, last).unwrap();
            run(Some(0x0060_0040), last).unwrap();
            for inside in [0, mxcc_isa::SRAM_ACT_1A, 0x005f_ffc0] {
                assert!(run(Some(inside), last).is_err(), "{inside:x}");
            }
        }
        // Other syncs ran with r54 in activation SRAM.
        for unit in [0, 1, 3, 4] {
            run(Some(0), Instruction::dma_sync(unit)).unwrap();
        }
    }

    #[test]
    fn register_numbers_do_not_change_a_replay() {
        let clean = CARD_RUNS
            .iter()
            .find(|k| k.mode == ReplayMode::Global8 && k.widths == [8, 16, 16])
            .expect("a known replay");
        let [_, m, k, r52, r53, r56, r60, r61] = clean.geometry;
        let check = |[first, rows, inputs, weights]: [u8; 4], k| {
            let mut regs = [0; 64];
            regs[usize::from(first)] = 0x3000;
            regs[usize::from(rows)] = m;
            regs[usize::from(inputs)] = k;
            [regs[52], regs[53], regs[56], regs[60], regs[61]] = [r52, r53, r56, r60, r61];
            regs[63] = 0x0001_0001;
            let word =
                Instruction::mac_exec_10([first, rows, 0, 0, 0, inputs, weights, 0, 0, 0], 0);
            let site = Site {
                modes: &[ReplayMode::Global8],
                core: "test",
                pc: 0,
            };
            let straight = || Ok(Context::Straight);
            let result = State::default().observe(site, word, &regs, straight, None);
            (word.major_opcode(), result.is_ok())
        };
        for (registers, opcode) in [
            ([5, 2, 3, 4], 0x10),
            ([13, 21, 22, 23], 0x11),
            ([21, 9, 10, 11], 0x12),
            ([29, 2, 3, 4], 0x13),
        ] {
            assert_eq!(check(registers, k), (opcode, true));
            assert_eq!(check(registers, k + 64), (opcode, false));
        }
    }

    #[test]
    fn only_shifted_replays_that_ran_pass() {
        // regs[0] flags, regs[9], weight field, rows, K, r56, r63
        type Case = (u32, u32, u32, u32, u32, u32, u32);
        let check = |mode, (reg0, reg9, w, m, k, r56, r63): Case| {
            let mut regs = [0; 64];
            (regs[2], regs[3], regs[4], regs[29], regs[6]) = (m, k, w, reg0, reg9);
            let r53 = if reg0 & 0x1000 != 0 { 128 * m } else { 64 * m };
            [regs[53], regs[56], regs[60], regs[61]] = [r53, r56, 64 * m, 64 * m];
            regs[63] = r63;
            let word = Instruction::mac_exec_10([29, 2, 0, 0, 0, 3, 4, 0, 0, 6], 0);
            let site = Site {
                modes: &[mode],
                core: "test",
                pc: 0,
            };
            let straight = || Ok(Context::Straight);
            State::default().observe(site, word, &regs, straight, None)
        };
        let table: Case = (0x5000, 0, 0x4000, 8, 64, 512, 8 << 16);
        let slot: Case = (0, 2 << 11, 0x8000, 1, 256, 128, 0);
        let refused = |mode, case| {
            check(mode, case).is_err_and(|e| e.to_string().contains("with an input shift"))
        };
        for case in [table, slot] {
            check(ReplayMode::Single, case).unwrap();
            assert!(refused(ReplayMode::Global8, case));
        }
        assert!(refused(
            ReplayMode::Single,
            (0x5000, 0, 0, 8, 64, 512, 8 << 16)
        ));
        assert!(refused(
            ReplayMode::Single,
            (0x5000, 0, 0x4000, 8, 128, 512, 8 << 16)
        ));
        assert!(refused(
            ReplayMode::Single,
            (0x5000, 2 << 11, 0x4000, 8, 64, 512, 8 << 16)
        ));
        assert!(refused(
            ReplayMode::Single,
            (0, 2 << 11, 0x8000, 1, 128, 128, 0)
        ));
        assert!(refused(
            ReplayMode::Single,
            (0x3000, 0x1_1080, 0, 1, 256, 128, 0x1_0001)
        ));
        let mismatch = check(ReplayMode::Single, (0x1000, 0, 0x4000, 8, 64, 512, 0));
        assert!(mismatch.unwrap_err().to_string().contains("disagreeing"));
    }

    #[test]
    fn clean_data_cannot_drop_or_replace_keys() {
        let mut census = Census::default();
        let mut bytes = Vec::new();
        let err = census.write_clean_data(&mut bytes).unwrap_err().to_string();
        assert!(err.contains("independent pair") && err.contains("replay ReplayKey {"));
        assert!(bytes.is_empty());
        census.independent_pairs.insert(CLEAN.independent_pair);
        census.replays = CLEAN.replays.clone();
        census.write_clean_data(&mut bytes).unwrap();
        let mut existing: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        existing["replays"][0] =
            serde_json::json!(["global8", 8, 16, 16, [19, 1, 999, 0, 0, 128, 64, 64]]);
        let err = census
            .check_existing(&existing.to_string())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("would drop replay ReplayKey { mode: Global8")
                && err.contains("[19, 1, 999,")
        );
        assert!(census.check_existing("{").is_err());
    }
}
