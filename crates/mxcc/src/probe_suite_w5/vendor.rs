// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use mxcc_container::{BinBlob, Bundle, MxqFile, RlcPatch, TailSection};
use mxcc_ext::{hex_encode, sha256_bytes};
use mxcc_isa::{
    DEP_DMA_SYS_LOAD, DEP_MAC1, DecodedOp, Instruction, SRAM_LUT_BASE, SRAM_PARAM_BASE,
    SRAM_WEIGHT_B0, SRAM_WEIGHT_B1, decode_stream,
};
use mxcc_sim::dma::{DmaDecoded, decode_dma_op};
use mxcc_sim::sram::{LOCAL_IMEM_END, LOCAL_IMEM_START, LOCAL_LUT_END, LOCAL_PARAM_END};
use serde_json::{Value, json};

use super::{LINE_BYTES, RECORD_SPECS, RecordSpec};

const VENDORS: [(&str, &str); 3] = [
    (
        "qwen25_05b_decoder.mxq",
        "55598395526117e44b9d0d8301ab79f291a1e9e545f9f43f02c77f2804640b49",
    ),
    (
        "whisper_small_decoder.mxq",
        "f2d187c325b73ceeae396f86905b79ff48a41043b28ff4be5517a64fd6f57d98",
    ),
    (
        "whisper_small_encoder.mxq",
        "17cd508f4d0db2becae292d072f6f124ab135f8182076074ea37d9245d72d632",
    ),
];
const MAX_RECORDS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Engine {
    Sfu,
    Vec,
}

impl Engine {
    pub(super) fn operands(self, word: Instruction, flag: u8) -> Option<[u8; 10]> {
        match (self, word.decode()) {
            (Self::Sfu, DecodedOp::SfuExec { regs, flags, .. })
            | (Self::Vec, DecodedOp::VecPoolExec { regs, flags, .. })
                if flags == flag =>
            {
                Some(regs)
            }
            _ => None,
        }
    }
}

type Registers = [Option<u32>; 64];

fn entry_registers() -> Registers {
    let mut regs = [None; 64];
    regs[0] = Some(0);
    regs[1] = Some(1);
    regs
}

fn write_registers(regs: &mut Registers, word: Instruction) {
    let hi = word.hi;
    let lo = word.lo;
    let dst = (hi & 63) as usize;
    let src = ((hi >> 6) & 63) as usize;
    match word.major_opcode() {
        0x20 => regs[dst] = Some(lo),
        0x24 => {
            regs[src] = Some(lo >> 16);
            regs[dst] = Some(lo & 0xffff);
        }
        0x2e => regs[dst] = regs[(lo >> 26) as usize],
        0x2c => {
            let high = regs[((lo >> 20) & 63) as usize];
            regs[dst] = regs[(lo >> 26) as usize];
            regs[src] = high;
        }
        0x48 | 0x49 => {
            let sub = (hi >> 20) & 15;
            regs[dst] = regs[src].and_then(|value| match (word.major_opcode(), sub) {
                (0x48, 0 | 1) => Some(value.wrapping_add(lo)),
                (0x48, 2) => Some(value.wrapping_shl(lo)),
                (0x48, 4) => Some(value.wrapping_shr(lo)),
                (0x48, 8 | 9) => Some(value.wrapping_mul(lo)),
                (0x48, 10) => Some(value & lo),
                (0x49, 0) => Some(value.wrapping_sub(lo)),
                _ => None,
            });
        }
        0x28 | 0x30 | 0x32 | 0x34 | 0x36 | 0x4c | 0x4d | 0x50 | 0x54 | 0x56 => regs[dst] = None,
        _ => {}
    }
    regs[0] = Some(0);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Contract {
    // Explicit width, height and strides, followed by the implicit byte counts and tile widths.
    geometry: [Option<u32>; 7],
    vec_mode: Option<u32>,
    vec_aux: Option<u32>,
}

impl Contract {
    fn read(engine: Engine, operands: [u8; 10], regs: &Registers) -> Self {
        let value = |slot: usize| regs[usize::from(operands[slot])];
        Self {
            geometry: [
                value(1),
                value(2),
                value(5),
                value(6),
                regs[56],
                regs[57],
                regs[63],
            ],
            vec_mode: (engine == Engine::Vec)
                .then(|| value(0).map(|val| val & !0xfff))
                .flatten(),
            vec_aux: (engine == Engine::Vec).then(|| value(9)).flatten(),
        }
    }

    pub(super) fn carrier(spec: &RecordSpec, words: &[Instruction]) -> Result<Self> {
        let mut regs = entry_registers();
        for &word in words {
            if let Some(operands) = spec.engine.operands(word, spec.flag) {
                let contract = Self::read(spec.engine, operands, &regs);
                ensure!(
                    contract.resolved(),
                    "{} has an incomplete register contract",
                    spec.name
                );
                return Ok(contract);
            }
            write_registers(&mut regs, word);
        }
        Err(anyhow!("{} is missing its measured instruction", spec.name))
    }

    fn resolved(self) -> bool {
        self.geometry.iter().all(Option::is_some)
    }

    fn score(self, carrier: Self) -> usize {
        let same_geometry = self
            .geometry
            .into_iter()
            .zip(carrier.geometry)
            .filter(|(a, b)| a == b)
            .count();
        same_geometry
            + usize::from(self.vec_mode == carrier.vec_mode)
            + usize::from(self.vec_aux == carrier.vec_aux)
    }

    fn params(self) -> Value {
        let [width, height, input_stride, output_stride, r56, r57, r63] = self.geometry;
        json!({
            "width": width, "height": height, "input_stride": input_stride,
            "output_stride": output_stride, "r56": r56, "r57": r57, "r63": r63,
            "vec_mode": self.vec_mode, "vec_aux": self.vec_aux,
        })
    }
}

#[derive(Debug)]
pub(super) struct Origin {
    pub file: &'static str,
    pub sha256: &'static str,
    bundle: usize,
    section: &'static str,
    stream_index: usize,
    word_index: usize,
    blob_index: usize,
    blob_kind: u32,
    offset: usize,
    pointer: u32,
    contract: Contract,
    contract_match: bool,
    score: usize,
}

impl Origin {
    pub(super) fn params(&self, length: usize) -> Value {
        json!({
            "vendor_file": self.file, "sha256": self.sha256, "bundle": self.bundle,
            "stream_section": self.section, "stream_index": self.stream_index, "word_index": self.word_index,
            "blob_index": self.blob_index, "blob_kind": self.blob_kind, "record_offset": self.offset,
            "record_length": length, "regs0_value": self.pointer,
            "analysis": "first_forward_visit",
            "contract_match": self.contract_match, "vendor_registers": self.contract.params(),
        })
    }
}

pub(super) struct Record {
    pub bytes: Vec<u8>,
    pub origin: Origin,
}

#[derive(Default)]
struct RecordSet {
    resolved: usize,
    skipped: usize,
    matching: usize,
    records: BTreeMap<Vec<u8>, Origin>,
}

impl RecordSet {
    fn keep(&mut self, bytes: &[u8], origin: Origin) {
        self.resolved += 1;
        self.matching += usize::from(origin.contract_match);
        match self.records.get_mut(bytes) {
            Some(previous) if previous.score < origin.score => *previous = origin,
            Some(_) => {}
            None => {
                self.records.insert(bytes.to_vec(), origin);
            }
        }
    }

    fn finish(self, spec: &RecordSpec) -> Vec<Record> {
        let mut records: Vec<_> = self
            .records
            .into_iter()
            .map(|(bytes, origin)| Record { bytes, origin })
            .collect();
        records.sort_by_key(|record| {
            let o = &record.origin;
            (
                Reverse(o.score),
                o.file,
                o.bundle,
                o.section,
                o.stream_index,
                o.word_index,
            )
        });
        let distinct = records.len();
        records.truncate(MAX_RECORDS);
        println!(
            "{} vendor instances: {} resolved ({} contract matches), {} skipped, {distinct} distinct, {} selected",
            spec.name,
            self.resolved,
            self.matching,
            self.skipped,
            records.len()
        );
        records
    }
}

/// A contiguous, linearly mapped slice of coefficient SRAM last loaded from DDR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mapping {
    start: u32,
    end: u32,
    source: u64,
}

impl Mapping {
    fn offset(self, start: u32) -> u64 {
        self.source + u64::from(start - self.start)
    }

    fn slice(self, start: u32, end: u32) -> Self {
        Self {
            start,
            end,
            source: self.offset(start),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    regs: Registers,
    maps: Vec<Mapping>,
}

impl State {
    fn entry() -> Self {
        Self {
            regs: entry_registers(),
            maps: Vec::new(),
        }
    }

    fn meet(&mut self, other: &Self) {
        for (old, new) in self.regs.iter_mut().zip(other.regs) {
            if old.is_some() && *old != new {
                *old = None;
            }
        }
        if self.maps != other.maps && !self.maps.is_empty() {
            let mut common = Vec::new();
            for &a in &self.maps {
                for &b in &other.maps {
                    let start = a.start.max(b.start);
                    let end = a.end.min(b.end);
                    if start < end && a.offset(start) == b.offset(start) {
                        common.push(a.slice(start, end));
                    }
                }
            }
            self.maps = merge_adjacent(common);
        }
    }

    fn step(&mut self, word: Instruction, preceding: &[Instruction]) {
        write_registers(&mut self.regs, word);
        if word.major_opcode() == 0x0c {
            self.load(word, preceding);
        }
    }

    fn load(&mut self, word: Instruction, preceding: &[Instruction]) {
        let Ok(DmaDecoded::Transfer2d {
            unit: 1,
            src_reg,
            src_stride_reg,
            chunk_len_reg,
            num_lines_reg,
            dst_reg,
            dst_stride_reg,
            bank_src,
            bank_dst: 0,
        }) = decode_dma_op("vendor", 0, word.hi, word.lo, &[0; 64], false)
        else {
            return;
        };
        let get = |r: u8| self.regs[usize::from(r)];
        let Some(dst) = get(dst_reg) else {
            if !is_weight_bank_load(preceding, dst_reg, &self.regs) {
                self.maps.clear();
            }
            return;
        };
        let (base, limit) = if (SRAM_PARAM_BASE..LOCAL_PARAM_END).contains(&dst) {
            (SRAM_PARAM_BASE, LOCAL_PARAM_END)
        } else if (SRAM_LUT_BASE..LOCAL_LUT_END).contains(&dst) {
            (SRAM_LUT_BASE, LOCAL_LUT_END)
        } else {
            return;
        };
        let [Some(chunk), Some(lines)] = [get(chunk_len_reg), get(num_lines_reg)] else {
            self.maps.retain(|m| m.start < base || m.start >= limit);
            return;
        };
        if chunk == 0 || lines == 0 {
            return;
        }
        let end = if lines == 1 {
            dst.checked_add(chunk)
        } else {
            get(dst_stride_reg)
                .and_then(|stride| (lines - 1).checked_mul(stride))
                .and_then(|tail| dst.checked_add(tail)?.checked_add(chunk))
        };
        let Some(end) = end.filter(|&end| end <= limit) else {
            self.maps.retain(|m| m.start < base || m.start >= limit);
            return;
        };

        self.maps = self
            .maps
            .iter()
            .flat_map(|&m| {
                if m.start >= end || m.end <= dst {
                    [Some(m), None]
                } else {
                    [
                        (m.start < dst).then(|| m.slice(m.start, dst)),
                        (end < m.end).then(|| m.slice(end, m.end)),
                    ]
                }
            })
            .flatten()
            .collect();
        if bank_src >= 8
            && let Some(src) = get(src_reg)
            && (lines == 1
                || (get(src_stride_reg) == Some(chunk) && get(dst_stride_reg) == Some(chunk)))
        {
            self.maps.push(Mapping {
                start: dst,
                end,
                source: (u64::from(bank_src) << 32) | u64::from(src),
            });
            self.maps = merge_adjacent(std::mem::take(&mut self.maps));
        }
    }

    fn resolve(&self, address: u32, length: usize) -> Option<u64> {
        self.maps
            .iter()
            .copied()
            .find(|m| {
                m.start <= address
                    && address
                        .checked_add(length as u32)
                        .is_some_and(|end| end <= m.end)
            })
            .map(|m| m.offset(address))
    }
}

fn is_weight_bank_load(preceding: &[Instruction], dst_reg: u8, regs: &Registers) -> bool {
    // The vendor's alternating weight-bank DMA resolves the bank dynamically.
    // Recognize the weight dependency, bank stride and addition of the weight
    // SRAM base together, without assigning a value to the bank selector.
    let recent = &preceding[preceding.len().saturating_sub(8)..];
    let Some(dep) = recent
        .iter()
        .rev()
        .find(|word| matches!(word.major_opcode(), 0x00 | 0x02 | 0x04..=0x06 | 0x0c))
    else {
        return false;
    };
    let weight = DEP_DMA_SYS_LOAD | DEP_MAC1;
    let immediate_dep = *dep == Instruction::dep_first(0, 0, weight, weight)
        || *dep == Instruction::dep_first(0, 0, 0x0840, weight);
    let dynamic_dep = matches!(dep.decode(), DecodedOp::DynDep { ch: 0, .. })
        && regs[((dep.lo >> 18) & 63) as usize] == Some(u32::from(weight));
    if !immediate_dep && !dynamic_dep {
        return false;
    }
    let Some((index, add)) = recent
        .iter()
        .enumerate()
        .rev()
        .find(|(_, w)| writes(w, dst_reg))
    else {
        return false;
    };
    let offset_reg = ((add.hi >> 6) & 63) as u8;
    if add.hi & 0xffe0_0000 != 0x4800_0000 || add.lo != SRAM_WEIGHT_B0 {
        return false;
    }
    let bank_stride = SRAM_WEIGHT_B1 - SRAM_WEIGHT_B0;
    recent[..index]
        .iter()
        .rev()
        .find(|w| writes(w, offset_reg))
        .is_some_and(|w| {
            let selects_bank =
                matches!(w.hi & 0xffff_f000, 0x5400_0000 | 0x5600_0000) && w.lo == bank_stride;
            let alternates_bank = w.major_opcode() == 0x4d
                && ((w.hi >> 12) & 63) as u8 == offset_reg
                && regs[((w.hi >> 6) & 63) as usize] == Some(bank_stride);
            selects_bank || alternates_bank
        })
}

fn writes(word: &Instruction, reg: u8) -> bool {
    let low = word.hi & 63;
    let high = (word.hi >> 6) & 63;
    let reg = u32::from(reg);
    match word.major_opcode() {
        0x24 | 0x2c => low == reg || high == reg,
        0x20 | 0x28 | 0x2e | 0x30 | 0x32 | 0x34 | 0x36 | 0x48 | 0x49 | 0x4c | 0x4d | 0x50
        | 0x54 | 0x56 => low == reg,
        _ => false,
    }
}

fn merge_adjacent(mut maps: Vec<Mapping>) -> Vec<Mapping> {
    maps.sort_unstable_by_key(|m| m.start);
    let mut merged: Vec<Mapping> = Vec::with_capacity(maps.len());
    for m in maps {
        if let Some(last) = merged.last_mut()
            && last.end == m.start
            && last.offset(last.end) == m.source
        {
            last.end = m.end;
        } else {
            merged.push(m);
        }
    }
    merged
}

struct CodePage {
    first_word: usize,
    imem_word: usize,
}

fn code_pages(words: &[Instruction], stream: &BinBlob) -> Vec<CodePage> {
    // The supplied streams refill alternate IMEM halves from the same ISA blob.
    // The refill address and destination are set in the straight-line block
    // immediately preceding the DMA. Branch addresses are relative to IMEM.
    let mut pages = BTreeMap::from([(0, 0)]);
    let mut regs = entry_registers();
    for &word in words {
        if word.major_opcode() == 0x0c
            && let Ok(DmaDecoded::Transfer2d {
                unit: 1,
                src_reg,
                dst_reg,
                bank_src,
                bank_dst: 0,
                ..
            }) = decode_dma_op("vendor IMEM", 0, word.hi, word.lo, &[0; 64], false)
            && let [Some(src), Some(dst)] = [regs[src_reg as usize], regs[dst_reg as usize]]
            && (LOCAL_IMEM_START..LOCAL_IMEM_END).contains(&dst)
            && dst.is_multiple_of((LOCAL_IMEM_END - LOCAL_IMEM_START) / 2)
        {
            let src = (u64::from(bank_src) << 32) | u64::from(src);
            for loc in &stream.locs {
                if let Some(offset) = src.checked_sub(loc.npu_addr)
                    && offset.is_multiple_of(8)
                    && (8..stream.data.len() as u64).contains(&offset)
                {
                    pages.insert(
                        (offset / 8) as usize,
                        ((dst - LOCAL_IMEM_START) / 8) as usize,
                    );
                }
            }
        }
        if matches!(word.decode(), DecodedOp::Branch { .. } | DecodedOp::Halt) {
            regs = entry_registers();
        } else {
            write_registers(&mut regs, word);
        }
    }
    pages
        .into_iter()
        .map(|(first_word, imem_word)| CodePage {
            first_word,
            imem_word,
        })
        .collect()
}

fn flows(
    word: Instruction,
    index: usize,
    length: usize,
    pages: &[CodePage],
) -> Option<[Option<usize>; 2]> {
    let next = (index + 1 < length).then_some(index + 1);
    match word.decode() {
        DecodedOp::Branch {
            cond,
            target_byte_pc,
        } => {
            let pc = (target_byte_pc / 8) as usize;
            let imem_words = ((LOCAL_IMEM_END - LOCAL_IMEM_START) / 8) as usize;
            let target = if target_byte_pc.is_multiple_of(8) && pc < imem_words {
                let current = pages.partition_point(|page| page.first_word <= index) - 1;
                [current, current + 1].into_iter().find_map(|i| {
                    let page = pages.get(i)?;
                    let end = pages.get(i + 1).map_or(length, |next| next.first_word);
                    let target = page.first_word + pc.checked_sub(page.imem_word)?;
                    (index < target && target < end).then_some(target)
                })
            } else {
                None
            };
            Some([target, if cond == 0 { None } else { next }])
        }
        DecodedOp::Halt => Some([None; 2]),
        _ => None,
    }
}

fn visit_stream(
    words: &[Instruction],
    pages: &[CodePage],
    mut visit: impl FnMut(usize, Instruction, &State),
) {
    if words.is_empty() {
        return;
    }
    // The local bootstraps load the main program and cold-start at word eight. The
    // branch in word six is the warm trampoline, which uses resident SRAM.
    let entry = if words
        .get(6)
        .is_some_and(|w| matches!(w.decode(), DecodedOp::Branch { .. }))
        && words.get(7) == Some(&Instruction::fence())
        && words.len() > 8
    {
        8
    } else {
        0
    };
    let mut starts = vec![0, entry, words.len()];
    for (pc, &word) in words.iter().enumerate() {
        if let Some(edges) = flows(word, pc, words.len(), pages) {
            starts.push(pc + 1);
            starts.extend(edges.into_iter().flatten());
        }
    }
    starts.sort_unstable();
    starts.dedup();

    // Each transfer ends at a branch. Only forward entries into a block can
    // provide constants, and their incoming facts must agree. This samples
    // the first encounter in a loop without attempting to enumerate iterations.
    let mut incoming = vec![None::<State>; starts.len() - 1];
    let entry = starts.binary_search(&entry).unwrap();
    incoming[entry] = Some(State::entry());
    for block in 0..incoming.len() {
        let start = starts[block];
        let end = starts[block + 1];
        let reachable = incoming[block].is_some();
        let mut state = incoming[block].take().unwrap_or_else(State::entry);
        for pc in start..end {
            let word = words[pc];
            visit(pc, word, &state);
            state.step(word, &words[start..pc]);
        }
        if !reachable {
            continue;
        }
        let edges = flows(words[end - 1], end - 1, words.len(), pages)
            .unwrap_or([(end < words.len()).then_some(end), None]);
        for pc in edges.into_iter().flatten() {
            let index = starts.binary_search(&pc).unwrap();
            match &mut incoming[index] {
                Some(previous) => previous.meet(&state),
                slot @ None => *slot = Some(state.clone()),
            }
        }
    }
}

struct Placement<'a> {
    blob: &'a BinBlob,
    index: usize,
    base: u64,
    relocated: bool,
}

fn blob_at<'a>(
    placements: &[Placement<'a>],
    address: u64,
    length: usize,
) -> Option<(usize, &'a BinBlob, usize)> {
    let mut matches: Vec<_> = placements
        .iter()
        .filter_map(|p| {
            let offset = usize::try_from(address.checked_sub(p.base)?).ok()?;
            (offset.checked_add(length)? <= p.blob.data.len()).then_some((p, offset))
        })
        .collect();
    if matches.iter().any(|(p, _)| p.relocated) {
        matches.retain(|(p, _)| p.relocated);
    }
    let (first, offset) = *matches.first()?;
    matches
        .iter()
        .all(|(p, o)| p.index == first.index && *o == offset)
        .then_some((first.index, first.blob, offset))
}

type RecordSets = [RecordSet; RECORD_SPECS.len()];

struct Source<'a> {
    file: &'static str,
    sha256: &'static str,
    bundle_index: usize,
    bundle: &'a Bundle,
    contracts: &'a [Contract; RECORD_SPECS.len()],
}

impl Source<'_> {
    fn scan(
        &self,
        section: &'static str,
        stream_index: usize,
        stream: &BinBlob,
        patches: &[&RlcPatch],
        sets: &mut RecordSets,
    ) -> Result<()> {
        use mxcc_container::BlobKind::{Lut, Params};

        let words = decode_stream(&stream.data).map_err(|e| anyhow!("{e}"))?;
        let placements: Vec<_> = self
            .bundle
            .blobs
            .iter()
            .enumerate()
            .filter(|(_, blob)| matches!(blob.kind, Lut | Params))
            .flat_map(|(index, blob)| {
                blob.locs
                    .iter()
                    .filter(move |loc| {
                        stream.locs.iter().any(|s| {
                            s.cluster_id == loc.cluster_id
                                && (s.mode_mask & 15) == (loc.mode_mask & 15)
                        })
                    })
                    .map(move |loc| Placement {
                        blob,
                        index,
                        base: loc.npu_addr,
                        relocated: patches.iter().any(|patch| patch.base_addr == loc.npu_addr),
                    })
            })
            .collect();
        let has_lut = placements.iter().any(|p| p.blob.kind == Lut);

        let pages = code_pages(&words, stream);
        visit_stream(&words, &pages, |word_index, word, state| {
            let Some((engine, flag, operands)) = (match word.decode() {
                DecodedOp::SfuExec { regs, flags, .. } => Some((Engine::Sfu, flags, regs)),
                DecodedOp::VecPoolExec { regs, flags, .. } => Some((Engine::Vec, flags, regs)),
                _ => None,
            }) else {
                return;
            };
            let Some(index) = RECORD_SPECS
                .iter()
                .position(|s| (s.engine, s.flag) == (engine, flag))
            else {
                return;
            };
            let spec = &RECORD_SPECS[index];
            let contract = Contract::read(engine, operands, &state.regs);
            let get_record = || {
                if !contract.resolved() {
                    return None;
                }
                let pointer = state.regs[usize::from(operands[0])]?;
                let line = if engine == Engine::Vec {
                    pointer & 0xfff
                } else {
                    pointer
                };
                let start = line
                    .checked_sub(spec.anchor as u32)?
                    .checked_mul(LINE_BYTES as u32)?;
                let length = spec.lines * LINE_BYTES;
                let base = if has_lut {
                    SRAM_LUT_BASE
                } else {
                    SRAM_PARAM_BASE
                };
                let address = state.resolve(base.checked_add(start)?, length)?;
                let (blob_index, blob, offset) = blob_at(&placements, address, length)?;
                Some((
                    &blob.data[offset..offset + length],
                    Origin {
                        file: self.file,
                        sha256: self.sha256,
                        bundle: self.bundle_index,
                        section,
                        stream_index,
                        word_index,
                        blob_index,
                        blob_kind: blob.kind.to_u32(),
                        offset,
                        pointer,
                        contract,
                        contract_match: contract == self.contracts[index],
                        score: contract.score(self.contracts[index]),
                    },
                ))
            };
            if let Some((bytes, origin)) = get_record() {
                sets[index].keep(bytes, origin);
            } else {
                sets[index].skipped += 1;
            }
        });
        Ok(())
    }
}

fn scan_container(
    file: &'static str,
    sha256: &'static str,
    mxq: &MxqFile,
    contracts: &[Contract; RECORD_SPECS.len()],
    records: &mut RecordSets,
) -> Result<()> {
    use mxcc_container::BlobKind::Instructions;

    for (bundle_index, bundle) in mxq.bundles.iter().enumerate() {
        let source = Source {
            file,
            sha256,
            bundle_index,
            bundle,
            contracts,
        };
        for (index, blob) in bundle
            .blobs
            .iter()
            .enumerate()
            .filter(|(_, b)| b.kind == Instructions)
        {
            let patches = match &bundle.tail {
                TailSection::V7Rlc(groups) => groups
                    .iter()
                    .filter(|group| {
                        group.target_blobs.iter().any(|target| {
                            blob.locs.iter().any(|loc| loc.npu_addr == target.blob_addr)
                        })
                    })
                    .flat_map(|group| &group.patches)
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            };
            source.scan("@BIN", index, blob, &patches, records)?;
        }
        if let TailSection::V8InbIvg { inb, .. } = &bundle.tail {
            for (index, entry) in inb
                .iter()
                .enumerate()
                .filter(|(_, e)| e.blob.kind == Instructions)
            {
                let patches: Vec<_> = entry.patches.iter().collect();
                source.scan("@INB", index, &entry.blob, &patches, records)?;
            }
        }
    }
    Ok(())
}

pub(super) fn collect(
    dir: &Path,
    contracts: &[Contract; RECORD_SPECS.len()],
) -> Result<[Vec<Record>; RECORD_SPECS.len()]> {
    let mut records = RecordSets::default();
    for (file, sha256) in VENDORS {
        let path = dir.join(file);
        let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            hex_encode(&sha256_bytes(&raw)) == sha256,
            "unexpected SHA-256 for {}",
            path.display()
        );
        let mxq = MxqFile::parse(&raw).with_context(|| format!("parsing {}", path.display()))?;
        drop(raw);
        scan_container(file, sha256, &mxq, contracts, &mut records)
            .with_context(|| format!("scanning {}", path.display()))?;
    }
    Ok(std::array::from_fn(|i| {
        std::mem::take(&mut records[i]).finish(&RECORD_SPECS[i])
    }))
}

#[cfg(test)]
pub(super) fn synthetic_records(carriers: &super::Carriers) -> [Vec<Record>; RECORD_SPECS.len()] {
    use mxcc_container::BlobKind::Lut;

    let contracts = std::array::from_fn(|i| {
        let spec = &RECORD_SPECS[i];
        Contract::carrier(spec, &carriers.words(spec.carrier).unwrap()).unwrap()
    });
    let mut records = RecordSets::default();
    for name in [
        super::F3,
        super::PIPELINE,
        "p2_16a_sfu_llm_fl08",
        "p2_16b_sfu_llm_fl48",
        "p2_16c_sfu_llm_fl68",
    ] {
        let mut mxq = carriers.get(name).unwrap().probe.mxq.clone();
        let len = super::carriers::blob(&mxq, Lut).unwrap().data.len();
        for seed in 1..=4 {
            let data: Vec<_> = (0..len)
                .map(|offset| seed + (offset / LINE_BYTES) as u8)
                .collect();
            super::replace_data(&mut mxq, Lut, &data).unwrap();
            scan_container("synthetic.mxq", "synthetic", &mxq, &contracts, &mut records).unwrap();
        }
    }
    std::array::from_fn(|i| std::mem::take(&mut records[i]).finish(&RECORD_SPECS[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_container::{ARIES_DRAM_BASE_ADDR, BlobKind, TargetLoc};
    use mxcc_isa::encode_stream;

    #[test]
    fn forward_joins_forget_conflicting_register_values() {
        let words = [
            Instruction::movi_pair(2, 3, 7, 21),
            Instruction::branch_lt(20, 22, 4 * 8),
            Instruction::movi(2, 8),
            Instruction::branch(0, 4 * 8),
            Instruction::alu_add_imm(4, 3, 2),
            Instruction::halt(),
        ];
        let page = CodePage {
            first_word: 0,
            imem_word: 0,
        };
        visit_stream(&words, &[page], |pc, _, state| {
            if pc == 5 {
                assert_eq!(state.regs[2], None);
                assert_eq!(state.regs[3], Some(21));
                assert_eq!(state.regs[4], Some(23));
            }
        });
    }

    #[test]
    fn imem_refill_translates_branch_pc_and_keeps_coefficient_mapping() {
        let ddr_offset = 0x4000;
        let words = [
            Instruction::movi(2, 0x8000),
            Instruction::movi(3, SRAM_LUT_BASE),
            Instruction::movi_pair(4, 5, 1, 2048),
            Instruction::dma_load_1d(2, 3, 4, 5),
            Instruction::movi(7, ddr_offset + 10 * 8),
            Instruction::movi(8, LOCAL_IMEM_START + 0x10000),
            Instruction::movi_pair(9, 10, 1, 64),
            Instruction::dma_load_1d(7, 8, 9, 10),
            Instruction::branch(0, 0x10000),
            Instruction::nop_stall(),
            Instruction::alu_add_imm(11, 2, 64),
            Instruction::halt(),
        ];
        let stream = BinBlob::new(
            BlobKind::Instructions,
            vec![TargetLoc {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x20,
                mem_flags: 0x3f,
                reserved: 0,
                npu_addr: ARIES_DRAM_BASE_ADDR + u64::from(ddr_offset),
            }],
            encode_stream(&words),
        );
        let pages = code_pages(&words, &stream);
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[1].first_word, 10);
        visit_stream(&words, &pages, |pc, _, state| {
            if pc == 11 {
                assert_eq!(state.regs[11], Some(0x8040));
                assert_eq!(
                    state.resolve(SRAM_LUT_BASE + 0x80, 1088),
                    Some(ARIES_DRAM_BASE_ADDR + 0x8080)
                );
            }
        });
    }
}
