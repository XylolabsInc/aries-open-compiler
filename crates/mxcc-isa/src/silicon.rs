// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Static checks for the MLA100 counted-loop, DMA and SRAM region rules.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::Instruction;
use crate::scalar::{ScalarRegisters, alu_result, branch_registers};

pub const SRAM_REGION_MIN_ALIGN: u32 = 0x1000;
// Each local core has a 256-byte register block. The kick register is at byte 8.
const LOCAL_CORE_MMIO_WINDOW: u32 = 0x1030 << 16;
const LOCAL_CORE_STRIDE: u32 = 0x100;
pub const LOCAL_CORE_KICK_MMIO_BASE: u32 = LOCAL_CORE_MMIO_WINDOW + 8;

/// Address of a local core's kick register, when the DMA word is an MMIO write.
pub fn local_core_kick(word: Instruction, dst: u32) -> Option<usize> {
    if word.major_opcode() != 0x0c || (word.hi >> 21) & 7 != 3 || word.lo & 0x0001_0f0f != 0 {
        return None;
    }
    let offset = dst.checked_sub(LOCAL_CORE_KICK_MMIO_BASE)?;
    (offset < 4 * LOCAL_CORE_STRIDE && offset.is_multiple_of(LOCAL_CORE_STRIDE))
        .then_some((offset / LOCAL_CORE_STRIDE) as usize)
}

/// `DMA_SYNC` on unit 0.
pub fn is_dma_sync_u0(w: &Instruction) -> bool {
    w.hi == 0x0c00_0000 && matches!(w.lo, 0x0001_0000 | 0x0001_0001)
}

pub fn sub_line_strided(line: u32, lines: u32, src_stride: u32, dst_stride: u32) -> bool {
    line > 0 && line < 64 && lines > 1 && (src_stride != line || dst_stride != line)
}

/// MLA100 region addresses use 1 MiB slots, with one additional address on channels 3 and E.
pub fn sram_region_precedented(ch: u32, addr: u32) -> bool {
    addr.is_multiple_of(0x10_0000) || (addr == 0x0010_1000 && matches!(ch, 0x3 | 0xe))
}

type Registers = [Option<u32>; 64];
type LoopEdge = (usize, usize);
type Successors = [Option<usize>; 2];

fn scalar_effect(word: Instruction, regs: &mut Registers) {
    let op = word.major_opcode();
    let ScalarRegisters {
        dst,
        dst_hi,
        src,
        src2,
        sub,
    } = ScalarRegisters::decode(op, word.hi, word.lo);
    match op {
        0x20 => regs[dst] = Some(word.lo),
        0x24 => {
            regs[dst_hi] = Some(word.lo >> 16);
            regs[dst] = Some(word.lo & 0xffff);
        }
        0x2c => {
            let (a, b) = (regs[src], regs[src2]);
            regs[dst] = a;
            regs[dst_hi] = b;
        }
        0x2e => regs[dst] = regs[src],
        0x48 | 0x49 | 0x4c | 0x4d => {
            let rhs = if op < 0x4c { Some(word.lo) } else { regs[src2] };
            regs[dst] = regs[src]
                .zip(rhs)
                .and_then(|(a, b)| alu_result(op, sub, a, b));
        }
        0x28 | 0x30 | 0x32 | 0x34 | 0x36 | 0x50 | 0x54 | 0x56 => regs[dst] = None,
        _ => {}
    }
    regs[0] = Some(0);
    regs[1] = Some(1);
}

fn successors(i: usize, w: Instruction, regs: Option<&Registers>) -> Successors {
    let next = Some(i + 1);
    let target = w.lo.is_multiple_of(8).then_some((w.lo / 8) as usize);
    match w.major_opcode() {
        0x7c => [None, None],
        0x00 if w.hi == 0 && w.lo == 0 => [None, None],
        0x68 if w.hi == 0x6800_0000 => [target, None],
        0x68 if w.hi != 0x6800_0040 || w.lo != 0 => [None, None],
        op @ (0x6a | 0x6b) => {
            let [a, b] = branch_registers(w.hi);
            let known = if a == b {
                Some(op == 0x6a)
            } else {
                let value = |r| match r {
                    0 => Some(0),
                    1 => Some(1),
                    _ => regs.and_then(|rset| rset[r]),
                };
                value(a)
                    .zip(value(b))
                    .map(|(a, b)| if op == 0x6a { a == b } else { a < b })
            };
            [
                if known != Some(false) { target } else { None },
                if known != Some(true) { next } else { None },
            ]
        }
        _ => [next, None],
    }
}

/// Find a reachable conditional back edge on a cycle through `start`. Following edges rather
/// than the byte layout permits branches over padding and terminators.
pub fn counted_loop_at(
    start: usize,
    word_at: impl Fn(usize) -> Option<Instruction>,
) -> Option<LoopEdge> {
    let mut predecessors: HashMap<usize, Vec<usize>> = HashMap::from([(start, vec![])]);
    let mut pending = vec![start];
    let mut back_edges = Vec::new();
    while let Some(i) = pending.pop() {
        let Some(w) = word_at(i) else {
            continue;
        };
        // Match the VM even for a one-iteration loop or a data-dependent
        // forward branch. Only hardwired predicates are invariant here.
        let [first, second] = successors(i, w, None);
        if matches!(w.major_opcode(), 0x6a | 0x6b)
            && let Some(target) = first.filter(|&target| target <= i)
        {
            back_edges.push((target, i));
        }
        for to in [first, second].into_iter().flatten() {
            use std::collections::hash_map::Entry;
            match predecessors.entry(to) {
                Entry::Occupied(mut entry) => entry.get_mut().push(i),
                Entry::Vacant(entry) => {
                    entry.insert(vec![i]);
                    pending.push(to);
                }
            }
        }
    }
    if back_edges.is_empty() {
        return None;
    }
    let mut reaches_start = HashSet::from([start]);
    pending.push(start);
    while let Some(i) = pending.pop() {
        for &predecessor in &predecessors[&i] {
            if reaches_start.insert(predecessor) {
                pending.push(predecessor);
            }
        }
    }
    back_edges
        .into_iter()
        .find(|(target, _)| reaches_start.contains(target))
}

fn register_states(
    words: &[Instruction],
    entry: usize,
    initial_regs: Option<&[u32; 64]>,
) -> Vec<Option<Registers>> {
    let mut states = vec![None; words.len()];
    let Some(initial) = states.get_mut(entry) else {
        return states;
    };
    let mut regs = initial_regs.map_or([None; 64], |regs| regs.map(Some));
    regs[0] = Some(0);
    regs[1] = Some(1);
    *initial = Some(regs);
    let mut pending = VecDeque::from([entry]);
    while let Some(i) = pending.pop_front() {
        let Some(mut regs) = states[i] else {
            continue;
        };
        let w = words[i];
        scalar_effect(w, &mut regs);
        for to in successors(i, w, Some(&regs)).into_iter().flatten() {
            let Some(incoming) = states.get_mut(to) else {
                continue;
            };
            if let Some(current) = incoming {
                let mut changed = false;
                for (old, new) in current.iter_mut().zip(regs) {
                    if old.is_some() && *old != new {
                        *old = None;
                        changed = true;
                    }
                }
                if changed {
                    pending.push_back(to);
                }
            } else {
                *incoming = Some(regs);
                pending.push_back(to);
            }
        }
    }
    states
}

fn loop_in_stream(
    words: &[Instruction],
    states: &[Option<Registers>],
    hit: impl Fn(&Instruction) -> bool,
) -> Option<(usize, usize, usize)> {
    if !words
        .iter()
        .enumerate()
        .any(|(i, w)| matches!(w.major_opcode(), 0x6a | 0x6b) && (w.lo / 8) as usize <= i)
    {
        return None;
    }
    words.iter().enumerate().find_map(|(i, word)| {
        if states[i].is_none() || !hit(word) {
            return None;
        }
        counted_loop_at(i, |j| words.get(j).copied()).map(|(target, branch)| (target, branch, i))
    })
}

// A standalone FF40 has no bootstrap to inspect. Include the standard post-DMA
// entry even when the warm start jumps immediately or uses a conditional branch.
fn stream_states(words: &[Instruction]) -> impl Iterator<Item = Vec<Option<Registers>>> + '_ {
    std::iter::once(register_states(words, 0, Some(&[0; 64])))
        .chain(has_cold_entry(words).then(|| register_states(words, 7, None)))
}

pub fn fence_in_counted_loop(words: &[Instruction]) -> Option<(usize, usize, usize)> {
    stream_states(words)
        .find_map(|states| loop_in_stream(words, &states, |w| w.major_opcode() == 0x6c))
}

pub fn dma_sync_u0_in_counted_loop(words: &[Instruction]) -> Option<(usize, usize, usize)> {
    stream_states(words).find_map(|states| loop_in_stream(words, &states, is_dma_sync_u0))
}

fn unsafe_dma(w: Instruction, regs: &Registers, global: bool) -> bool {
    if w.major_opcode() != 0x0c || w.lo & 0x0001_0000 != 0 {
        return false;
    }
    let dst = ((w.lo >> 23) & 63) as usize;
    if global
        && regs[dst]
            .and_then(|addr| local_core_kick(w, addr))
            .is_some()
    {
        return false;
    }
    let line = ((w.hi >> 3) & 63) as usize;
    let lines = (((w.hi & 7) << 3) | (w.lo >> 29)) as usize;
    let src_stride = ((w.hi >> 9) & 63) as usize;
    let dst_stride = ((w.lo >> 17) & 63) as usize;
    match [line, lines, src_stride, dst_stride].map(|reg| regs[reg]) {
        [Some(l), Some(n), Some(s), Some(d)] => sub_line_strided(l, n, s, d),
        _ => {
            let equals_line = |r| r == line || (regs[line].is_some() && regs[r] == regs[line]);
            !(regs[line].is_some_and(|l| l == 0 || l >= 64)
                || regs[lines].is_some_and(|n| n <= 1)
                || (equals_line(src_stride) && equals_line(dst_stride)))
        }
    }
}

fn descriptor_hits(
    words: &[Instruction],
    hit: impl Fn(Instruction, &Registers) -> bool,
) -> Vec<usize> {
    let mut hits = std::collections::BTreeSet::new();
    for states in stream_states(words) {
        for (i, (word, regs)) in words.iter().zip(states).enumerate() {
            if regs.is_some_and(|r| hit(*word, &r)) {
                hits.insert(i);
            }
        }
    }
    hits.into_iter().collect()
}

pub fn find_sub_line_strided_dmas(words: &[Instruction]) -> Vec<usize> {
    let global = is_controller(words);
    descriptor_hits(words, |w, regs| unsafe_dma(w, regs, global))
}

pub fn find_unaligned_sram_regions(words: &[Instruction]) -> Vec<usize> {
    descriptor_hits(words, |w, regs| {
        w.major_opcode() == 0x08
            && !regs[w.sram_region_address_register()]
                .is_some_and(|a| a.is_multiple_of(SRAM_REGION_MIN_ALIGN))
    })
}

pub fn find_unprecedented_sram_regions(words: &[Instruction]) -> Vec<usize> {
    descriptor_hits(words, |w, regs| {
        w.major_opcode() == 0x08
            && !regs[w.sram_region_address_register()]
                .is_some_and(|a| sram_region_precedented((w.hi >> 20) & 15, a))
    })
}

pub fn is_controller(words: &[Instruction]) -> bool {
    words
        .iter()
        .any(|w| *w == Instruction::new(0x0c00_0000, 0x0101_0801))
}

/// Word 7 is the first fetch after a standard FF14 load, regardless of
/// how the resident FF40 enters its warm path.
pub fn has_cold_entry(words: &[Instruction]) -> bool {
    words.len() > 7
}

pub fn validate_stream(
    words: &[Instruction],
    bootstrap: bool,
    global: bool,
    mut error: impl FnMut(usize, String),
) {
    let mut issues = std::collections::BTreeMap::new();
    let mut record = |i, issue| {
        issues.insert(i, issue);
    };
    validate_entry(words, 0, Some(&[0; 64]), global, &mut record);
    if !bootstrap && has_cold_entry(words) {
        validate_entry(words, 7, None, global, &mut record);
    }
    for (i, issue) in issues {
        error(i, issue);
    }
}

/// Validate one execution path with the register file at the given entry word.
/// Without an FF14 trace, only r0 and r1 are known on cold entry.
pub fn validate_entry(
    words: &[Instruction],
    entry: usize,
    initial_regs: Option<&[u32; 64]>,
    global: bool,
    mut error: impl FnMut(usize, String),
) {
    let states = register_states(words, entry, initial_regs);
    for (i, (w, regs)) in words.iter().copied().zip(&states).enumerate() {
        let Some(regs) = regs else { continue };
        let issue = match w.major_opcode() {
            0x08 => {
                if let Some(addr) = regs[w.sram_region_address_register()] {
                    if !addr.is_multiple_of(SRAM_REGION_MIN_ALIGN) {
                        Some(format!(
                            "rule 3: SRAM_08 region {addr:#x} is below 4 KiB alignment"
                        ))
                    } else if !sram_region_precedented((w.hi >> 20) & 15, addr) {
                        Some(format!(
                            "rule 3: SRAM_08 region {addr:#x} lacks silicon precedent on this channel"
                        ))
                    } else {
                        None
                    }
                } else {
                    Some("rule 3: cannot prove SRAM_08 region address safe".into())
                }
            }
            0x0c if unsafe_dma(w, regs, global) => {
                Some("rule 2: sub-line strided DMA transfer or unresolved geometry".into())
            }
            _ => None,
        };
        if let Some(issue) = issue {
            error(i, issue);
        }
    }
    for (rule, unit, hit) in [
        (
            1,
            "FENCE",
            (|w: &Instruction| w.major_opcode() == 0x6c) as fn(&Instruction) -> bool,
        ),
        (4, "u0 DMA_SYNC", is_dma_sync_u0),
    ] {
        if let Some((target, branch, i)) = loop_in_stream(words, &states, hit) {
            error(
                i,
                format!("rule {rule}: {unit} inside the counted loop [{target}, {branch}]"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn issues(words: &[Instruction], controller: bool) -> Vec<String> {
        let mut issues = Vec::new();
        validate_stream(words, false, controller, |_, message| issues.push(message));
        issues
    }

    #[test]
    fn cold_checks_ignore_the_warm_branch_encoding() {
        let mut words = vec![Instruction::halt(); 8];
        words[0] = Instruction::branch(0, 8);
        words[6] = Instruction::branch_eq(1, 1, 8);
        words[7] = Instruction::sram_region(3, 0, 0, 0, 1, 36);
        assert_eq!(find_unaligned_sram_regions(&words), [7]);
        assert_eq!(find_unprecedented_sram_regions(&words), [7]);
        assert!(issues(&words, false)[0].contains("rule 3"));
        words[7] = Instruction::movi(8, 2);
        words.push(Instruction::new(0x0c60_0009, 0x0200_0000));
        assert_eq!(find_sub_line_strided_dmas(&words), [8]);
        assert!(issues(&words, false)[0].contains("rule 2"));
        words[7] = Instruction::fence();
        words[8] = Instruction::branch_eq(1, 1, 56);
        assert_eq!(fence_in_counted_loop(&words), Some((7, 8, 7)));
        assert!(issues(&words, false)[0].contains("rule 1"));
        words[7] = Instruction::dma_sync(0);
        assert_eq!(dma_sync_u0_in_counted_loop(&words), Some((7, 8, 7)));
        assert!(issues(&words, false)[0].contains("rule 4"));
    }

    #[test]
    fn unknown_scalar_writes_invalidate_the_address() {
        for op in [0x28, 0x30, 0x32, 0x34, 0x36, 0x50, 0x54, 0x56] {
            let words = [
                Instruction::movi(28, 0x10_0000),
                Instruction::new(op << 24 | 28, 0),
                Instruction::sram_region(3, 0, 0, 0, 28, 36),
            ];
            assert!(issues(&words, false)[0].contains("cannot prove SRAM_08"));
        }
    }

    #[test]
    fn loop_guard_matches_vm_on_forward_conditional_edges() {
        let words = [
            Instruction::movi(10, 2),
            Instruction::fence(),
            Instruction::branch_eq(10, 1, 32),
            Instruction::halt(),
            Instruction::branch_lt(1, 10, 8),
        ];
        assert_eq!(counted_loop_at(1, |i| words.get(i).copied()), Some((1, 4)));
        assert_eq!(fence_in_counted_loop(&words), Some((1, 4, 1)));
    }

    #[test]
    fn sram_uses_six_address_bits_and_tracks_alu_branches_and_constants() {
        let region = Instruction::sram_region(3, 0, 0, 2, 28, 36);
        let mut words = [
            Instruction::movi(1, 64),
            Instruction::movi(28, 0x10_0000),
            Instruction::branch_eq(0, 1, 40),
            Instruction::alu_imm(0, 28, 28, 64),
            region,
            Instruction::halt(),
        ];
        assert_eq!(region.sram_region_address_register(), 28);
        assert_eq!(find_unaligned_sram_regions(&words), [4]);
        assert_eq!(find_unprecedented_sram_regions(&words), [4]);
        assert!(issues(&words, false)[0].contains("rule 3"));

        words[2] = Instruction::branch_eq(1, 1, 32);
        assert!(find_unaligned_sram_regions(&words).is_empty());
        assert!(find_unprecedented_sram_regions(&words).is_empty());
        assert!(issues(&words, false).is_empty());
    }

    #[test]
    fn lifted_dma_rule_distinguishes_controller_kick_and_transfer() {
        let kick = Instruction::new(0x0c60_0009, 0x0200_0000);
        let words = [
            Instruction::movi(4, LOCAL_CORE_KICK_MMIO_BASE),
            Instruction::movi(8, 2),
            kick,
            Instruction::halt(),
        ];
        assert!(issues(&words, true).is_empty());
        assert!(issues(&words, false)[0].contains("rule 2"));
    }

    #[test]
    fn guarded_loop_can_jump_over_halt_or_padding() {
        for guarded in [Instruction::fence(), Instruction::dma_sync(0)] {
            let mut words = [
                Instruction::movi(10, 2),
                guarded,
                Instruction::branch(0, 40),
                Instruction::halt(),
                Instruction::zero_pad(),
                Instruction::branch_lt(1, 10, 8),
                Instruction::halt(),
            ];
            let edges = |words: &[Instruction]| counted_loop_at(1, |i| words.get(i).copied());
            assert_eq!(edges(&words), Some((1, 5)));
            assert_eq!(issues(&words, false).len(), 1);
            words[2] = Instruction::branch(0, 48);
            assert_eq!(edges(&words), None);
            assert!(issues(&words, false).is_empty());
        }
    }

    #[test]
    fn unresolved_region_at_loop_join_fails_validation() {
        let words = [
            Instruction::movi(10, 2),
            Instruction::movi(28, 0x10_0000),
            Instruction::sram_region(3, 0, 0, 0, 28, 36),
            Instruction::alu_imm(0, 28, 28, 64),
            Instruction::alu_imm(0, 11, 11, 1),
            Instruction::branch_lt(11, 10, 16),
            Instruction::halt(),
        ];
        assert!(issues(&words, false)[0].contains("cannot prove SRAM_08"));
    }
}
