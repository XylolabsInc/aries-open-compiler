// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Start-up, completion and program-loader code for ARIES cores.
//!
//! Every engine waits for credits before it runs: a self credit means "my previous operation is
//! done", and a credit from another engine means "your input is ready" or "a buffer is free".
//! After reset no engine holds any. The start-up code hands out exactly the credits a GEMM body
//! consumes first; the completion code collects the last ones and rings the doorbell.

use crate::isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG, DEP_MAC_OUT, DEP_MAC1, DEP_SFU,
    DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT, DEP_VEC, Instruction, SRAM_ACT_0A, SRAM_ACT_0B,
    SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A, SRAM_DONE_DOORBELL, SRAM_DUMMY_SCRATCH,
    SRAM_GLOBAL_IMEM_BASE, SRAM_IMEM_BASE,
};

/// Scoreboard bit of the cluster barrier (`0x70`) on a local core.
pub const DEP_CLUSTER_BARRIER: u16 = 0x0800;
/// `MAC_EXEC` flag that steps the engine without reading or writing data.
pub const MAC_FLAG_NO_OP: u8 = 0x20;

const CH_MAC_FEED: u8 = 0x9;
const CH_MAC_WEIGHT: u8 = 0x5;
const CH_MAC_OUT: u8 = 0x3;

/// Write all nine MAC rules. `feed` and `weight` are what the first step of each half waits for,
/// `weight_last` what the weight half's last step waits for, `out` what the output stage's first
/// step waits for, and `tell` who hears about the output stage's last step.
fn mac_rules(
    v: &mut Vec<Instruction>,
    (feed, weight, weight_last, out): (u16, u16, u16, u16),
    tell: u16,
) {
    let mut rule = |ch, first: u16, last: u16, own: u16, tell_last: u16| {
        v.push(Instruction::dep_first(ch, 0, own, first));
        v.push(Instruction::dep_mid(ch, 0, own, own));
        v.push(Instruction::dep_last(ch, 0, own | tell_last, last));
    };
    rule(CH_MAC_FEED, feed, DEP_MAC_ENG, DEP_MAC_ENG, 0);
    // The weight half's last step also tells the weight loader that a bank is free.
    rule(
        CH_MAC_WEIGHT,
        weight,
        weight_last,
        DEP_MAC_ENG,
        DEP_DMA_SYS_LOAD,
    );
    rule(CH_MAC_OUT, out, DEP_MAC_OUT, DEP_MAC_OUT, tell);
}

/// Hand out the credits a GEMM body needs, no fewer and no more. A missing credit stops the core;
/// a spare one lets an engine run ahead of its input.
///
/// The two halves of the MAC keep a fixed distance: the weights may run two steps ahead of the
/// activation feed, and the feed holds no spare "weights are ready" credit. On the card, one spare
/// credit there paired every activation step with the weights of the step before.
///
/// Each of the two no-op MACs frees one weight bank. One would do for correct results, but then
/// weights never load while the MAC works: a 4096 x 4096 projection took 590 instead of 340 us.
///
/// `in_cluster` makes the first load also wait for the cluster start barrier. VEC and SFU get no
/// credit here; a body that uses them starts with [`start_all_engines`].
pub fn start_engines(in_cluster: bool) -> Vec<Instruction> {
    let mut v = no_op_operands();
    v.extend(step_macs());
    v.extend(open_gate(in_cluster, 0));
    v
}

/// [`start_engines`] for bodies that also use VEC or SFU: gives those two engines their first
/// credit with a one-line copy and a one-line fill.
pub fn start_all_engines(in_cluster: bool) -> Vec<Instruction> {
    const R_COPY_FROM: u8 = 4;
    const R_COPY_TO: u8 = 5;
    const R_FILL: u8 = 7;
    let mut v = no_op_operands();
    v.extend(step_macs());
    v.extend([
        Instruction::movi(R_COPY_FROM, SRAM_ACT_0B),
        Instruction::movi(R_COPY_TO, SRAM_ACT_1B),
        Instruction::movi(R_FILL, SRAM_ACT_2A),
        Instruction::dep_first(0, 0, DEP_VEC | DEP_DMA_ACT_LOAD, 0),
        Instruction::vec_exec_10([0, 1, 1, R_COPY_FROM, R_COPY_TO, 1, 1, 0, 0, 0], 0),
        Instruction::dep_first(0, 0, DEP_SFU | DEP_DMA_ACT_LOAD, 0),
        Instruction::sfu_exec_10([0, 1, 1, 0, R_FILL, 0, 1, R_FILL, 1, 0], 0x10),
    ]);
    v.extend(open_gate(in_cluster, DEP_VEC | DEP_SFU));
    v
}

const R_STEP: u8 = 2;
const R_ROWS: u8 = 3;
/// Credits carry their source engine, so only a MAC can create the MAC ones.
const NO_OP_MAC: Instruction =
    Instruction::mac_exec_10([0, R_ROWS, 1, 0, 0, 0, 0, 0, R_STEP, 0], MAC_FLAG_NO_OP);

fn no_op_operands() -> Vec<Instruction> {
    vec![
        // Pointer registers a MAC uses for ports the body leaves idle.
        Instruction::movi(48, SRAM_DUMMY_SCRATCH),
        Instruction::movi(49, SRAM_DUMMY_SCRATCH),
        Instruction::movi(55, SRAM_DUMMY_SCRATCH),
        // Operands of the no-op MAC: valid addresses, two rows, one step.
        Instruction::movi(58, SRAM_ACT_0A),
        Instruction::movi(59, SRAM_ACT_1A),
        Instruction::movi_pair(60, 61, 128, 64),
        // r51 = 1: a normal step, not a replay of resident weights.
        Instruction::movi_pair(51, R_ROWS, 1, 2),
        Instruction::movi(R_STEP, 0x0100_0000),
    ]
}

/// Both no-op MACs, with the rules for each. The sync unit between loads and the MAC gets its own
/// credit in between.
fn step_macs() -> Vec<Instruction> {
    let mut v = Vec::new();
    // The feed's first step waits for the weights' first step, not the other way round.
    mac_rules(&mut v, (DEP_MAC1, 0, DEP_MAC_ENG, 0), 0);
    v.push(NO_OP_MAC);
    // Every rule is written again, so nothing depends on the hardware keeping the first set. Only
    // this MAC tells the MAC-to-store sync unit that it is done.
    let second = (DEP_MAC_ENG, DEP_MAC1, DEP_MAC_ENG, DEP_MAC_OUT);
    mac_rules(&mut v, second, DEP_SYNC_MAC_OUT);
    v.extend([
        Instruction::dep_first(0, 0, DEP_SYNC_ACT_MAC, 0),
        Instruction::dma_sync(3),
        NO_OP_MAC,
    ]);
    v
}

/// The MAC-to-store sync unit follows the MAC, then the first load may start.
fn open_gate(in_cluster: bool, also: u16) -> [Instruction; 4] {
    let mut gate = starts_first_load(in_cluster);
    gate.lo |= u32::from(also);
    [
        Instruction::dep_first(0, 0, DEP_SYNC_MAC_OUT | DEP_DMA_ACT_LOAD, DEP_MAC_OUT),
        Instruction::dma_sync(4),
        gate,
        Instruction::dma_sync(0),
    ]
}

/// The dependency word that releases the first activation load: the engines are started, and in a
/// cluster program every core has reached the start barrier.
pub const fn starts_first_load(in_cluster: bool) -> Instruction {
    let barrier = if in_cluster { DEP_CLUSTER_BARRIER } else { 0 };
    Instruction::dep_first(0, 0, DEP_DMA_ACT_LOAD, DEP_SYNC_MAC_OUT | barrier)
}

/// Whether `w` is the gate of [`start_engines`]. A start-up that also starts VEC or SFU adds their
/// bits to the wait, and one built before 2026-12-23 also waits for the load unit's own credit.
pub fn is_first_load_gate(w: Instruction, in_cluster: bool) -> bool {
    let gate = starts_first_load(in_cluster);
    let extra = u32::from(DEP_VEC | DEP_SFU | DEP_DMA_ACT_LOAD);
    w.hi == gate.hi && w.lo & !extra == gate.lo
}

/// Zero-length system-unit transfer to the address in `r`: a doorbell write.
const fn ring(r: u8) -> Instruction {
    Instruction::dma_xfer(0x20_0000, ((r as u32) << 23) | 0x0001_0800)
}

/// Wait for the last store, then ring the core's doorbell. The caller appends `FENCE` and `HALT`.
pub fn finish_single() -> Vec<Instruction> {
    const R_BELL: u8 = 2;
    vec![
        // r54 names the activation region of a transfer; keep the doorbell off the output slot.
        Instruction::movi(54, SRAM_DUMMY_SCRATCH),
        Instruction::movi(R_BELL, SRAM_DONE_DOORBELL),
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_STORE),
        Instruction::dma_sync(5),
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD | DEP_DMA_STORE),
        ring(R_BELL),
    ]
}

/// Finish a local core of a cluster program: collect the last MAC output (when `after_mac`) and
/// the last store in one wait, ring, meet the global core at the barrier, and ring again.
pub fn finish_local(after_mac: bool) -> Vec<Instruction> {
    const R_BELL: u8 = 2;
    let mut v = vec![
        Instruction::movi(54, SRAM_DUMMY_SCRATCH),
        Instruction::movi(R_BELL, SRAM_DONE_DOORBELL),
    ];
    let mut last = DEP_DMA_SYS_LOAD | DEP_DMA_STORE;
    if after_mac {
        v.push(Instruction::dep_first(
            0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_SYNC_MAC_OUT,
        ));
        v.push(Instruction::dma_sync(4));
        last |= DEP_SYNC_MAC_OUT;
    }
    v.extend([
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_STORE),
        Instruction::dma_sync(5),
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD | DEP_CLUSTER_BARRIER, last),
        ring(R_BELL),
        Instruction::fence(),
        Instruction::global_barrier(0, 0x1840, 0x0840),
        Instruction::dep_first(
            0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD | DEP_CLUSTER_BARRIER,
        ),
        ring(R_BELL),
        Instruction::fence(),
    ]);
    v
}

/// The 128-byte program that copies a core's code from DDR into its instruction memory.
///
/// The copy overwrites this loader from word 0, so the fence sits at word 7: the next word the
/// core runs is word 8 of the new program, its cold entry. Until the new word 8 is visible the
/// core spins on the branch there. Relocation patches word 1 (address) and word 6 (transfer).
pub fn program_loader(ddr_offset: u32, len_bytes: usize, global_core: bool) -> [u8; 128] {
    const R_SRC: u8 = 2;
    const R_DST: u8 = 3;
    const R_LINE: u8 = 4;
    const R_LINES: u8 = 5;
    let pages = len_bytes.div_ceil(4096).clamp(1, u16::MAX as usize) as u16;
    let (imem, unit, own, dst_bank) = if global_core {
        (SRAM_GLOBAL_IMEM_BASE, 0, 0x0001, 1)
    } else {
        (SRAM_IMEM_BASE, 1, DEP_DMA_SYS_LOAD, 0)
    };
    let words = [
        Instruction::movi_pair(R_LINE, R_LINES, 4096, pages),
        Instruction::movi(R_SRC, ddr_offset),
        Instruction::movi(R_DST, imem),
        Instruction::dep_first(0, 0, own, 0),
        Instruction::nop_stall(),
        Instruction::nop_stall(),
        Instruction::dma_2d(
            unit, R_SRC, R_LINE, R_LINE, R_LINES, R_DST, R_LINE, 8, dst_bank,
        ),
        Instruction::fence(),
        Instruction::branch(0, 0x40),
    ];
    let mut out = [0u8; 128];
    for (slot, w) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *slot = w.to_le_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, VecDeque};

    const FEED: usize = 0;
    const WEIGHT: usize = 1;
    const OUT: usize = 2;

    /// Credits `(holder, source) -> count` once `words` has run, counting every step of a no-op
    /// MAC on its feed, weight and output side. Panics if a unit is left waiting.
    fn credits(words: &[Instruction], in_cluster: bool) -> BTreeMap<(usize, usize), i32> {
        // What the opening hands over: the own credits of `u=1` and `u=5`. The start-up gives
        // `u=0` its own.
        let mut have: BTreeMap<(usize, usize), i32> = [((6, 6), 1), ((10, 10), 1)].into();
        if in_cluster {
            have.extend([((5, 11), 1), ((11, 11), 1)]);
        }
        let mut queue: BTreeMap<usize, VecDeque<(u16, u16)>> = BTreeMap::new();
        let mut rules = [[(0u16, 0u16); 3]; 16];
        let mut next = (0, 0);
        let mut regs = [0u32; 64];
        regs[1] = 1;
        for w in words {
            let pair = ((w.lo >> 16) as u16, w.lo as u16);
            let channel = (w.hi >> 20) as usize & 15;
            match w.major_opcode() {
                0x20 => regs[w.hi as usize & 63] = w.lo,
                0x24 => {
                    regs[(w.hi >> 6) as usize & 63] = w.lo >> 16;
                    regs[w.hi as usize & 63] = w.lo & 0xffff;
                }
                op @ 4..=6 if channel > 0 => rules[channel][op as usize - 4] = pair,
                4 => next = pair,
                0x0c => {
                    let unit = [5, 6, 7, 8, 9, 10][(w.hi >> 21) as usize & 7];
                    queue.entry(unit).or_default().push_back(next);
                }
                0x10..=0x13 => {
                    let rows =
                        regs[((u64::from(w.hi) << 32 | u64::from(w.lo)) >> 48) as usize & 31];
                    assert_eq!(rows, 2, "the no-op MAC takes a first and a last step");
                    for (channel, unit) in [(9, FEED), (5, WEIGHT), (3, OUT)] {
                        let [first, _, last] = rules[channel];
                        queue.entry(unit).or_default().extend([first, last]);
                    }
                }
                0x14..=0x17 => queue.entry(3).or_default().push_back(next),
                0x18..=0x1b => queue.entry(4).or_default().push_back(next),
                _ => {}
            }
            loop {
                let ready = queue.iter().find_map(|(&unit, q)| {
                    let &(_, wait) = q.front()?;
                    let all = (0..14)
                        .filter(|b| wait >> b & 1 == 1)
                        .all(|b| have.get(&(unit, b)).copied().unwrap_or(0) > 0);
                    all.then_some(unit)
                });
                let Some(unit) = ready else { break };
                let (signal, wait) = queue.get_mut(&unit).unwrap().pop_front().unwrap();
                for b in (0..14).filter(|b| wait >> b & 1 == 1) {
                    *have.get_mut(&(unit, b)).unwrap() -= 1;
                }
                for b in (0..14).filter(|b| signal >> b & 1 == 1) {
                    *have.entry((b, unit)).or_default() += 1;
                }
            }
        }
        assert!(
            queue.values().all(VecDeque::is_empty),
            "a unit never got its credits"
        );
        have.retain(|_, n| *n != 0);
        have
    }

    #[test]
    fn bodies_start_with_exactly_the_credits_they_wait_for() {
        for in_cluster in [false, true] {
            for words in [start_engines(in_cluster), start_all_engines(in_cluster)] {
                let have = credits(&words, in_cluster);
                let count = |holder, source| have.get(&(holder, source)).copied().unwrap_or(0);
                // The weights lead the feed by two steps, and the feed holds nothing spare.
                assert_eq!(count(WEIGHT, FEED), 2);
                assert_eq!(count(FEED, WEIGHT), 0);
                for unit in [FEED, WEIGHT, OUT, 5, 6, 8, 9, 10] {
                    assert_eq!(count(unit, unit), 1, "unit {unit}");
                }
                // Both weight banks are free, so weights load while the MAC works.
                assert_eq!(count(6, WEIGHT), 2);
                // Nothing is left that would let the first load or the first MAC run early.
                for (holder, source) in [(5, 9), (5, 11), (FEED, 8), (OUT, 8), (9, OUT)] {
                    assert_eq!(count(holder, source), 0, "{holder} <- {source}");
                }
            }
        }
    }

    #[test]
    fn a_feed_that_does_not_wait_for_the_weights_is_caught() {
        // The mistake that gave wrong results on the card: the feed's first step waits for nothing.
        let mut words = start_engines(false);
        let rule = Instruction::dep_first(CH_MAC_FEED, 0, DEP_MAC_ENG, DEP_MAC1);
        let at = words.iter().position(|w| *w == rule).unwrap();
        words[at] = Instruction::dep_first(CH_MAC_FEED, 0, DEP_MAC_ENG, 0);
        assert_eq!(credits(&words, false).get(&(FEED, WEIGHT)), Some(&1));
    }

    #[test]
    fn only_the_full_form_starts_vec_and_sfu() {
        let has = |words: &[Instruction], unit| credits(words, false).contains_key(&(unit, unit));
        for unit in [3, 4] {
            assert!(!has(&start_engines(false), unit));
            assert!(has(&start_all_engines(false), unit));
        }
        for words in [start_engines(true), start_all_engines(true)] {
            assert_eq!(
                words
                    .iter()
                    .filter(|w| is_first_load_gate(**w, true))
                    .count(),
                1
            );
            assert!(!words.iter().any(|w| is_first_load_gate(*w, false)));
        }
    }

    #[test]
    fn the_bell_waits_for_the_last_store() {
        let bell = |words: &[Instruction]| {
            let at = words
                .iter()
                .position(|w| w.major_opcode() == 0x0c && w.lo & 0x1_0800 == 0x1_0800)
                .unwrap();
            (words[at - 1].lo & 0xffff) as u16
        };
        let store = DEP_DMA_SYS_LOAD | DEP_DMA_STORE;
        assert_eq!(bell(&finish_single()), store);
        assert_eq!(bell(&finish_local(false)), store);
        assert_eq!(bell(&finish_local(true)), store | DEP_SYNC_MAC_OUT);
        for words in [finish_single(), finish_local(false), finish_local(true)] {
            assert_eq!(words[0], Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        }
    }

    #[test]
    fn the_loader_ends_right_before_the_cold_entry() {
        for global_core in [false, true] {
            let words = crate::decode_stream(&program_loader(0x1000, 8193, global_core)).unwrap();
            // Relocation patches the address in word 1 and the transfer in word 6.
            assert_eq!(words[1].lo, 0x1000);
            assert_eq!(words[6].major_opcode(), 0x0c);
            assert_eq!(words[0].lo, 4096 << 16 | 3);
            assert_eq!(words[7], Instruction::fence());
            assert_eq!(words[8], Instruction::branch(0, 0x40));
        }
    }
}
