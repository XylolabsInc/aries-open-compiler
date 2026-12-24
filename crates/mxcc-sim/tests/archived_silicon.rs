// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Compare archived MLA100 captures against the simulator. See docs/simulator.md for
//! the required runs and the corpus-dependent gate command.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use mxcc_container::{BlobKind, MxqFile, TailSection};
use mxcc_sim::timing::{self, Dispatch, Op, trace::Work};
use mxcc_sim::{AriesVm, LoadedProgram, VmConfig, VmMode, VmRunResult};
use mxcc_target::CharMode;
use rayon::prelude::*;

#[path = "archived_silicon/archive.rs"]
mod archive;
#[path = "archived_silicon/ordered.rs"]
mod ordered;
#[path = "support/paths.rs"]
mod paths;

use archive::{Entry, Replay, Result, W3, collect, corpus_root};

#[derive(Default)]
struct Repeatability {
    records: usize,
    stable: usize,
    cold: BTreeMap<String, BTreeMap<usize, Vec<u8>>>,
}

impl Repeatability {
    fn observe(&mut self, job: &Replay) -> Result<()> {
        let r = &job.record;
        self.records += 1;
        self.stable += usize::from(r.calls.distinct_outputs == 1);
        let rounds = self.cold.entry(r.id.clone()).or_default();
        let dump = job.read_output(&job.dump).map_err(|err| job.error(err))?;
        rounds.insert(r.round, dump);
        Ok(())
    }

    fn cold_matches(&self) -> (usize, usize) {
        let repeated = self.cold.values().filter(|rounds| rounds.len() > 1);
        let mut same = 0;
        let mut total = 0;
        for rounds in repeated {
            let mut dumps = rounds.values();
            if let Some(first) = dumps.next() {
                same += usize::from(dumps.all(|dump| dump == first));
                total += 1;
            }
        }
        (same, total)
    }
}

// Batched GEMMs store one [rows x 64] plane per OC tile for O8, two for O16.
// A signed low byte is added to the shifted signed high byte, even at the rails.
fn summary(entry: &Entry, vm: &[i8], card: &[i8]) -> String {
    if vm.len() != card.len() {
        return format!("length vm={} card={}", vm.len(), card.len());
    }
    let plane = entry.params["m"]
        .as_u64()
        .and_then(|rows| usize::try_from(rows).ok())
        .and_then(|rows| rows.max(1).checked_mul(64))
        .filter(|&plane| plane <= usize::MAX / 2)
        .unwrap_or(64);
    let o16 = entry.params["out_act_bits"] == 16 && vm.len().is_multiple_of(2 * plane);
    let bytes = if o16 { plane * 2 } else { plane };
    let all = std::env::var_os("MLA100_ALL_DIFFS").is_some();
    let mut count = 0;
    let mut examples = Vec::new();
    for (tile, (a, b)) in vm.chunks(bytes).zip(card.chunks(bytes)).enumerate() {
        for i in 0..a.len().min(plane) {
            let value = |data: &[i8]| {
                if o16 {
                    mxcc_quant::decode_a16_s8s8_lane(data[i], data[i + plane])
                } else {
                    i32::from(data[i])
                }
            };
            let (x, y) = (value(a), value(b));
            if x != y {
                count += 1;
                if all || examples.len() < 8 {
                    examples.push((i / 64, tile * 64 + i % 64, x, y));
                }
            }
        }
    }
    format!("{count} elements (row,channel,vm,card) {examples:?}")
}

struct Comparison {
    unwritten: bool,
    diff: Option<String>,
}

fn mode(e: &Entry) -> VmMode {
    match e.mode {
        CharMode::Single => VmMode::Single,
        CharMode::Global4 => VmMode::Global4,
        CharMode::Global8 => VmMode::Global8,
    }
}

fn w3_calls(job: &Replay) -> usize {
    // Preserve cold-only coverage for W3 power soaks. The runner capped
    // their output IDs at 4097, well before the end of the dispatches.
    if job.entry.family == "P0" {
        return 1;
    }
    job.record.calls.out_ids.len()
}

fn execute(
    vm: &mut AriesVm,
    prog: &mut LoadedProgram,
    input: &[i8],
    job: &Replay,
    call: usize,
) -> Result<VmRunResult> {
    vm.execute_loaded(prog, &[input])
        .map_err(|err| job.error(format!("call {call}: {err}")))
}

fn output<'a>(result: &'a VmRunResult, job: &Replay) -> Result<&'a [i8]> {
    let [tensor] = result.outputs.as_slice() else {
        return Err(job.error("expected one output tensor"));
    };
    Ok(&tensor.data_i8)
}

fn compare(job: &Replay) -> Result<Comparison> {
    let e = &job.entry;
    let mut vm = AriesVm::new(VmConfig {
        mode: mode(e),
        ..VmConfig::default()
    })?;
    let input: Vec<_> = job.input()?.into_iter().map(|b| b as i8).collect();
    let mut prog = vm.load_mxq(&job.mxq()?).map_err(|err| job.error(err))?;
    let run = execute(&mut vm, &mut prog, &input, job, 0)?;
    let out = output(&run, job)?;
    let dumps = job.dumps()?;
    let card = dumps
        .first()
        .ok_or_else(|| job.error("missing cold output"))?;
    // A HALT or load-only timing probe can expose a prior DDR allocation on
    // the card. Compare defined output whenever the program wrote DDR.
    let unwritten = e.expected.is_none() && vm.ddr.bank_stats().iter().all(|b| b.write_bytes == 0);
    let mut diff = (out != card).then(|| summary(e, out, card));
    if !unwritten {
        let c = &job.record.calls;
        if c.distinct_outputs != 1 || c.out_ids.iter().any(|&id| id != 0) {
            return Err(job.error("expected a single stable output"));
        }
        for i in 1..w3_calls(job) {
            let warm = execute(&mut vm, &mut prog, &input, job, i)?;
            let data = output(&warm, job)?;
            if data != card && diff.is_none() {
                diff = Some(format!("call {i} {}", summary(e, data, card)));
            }
        }
    }
    Ok(Comparison { unwritten, diff })
}

/// Exact replays and differences for one window, and whether each record
/// replayed bit-exact with a defined output.
struct WindowReplay {
    exact: usize,
    diff: usize,
    exact_records: Vec<bool>,
}

fn replay_independent(
    root: &Path,
    window: &str,
    jobs: &[Replay],
    threads: &rayon::ThreadPool,
) -> Result<WindowReplay> {
    let results: Vec<_> = threads.install(|| jobs.par_iter().map(compare).collect());
    let mut counts = BTreeMap::<_, [usize; 4]>::new();
    let mut byte_calls = 0;
    let mut exact_records = Vec::with_capacity(jobs.len());
    for (job, result) in jobs.iter().zip(results) {
        let Comparison { unwritten, diff } = result?;
        exact_records.push(!unwritten && diff.is_none());
        if !unwritten {
            byte_calls += w3_calls(job);
        }
        counts.entry(&job.entry.family).or_default()
            [2 * usize::from(unwritten) + usize::from(diff.is_some())] += 1;
        if let Some(detail) = diff {
            let tag = if unwritten { "UNWRITTEN DIFF" } else { "DIFF" };
            let path = job.dump.strip_prefix(root).unwrap_or(&job.dump);
            println!("{tag} {} {detail}", path.display());
        }
    }
    let mut total = [0; 4];
    for (family, row) in &counts {
        for (sum, n) in total.iter_mut().zip(row) {
            *sum += n;
        }
        println!(
            "{family} EXACT={} DIFF={} UNWRITTEN EXACT={} DIFF={}",
            row[0], row[1], row[2], row[3]
        );
    }
    let [exact, diff, observed_exact, observed_diff] = total;
    println!(
        "{window} TOTAL {} EXACT={exact} DIFF={diff} byte_calls={byte_calls} UNWRITTEN EXACT={observed_exact} DIFF={observed_diff}",
        jobs.len()
    );
    Ok(WindowReplay {
        exact,
        diff,
        exact_records,
    })
}

struct W6wComparison {
    diff: Option<String>,
    cold_skipped: bool,
    cold_differs: bool,
}

// W6W probes read resident MAC weights. A probe's entry on input 0 runs right
// after a different program, and its cold call can return weights left by
// that program, which a fresh VM does not hold. Only that cold call is
// skipped. Every other call must match its recorded output.
fn compare_w6w(job: &Replay) -> Result<W6wComparison> {
    let e = &job.entry;
    let cold_skipped = e.params["role"] == "probe" && e.params["lane"] == 0;
    let mut vm = AriesVm::new(VmConfig {
        mode: mode(e),
        ..VmConfig::default()
    })?;
    let input: Vec<_> = job.input()?.into_iter().map(|b| b as i8).collect();
    let mut prog = vm.load_mxq(&job.mxq()?).map_err(|err| job.error(err))?;
    let dumps = job.dumps()?;
    let mut diff = None;
    let mut cold_differs = false;
    for (i, &id) in job.record.calls.out_ids.iter().enumerate() {
        let run = execute(&mut vm, &mut prog, &input, job, i)?;
        if vm.ddr.bank_stats().iter().all(|b| b.write_bytes == 0) {
            return Err(job.error("expected a written output"));
        }
        let data = output(&run, job)?;
        let card = dumps
            .get(id)
            .ok_or_else(|| job.error(format!("missing output {id}")))?;
        if i == 0 && cold_skipped {
            cold_differs = data != card;
        } else if data != card && diff.is_none() {
            diff = Some(format!("call {i} {}", summary(e, data, card)));
        }
    }
    Ok(W6wComparison {
        diff,
        cold_skipped,
        cold_differs,
    })
}

fn replay_w6w(root: &Path, jobs: &[Replay], threads: &rayon::ThreadPool) -> Result<()> {
    let results: Vec<_> = threads.install(|| jobs.par_iter().map(compare_w6w).collect());
    let (mut exact, mut skipped, mut stale, mut warm) = (0, 0, 0, 0);
    for (job, result) in jobs.iter().zip(results) {
        let c = result?;
        warm += job.record.calls.out_ids.len().saturating_sub(1);
        skipped += usize::from(c.cold_skipped);
        stale += usize::from(c.cold_differs);
        if let Some(detail) = c.diff {
            let path = job.dump.strip_prefix(root).unwrap_or(&job.dump);
            println!("DIFF {} {detail}", path.display());
        } else {
            exact += 1;
        }
    }
    let diff = jobs.len() - exact;
    println!(
        "W6W TOTAL {} EXACT={exact} DIFF={diff} skipped_cold={skipped} stale_cold={stale} warm_calls={warm}",
        jobs.len()
    );
    if (jobs.len(), exact, skipped, stale, warm) != (1430, 1430, 36, 34, 42_900) {
        return Err("W6W: expected 1430 exact records, 36 skipped cold calls with 34 stale, and 42,900 warm calls".into());
    }
    Ok(())
}

/// Architecture probe windows (2026-12-21, firmware 1.2.8, stock open driver): arch-mac and
/// arch-dma, then the arch-gap DMA, MAC and O8 follow-ups and the MAC loops at 4 and 8 rows.
/// Every record was EXACT or NO_EXPECTED on the card. Each program is replayed on its own, like
/// W3a2.
const ARCH: [&str; 6] = ["amac", "adma", "dma2", "mac2", "o8k", "mac2n"];

/// Exact and unwritten records per architecture window, in `ARCH` order. The unwritten arch-dma
/// records are the u1 weight-load baselines, which write no output.
const ARCH_EXPECTED: [(usize, usize); 6] =
    [(189, 0), (162, 27), (126, 0), (216, 0), (36, 0), (135, 0)];

fn replay_arch(
    root: &Path,
    windows: &[(&str, Vec<Replay>)],
    threads: &rayon::ThreadPool,
) -> Result<()> {
    let (mut records, mut exact, mut diff) = (0, 0, 0);
    for ((window, jobs), expected) in windows.iter().zip(ARCH_EXPECTED) {
        let replay = replay_independent(root, window, jobs, threads)?;
        let unwritten = jobs.len() - replay.exact - replay.diff;
        if (replay.exact, replay.diff, unwritten) != (expected.0, 0, expected.1) {
            return Err(format!(
                "{window}: expected {} exact, zero differences and {} unwritten records",
                expected.0, expected.1
            )
            .into());
        }
        records += jobs.len();
        exact += replay.exact;
        diff += replay.diff;
    }
    println!("ARCH TOTAL {records} EXACT={exact} DIFF={diff}");
    Ok(())
}

/// aries-offload ISA windows (2026-12-21, firmware 1.2.8, stock open driver): the SFU F3 exp and
/// reciprocal tables, the VEC column-max chain, two-plane E0 and E8 operations whose seeds set
/// the state the next operation reads, and the VEC 0x10, 0x12 and 0x38 programs. Each window
/// replays in capture order on one VM and compares every call, with one exception: the E0 and E8
/// windows open with a P2-16c canary whose 31 calls recur on its own output, starting from state
/// an earlier program left on the card, which a fresh VM does not hold. That first record runs
/// but is not compared. The flag allows the extrapolated E8 products these windows measured.
const OFFLOAD: [(&str, bool, usize, bool); 7] = [
    ("off-f3sm", false, 35, false),
    ("off-cmax", false, 9, false),
    ("off-e0", false, 56, true),
    ("off-e8", true, 65, true),
    ("off-v10", false, 8, false),
    ("off-v12", false, 6, false),
    ("off-v38", false, 6, false),
];

fn replay_offload(windows: &[(&str, bool, bool, Vec<Replay>)]) -> Result<()> {
    let (mut records, mut exact) = (0, 0);
    for ((window, e8, skip_first, jobs), (_, _, expected, _)) in windows.iter().zip(OFFLOAD) {
        let mut vm = AriesVm::new(VmConfig {
            allow_experimental_e8: *e8,
            ..VmConfig::default()
        })?;
        let mut matched = 0;
        for (k, job) in jobs.iter().enumerate() {
            vm.config.mode = mode(&job.entry);
            let input: Vec<_> = job.input()?.into_iter().map(|b| b as i8).collect();
            let mut prog = vm.load_mxq(&job.mxq()?).map_err(|err| job.error(err))?;
            let dumps = job.dumps()?;
            let calls = &job.record.calls;
            let compared = !(*skip_first && k == 0);
            let mut diff = None;
            for (i, &id) in calls.out_ids.iter().enumerate() {
                let run = execute(&mut vm, &mut prog, &input, job, i)?;
                let out = output(&run, job)?;
                let differs = match dumps.get(id) {
                    Some(card) => out != card.as_slice(),
                    None => archive::hash(out) != calls.out_hashes[id],
                };
                if compared && differs && diff.is_none() {
                    diff = Some(i);
                }
            }
            match (compared, diff) {
                (true, Some(i)) => println!("DIFF {} call={i}", job.context),
                (true, None) => matched += 1,
                (false, _) => {}
            }
        }
        let skipped = usize::from(*skip_first);
        println!(
            "{window} TOTAL {} EXACT={matched} skipped_first={skipped}",
            jobs.len()
        );
        if (jobs.len(), matched + skipped) != (expected, expected) {
            return Err(
                format!("{window}: expected {expected} records, all compared ones exact").into(),
            );
        }
        records += jobs.len();
        exact += matched;
    }
    println!("OFFLOAD TOTAL {records} EXACT={exact}");
    Ok(())
}

/// aries-gscale windows (2026-12-22, firmware 1.2.8, stock open driver) and their record counts:
/// FF44 bytes and a regs[0] half that do nothing, the 64-byte shift table of regs[0] bit 14, and
/// the regs[9] shift of one A16 tile. The two grid windows hold 92 replayed GEMMs, with the same
/// canary first in each.
const EXACT_WINDOWS: [(&str, usize); 19] = [
    ("gs-fsb", 12),
    ("gs-b14s", 14),
    ("gs-acc", 12),
    ("gs-b14x", 9),
    ("gs-b14p", 5),
    ("gs-pp", 9),
    ("gs-pp2", 5),
    ("gs-a8s", 6),
    ("gs-dw", 10),
    ("gs-dwh", 9),
    ("gs-gbp", 7),
    ("gs-gbt", 34),
    ("start3", 2),
    ("start8", 9),
    ("start9", 3),
    ("ship1", 3),
    ("plan1", 32),
    ("grid2", 82),
    ("grid2-long", 12),
];

fn replay_exact_windows(
    root: &Path,
    windows: &[(&str, Vec<Replay>)],
    threads: &rayon::ThreadPool,
) -> Result<()> {
    let mut total = 0;
    for ((window, jobs), (_, expected)) in windows.iter().zip(EXACT_WINDOWS) {
        let replay = replay_independent(root, window, jobs, threads)?;
        if (replay.exact, replay.diff, jobs.len()) != (expected, 0, expected) {
            return Err(format!("{window}: expected {expected} records, all exact").into());
        }
        total += replay.exact;
    }
    println!("EXACT WINDOWS TOTAL {total} EXACT={total}");
    Ok(())
}

/// Raw FF44 base bytes above 63 and post-MAC lane shifts above 48 in a
/// record's parameter tiles. The compiler refuses both in O8 and O16 tiles,
/// and the cached evaluator refuses O16 tiles outside them. The VM must
/// still evaluate them as the silicon did.
fn beyond_post_mac_limits(job: &Replay) -> Result<(BTreeSet<u8>, BTreeSet<i32>)> {
    // O16 shifts subtract 15 and O8 shifts subtract 7.
    let offset = if job.entry.id.contains("o16") { 15 } else { 7 };
    let mut bases = BTreeSet::new();
    let mut shifts = BTreeSet::new();
    for blob in job.mxq()?.bundles.iter().flat_map(|b| &b.blobs) {
        if blob.kind != BlobKind::Params {
            continue;
        }
        for tile in blob.data.as_chunks::<512>().0 {
            let raw = tile[496] & 0x7f;
            if raw > 63 {
                bases.insert(raw);
            }
            for lane in 0..64 {
                let nibble = (tile[448 + lane / 2] >> (4 * (lane % 2))) & 15;
                let shift = i32::from(raw & 63) + i32::from(nibble) - offset;
                if shift > 48 {
                    shifts.insert(shift);
                }
            }
        }
    }
    Ok((bases, shifts))
}

/// Require that the W4 N9 shift probes (bases 78, 126 and 127 for O16, 70,
/// 126 and 127 for O8) and the W4b over-shift probes (lane shifts 49..63
/// after the wrap) still replay exactly.
fn check_beyond_limit_records(
    window: &str,
    jobs: &[Replay],
    replay: &WindowReplay,
    expected: &BeyondLimits,
) -> Result<()> {
    let mut bases = BTreeSet::new();
    let mut shifts = BTreeSet::new();
    let mut records = 0;
    let mut failed = Vec::new();
    for (job, &exact) in jobs.iter().zip(&replay.exact_records) {
        let (b, s) = beyond_post_mac_limits(job)?;
        if b.is_empty() && s.is_empty() {
            continue;
        }
        records += 1;
        bases.extend(b);
        shifts.extend(s);
        if !exact {
            failed.push(job.context.clone());
        }
    }
    let shift_range = (
        shifts.first().copied().unwrap_or(0),
        shifts.last().copied().unwrap_or(0),
    );
    println!(
        "{window} beyond post-MAC limits: records={records} EXACT={} bases={bases:?} shifts={}..={}",
        records - failed.len(),
        shift_range.0,
        shift_range.1,
    );
    if !failed.is_empty() {
        return Err(format!(
            "{window}: records with post-MAC bases above 63 or lane shifts above 48 no longer replay bit-exact: {failed:?}"
        )
        .into());
    }
    let expected_bases: BTreeSet<_> = expected.bases.iter().copied().collect();
    if (records, &bases, shift_range) != (expected.records, &expected_bases, expected.shifts) {
        return Err(format!(
            "{window}: expected {} beyond-limit records with bases {expected_bases:?} and shifts {:?}, found {records} with {bases:?} and {shift_range:?}",
            expected.records, expected.shifts
        )
        .into());
    }
    Ok(())
}

/// W4 and W4b records outside the compiler's post-MAC limits: record count,
/// raw base bytes above 63, and the lowest and highest lane shift above 48
/// before the 6-bit wrap.
struct BeyondLimits {
    records: usize,
    bases: &'static [u8],
    shifts: (i32, i32),
}

const BEYOND_LIMITS: [(&str, BeyondLimits); 2] = [
    (
        "W4",
        BeyondLimits {
            records: 25,
            bases: &[70, 78, 126, 127],
            shifts: (49, 71),
        },
    ),
    (
        "W4b",
        BeyondLimits {
            records: 13,
            bases: &[70, 78, 126, 127],
            shifts: (49, 71),
        },
    ),
];

#[test]
fn archived_silicon() -> Result<()> {
    let Some(root) = corpus_root()? else {
        return Ok(());
    };
    // Reconcile the complete manifest and record coverage before running the VM.
    let w3a = collect(&root, &["w3a"])?;
    let w3a2 = collect(&root, &["w3a2"])?;
    let w3b2 = collect(&root, &["w3b2"])?;
    let w4 = collect(&root, &["w4"])?;
    let w4b = collect(&root, &["w4b"])?;
    let w4c = collect(&root, &["w4c"])?;
    let w1 = collect(&root, &["w1"])?;
    let w5 = collect(&root, &["w5"])?;
    let w5b = collect(&root, &["w5b"])?;
    let w5b2 = collect(&root, &["w5b2"])?;
    let w5c = collect(&root, &["w5c"])?;
    let w5d = collect(&root, &["w5d"])?;
    let w6w = collect(&root, &["w6w"])?;
    let arch: Vec<_> = ARCH
        .iter()
        .map(|&w| collect(&root, &[w]).map(|jobs| (w, jobs)))
        .collect::<Result<_>>()?;
    let offload: Vec<_> = OFFLOAD
        .iter()
        .map(|&(w, e8, _, skip)| collect(&root, &[w]).map(|jobs| (w, e8, skip, jobs)))
        .collect::<Result<_>>()?;
    let exact_windows: Vec<_> = EXACT_WINDOWS
        .iter()
        .map(|&(w, _)| collect(&root, &[w]).map(|jobs| (w, jobs)))
        .collect::<Result<_>>()?;

    let mut repeatability = BTreeMap::<(String, String), Repeatability>::new();
    for job in &w5 {
        let run = format!("run{}", job.run_suffix);
        repeatability
            .entry((run, job.entry.family.clone()))
            .or_default()
            .observe(job)?;
    }
    for ((run, family), observations) in repeatability {
        let (same, repeated) = observations.cold_matches();
        println!(
            "{run} {family} stable records={}/{} same cold rounds={same}/{repeated}",
            observations.stable, observations.records,
        );
    }

    let threads = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    let mut defined_exact = 0;
    let mut defined_diff = 0;
    for (window, jobs, expected, unwritten) in [
        ("W3a", &w3a, 59, 39),
        ("W3a2", &w3a2, 1901, 740),
        ("W3b2", &w3b2, 910, 0),
        ("W4", &w4, 210, 0),
        ("W4b", &w4b, 90, 0),
        ("W4c", &w4c, 29, 0),
    ] {
        let replay = replay_independent(&root, window, jobs, &threads)?;
        let (exact, diff) = (replay.exact, replay.diff);
        if (exact, diff, jobs.len() - exact - diff) != (expected, 0, unwritten) {
            return Err(format!("{window}: expected {expected} exact, zero differences and {unwritten} unwritten records").into());
        }
        if let Some((_, expected)) = BEYOND_LIMITS.iter().find(|(w, _)| *w == window) {
            check_beyond_limit_records(window, jobs, &replay, expected)?;
        }
        // W4c is reported separately for continuity with the published totals.
        if window == "W4c" {
            continue;
        }
        defined_exact += exact;
        defined_diff += diff;
    }
    // W6W and the architecture probes are reported separately, outside the published totals.
    replay_w6w(&root, &w6w, &threads)?;
    replay_arch(&root, &arch, &threads)?;
    let (exact, diff, fitted) = ordered::run(
        &w1,
        &w5,
        [("W5b", &w5b), ("W5b2", &w5b2), ("W5c", &w5c), ("W5d", &w5d)],
    )?;
    defined_exact += exact;
    defined_diff += diff;
    println!("DEFINED EXACT={defined_exact} DIFF={defined_diff} fitted={fitted}");
    if (defined_exact, defined_diff, fitted) != (16_263, 0, 35) {
        return Err("archived replay did not match the required exact coverage".into());
    }
    replay_offload(&offload)?;
    replay_exact_windows(&root, &exact_windows, &threads)?;
    Ok(())
}

#[test]
fn w3a2_n3_tile_cancellation() {
    // Literal rows from r0_N3_a16_i30_k*_n1, channels 3, 7, 19 and 23.
    // Rows 0/1 have uniform inputs. Rows 2/3 alternate signs between banks.
    let captures = [
        (
            256,
            [
                [63, 1992, 63, 1992],
                [-63, -2000, -63, -2000],
                [2048, 1064, 2048, 1064],
                [-2048, -1068, -2048, -1068],
            ],
        ),
        (
            384,
            [
                [0, -956, -1961, -988],
                [0, 968, 1969, 1000],
                [2048, 2048, 2048, 2048],
                [-2048, -2048, -2048, -2048],
            ],
        ),
        (
            1024,
            [
                [0, 0, -2048, -2048],
                [0, 0, 2048, 2048],
                [0, 0, 2048, 2048],
                [0, 0, -2048, -2048],
            ],
        ),
        (
            2048,
            [
                [0, -956, -2048, -2048],
                [0, 968, 2048, 2048],
                [0, -956, 2048, 2048],
                [0, 968, -2048, -2048],
            ],
        ),
        (
            4096,
            [
                [0, -956, -2048, -2048],
                [0, 968, 2048, 2048],
                [0, -956, 2048, 2048],
                [0, 968, -2048, -2048],
            ],
        ),
    ];
    let cases = mxcc_target::generate_char_probe_suite(&[mxcc_target::CharFamily::N3]);
    assert_eq!(cases.len(), captures.len());
    for (case, (k, rows)) in cases.iter().zip(captures) {
        let probe = case.build(1).unwrap();
        assert_eq!(probe.params["k"], k);
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        let input: Vec<_> = probe.raw_input.iter().map(|&b| b as i8).collect();
        let result = vm.run_mxq_i8(&probe.mxq, &[&input]).unwrap();
        let data = &result.outputs[0].data_i8;
        for (row, expected) in rows.into_iter().enumerate() {
            let actual = [3, 7, 19, 23].map(|c| {
                let i = row * 64 + c;
                mxcc_quant::decode_a16_s8s8_lane(data[i], data[i + 256])
            });
            assert_eq!(actual, expected, "K={k} row={row}");
        }
    }
}

#[test]
fn w4_a16_pass_crossings() {
    use mxcc_target::{CharFamily, generate_char_probe_suite, generate_w4b_probe_suite};

    // Round zero, row zero. OC0..15 compare adjacent continuation slots,
    // OC16..31 sweep +++- on reset. N12 crosses in a later block.
    let mut captures = BTreeMap::from([
        (
            "N11_w8a16o16_order_m1_kt6_n1",
            ([0, 1, 2, 3], [8256, 16256, 16256, 8256]),
        ),
        (
            "N11_w8a16o16_order_m4_kt15_n1",
            ([2, 3, 16, 17], [8256, 16256, 16256, 8256]),
        ),
        (
            "N11_w8a16o16_order_m4_kt32_n1",
            ([7, 8, 19, 20], [16256, 8256, 8256, 16256]),
        ),
        ("N12_w2a16o16_cross_n1", ([0, 18, 19, 35], [0, -3, 0, -4])),
        // W4b changes the neighbors, keeping the same K and M carriers.
        // The direction in the odd pass changes when it commits output.
        (
            "N11_w8a16o16_w4b_m4_kt17_block0_n1",
            ([0, 20, 32, 52], [16256, 16256, 8256, 8256]),
        ),
        (
            "N11_w8a16o16_w4b_m4_kt64_block0_n1",
            ([3, 23, 24, 35], [16256, 16256, 8256, 8256]),
        ),
        (
            "N11_w8a16o16_w4b_m4_kt64_block1_n1",
            ([7, 23, 24, 38], [16256, 8256, 16256, 8256]),
        ),
        (
            "N12_w2a16o16_w4b_interior_n1",
            ([13, 29, 41, 57], [0, 0, -12, -12]),
        ),
    ]);
    for case in generate_char_probe_suite(&[CharFamily::N11, CharFamily::N12])
        .into_iter()
        .chain(generate_w4b_probe_suite())
    {
        let probe = case.build(1).unwrap();
        let Some((channels, expected)) = captures.remove(probe.id.as_str()) else {
            continue;
        };
        let mut vm = AriesVm::new(VmConfig::default()).unwrap();
        let input: Vec<_> = probe.raw_input.iter().map(|&b| b as i8).collect();
        let result = vm.run_mxq_i8(&probe.mxq, &[&input]).unwrap();
        let data = &result.outputs[0].data_i8;
        let actual =
            channels.map(|c| mxcc_quant::decode_a16_s8s8_lane(data[c], data[c + data.len() / 2]));
        assert_eq!(actual, expected, "{}", probe.id);
    }
    assert!(captures.is_empty());
}

// Keep opcode and register fields, all flag bytes, dependency masks and DMA
// descriptors. Only varying scalar immediates and branch targets are ignored.
fn instruction_shapes(mxq: &MxqFile) -> Result<BTreeSet<(u32, u32)>> {
    let mut shapes = BTreeSet::new();
    // Version 8 files keep their programs behind the blobs.
    let blobs = mxq.bundles.iter().flat_map(|bundle| {
        let inb = match &bundle.tail {
            TailSection::V8InbIvg { inb, .. } => inb.as_slice(),
            TailSection::V7Rlc(_) => &[],
        };
        bundle.blobs.iter().chain(inb.iter().map(|e| &e.blob))
    });
    for blob in blobs {
        if !matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap) {
            continue;
        }
        for word in mxcc_isa::decode_stream(&blob.data)? {
            let lo = match word.major_opcode() {
                0x20 | 0x24 | 0x48 | 0x49 | 0x68 | 0x6a | 0x6b => 0,
                _ => word.lo,
            };
            shapes.insert((word.hi, lo));
        }
    }
    Ok(shapes)
}

#[test]
fn w4_uses_archived_instruction_shapes() -> Result<()> {
    use mxcc_target::{CharFamily, generate_char_probe_suite};

    let Some(root) = corpus_root()? else {
        return Ok(());
    };
    let programs: BTreeSet<_> = collect(&root, W3)?
        .into_iter()
        .filter(|job| {
            matches!(
                job.entry.family.as_str(),
                "N1" | "N2" | "N3" | "N4" | "N5" | "N6"
            )
        })
        .chain(collect(&root, &["start3", "start8", "ship1", "plan1"])?)
        .map(|job| job.entry.mxq.clone())
        .collect();
    let mut known = BTreeSet::new();
    for path in &programs {
        known.extend(
            instruction_shapes(&archive::parse_mxq(path)?)
                .map_err(|err| format!("{}: {err}", path.display()))?,
        );
    }
    let cases = generate_char_probe_suite(&[
        CharFamily::N8,
        CharFamily::N9,
        CharFamily::N10,
        CharFamily::N11,
        CharFamily::N12,
    ]);
    for case in &cases {
        let probe = case.build(1).unwrap();
        let shapes = instruction_shapes(&probe.mxq)?;
        let new: Vec<_> = shapes.difference(&known).collect();
        if !new.is_empty() {
            return Err(format!("{}: new shapes {new:x?}", probe.id).into());
        }
    }
    println!(
        "{} W4 programs checked against {} archived carriers",
        cases.len(),
        programs.len()
    );
    Ok(())
}

// The selected GEMM carriers have planar inputs and 512-byte FF44 records.
// Check complete packed weight bytes, decoded inputs and each parameter field
// separately. W4b and W4c change their combinations.
fn operand_values(
    mxq: &MxqFile,
    input: &[u8],
    params: &serde_json::Value,
) -> Result<BTreeSet<(&'static str, i32)>> {
    let mut values = BTreeSet::new();
    let field = |name: &str| -> Result<usize> {
        let v = params[name]
            .as_u64()
            .ok_or_else(|| format!("missing or invalid {name}"))?;
        Ok(usize::try_from(v)?)
    };
    if params["in_act_bits"] == 16 {
        let plane = field("m")?
            .checked_mul(64)
            .filter(|&p| p > 0 && p <= usize::MAX / 2)
            .ok_or("invalid A16 plane size")?;
        if !input.len().is_multiple_of(2 * plane) {
            return Err("truncated A16 operand".into());
        }
        for tile in input.chunks_exact(2 * plane) {
            let (hi, lo) = tile.split_at(plane);
            for (&h, &l) in hi.iter().zip(lo) {
                values.insert(("A16", mxcc_quant::decode_a16_s8s8_lane(h as i8, l as i8)));
            }
        }
    } else {
        values.extend(input.iter().map(|&x| ("A8", i32::from(x as i8))));
    }
    let width = match field("weight_bits")? {
        2 => "W2",
        4 => "W4",
        8 => "W8",
        bits => return Err(format!("unexpected weight width {bits}").into()),
    };
    let cols = field("output_channels")?;
    for blob in mxq.bundles.iter().flat_map(|b| &b.blobs) {
        match blob.kind {
            BlobKind::Weights => values.extend(blob.data.iter().map(|&b| (width, i32::from(b)))),
            BlobKind::Params => {
                if cols.div_ceil(64) > blob.data.len() / 512 {
                    return Err("truncated FF44 parameters".into());
                }
                let channels = mxcc_quant::decode_post_mac_params(&blob.data, cols);
                if channels.len() != cols {
                    return Err("FF44 channel count mismatch".into());
                }
                for p in channels {
                    values.extend([
                        ("bias", p.bias_i24),
                        ("positive gain", i32::from(p.mult_pos)),
                        ("negative gain", i32::from(p.mult_neg)),
                        ("base", i32::from(p.base_shift_hw)),
                        ("nibble", i32::from(p.shift_lo)),
                    ]);
                }
            }
            _ => {}
        }
    }
    Ok(values)
}

/// A store to DDR, not a sync of its unit.
fn is_store(word: u64) -> bool {
    word >> 56 == 0x0c && word >> 53 & 7 == 5 && word & 0x1_0000 == 0
}

/// What a one-core program does from the `CTRL_77` pair after its start-up through its last store:
/// every instruction but scalar ones, in the order of execution, with the values it reads. Register
/// numbers and the order in which registers are set are left out, because the compiler may choose
/// them anew. Everything else counts: K, pass lengths, accumulator offsets, DMA addresses and
/// lengths, waits, flags and branches taken. The loader, start-up and completion around the body
/// have their own card runs.
fn gemm_reads(mxq: &MxqFile, input: &[i8]) -> Result<String> {
    use std::fmt::Write as _;
    // The trace keeps every step, so a program that never ends must stop early.
    let mut vm = AriesVm::new_for_numerics_test(VmConfig {
        max_steps_per_core: 100_000,
        ..VmConfig::default()
    })?;
    let mut program = vm.load_mxq(mxq)?;
    let (_, trace) = timing::capture(&mut vm, &mut program, &[input], &Dispatch::default())?;
    let [core] = trace.cores.as_slice() else {
        return Err("expected a one-core program".into());
    };
    let steps = &core.steps;
    let start = steps
        .iter()
        .position(|s| s.word >> 56 == 0x77)
        .ok_or("no CTRL_77 after the start-up")?;
    let end = steps
        .iter()
        .rposition(|s| is_store(s.word))
        .ok_or("no store")?;
    let mut regs = [0u32; 64];
    let mut out = String::new();
    for (i, step) in steps[..=end].iter().enumerate() {
        if i >= start {
            // The units also read r5 and r48 to r63, without naming them.
            let fixed = (regs[5], &regs[48..]);
            let word = step.word;
            match step.op {
                Op::Mac(flags) | Op::Vec(flags) | Op::Sfu(flags) => {
                    let named: [u32; 10] =
                        std::array::from_fn(|i| regs[(word >> (53 - 5 * i) & 31) as usize]);
                    writeln!(out, "{:x} {flags:x} {named:x?} {fixed:x?}", word >> 58)?;
                }
                // The word without its register fields.
                Op::Dma(_) if word & 0x1_0000 == 0 => {
                    let Work::Dma { geometry, .. } = &step.work else {
                        return Err(format!("no transfer at {:#x}", step.pc).into());
                    };
                    let rest = word & !((1 << 53) - (1 << 17));
                    writeln!(out, "{rest:x} {geometry:x?} {fixed:x?}")?;
                }
                Op::Region(region) => {
                    writeln!(out, "{region:x?} {fixed:x?}")?;
                }
                // The opcode tells the first, a middle and the last wait of a group apart.
                Op::Dependency(dependency) => writeln!(out, "{:x} {dependency:x?}", word >> 56)?,
                Op::Branch { taken, .. } => writeln!(out, "branch {taken}")?,
                Op::Scalar { opcode, .. } if opcode != 0x77 => {}
                _ => writeln!(out, "{word:x}")?,
            }
        }
        for register in &step.writes {
            regs[usize::from(register.index)] = register.value;
        }
    }
    Ok(out)
}

/// Needs no archive. Two settings of different registers may change places, unless a loop jumps
/// between them. One changed bit in each word shows, and so does a middle wait in place of the last
/// one. A few adds and moves are the exception: nothing reads their result any more.
#[test]
fn gemm_reads_ignore_only_the_order_of_settings() {
    let probe = mxcc_target::generate_w4b_probe_suite()[0].build(1).unwrap();
    let input: Vec<i8> = probe.raw_input.iter().map(|&b| b as i8).collect();
    let blob = probe.mxq.bundles[0]
        .blobs
        .iter()
        .position(|b| b.kind == BlobKind::Instructions)
        .unwrap();
    let words = mxcc_isa::decode_stream(&probe.mxq.bundles[0].blobs[blob].data).unwrap();
    let reads = |words: &[mxcc_isa::Instruction]| {
        let mut mxq = probe.mxq.clone();
        mxq.bundles[0].blobs[blob].data = mxcc_isa::encode_stream(words);
        mxq.recompute_checksums();
        gemm_reads(&mxq, &input).ok()
    };
    let expected = reads(&words).expect("the probe runs");
    let start = words.iter().position(|w| w.major_opcode() == 0x77).unwrap();
    let end = words
        .iter()
        .rposition(|w| is_store(u64::from(w.hi) << 32 | u64::from(w.lo)))
        .unwrap();
    let targets: BTreeSet<_> = words
        .iter()
        .filter(|w| matches!(w.major_opcode(), 0x6a | 0x6b))
        .map(|w| w.lo as usize / 8)
        .collect();
    let setting = |w: &mxcc_isa::Instruction| (w.major_opcode() == 0x20).then_some(w.hi & 63);
    let (mut swapped, mut waits, mut unseen) = (0, 0, 0);
    for i in start..=end {
        if let (Some(a), Some(b)) = (setting(&words[i]), setting(&words[i + 1]))
            && a != b
            && !targets.contains(&(i + 1))
        {
            let mut words = words.clone();
            words.swap(i, i + 1);
            assert_eq!(reads(&words).as_ref(), Some(&expected), "swap at {i}");
            swapped += 1;
        }
        let op = words[i].major_opcode();
        if matches!(op, 0x05 | 0x06) {
            let mut words = words.clone();
            words[i].hi ^= 0x0300_0000;
            assert_ne!(reads(&words).as_ref(), Some(&expected), "wait at {i}");
            waits += 1;
        }
        // One bit of an immediate, a source register, a wait, a length or a flag.
        let mut changed = words.clone();
        changed[i].lo ^= match op {
            0x20 => 64,
            0x2e => 1 << 26,
            _ => 1,
        };
        if reads(&changed).as_ref() == Some(&expected) {
            assert!(matches!(op, 0x2e | 0x48), "unseen change at {i}");
            unseen += 1;
        }
    }
    assert!(
        swapped > 50 && waits > 10 && unseen <= 8,
        "{swapped} {waits} {unseen}"
    );
}

#[test]
fn w4_followups_reuse_archived_streams_and_operand_values() -> Result<()> {
    // Everything that an instruction reads must match a single recorded carrier.
    let bytes = |input: &[u8]| input.iter().map(|&b| b as i8).collect::<Vec<_>>();
    let Some(root) = corpus_root()? else {
        return Ok(());
    };
    let mut seen = BTreeSet::new();
    let mut known = BTreeSet::new();
    let mut operands = BTreeSet::new();
    for job in collect(&root, W3)?
        .into_iter()
        .chain(collect(&root, &["w4"])?)
    {
        let e = &job.entry;
        if matches!(
            e.family.as_str(),
            "N1" | "N2" | "N3" | "N8" | "N9" | "N10" | "N11" | "N12"
        ) && seen.insert(e.mxq.clone())
        {
            let mxq = job.mxq()?;
            let input = job.input()?;
            known.insert(gemm_reads(&mxq, &bytes(&input)).map_err(|err| job.error(err))?);
            operands.extend(operand_values(&mxq, &input, &e.params).map_err(|err| job.error(err))?);
        }
    }
    for (window, cases) in [
        ("W4b", mxcc_target::generate_w4b_probe_suite()),
        ("W4c", mxcc_target::generate_w4c_probe_suite()),
    ] {
        for case in &cases {
            let probe = case.build(1).unwrap();
            let reads = gemm_reads(&probe.mxq, &bytes(&probe.raw_input))?;
            assert!(known.contains(&reads), "{}", probe.id);
            let values = operand_values(&probe.mxq, &probe.raw_input, &probe.params)?;
            let new: Vec<_> = values.difference(&operands).collect();
            assert!(new.is_empty(), "{}: new operands {new:?}", probe.id);
        }
        println!(
            "{} {window} programs reuse archived instruction streams and operand values",
            cases.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires all archived MLA100 captures"]
fn archived_silicon_required() -> Result<()> {
    std::env::var_os("MLA100_CORPUS_DIR").ok_or("set MLA100_CORPUS_DIR")?;
    archived_silicon()?;
    w4_uses_archived_instruction_shapes()?;
    w4_followups_reuse_archived_streams_and_operand_values()
}
