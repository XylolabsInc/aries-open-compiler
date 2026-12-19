// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! W1 P2 and the W5 follow-ups. One VM per capture and one program per record.

use super::archive::hash;
use super::{AriesVm, BTreeMap, Replay, Result, VmConfig, execute, mode, output, summary};
use mxcc_isa::{SRAM_ACT_1A, SRAM_LUT_BASE, SRAM_WEIGHT_B0};
use mxcc_sim::sram::LocalSram;

const STATE_CANARIES: [&str; 3] = [
    "w5a_sfu_08_r00_domain0",
    "w5a_sfu_68_r00_domain0",
    "w5b_sfu_f3_row2048_domain0",
];

fn unsigned_dump(job: &Replay) -> Result<Vec<u8>> {
    job.dumps()?
        .into_iter()
        .next()
        .map(|dump| dump.into_iter().map(|b| b as u8).collect())
        .ok_or_else(|| job.error("expected cold output dump"))
}

fn input(job: &Replay) -> Result<Vec<i8>> {
    Ok(job.input()?.into_iter().map(|b| b as i8).collect())
}

fn local_sram(vm: &mut AriesVm) -> Result<&mut LocalSram> {
    vm.local_sram_mut(0, 0)
        .ok_or_else(|| "VM has no local SRAM".into())
}

fn seed(vm: &mut AriesVm, addr: u32, data: &[u8]) -> Result<()> {
    local_sram(vm)?.write("initial replay SRAM", addr, data)?;
    Ok(())
}

// The canary runner retained four distinct dumps, with the first four calls
// all different. For 08 find a compatible initial destination. For 68 use
// three warm transitions to infer the second multiplier's high byte.
fn infer_line(job: &Replay, high_gain: bool) -> Result<[u8; 64]> {
    let mxq = job.mxq()?;
    let x = input(job)?;
    let observations = job.dumps()?;
    if observations.len() != 4
        || job.record.calls.out_ids.get(..4) != Some(&[0, 1, 2, 3])
        || observations.iter().any(|dump| dump.len() < 64)
    {
        return Err(job.error("expected four distinct initial-state dumps of at least 64 bytes"));
    }
    let initial: Vec<_> = observations[0].iter().map(|&b| b as u8).collect();
    let mut candidates: [Vec<u8>; 64] = std::array::from_fn(|_| vec![]);
    for guess in 0..=u8::MAX {
        let mut vm = AriesVm::new(VmConfig::default())?;
        let mut prog = vm.load_mxq(&mxq).map_err(|err| job.error(err))?;
        let targets = if high_gain {
            seed(&mut vm, SRAM_ACT_1A, &initial)?;
            seed(&mut vm, SRAM_LUT_BASE + 16 * 64, &[guess; 64])?;
            &observations[1..]
        } else {
            seed(&mut vm, SRAM_ACT_1A, &[guess; 64])?;
            &observations[..1]
        };
        let mut fits = [true; 64];
        for (i, target) in targets.iter().enumerate() {
            let run = execute(&mut vm, &mut prog, &x, job, i)?;
            let out = output(&run, job)?
                .get(..64)
                .ok_or_else(|| job.error("short initial-state output"))?;
            for (f, (&sim, &card)) in fits.iter_mut().zip(out.iter().zip(target)) {
                *f &= sim == card;
            }
        }
        for (j, v) in fits.into_iter().enumerate() {
            if v {
                candidates[j].push(guess);
            }
        }
    }
    let mut values = [0u8; 64];
    for (j, options) in candidates.iter().enumerate() {
        let next = values[j.saturating_sub(1)].wrapping_add(1);
        values[j] = if high_gain && !options.contains(&0) && options.contains(&next) {
            next
        } else {
            *options
                .first()
                .ok_or_else(|| job.error(format!("lane {j}: no initial value")))?
        };
    }
    Ok(values)
}

fn calibration_lane(job: &Replay) -> Option<usize> {
    (job.record.round == 0
        && job.entry.params["mode_bits"] == 0xc000
        && job.entry.params["field_bits"] == 1)
        .then(|| job.entry.params["input"]["lane"].as_u64())
        .flatten()
        .filter(|lane| (32..64).contains(lane))
        .map(|lane| lane as usize)
}

fn condition_w5(vm: &mut AriesVm, jobs: &[Replay]) -> Result<[u8; 64]> {
    let canary = |id: &str| {
        jobs.iter()
            .find(|job| job.run_suffix == "_c" && job.entry.id == id)
            .ok_or_else(|| format!("missing W5 canary {id}"))
    };
    let [first, split, wide] = STATE_CANARIES;
    let (first, split, wide) = (canary(first)?, canary(split)?, canary(wide)?);
    seed(vm, SRAM_ACT_1A, &infer_line(first, false)?)?;
    // Unmodified portions of the first wide stores reveal the previous SRAM.
    let split_dump = unsigned_dump(split)?;
    let wide_dump = unsigned_dump(wide)?;
    seed(
        vm,
        SRAM_ACT_1A + 64,
        split_dump
            .get(64..)
            .filter(|tail| !tail.is_empty())
            .ok_or_else(|| split.error("missing split tail"))?,
    )?;
    seed(
        vm,
        SRAM_ACT_1A + 128,
        wide_dump
            .get(128..1984)
            .ok_or_else(|| wide.error("missing wide tail"))?,
    )?;
    let line = infer_line(split, true)?;
    seed(vm, SRAM_LUT_BASE + 16 * 64, &line)?;
    seed(vm, SRAM_LUT_BASE + 32 * 64, &line)?;

    // A one-hot upper-lane measurement reads each initially unobserved weight row.
    let mut seen = [false; 32];
    for job in jobs {
        let Some(lane) = calibration_lane(job) else {
            continue;
        };
        let row = lane - 32;
        let mut expected = [0; 64];
        expected[lane] = 4;
        let data = unsigned_dump(job)?;
        if seen[row] || input(job)? != expected || data.len() != 64 {
            return Err(job.error(format!("invalid calibration data for row {row}")));
        }
        seen[row] = true;
        seed(vm, SRAM_WEIGHT_B0 + 6144 + row as u32 * 64, &data)?;
    }
    if seen != [true; 32] {
        return Err("missing W5 rows for initial SRAM calibration".into());
    }
    Ok(line)
}

#[derive(Default)]
struct Count {
    exact: usize,
    diff: usize,
    bytes: usize,
    hashes: usize,
    varying: usize,
    fitted: usize,
    unwritten: usize,
    extrapolated_e8: usize,
}

fn check(vm: &mut AriesVm, job: &Replay, stats: &mut Count, condition: bool) -> Result<()> {
    let e = &job.entry;
    let c = &job.record.calls;
    vm.config.mode = mode(e);
    let mut prog = vm.load_mxq(&job.mxq()?).map_err(|err| job.error(err))?;
    let x = input(job)?;
    let dumps = job.dumps()?;
    if e.family == "W5d"
        && let Some(prediction) = &e.expected
    {
        let bytes = super::archive::read(prediction).map_err(|err| job.error(err))?;
        if !dumps
            .first()
            .is_some_and(|card| bytes.iter().copied().eq(card.iter().map(|&v| v as u8)))
        {
            return Err(job.error("W5d pipeline dump differs from the archived prediction"));
        }
    }
    // Intervening W1 P1/G2 loads and stores condition the next P2 program.
    if e.family.is_empty() && !e.id.starts_with("p2_") {
        execute(vm, &mut prog, &x, job, 0)?;
        return Ok(());
    }
    let mut diff = false;
    let mut unwritten = false;
    let mut extrapolated = false;
    for (i, &id) in c.out_ids.iter().enumerate() {
        // Collection validated every output ID against the hash inventory.
        let expected_hash = &c.out_hashes[id];
        let run = execute(vm, &mut prog, &x, job, i)?;
        extrapolated |= run.extrapolated_e8;
        let out = output(&run, job)?;
        if i == 0 {
            unwritten =
                e.expected.is_none() && vm.ddr.bank_stats().iter().all(|b| b.write_bytes == 0);
            if unwritten != e.id.starts_with("p2_17_") {
                return Err(job.error("unexpected DDR output coverage"));
            }
        }
        let bad = if let Some(card) = dumps.get(id) {
            stats.bytes += usize::from(!unwritten);
            out != card
        } else {
            stats.hashes += 1;
            hash(out) != *expected_hash
        };
        if bad && !diff && !unwritten {
            let detail = if let Some(card) = dumps.get(id) {
                summary(e, out, card)
            } else {
                format!("hash {} != {expected_hash}", hash(out))
            };
            println!("DIFF {} call={i} {detail}", job.context);
        }
        diff |= bad;
    }
    if extrapolated != vm.config.allow_experimental_e8 {
        return Err(job.error("unexpected experimental E8 coverage"));
    }
    if unwritten {
        stats.unwritten += 1;
        return Ok(());
    }
    stats.varying += usize::from(c.distinct_outputs > 1);
    stats.fitted += usize::from(condition);
    stats.extrapolated_e8 += usize::from(extrapolated);
    stats.exact += usize::from(!diff);
    stats.diff += usize::from(diff);
    Ok(())
}

pub(super) fn run(
    w1: &[Replay],
    w5: &[Replay],
    followups: [(&str, &[Replay]); 4],
) -> Result<(usize, usize, usize)> {
    let mut counts = BTreeMap::<(&str, String), Count>::new();
    let config = VmConfig::default();
    let mut vm = AriesVm::new(config.clone())?;
    let initial = condition_w5(&mut vm, w5)?;
    // Each follow-up independently starts from the W5 power-up state.
    let power_up = local_sram(&mut vm)?.clone();
    for job in w5 {
        let e = &job.entry;
        let group = if e.family == "W5W" {
            let bits = e.params["mode_bits"]
                .as_u64()
                .ok_or_else(|| job.error("missing mode_bits"))?;
            format!("W5W {bits:04x}")
        } else {
            let flag = e.params["flag"]
                .as_str()
                .ok_or_else(|| job.error("missing flag"))?;
            format!("W5 {flag}")
        };
        let condition = calibration_lane(job).is_some()
            || (job.run_suffix == "_c" && STATE_CANARIES.contains(&e.id.as_str()));
        check(
            &mut vm,
            job,
            counts.entry(("W5", group)).or_default(),
            condition,
        )?;
    }
    for (window, jobs) in followups {
        let mut vm = AriesVm::new(config.clone())?;
        *local_sram(&mut vm)? = power_up.clone();
        for job in jobs {
            vm.config.allow_experimental_e8 = matches!(
                (window, job.run_suffix, job.record.calls.order),
                ("W5b", "_c", 37 | 38) | ("W5b2", "_c", 36 | 37) | ("W5b2", "_a", 100 | 103)
            );
            let role = job.entry.params["role"]
                .as_str()
                .ok_or_else(|| job.error("missing role"))?;
            check(
                &mut vm,
                job,
                counts
                    .entry((window, format!("{window} {role}")))
                    .or_default(),
                false,
            )?;
        }
    }

    let mut vm = AriesVm::new(config)?;
    seed(&mut vm, SRAM_LUT_BASE + 32 * 64, &initial)?;
    for job in w1 {
        let group = if job.entry.id.starts_with("p2_") {
            format!("W1 {}", job.entry.id)
        } else {
            "conditioning".to_owned()
        };
        check(
            &mut vm,
            job,
            counts.entry(("W1", group)).or_default(),
            false,
        )?;
    }

    let (mut exact, mut diff, mut fitted, mut extrapolated) = (0, 0, 0, 0);
    let mut coverage = BTreeMap::<_, [usize; 4]>::new();
    for ((window, group), s) in counts {
        if group == "conditioning" {
            continue;
        }
        println!(
            "{group} EXACT={} DIFF={} fitted={} varying={} byte_calls={} hash_calls={} unwritten={} extrapolated_e8={}",
            s.exact, s.diff, s.fitted, s.varying, s.bytes, s.hashes, s.unwritten, s.extrapolated_e8
        );
        let row = coverage.entry(window).or_default();
        row[0] += s.exact;
        row[1] += s.diff;
        row[2] += s.unwritten;
        row[3] += s.extrapolated_e8;
        exact += s.exact;
        diff += s.diff;
        fitted += s.fitted;
        extrapolated += s.extrapolated_e8;
    }
    for (window, expected) in [
        ("W1", [216, 0, 8, 0]),
        ("W5", [4705, 0, 0, 0]),
        ("W5b", [39, 0, 0, 2]),
        ("W5b2", [4635, 0, 0, 4]),
        ("W5c", [2578, 0, 0, 0]),
        ("W5d", [920, 0, 0, 0]),
    ] {
        if coverage.get(window) != Some(&expected) {
            return Err(format!(
                "{window}: expected [exact, diff, unwritten, extrapolated] {expected:?}, got {:?}",
                coverage.get(window)
            )
            .into());
        }
    }
    println!("Ordered replay records using extrapolated E8: {extrapolated}");
    Ok((exact, diff, fitted))
}
