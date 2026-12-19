// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use mxcc_container::MxqFile;
use rayon::prelude::*;
use serde::Serialize;

use crate::{AriesVm, VmConfig, VmMode, VmRunResult};

use super::super::{self as timing, Calibration, DeviceReport, Dispatch, NativeTrace, Stall};
use super::completion::work_interval;
use super::corpus::{Case, Corpus, checked_bytes, is_carrier, is_extension, is_numerics};
use super::model::{DRIVER, POLICIES, Reduced, Series, late};
use super::split::Split;
use super::stats::{Row, TIMER_US, huber, median, predict};
use super::{Result, invalid};

#[derive(Clone, Serialize)]
pub(super) struct ReplayPoint {
    pub cold_us: f64,
    pub warm_us: f64,
    pub cold_cycles: u64,
    pub warm_cycles: u64,
    pub warm_unit_busy: BTreeMap<String, u64>,
    pub warm_stalls: BTreeMap<Stall, u64>,
    pub critical_pc: Option<u32>,
    pub replay_bytes: u128,
    pub terminal_doorbell_cycle: Option<u64>,
}

impl ReplayPoint {
    fn reports(cold: &DeviceReport, warm: &DeviceReport) -> Option<Self> {
        let core = warm.cores.iter().max_by_key(|c| c.halt)?;
        Some(Self {
            cold_us: cold.ns? * 0.001,
            warm_us: warm.ns? * 0.001,
            cold_cycles: cold.cycles,
            warm_cycles: warm.cycles,
            warm_unit_busy: core.unit_busy_cycles.clone(),
            warm_stalls: core.stalls.clone(),
            critical_pc: warm.critical_path.last().map(|p| p.pc),
            replay_bytes: warm.service_bytes,
            terminal_doorbell_cycle: warm.cores.iter().filter_map(|c| c.last_doorbell).max(),
        })
    }
}

type Trial = std::result::Result<ReplayPoint, String>;

pub(super) struct Grid {
    pub trials: BTreeMap<usize, Vec<Trial>>,
}

fn raw_output(run: &VmRunResult) -> Vec<u8> {
    run.outputs
        .iter()
        .flat_map(|o| o.data_i8.iter().map(|&v| v as u8))
        .collect()
}

fn err(reason: impl std::fmt::Display) -> String {
    reason
        .to_string()
        .lines()
        .next()
        .unwrap_or("replay failed")
        .to_owned()
}

fn mode(name: &str) -> Result<VmMode> {
    match name {
        "single" => Ok(VmMode::Single),
        "global4" => Ok(VmMode::Global4),
        "global8" => Ok(VmMode::Global8),
        _ => Err(invalid("unsupported VM mode")),
    }
}

fn trace_case(corpus: &Corpus, index: usize) -> Result<(NativeTrace, NativeTrace)> {
    let case = &corpus.cases[index];
    let checks_output = case.entry.expected.is_some() || is_carrier(case.window);
    let output_hash = if checks_output {
        Some(
            case.output_hash()
                .ok_or_else(|| invalid("archived output varies across calls or rounds"))?,
        )
    } else {
        None
    };
    let sums = &corpus.sums[&case.stage];
    let mxq = checked_bytes(&case.stage, sums, &case.entry.mxq)?;
    let input = checked_bytes(&case.stage, sums, &case.entry.input)?;
    let expected = case
        .entry
        .expected
        .as_ref()
        .map(|p| checked_bytes(&case.stage, sums, p))
        .transpose()?;
    let parsed = MxqFile::parse(&mxq).map_err(err).map_err(invalid)?;
    let placement = case.batches[0].placement.as_ref();
    if case
        .batches
        .iter()
        .any(|b| b.placement.as_ref().map(|p| p.base) != placement.map(|p| p.base))
    {
        return Err(invalid(
            "DDR base changes across rounds; distinct runtime maps required",
        ));
    }
    let mut vm = AriesVm::new(VmConfig {
        mode: mode(&case.entry.mode)?,
        relocate_ddr_base: placement.map(|p| p.base),
        max_steps_per_core: 2_000_000,
        ..VmConfig::default()
    })
    .map_err(err)
    .map_err(invalid)?;
    let mut prog = vm.load_mxq(&parsed).map_err(err).map_err(invalid)?;
    let input: Vec<i8> = input.into_iter().map(|v| v as i8).collect();
    let (cold, cold_trace) = timing::capture(&mut vm, &mut prog, &[&input], &Dispatch { id: 0 })
        .map_err(err)
        .map_err(invalid)?;
    let (warm, warm_trace) = timing::capture(&mut vm, &mut prog, &[&input], &Dispatch { id: 1 })
        .map_err(err)
        .map_err(invalid)?;
    if let Some(output_hash) = output_hash {
        let warm_output = raw_output(&warm);
        if raw_output(&cold) != warm_output {
            return Err(invalid("cold/warm VM bytes disagree"));
        }
        if !case.reference_diff && expected.is_some_and(|bytes| bytes != warm_output) {
            return Err(invalid("VM bytes disagree with the staged expectation"));
        }
        let hash = warm_output
            .iter()
            .fold(0xcbf29ce484222325u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
        if output_hash != format!("{hash:016x}") {
            return Err(invalid("VM output hash disagrees with the runner"));
        }
    }
    Ok((cold_trace, warm_trace))
}

pub(super) fn vision(path: &Path, mode_name: &str, cal: &Calibration) -> Result<ReplayPoint> {
    let parsed = MxqFile::parse(&std::fs::read(path)?)
        .map_err(err)
        .map_err(invalid)?;
    if parsed.bundles.len() != 1 {
        return Err(invalid(
            "vision archive lacks per-bundle input, dispatch order and residency",
        ));
    }
    let mut vm = AriesVm::new(VmConfig {
        mode: mode(mode_name)?,
        max_steps_per_core: 2_000_000,
        ..VmConfig::default()
    })
    .map_err(err)
    .map_err(invalid)?;
    let mut prog = vm.load_mxq(&parsed).map_err(err).map_err(invalid)?;
    let ins: Vec<_> = prog
        .inputs
        .iter()
        .map(|(d, _)| {
            let bytes = crate::vm::checked_tensor_len(d.logical_shape, "archived vision input")
                .map_err(err)
                .map_err(invalid)?;
            Ok(vec![0i8; bytes * (prog.in_act_bits as usize / 8)])
        })
        .collect::<Result<_>>()?;
    let ins: Vec<_> = ins.iter().map(Vec::as_slice).collect();
    let (cold, ct) = timing::capture(&mut vm, &mut prog, &ins, &Dispatch { id: 0 })
        .map_err(err)
        .map_err(invalid)?;
    let (warm, wt) = timing::capture(&mut vm, &mut prog, &ins, &Dispatch { id: 1 })
        .map_err(err)
        .map_err(invalid)?;
    if raw_output(&cold) != raw_output(&warm) {
        return Err(invalid(
            "vision replay changed output across residency states",
        ));
    }
    replay_pair(&ct, &wt, cal).map_err(invalid)
}

fn replay_pair(cold: &NativeTrace, warm: &NativeTrace, cal: &Calibration) -> Trial {
    let warm = timing::replay(warm, cal).map_err(err)?;
    let cold = timing::replay(cold, cal).map_err(err)?;
    ReplayPoint::reports(&cold, &warm).ok_or_else(|| "missing replay clock or halt".into())
}

pub(super) fn anchors(reduced: &Reduced<'_>, series: &Series) -> Vec<usize> {
    if series.cases.len() <= 3 || reduced.case(series.cases[0]).entry.family() == "C2" {
        return series.cases.clone();
    }
    let mut selected = Vec::new();
    // Replay a zero-entry path plus the positive loop separately, as branches
    // and the fixed reference pass can change between zero and positive N.
    selected.extend(
        series
            .cases
            .iter()
            .filter(|&&i| reduced.case(i).n() == Some(0))
            .copied(),
    );
    let positive: Vec<_> = series
        .cases
        .iter()
        .copied()
        .filter(|&i| reduced.case(i).n().unwrap_or(0) > 0)
        .collect();
    if let Some(&first) = positive.first() {
        selected.push(first);
        if let Some(&last) = positive
            .iter()
            .rev()
            .find(|&&i| i != first && reduced.case(i).n().unwrap() <= 16)
        {
            selected.push(last);
        }
    }
    selected
}

impl Grid {
    pub fn run(reduced: &Reduced<'_>, ids: &[usize], calibrations: &[Calibration]) -> Result<Self> {
        // Explicit bound so the offline fitting entry point cannot fan out with
        // host core count. Archive large DMA traces also use substantial RAM.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .map_err(err)
            .map_err(invalid)?;
        let rows: Vec<_> = pool.install(|| {
            ids.par_iter()
                .map(|&i| {
                    let trials = match trace_case(reduced.corpus, i) {
                        Ok((cold, warm)) => calibrations
                            .iter()
                            .map(|c| replay_pair(&cold, &warm, c))
                            .collect(),
                        Err(error) => vec![Err(err(error)); calibrations.len()],
                    };
                    (i, trials)
                })
                .collect()
        });
        Ok(Self {
            trials: rows.into_iter().collect(),
        })
    }

    pub fn point(&self, i: usize, variant: usize) -> Option<&ReplayPoint> {
        self.trials.get(&i)?.get(variant)?.as_ref().ok()
    }

    pub fn work(
        &self,
        reduced: &Reduced<'_>,
        series: &Series,
        i: usize,
        variant: usize,
        cold: bool,
    ) -> Option<(f64, bool)> {
        let work = |point: &ReplayPoint| if cold { point.cold_us } else { point.warm_us };
        if let Some(row) = self.trials.get(&i) {
            return row[variant].as_ref().ok().map(|point| (work(point), true));
        }
        let n = reduced.case(i).n()? as f64;
        if n == 0.0 {
            return None;
        }
        let mut sampled = series.cases.iter().filter_map(|&j| {
            let n = reduced.case(j).n()? as f64;
            (n > 0.0)
                .then(|| self.point(j, variant).map(|p| (n, work(p))))
                .flatten()
        });
        let (a, y) = sampled.next()?;
        let (b, z) = sampled.next_back()?;
        if b == a || z < y {
            return None;
        }
        Some(((y + (z - y) * (n - a) / (b - a)).max(0.0), false))
    }
}

pub(super) fn training_anchors(reduced: &Reduced<'_>, split: &Split) -> Vec<usize> {
    reduced
        .groups
        .iter()
        .filter(|g| split.train(&reduced.case(g.cases[0]).shape))
        .flat_map(|g| anchors(reduced, g))
        .collect()
}

#[derive(Serialize)]
pub(super) struct PolicyScore {
    pub policy: String,
    pub loss: f64,
    pub cases: usize,
    pub missing: usize,
}

pub(super) fn score_policy(
    reduced: &Reduced<'_>,
    split: &Split,
    grid: &Grid,
    q: timing::CompletionModel,
) -> Vec<PolicyScore> {
    POLICIES
        .iter()
        .enumerate()
        .map(|(variant, policy)| {
            let mut groups = BTreeMap::<String, (f64, usize)>::new();
            let mut cases = 0;
            let mut missing = 0;
            for s in &reduced.groups {
                let c = reduced.case(s.cases[0]);
                if !split.train(&c.shape) || !matches!(c.entry.family(), "C1" | "C6" | "C7") {
                    continue;
                }
                let e = groups.entry(c.entry.family().to_owned()).or_default();
                for &i in &s.cases {
                    let Some(actual) = reduced.value(i, DRIVER, false, None) else {
                        continue;
                    };
                    cases += 1;
                    e.1 += 1;
                    if let Some((pred, _)) = grid.work(reduced, s, i, variant, false) {
                        e.0 += huber(
                            (q.predict_ns(pred * 1000.0) * 0.001 - actual)
                                / reduced.observations[i].noise(DRIVER),
                        );
                    } else {
                        missing += 1;
                        e.0 += huber(60.0);
                    }
                }
            }
            PolicyScore {
                policy: policy.name(),
                loss: groups
                    .values()
                    .map(|&(loss, n)| loss / n.max(1) as f64)
                    .sum(),
                cases,
                missing,
            }
        })
        .collect()
}

pub(super) struct Datum {
    pub series: usize,
    pub point: Option<usize>,
    pub x: Vec<f64>,
    pub base: f64,
    pub sigma: f64,
    pub weight: f64,
    pub shape: String,
}

pub(super) fn joint_case(case: &Case) -> bool {
    matches!(case.entry.family(), "C3" | "C4" | "C5" | "C6" | "C7")
        || (is_numerics(case.window) && case.run == "run_a")
}

pub(super) fn on_lattice(driver_us: f64, q: timing::CompletionModel) -> bool {
    let phase = q.phase_ns * 0.001;
    let period = q.period_ns * 0.001;
    let level = ((driver_us - phase) / period).round().max(0.0);
    (driver_us - (phase + level * period)).abs() <= TIMER_US + 1e-9
}

pub(super) fn joint_features(
    reduced: &Reduced<'_>,
    split: &Split,
    grid: &Grid,
    q: timing::CompletionModel,
) -> Vec<Datum> {
    let mut datums = Vec::new();
    let mut cohorts = BTreeMap::<&str, usize>::new();
    for (g, s) in reduced.groups.iter().enumerate() {
        let c = reduced.case(s.cases[0]);
        if !split.train(&c.shape) || !joint_case(c) {
            continue;
        }
        let standalone = is_extension(c.window) || is_numerics(c.window);
        let cohort = if is_numerics(c.window) {
            "W4"
        } else {
            c.entry.family()
        };
        for &i in &s.cases {
            let Some(actual) = reduced.value(i, DRIVER, false, None) else {
                continue;
            };
            let [lo, hi] = work_interval(actual, q);
            let upper_only = lo == 0.0;
            if (standalone && !on_lattice(actual, q)) || (!standalone && upper_only) {
                continue;
            }
            let values: Option<Vec<_>> = (0..=4)
                .map(|j| Some(grid.work(reduced, s, i, j, false)?.0))
                .collect();
            let Some(values) = values else { continue };
            let x: Vec<_> = values[1..].iter().map(|v| 2.0 * (v - values[0])).collect();
            if x.iter().all(|v| v.abs() < 1e-7) {
                continue;
            }
            *cohorts.entry(cohort).or_default() += 1;
            datums.push(Datum {
                series: g,
                point: Some(i),
                base: values[0] - x.iter().sum::<f64>(),
                x,
                sigma: ((hi - lo) * 0.5).max(reduced.observations[i].noise(DRIVER)),
                weight: 0.25,
                shape: c.shape.clone(),
            });
        }
        let points = reduced.points(s, DRIVER, false, None);
        let Some(fit) = late(&points) else { continue };
        let span = points.last().unwrap().0 - points[0].0;
        if span <= 0.0 || fit.slope * span < q.period_ns * 0.001 {
            continue;
        }
        let slopes: Option<Vec<_>> = (0..=4)
            .map(|variant| {
                let predicted: Vec<_> = s
                    .cases
                    .iter()
                    .filter_map(|&i| {
                        Some((
                            reduced.case(i).n()? as f64,
                            grid.work(reduced, s, i, variant, false)?.0,
                        ))
                    })
                    .collect();
                Some(late(&predicted)?.slope)
            })
            .collect();
        let Some(slopes) = slopes else { continue };
        let x: Vec<_> = slopes[1..].iter().map(|v| 2.0 * (v - slopes[0])).collect();
        let base = slopes[0] - x.iter().sum::<f64>();
        if x.iter().all(|v| v.abs() < 1e-7) {
            continue;
        }
        *cohorts.entry(cohort).or_default() += 1;
        datums.push(Datum {
            series: g,
            point: None,
            x,
            base,
            sigma: (TIMER_US / span).max(0.001),
            weight: 1.0,
            shape: c.shape.clone(),
        });
    }
    for datum in &mut datums {
        let c = reduced.case(reduced.groups[datum.series].cases[0]);
        let cohort = if is_numerics(c.window) {
            "W4"
        } else {
            c.entry.family()
        };
        datum.weight /= cohorts[cohort] as f64;
    }
    datums
}

pub(super) fn joint_rows(
    reduced: &Reduced<'_>,
    datums: &[Datum],
    q: timing::CompletionModel,
    draw: Option<u64>,
) -> Vec<Row> {
    datums
        .iter()
        .filter_map(|d| {
            let (measured, upper_only) = if let Some(i) = d.point {
                let observed = reduced.value(i, DRIVER, false, draw)?;
                let [lo, hi] = work_interval(observed, q);
                let window = reduced.case(i).window;
                let standalone = is_extension(window) || is_numerics(window);
                if standalone && !on_lattice(observed, q) {
                    return None;
                }
                if standalone && lo == 0.0 {
                    (hi, true)
                } else {
                    ((lo + hi) * 0.5, false)
                }
            } else {
                let points = reduced.points(&reduced.groups[d.series], DRIVER, false, draw);
                (late(&points)?.slope, false)
            };
            Some(Row {
                x: d.x.clone(),
                y: measured - d.base,
                sigma: d.sigma,
                weight: d.weight,
                upper_only,
            })
        })
        .collect()
}

pub(super) fn shape_errors(
    reduced: &Reduced<'_>,
    datums: &[Datum],
    q: timing::CompletionModel,
) -> Vec<f64> {
    let rows = joint_rows(reduced, datums, q, None);
    let shapes: BTreeSet<_> = datums.iter().map(|d| &d.shape).collect();
    shapes
        .into_iter()
        .filter_map(|shape| {
            let training: Vec<_> = datums
                .iter()
                .zip(&rows)
                .filter(|(d, _)| &d.shape != shape)
                .map(|(_, row)| row.clone())
                .collect();
            if training.is_empty() {
                return None;
            }
            let fit = super::stats::nnls(&training, 4);
            median(
                datums
                    .iter()
                    .zip(&rows)
                    .filter(|(d, _)| &d.shape == shape)
                    .map(|(d, row)| {
                        row.residual(predict(&row.x, &fit)).abs()
                            / (row.y + d.base).abs().max(0.001)
                    }),
            )
        })
        .collect()
}
