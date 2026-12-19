// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::path::Path;

use super::super::calibration::File;
use super::completion::ScalarFit;
use super::external::{Phases, Vision};
use super::model::{Reduced, StageFit};
use super::native::{Datum, Grid, PolicyScore, on_lattice};
use super::paths::{PathFit, PathScore};
use super::split::Split;
use super::stats::Row;
use super::{Draw, Result};

pub(super) struct Inputs<'a> {
    pub root: &'a Path,
    pub seed: u64,
    pub split: &'a Split,
    pub reduced: &'a Reduced<'a>,
    pub calibration: &'a File,
    pub completion: ScalarFit,
    pub draws: &'a [Draw],
    pub factors: [f64; 4],
    pub tuned: [bool; 4],
    pub joint_rank: usize,
    pub datums: &'a [Datum],
    pub rows: &'a [Row],
    pub leave_shape: &'a [f64],
    pub stages: &'a [StageFit],
    pub policies: &'a [PolicyScore],
    pub selected: usize,
    pub grid: &'a Grid,
    pub submit: &'a BTreeMap<String, f64>,
    pub path_fits: &'a [PathFit],
    pub path_score: &'a [PathScore],
    pub vision: &'a [Vision],
    pub phases: &'a Phases,
}

pub(super) fn write(path: &Path, input: Inputs<'_>) -> Result<()> {
    let cases = group_points(&input);
    let slopes = slopes(&input, &cases);
    let window_scores = window_scores(&cases);
    let profiles = profiles(input.rows, &input.factors);
    let legacy = legacy_comparison(input.root, &slopes)?;
    let details = path.with_extension("details.json");
    let calls = path.with_extension("calls.jsonl");

    let mut out = String::from("# MLA100 firmware 1.2.8 offline fit\n\n");
    writeln!(out, "Frozen split `{}`, seed `{}`. Train digest `{}` and validation digest `{}`. Firmware CRC `{:08x}`, {} MHz NPU from {} telemetry samples across {} runs.",
        input.split.digest, input.seed, input.calibration.train, input.calibration.holdout,
        input.reduced.corpus.fw_crc, input.reduced.corpus.clock_mhz,
        input.reduced.corpus.counts.values().map(|c| c.telemetry).sum::<usize>(),
        input.split.manifests.len()).unwrap();
    writeln!(out, "\n| Window | Records | Exact | No reference | Diagnostic diff | Variable output | Host calls | Paired driver calls | Ring wrap flags |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|").unwrap();
    for (name, c) in &input.reduced.corpus.counts {
        writeln!(
            out,
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {} |",
            c.records,
            c.exact,
            c.shells,
            c.diagnostic_diff,
            c.varying_output,
            c.calls,
            c.driver_calls,
            c.wrapped
        )
        .unwrap();
    }
    writeln!(out, "\nExcluded {} records. W3a ends at the first `C2_fence_n1` fault. Monitor windows span the earliest lane begin and latest lane end. Wrapped rings contribute only their matchable call suffix. Profiling retains call zero separately. W1 has no saved DDR base or span, so its replay uses VM placement.",
        input.reduced.corpus.excluded.len()).unwrap();
    writeln!(out, "W3c, W3c3 and W5b stop at their archived cold faults. W4 diagnostic differences and variable W5 captures retain completed timing calls. Replay scores for W4/W5 require stable archived output hashes and strict VM replay.").unwrap();
    writeln!(out, "\n## Completion and identified terms\n").unwrap();
    writeln!(out, "A separate POST_INFER completion term adds the first observed level to an integer number of periods. HALT ticks and device busy cycles remain in the cycle report. Threshold uses C2 to locate the first transition relative to modeled device work. The window lacks separate start, interrupt and wake timestamps.").unwrap();
    writeln!(
        out,
        "\n| Term | Unit | Point | 95% round/block interval | Evidence |\n|---|---|---:|---:|---|"
    )
    .unwrap();
    for (name, p) in input
        .calibration
        .params
        .iter()
        .filter(|(_, p)| p.ci95.is_some())
    {
        let [lo, hi] = p.ci95.unwrap();
        writeln!(
            out,
            "| `{name}` | {} | {:.3} | {:.3}–{:.3} | {} |",
            p.unit,
            p.estimate.unwrap(),
            lo,
            hi,
            p.evidence[0]
        )
        .unwrap();
    }
    for (name, p) in input
        .calibration
        .params
        .iter()
        .filter(|(_, p)| p.status == super::super::calibration::Status::Bounded)
    {
        writeln!(
            out,
            "| `{name}` | {} | bounded | — | {} |",
            p.unit, p.evidence[0]
        )
        .unwrap();
    }
    writeln!(out, "\n| W3a2 C2 alu16, warm N | Driver observed / predicted µs | Submit/wait observed / predicted µs | HALT µs |\n|---:|---:|---:|---:|").unwrap();
    for n in [0, 16, 64, 256, 1024] {
        if let Some(r) = cases.iter().find(|r| {
            !r.cold && r.window == "w3a2" && r.run == "run_a" && r.id == format!("C2_alu16_n{n}")
        }) {
            let format = |x: Option<f64>| x.map_or("—".into(), |x| format!("{x:.2}"));
            writeln!(
                out,
                "| {n} | {} / {} | {} / {} | {} |",
                format(r.duration_us[DRIVER]),
                format(r.driver_prediction_us),
                format(r.duration_us[NPU]),
                format(r.npu_prediction_us),
                format(r.device_work_us)
            )
            .unwrap();
        }
    }
    writeln!(out, "\nEach baseline uses positive-N Theil–Sen slopes with OLS as a check. The details file includes zero-point residuals, early increments, the first observed step and round omission. Stage regressions seed replay. The joint update uses finite differences of the native scheduler, Huber loss with a 1 µs driver timer floor, and equal family weights across late slopes and completion-bin work midpoints. Longer loop grids project the measured positive-N replay segment and carry a projection flag.").unwrap();
    writeln!(
        out,
        "\n| Stage | Group slopes | Shapes | Warm calls | Design rank |\n|---|---:|---:|---:|---:|"
    )
    .unwrap();
    for s in input.stages {
        writeln!(
            out,
            "| {} `{}` | {} | {} | {} | {}/{} |",
            s.family,
            s.route,
            s.slopes,
            s.shapes,
            s.calls,
            s.rank,
            s.terms.len()
        )
        .unwrap();
    }
    writeln!(out, "\nJoint replay rank {}/4 from {} equality rows and {} upper bounds ({} slope rows). Within one timer tick of the completion lattice, replayable training W3c/W3c3/W3c4 and W4 measurement points contribute whole-program evidence. First-bin rows penalize predicted HALT time above the bin ceiling. {} bootstrap refits resample each run's rounds and paired contiguous warm-call blocks. Replay factors use a fixed Jacobian and policy.",
        input.joint_rank, input.rows.iter().filter(|r| !r.upper_only).count(),
        input.rows.iter().filter(|r| r.upper_only).count(),
        input.datums.iter().filter(|d| d.point.is_none()).count(), input.draws.len()).unwrap();
    writeln!(out, "\n| Replay cost multiplier | Point | 95% interval | Profile minimum to maximum loss |\n|---|---:|---:|---:|").unwrap();
    for (i, name) in COMPONENTS.iter().enumerate() {
        let [lo, hi] = ci(input.draws.iter().map(|d| d.factors[i]).collect());
        let range = profiles[i]
            .iter()
            .map(|&(_, loss)| loss)
            .fold([f64::INFINITY, 0.0f64], |[a, b], v| [a.min(v), b.max(v)]);
        let interval = if input.tuned[i] {
            format!("{lo:.3}–{hi:.3}")
        } else {
            "assumed".into()
        };
        writeln!(
            out,
            "| {name} | {:.3} | {interval} | {:.2}–{:.2} |",
            input.factors[i], range[0], range[1]
        )
        .unwrap();
    }
    if let Some(p) = median(input.leave_shape.iter().copied()) {
        writeln!(out, "\nThe training leave-one-shape-out median error is {:.1}% across {} shapes using the local replay response.", p * 100.0, input.leave_shape.len()).unwrap();
    }
    writeln!(
        out,
        "Selected policy `{}`. Candidate loss/missing cases are {}.",
        input.policies[input.selected].policy,
        input
            .policies
            .iter()
            .map(|p| format!("{} {:.2}/{}", p.policy, p.loss, p.missing))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .unwrap();
    if let Some(delta) = median(legacy.iter().map(|row| row.delta_us_per_iteration.abs())) {
        writeln!(out, "Median absolute delta against the staged quick-fit driver slopes is {delta:.4} µs/iteration across {} matched groups. The quick fit includes N=0 and drops the first retained ring record.",
            legacy.len()).unwrap();
    }
    writeln!(out, "W1 DMA fits use the reported {} B polling threshold, effective direction/path and pinned chunk count. The archive has {} verified combinations. The details file records separate first-use setup observations, slopes, change-point tests and intervals.", input.reduced.corpus.poll_threshold, input.path_score.len()).unwrap();

    score_table(&mut out, &input, &cases, &slopes);
    window_table(&mut out, &window_scores);
    external_tables(&mut out, &input);
    writeln!(out, "\nDetailed observations, profiles, bootstrap draws and scores are in `{}`. Joined calls are in `{}`.",
        details.file_name().unwrap().to_string_lossy(), calls.file_name().unwrap().to_string_lossy()).unwrap();
    let mut output = BufWriter::new(fs::File::create(&details)?);
    serde_json::to_writer(
        &mut output,
        &json!({
            "split": input.split, "seed": input.seed, "counts": input.reduced.corpus.counts, "excluded": input.reduced.corpus.excluded,
            "completion": input.completion, "joint_rank": input.joint_rank, "rows": input.rows.len(), "draws": input.draws,
            "joint_tuned": input.tuned, "equally_weighted_scores": fold_scores(&cases),
            "joint_training_points": input.datums.iter().zip(input.rows).map(|(datum, row)| {
                let case = input.reduced.case(input.reduced.groups[datum.series].cases[0]);
                json!({"window": case.window, "run": case.run, "case_index": datum.point,
                       "shape": datum.shape, "upper_only": row.upper_only})
            }).collect::<Vec<_>>(),
            "parameters": input.calibration.params, "window_scores": window_scores,
            "duration_domains": ["host_wall", "npu", "driver", "h2d", "d2h", "bar4", "paired_submit_residual"],
            "profiles": profiles, "leave_one_shape_out": input.leave_shape, "asymptotic_seeds": input.stages,
            "scores": cases, "slopes": slopes, "legacy_comparison": legacy, "policy_search": input.policies,
            "replay_anchors": input.grid.trials, "W1_path_fits": input.path_fits, "W1_path_scores": input.path_score,
            "W2_vision": input.vision, "F1_phase_totals": input.phases.rows,
            "F1_rounds_by_runtime": input.phases.rounds_by_runtime, "W6": "reserved"
        }),
    )?;
    output.flush()?;
    call_rows(&calls, &input, &cases)?;
    fs::write(path, out)?;
    Ok(())
}

use std::fmt::Write as _;
use std::fs;
use std::io::{BufWriter, Write as _};

use serde::Serialize;
use serde_json::json;

use super::corpus::{Sample, is_carrier, is_extension, is_numerics};
use super::model::{BAR4, COMPONENTS, D2H, DRIVER, H2D, HOST, NPU, late};
use super::stats::{BOOTSTRAPS, Rng, ci, line, median, nnls, percentile, predict};

#[derive(Serialize)]
struct Score {
    n: usize,
    median_pct: f64,
    p90_pct: f64,
    p99_pct: f64,
    bias_pct: f64,
    median_us: f64,
    p90_us: f64,
    p99_us: f64,
}

impl Score {
    fn new(pairs: impl IntoIterator<Item = (f64, f64)>) -> Option<Self> {
        let pairs: Vec<_> = pairs
            .into_iter()
            .filter(|(actual, pred)| *actual > 0.0 && pred.is_finite())
            .collect();
        if pairs.is_empty() {
            return None;
        }
        let n = pairs.len();
        let mut absolute: Vec<_> = pairs
            .iter()
            .map(|(actual, pred)| (pred - actual).abs())
            .collect();
        let mut ape = Vec::with_capacity(n);
        let mut bias = 0.0;
        for (actual, pred) in pairs {
            let signed = (pred - actual) / actual * 100.0;
            bias += signed;
            ape.push(signed.abs());
        }
        let quantiles = |v: &mut [f64]| [0.5, 0.9, 0.99].map(|p| percentile(v, p).unwrap());
        let [median_us, p90_us, p99_us] = quantiles(&mut absolute);
        let [median_pct, p90_pct, p99_pct] = quantiles(&mut ape);
        Some(Self {
            n,
            median_pct,
            p90_pct,
            p99_pct,
            bias_pct: bias / n as f64,
            median_us,
            p90_us,
            p99_us,
        })
    }

    fn cells(&self) -> String {
        format!(
            "{} | {:.2}% | {:.2}% | {:+.2}% | {:.2} / {:.2}",
            self.n, self.median_pct, self.p90_pct, self.bias_pct, self.median_us, self.p90_us
        )
    }

    fn gate(&self, median: f64, p90: f64) -> &'static str {
        if self.median_pct <= median && self.p90_pct <= p90 {
            "Pass"
        } else {
            "Fail"
        }
    }
}

#[derive(Serialize)]
struct CaseScore {
    index: usize,
    manifest: String,
    window: &'static str,
    run: &'static str,
    id: String,
    family: String,
    group: String,
    shape: String,
    n: Option<u64>,
    mode: String,
    train: bool,
    shell: bool,
    cold: bool,
    calls: usize,
    paired_driver_calls: usize,
    duration_us: [Option<f64>; Sample::DOMAINS],
    device_work_us: Option<f64>,
    observed_work_interval_us: Option<[f64; 2]>,
    driver_prediction_us: Option<f64>,
    npu_prediction_us: Option<f64>,
    driver_completion_interval_us: Option<[f64; 2]>,
    submit_completion_interval_us: Option<[f64; 2]>,
    direct_replay: bool,
    error: Option<String>,
}

fn extended(window: &str) -> bool {
    is_extension(window) || is_numerics(window) || is_carrier(window)
}

#[derive(Serialize)]
struct WindowScore {
    window: &'static str,
    run: &'static str,
    train: bool,
    cold: bool,
    entries: usize,
    calls: usize,
    paired_calls: usize,
    driver_median_us: Option<f64>,
    profiler_median_us: Option<f64>,
    driver_score: Option<Score>,
    profiler_score: Option<Score>,
}

fn window_scores(cases: &[CaseScore]) -> Vec<WindowScore> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for row in cases.iter().filter(|s| extended(s.window)) {
        groups
            .entry((row.window, row.run, !row.train, row.cold))
            .or_default()
            .push(row);
    }
    groups
        .into_iter()
        .map(|((window, run, validation, cold), rows)| WindowScore {
            window,
            run,
            train: !validation,
            cold,
            entries: rows.len(),
            calls: rows.iter().map(|s| s.calls).sum(),
            paired_calls: rows.iter().map(|s| s.paired_driver_calls).sum(),
            driver_median_us: median(rows.iter().filter_map(|s| s.duration_us[DRIVER])),
            profiler_median_us: median(rows.iter().filter_map(|s| s.duration_us[NPU])),
            driver_score: Score::new(
                rows.iter()
                    .filter_map(|s| Some((s.duration_us[DRIVER]?, s.driver_prediction_us?))),
            ),
            profiler_score: Score::new(
                rows.iter()
                    .filter_map(|s| Some((s.duration_us[NPU]?, s.npu_prediction_us?))),
            ),
        })
        .collect()
}

fn window_table(out: &mut String, windows: &[WindowScore]) {
    writeln!(out, "\n## W3c/W4/W5 per-entry timing\n").unwrap();
    writeln!(out, "Observed columns show the median of entry medians in µs. Error uses only compatible native replays. W3c and W3c3 have N=0 or N=1 per geometry, so they contribute absolute timings and conditional completion bounds. W3c4 reruns W3c3 programs at N=2 to 1024 (C2) and N=4 to 256 (C4, C5), so its ladders also enter the C-series slope scores.\n").unwrap();
    writeln!(out, "| Window / run | Fold | Call | Entries | Paired / total calls | Observed ring / profiler µs | Ring scored / median / p90 APE | Profiler scored / median / p90 APE |\n|---|---|---|---:|---:|---:|---:|---:|").unwrap();
    let observed = |value: Option<f64>| value.map_or("—".to_owned(), |v| format!("{v:.2}"));
    let score = |s: Option<&Score>| {
        s.map_or("0 / — / —".to_owned(), |s| {
            format!("{} / {:.2}% / {:.2}%", s.n, s.median_pct, s.p90_pct)
        })
    };
    for w in windows {
        writeln!(
            out,
            "| {} / {} | {} | {} | {} | {} / {} | {} / {} | {} | {} |",
            w.window,
            w.run,
            if w.train { "Train" } else { "Validation" },
            if w.cold { "Cold" } else { "Warm" },
            w.entries,
            w.paired_calls,
            w.calls,
            observed(w.driver_median_us),
            observed(w.profiler_median_us),
            score(w.driver_score.as_ref()),
            score(w.profiler_score.as_ref())
        )
        .unwrap();
    }
}

fn fold_scores(cases: &[CaseScore]) -> BTreeMap<String, Score> {
    let mut scores = BTreeMap::new();
    for (train, fold) in [(true, "train"), (false, "validation")] {
        for (cold, phase) in [(false, "warm"), (true, "cold")] {
            for (domain, source) in [(DRIVER, "driver"), (NPU, "submit_wait")] {
                let pairs = cases
                    .iter()
                    .filter(|s| s.train == train && s.cold == cold && !extended(s.window))
                    .filter_map(|s| {
                        Some((
                            s.duration_us[domain]?,
                            if domain == DRIVER {
                                s.driver_prediction_us?
                            } else {
                                s.npu_prediction_us?
                            },
                        ))
                    });
                if let Some(score) = Score::new(pairs) {
                    scores.insert(format!("{fold}_{phase}_{source}"), score);
                }
            }
        }
    }
    scores
}

#[derive(Serialize)]
struct GroupSlope {
    group: String,
    window: &'static str,
    run: &'static str,
    train: bool,
    family: String,
    domain: &'static str,
    cold: bool,
    n_grid: Vec<u64>,
    calls: usize,
    robust: super::stats::Line,
    late: Option<super::stats::Line>,
    zero_delta_us: Option<f64>,
    initial_increment_us: Option<f64>,
    first_step_n: Option<u64>,
    prediction: Option<f64>,
    loo_round_slope: Option<[f64; 2]>,
}

fn group_points(input: &Inputs<'_>) -> Vec<CaseScore> {
    let mut scores = Vec::new();
    for series in &input.reduced.groups {
        for &i in &series.cases {
            let case = input.reduced.case(i);
            for cold in [false, true] {
                let work = input.grid.work(input.reduced, series, i, 0, cold);
                let predicted = work
                    .map(|(work, _)| input.completion.completion.predict_ns(work * 1000.0) * 0.001);
                let npu = predicted
                    .zip(input.submit.get(&case.entry.mode))
                    .map(|(ring, residual)| ring + residual);
                let mode = super::MODES.iter().position(|&m| m == case.entry.mode);
                let (driver_completion_interval_us, submit_completion_interval_us) =
                    work.map_or((None, None), |(halt, _)| {
                        let driver =
                            |d: &Draw| d.scalar.completion.predict_ns(halt * 1000.0) * 0.001;
                        let range = ci(input.draws.iter().map(driver).collect());
                        let submit: Vec<_> = input
                            .draws
                            .iter()
                            .filter_map(|d| Some(driver(d) + d.submit_us[mode?]?))
                            .collect();
                        (Some(range), (!submit.is_empty()).then(|| ci(submit)))
                    });
                scores.push(CaseScore {
                    index: i,
                    manifest: case.manifest.clone(),
                    window: case.window,
                    run: case.run,
                    id: case.entry.id.clone(),
                    family: case.entry.family().into(),
                    group: series.group.clone(),
                    shape: case.shape.clone(),
                    n: case.n(),
                    mode: case.entry.mode.clone(),
                    train: input.split.train(&case.shape),
                    shell: case.entry.expected.is_none(),
                    cold,
                    calls: case
                        .batches
                        .iter()
                        .map(|b| if cold { 1 } else { b.samples.len() - 1 })
                        .sum(),
                    paired_driver_calls: case
                        .batches
                        .iter()
                        .map(|b| {
                            if cold {
                                usize::from(b.samples[0].driver.is_some())
                            } else {
                                b.samples[1..].iter().filter(|s| s.driver.is_some()).count()
                            }
                        })
                        .sum(),
                    duration_us: std::array::from_fn(|d| input.reduced.value(i, d, cold, None)),
                    device_work_us: work.map(|p| p.0),
                    observed_work_interval_us: input
                        .reduced
                        .value(i, DRIVER, cold, None)
                        .filter(|&y| {
                            extended(case.window)
                                && case.entry.mode == "single"
                                && on_lattice(y, input.completion.completion)
                        })
                        .map(|y| super::completion::work_interval(y, input.completion.completion)),
                    driver_prediction_us: predicted,
                    npu_prediction_us: npu,
                    driver_completion_interval_us,
                    submit_completion_interval_us,
                    direct_replay: work.is_some_and(|p| p.1),
                    error: input
                        .grid
                        .trials
                        .get(&i)
                        .and_then(|row| row[0].as_ref().err().cloned()),
                });
            }
        }
    }
    scores
}

fn slopes(input: &Inputs<'_>, scores: &[CaseScore]) -> Vec<GroupSlope> {
    let lookup: BTreeMap<_, _> = scores.iter().map(|s| ((s.index, s.cold), s)).collect();
    let mut output = Vec::new();
    for series in &input.reduced.groups {
        let case = input.reduced.case(series.cases[0]);
        for cold in [false, true] {
            for (domain, name) in [(HOST, "wall"), (NPU, "npu"), (DRIVER, "driver")] {
                let points = input.reduced.points(series, domain, cold, None);
                let positive: Vec<_> = points.iter().copied().filter(|p| p.0 > 0.0).collect();
                let Some(robust) = line(&positive) else {
                    continue;
                };
                let late_fit = late(&points);
                let supported: Vec<_> = series
                    .cases
                    .iter()
                    .filter_map(|&idx| {
                        let row = lookup[&(idx, cold)];
                        let pred = match domain {
                            DRIVER => row.driver_prediction_us,
                            NPU => row.npu_prediction_us,
                            _ => None,
                        };
                        Some((row.n? as f64, row.duration_us[domain]?, pred?))
                    })
                    .collect();
                let comparable = supported.len() == points.len()
                    && late_fit.as_ref().is_some_and(|fit| {
                        fit.slope > 0.0
                            && fit.slope * (points.last().unwrap().0 - points[0].0)
                                >= input.completion.completion.period_ns * 0.001
                    });
                let prediction = if comparable {
                    late(
                        &supported
                            .iter()
                            .map(|&(n, _, p)| (n, p))
                            .collect::<Vec<_>>(),
                    )
                    .map(|p| p.slope)
                } else {
                    None
                };
                let zero = points.iter().find(|p| p.0 == 0.0).map(|p| p.1);
                let base = zero.or_else(|| points.first().map(|p| p.1));
                let first = positive.first().map(|p| p.1);
                let calls = series
                    .cases
                    .iter()
                    .map(|&i| {
                        let row = lookup[&(i, cold)];
                        if domain == DRIVER {
                            row.paired_driver_calls
                        } else {
                            row.calls
                        }
                    })
                    .sum();
                let rounds = input.reduced.observations[series.cases[0]].rounds;
                let leave: Vec<_> = if rounds > 1 {
                    (0..rounds)
                        .filter_map(|skip| {
                            let points: Vec<_> = series
                                .cases
                                .iter()
                                .filter_map(|&i| {
                                    let obs = &input.reduced.observations[i];
                                    Some((
                                        input.reduced.case(i).n()? as f64,
                                        median(
                                            obs.batches
                                                .iter()
                                                .filter(|b| b.round != skip)
                                                .filter_map(|b| {
                                                    if cold {
                                                        b.cold[domain]
                                                    } else {
                                                        b.warm[domain]
                                                    }
                                                }),
                                        )?,
                                    ))
                                })
                                .collect();
                            Some(late(&points)?.slope)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let loo_round_slope = (!leave.is_empty()).then(|| {
                    [
                        leave.iter().copied().fold(f64::INFINITY, f64::min),
                        leave.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    ]
                });
                output.push(GroupSlope {
                    group: series.group.clone(),
                    window: case.window,
                    run: case.run,
                    train: input.split.train(&case.shape),
                    family: case.entry.family().into(),
                    domain: name,
                    cold,
                    n_grid: points.iter().map(|p| p.0 as u64).collect(),
                    calls,
                    zero_delta_us: zero.map(|z| z - robust.intercept),
                    initial_increment_us: first.zip(zero).map(|(a, b)| a - b),
                    first_step_n: base.and_then(|t| {
                        positive
                            .iter()
                            .find(|p| p.1 - t >= input.completion.completion.period_ns * 0.0005)
                            .map(|p| p.0 as u64)
                    }),
                    robust,
                    late: late_fit,
                    prediction,
                    loo_round_slope,
                });
            }
        }
    }
    output
}

fn profiles(rows: &[Row], point: &[f64; 4]) -> Vec<Vec<(f64, f64)>> {
    (0..4)
        .map(|j| {
            let mut grid = vec![0.0, 0.25, 0.5, 1.0, 2.0, 4.0, point[j]];
            grid.sort_unstable_by(f64::total_cmp);
            grid.dedup();
            grid.into_iter()
                .map(|v| {
                    let fixed: Vec<_> = rows
                        .iter()
                        .map(|r| Row {
                            x: r.x
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| *i != j)
                                .map(|(_, x)| *x)
                                .collect(),
                            y: r.y - r.x[j] * v,
                            weight: r.weight,
                            sigma: r.sigma,
                            upper_only: r.upper_only,
                        })
                        .collect();
                    let b = nnls(&fixed, 3);
                    let loss = fixed.iter().map(|r| r.loss(predict(&r.x, &b))).sum();
                    (v, loss)
                })
                .collect()
        })
        .collect()
}

fn score_bootstrap(
    input: &Inputs<'_>,
    cases: &[&CaseScore],
    domain: usize,
) -> Option<[[f64; 2]; 3]> {
    let mut rng = Rng(input.seed ^ 0xc0c0);
    let mut scores: [Vec<f64>; 3] = Default::default();
    if cases.is_empty() {
        return None;
    }
    for _ in 0..BOOTSTRAPS {
        let draw = rng.next();
        let bootstrap = Score::new(cases.iter().filter_map(|s| {
            Some((
                input.reduced.value(s.index, domain, s.cold, Some(draw))?,
                if domain == DRIVER {
                    s.driver_prediction_us?
                } else {
                    s.npu_prediction_us?
                },
            ))
        }));
        if let Some(score) = bootstrap {
            for (d, value) in
                scores
                    .iter_mut()
                    .zip([score.median_pct, score.p90_pct, score.bias_pct])
            {
                d.push(value);
            }
        }
    }
    (!scores[0].is_empty()).then(|| scores.map(ci))
}

fn call_rows(path: &Path, input: &Inputs<'_>, cases: &[CaseScore]) -> Result<()> {
    let mut out = BufWriter::new(fs::File::create(path)?);
    for row in cases {
        let case = input.reduced.case(row.index);
        for b in &case.batches {
            let calls = b
                .samples
                .iter()
                .enumerate()
                .filter(|(i, _)| (*i == 0) == row.cold);
            for (call, actual) in calls {
                let residual =
                    |pred: Option<f64>, obs: Option<f64>| pred.zip(obs).map(|(p, o)| p - o);
                serde_json::to_writer(
                    &mut out,
                    &json!({
                        "window": row.window, "run": row.run, "manifest": row.manifest, "round": b.round,
                        "id": row.id, "call": call, "mask": b.mask, "ring_wrapped": b.wrapped,
                        "shape": row.shape, "mode": row.mode, "n": row.n, "cold": row.cold,
                        "train": row.train, "shell": row.shell, "placement": b.placement,
                        "temperature_c": b.temperature_c, "actual_us": actual,
                        "driver_prediction_us": row.driver_prediction_us, "npu_prediction_us": row.npu_prediction_us,
                        "driver_residual_us": residual(row.driver_prediction_us, actual.driver),
                        "npu_residual_us": residual(row.npu_prediction_us, Some(actual.npu)),
                        "device_work_us": row.device_work_us, "exact_grid_replay": row.direct_replay,
                    }),
                )?;
                out.write_all(b"\n")?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn score_table(out: &mut String, input: &Inputs<'_>, cases: &[CaseScore], slopes: &[GroupSlope]) {
    writeln!(out, "\n## Frozen scorecard\n").unwrap();
    writeln!(out, "Equal weight per archived program and residency case. Bias is mean signed percentage error. Absolute errors are in µs, or µs/iteration for slopes. Empty cells lack a valid prediction.\n").unwrap();
    writeln!(out, "| Partition | Quantity | Cases | Median APE | p90 APE | Bias | Median / p90 abs |\n|---|---|---:|---:|---:|---:|---:|").unwrap();
    for (train, label) in [(true, "Train"), (false, "Validation")] {
        for (cold, phase) in [(false, "warm"), (true, "cold")] {
            let rows: Vec<_> = cases
                .iter()
                .filter(|s| s.train == train && s.cold == cold && !extended(s.window))
                .collect();
            for (quantity, domain) in [("driver", DRIVER), ("submit/wait", NPU)] {
                let data = rows.iter().filter_map(|s| {
                    Some((
                        s.duration_us[domain]?,
                        if domain == DRIVER {
                            s.driver_prediction_us?
                        } else {
                            s.npu_prediction_us?
                        },
                    ))
                });
                if let Some(result) = Score::new(data) {
                    writeln!(out, "| {label} | {phase} {quantity} | {} |", result.cells()).unwrap();
                }
            }
        }
        if let Some(result) = Score::new(
            slopes
                .iter()
                .filter(|s| s.train == train && !s.cold && s.domain == "driver")
                .filter_map(|s| Some((s.late.as_ref()?.slope, s.prediction?))),
        ) {
            writeln!(
                out,
                "| {label} | C-series driver slopes | {} |",
                result.cells()
            )
            .unwrap();
        }
        if let Some(result) = Score::new(
            input
                .path_score
                .iter()
                .filter(|s| s.train == train)
                .filter_map(|s| Some((s.actual_us, s.predicted_us?))),
        ) {
            writeln!(
                out,
                "| {label} | W1 host DMA path medians | {} |",
                result.cells()
            )
            .unwrap();
        }
    }

    let rows: Vec<_> = cases
        .iter()
        .filter(|s| !s.train && !s.cold && !extended(s.window))
        .collect();
    if let Some(intervals) = score_bootstrap(input, &rows, NPU) {
        writeln!(out, "\nValidation warm submit/wait 95% round/block intervals, with predictions fixed. Median APE {:.2}–{:.2}%, p90 {:.2}–{:.2}%, bias {:+.2} to {:+.2}%.",
            intervals[0][0], intervals[0][1], intervals[1][0], intervals[1][1], intervals[2][0], intervals[2][1]).unwrap();
    }
    let short = Score::new(rows.iter().filter_map(|s| {
        Some((
            s.duration_us[NPU].filter(|t| *t < 20.0)?,
            s.npu_prediction_us?,
        ))
    }));
    if let Some(short) = short {
        writeln!(out, "Validation warm submit/wait spans below 20 µs have {:.2}/{:.2} µs median/p90 absolute error over {} cases.", short.median_us, short.p90_us, short.n).unwrap();
    }

    let total = rows
        .iter()
        .filter(|s| !input.reduced.case(s.index).entry.diagnostic)
        .count();
    let direct = rows
        .iter()
        .filter(|s| s.direct_replay && !input.reduced.case(s.index).entry.diagnostic)
        .count();
    let projected = rows
        .iter()
        .filter(|s| !s.direct_replay && s.device_work_us.is_some())
        .count();
    writeln!(out, "\nStrict replay and cold/warm parity cover {direct}/{total} retained nondiagnostic validation programs at their exact N. Predictions at {projected} other validation points use the two positive-N replay anchors. The JSON lists failed checks and unscored cases.").unwrap();
    let w1 = |domain, cold| {
        median(
            cases
                .iter()
                .filter(|s| s.window == "w1" && s.cold == cold)
                .filter_map(|s| s.duration_us[domain]),
        )
        .unwrap_or(0.0)
    };
    writeln!(out, "W1 observed case-median H2D {:.2} µs, D2H {:.2} µs and cold BAR4 {:.2} µs. Wall and stage observations are retained independently.", w1(H2D, false), w1(D2H, false), w1(BAR4, true)).unwrap();

    writeln!(
        out,
        "\n| Acceptance quantity | Target | Result |\n|---|---|---|"
    )
    .unwrap();
    writeln!(out, "| Functional parity and trace validity | 100%, no unexplained deadlocks, races or missing bytes | {} ({direct}/{total} exact) |", if direct == total { "Pass" } else { "Fail" }).unwrap();
    for (name, result) in [
        (
            "Identifiable C-series driver slopes",
            Score::new(
                slopes
                    .iter()
                    .filter(|s| !s.train && !s.cold && s.domain == "driver")
                    .filter_map(|s| Some((s.late.as_ref()?.slope, s.prediction?))),
            ),
        ),
        (
            "W1 host path medians",
            Score::new(
                input
                    .path_score
                    .iter()
                    .filter(|s| !s.train)
                    .filter_map(|s| Some((s.actual_us, s.predicted_us?))),
            ),
        ),
    ] {
        let status = result
            .as_ref()
            .map_or("Fail (unscored)", |s| s.gate(10.0, 20.0));
        writeln!(out, "| {name} | Median ≤10%, p90 ≤20% | {status} |").unwrap();
    }
    writeln!(out, "| W6 dispatch and host stages | Median ≤10%, p90 ≤20%, abs bias ≤5%, short spans ≤2/4 µs | Fail (W6 reserved) |").unwrap();
    for ((mode, workers), items) in vision_groups(input.vision) {
        let score = Score::new(
            items
                .iter()
                .filter_map(|v| Some((v.npu[0], v.predicted_submit_us?))),
        );
        let status = match score {
            Some(s) if s.n == items.len() => s.gate(15.0, 25.0),
            _ => "Fail (incomplete replay)",
        };
        writeln!(
            out,
            "| W2 vision {mode}, {workers} workers | Median ≤15%, p90 ≤25% | {status} |"
        )
        .unwrap();
    }
    writeln!(out, "| F1 LLM and W6 open phases | Each NPU sum within 10%, TTFT/decode wall within 15% | Fail (F1 totals observed, W6 reserved) |").unwrap();
    writeln!(out, "| Vendor timed cohort | Median ≤20%, p90 ≤35% and ≥90% matched rows and models | Fail (unmatched external cohort) |").unwrap();
}

fn vision_groups(vision: &[Vision]) -> BTreeMap<(&str, usize), Vec<&Vision>> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for row in vision {
        groups
            .entry((row.mode.as_str(), row.workers))
            .or_default()
            .push(row);
    }
    groups
}

#[derive(Serialize)]
struct LegacyComparison {
    window: &'static str,
    run: &'static str,
    group: String,
    quick_us_per_iteration: f64,
    positive_n_us_per_iteration: f64,
    delta_us_per_iteration: f64,
}

fn legacy_comparison(root: &Path, slopes: &[GroupSlope]) -> Result<Vec<LegacyComparison>> {
    use serde_json::Value;
    let mut rows = Vec::new();
    for (window, runs) in [("w3a2", &["run_a"][..]), ("w3b2", &["run_a", "run_b"][..])] {
        let name = format!("mla100-corpus-{window}");
        for &run in runs {
            let work = root.join(&name).join(format!("{name}-work")).join(run);
            if !work.join("fits.json").is_file() {
                continue;
            }
            let original: Vec<Value> =
                super::corpus::json(&super::corpus::data_path(&work, Path::new("fits.json"))?)?;
            for entry in original {
                let (Some(mut group), Some(quick)) = (
                    entry["group"].as_object().cloned(),
                    entry["drv"]["slope_us"].as_f64(),
                ) else {
                    continue;
                };
                let family = group.remove("family").unwrap_or_default();
                let mode = group.remove("mode").unwrap_or_default();
                let sorted: BTreeMap<_, _> = group.into_iter().collect();
                let group = serde_json::to_string(&(family, mode, "", sorted))?;
                if let Some(row) = slopes.iter().find(|s| {
                    s.window == window
                        && s.run == run
                        && !s.cold
                        && s.domain == "driver"
                        && s.group == group
                }) {
                    rows.push(LegacyComparison {
                        window,
                        run,
                        group,
                        quick_us_per_iteration: quick,
                        positive_n_us_per_iteration: row.robust.slope,
                        delta_us_per_iteration: row.robust.slope - quick,
                    });
                }
            }
        }
    }
    Ok(rows)
}

fn external_tables(out: &mut String, input: &Inputs<'_>) {
    writeln!(out, "\n## Open-runtime holdouts\n").unwrap();
    writeln!(out, "| W2 mode | Workers | Timed configs | NPU calls | Observed model-median µs | Scored | Median / p90 APE | Bias |\n|---|---:|---:|---:|---:|---:|---:|---:|").unwrap();
    for ((mode, workers), items) in vision_groups(input.vision) {
        let mid = median(items.iter().map(|v| v.npu[0])).unwrap();
        let score = Score::new(
            items
                .iter()
                .filter_map(|v| Some((v.npu[0], v.predicted_submit_us?))),
        );
        let (n, error, bias) = score.map_or((0, "—".into(), "—".into()), |s| {
            (
                s.n,
                format!("{:.1} / {:.1}%", s.median_pct, s.p90_pct),
                format!("{:+.1}%", s.bias_pct),
            )
        });
        writeln!(
            out,
            "| {mode} | {workers} | {} | {} | {mid:.2} | {n} | {error} | {bias} |",
            items.len(),
            items.iter().map(|v| v.calls).sum::<usize>()
        )
        .unwrap();
    }
    let errors: std::collections::BTreeSet<_> = input
        .vision
        .iter()
        .filter(|v| v.predicted_submit_us.is_none())
        .map(|v| &v.reason)
        .collect();
    for error in errors {
        writeln!(out, "\n- {}", error.replace('|', "\\|")).unwrap();
    }
    writeln!(out, "\nF1 stores phase totals, aggregate dispatch counts and host DMA/IMEM totals. Independent phase predictions require the ordered projection/variant waves, waits, physical masks and residency. The details file retains {} runtime/model/overlap/prompt rows. Decode totals use the observed generated token count minus one.", input.phases.rows.len()).unwrap();
    for (runtime, rounds) in &input.phases.rounds_by_runtime {
        writeln!(
            out,
            "Runtime `{runtime}` contributed {} archived rounds.",
            rounds.len()
        )
        .unwrap();
    }
    writeln!(out, "\n| F1 runtime | Pack | Overlap | Prompt | Rounds | Observed prefill NPU ms / dispatches | Observed decode NPU ms / dispatches |\n|---|---|---|---:|---:|---:|---:|").unwrap();
    for row in input
        .phases
        .rows
        .iter()
        .filter(|p| [128, 512].contains(&p.prompt))
    {
        let model = row.model.split("_w8").next().unwrap_or(&row.model);
        writeln!(
            out,
            "| {} | {model} | {} | {} | {} | {:.2} / {:.0} | {:.2} / {:.0} |",
            row.runtime,
            row.overlap,
            row.prompt,
            row.rounds,
            row.prefill_npu_ms,
            row.prefill_dispatches,
            row.decode_npu_ms,
            row.decode_dispatches
        )
        .unwrap();
    }
}
