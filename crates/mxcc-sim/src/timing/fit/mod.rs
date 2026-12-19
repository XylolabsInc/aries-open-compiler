// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Offline calibration of the archived open-driver MLA100 characterization corpus.

mod completion;
mod corpus;
mod external;
mod model;
mod native;
mod paths;
mod report;
mod split;
mod stats;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Serialize;
use thiserror::Error;

use super::calibration::{File, Parameter, Status};
use completion::{ScalarFit, scalar};
use corpus::Corpus;
use model::{DRIVER, POLICIES, Reduced, load};
use native::Grid;
use split::Split;
use stats::{BOOTSTRAPS, Rng, rank};

pub const DEFAULT_SEED: u64 = 2026121805;

type Result<T> = std::result::Result<T, FitError>;

#[derive(Debug, Error)]
pub enum FitError {
    #[error("fit data: {0}")]
    Data(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Timing(#[from] super::TimingError),
}

fn invalid(message: impl Into<String>) -> FitError {
    FitError::Data(message.into())
}

/// Load the archived corpus and create a workload-family partition without fitting.
pub fn freeze(root: &Path, path: &Path, seed: u64) -> Result<String> {
    let root = root.canonicalize()?;
    let corpus = Corpus::load(&root)?;
    let split = Split::new(&corpus, seed)?;
    split.write(path)?;
    Ok(split.digest)
}

#[derive(Serialize)]
struct Draw {
    scalar: ScalarFit,
    factors: [f64; 4],
    submit_us: [Option<f64>; 3],
    stages: Vec<Vec<f64>>,
}

const MODES: [&str; 3] = ["single", "global4", "global8"];

fn scalar_param(file: &mut File, name: &str, value: f64, draws: Vec<f64>, calls: usize) {
    let interval = stats::ci(draws.clone());
    if interval[0] == 0.0 {
        file.params.insert(name.into(), Parameter {
            unit: "cycle".into(),
            range: [0.0, 1024.0],
            estimate: None,
            ci95: None,
            status: Status::Bounded,
            evidence: vec![format!("C2 constrained refit interval {:.3}–{:.3} cycles hits zero over {calls} warm ring calls. The range is an engineering prior.", interval[0], interval[1])],
        });
        return;
    }
    model::measured(
        file,
        name,
        "cycle",
        [0.0, 1024.0],
        value,
        draws,
        format!("Effective loop coefficient over {calls} W3a2 C2 training warm ring calls"),
    );
}

fn write_calibration(path: &Path, file: &File) -> Result<()> {
    use std::io::Write;
    let mut output = std::io::BufWriter::new(fs::File::create(path)?);
    // One record per parameter keeps the generated calibration easy to check in a diff.
    writeln!(output, "{{")?;
    writeln!(output, "  \"version\": {},", file.version)?;
    writeln!(
        output,
        "  \"platform\": {},",
        serde_json::to_string(&file.platform)?
    )?;
    writeln!(output, "  \"train\": \"{}\",", file.train)?;
    writeln!(output, "  \"holdout\": \"{}\",", file.holdout)?;
    writeln!(
        output,
        "  \"policy\": {},",
        serde_json::to_string(&file.policy)?
    )?;
    writeln!(output, "  \"params\": {{")?;
    for (i, (name, value)) in file.params.iter().enumerate() {
        let end = if i + 1 == file.params.len() { "" } else { "," };
        writeln!(
            output,
            "    \"{name}\": {}{end}",
            serde_json::to_string(value)?
        )?;
    }
    writeln!(output, "  }}\n}}")?;
    output.flush()?;
    super::load(&fs::read(path)?, &file.platform)?;
    Ok(())
}

/// Fit the training shapes of an existing frozen split and score the calibration offline.
pub fn run(
    root: &Path,
    split_path: &Path,
    out: &Path,
    report_path: &Path,
    seed: u64,
) -> Result<()> {
    if [out, report_path].contains(&split_path) || out == report_path {
        return Err(invalid(
            "split, calibration and report must be different files",
        ));
    }
    let root = root.canonicalize()?;
    let corpus = Corpus::load(&root)?;
    let split = Split::read(split_path, &corpus, seed)?;
    let reduced = Reduced::new(&corpus)?;
    let mhz = corpus.clock_mhz as f64;
    let scalar_points = reduced.scalar_points(&split, None);
    let observed = scalar(&scalar_points, mhz, None)
        .ok_or_else(|| invalid("training split has no identifiable C2 completion ladder"))?;
    let scalar_calls = corpus
        .cases
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.window == "w3a2"
                && c.run == "run_a"
                && c.entry.family() == "C2"
                && split.train(&c.shape)
        })
        .map(|(i, _)| reduced.observations[i].count(DRIVER))
        .sum();
    let largest_body = scalar_points
        .iter()
        .filter(|p| !p.stall)
        .map(|p| p.adds)
        .max();
    let lattice_calls = corpus
        .cases
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.window == "w3a2"
                && c.run == "run_a"
                && c.entry.family() == "C2"
                && c.entry.operation() == "alu_add"
                && c.entry.parameter("alu_adds") == largest_body
                && split.train(&c.shape)
        })
        .map(|(i, _)| reduced.observations[i].count(DRIVER))
        .sum();
    let (path_fits, path_score) = paths::fit(&corpus, &split, seed);
    let (mut scenario, mut stages) = model::scenario(&reduced, &split, observed)?;
    let train = native::training_anchors(&reduced, &split);
    eprintln!(
        "Frozen split {}. Capturing {} training anchors.",
        split.digest,
        train.len()
    );

    let policy_cals = POLICIES
        .iter()
        .map(|policy| {
            let mut doc = scenario.clone();
            policy.set(&mut doc);
            load(&doc)
        })
        .collect::<Result<Vec<_>>>()?;
    let sweep_ids: Vec<_> = train
        .iter()
        .copied()
        .filter(|&i| matches!(reduced.case(i).entry.family(), "C1" | "C6" | "C7"))
        .collect();
    let sweep_grid = Grid::run(&reduced, &sweep_ids, &policy_cals)?;
    let policies = native::score_policy(&reduced, &split, &sweep_grid, observed.completion);
    let best = policies
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.loss.total_cmp(&b.1.loss))
        .unwrap()
        .0;
    // The normalized loss must improve by a timer-MAD unit before selecting the
    // more restrictive or early-credit alternative.
    let selected = if policies[0].loss - policies[best].loss > 1.0
        && policies[best].missing <= policies[0].missing
    {
        best
    } else {
        0
    };
    POLICIES[selected].set(&mut scenario);

    let joint_ids: Vec<_> = train
        .iter()
        .copied()
        .filter(|&i| native::joint_case(reduced.case(i)))
        .collect();
    eprintln!(
        "Replaying {} anchors for the nonnegative joint refit.",
        joint_ids.len()
    );
    let variants = std::iter::once(load(&scenario))
        .chain((0..4).map(|j| {
            let mut factors = [1.0; 4];
            factors[j] = 1.5;
            load(&model::scaled(&scenario, factors))
        }))
        .collect::<Result<Vec<_>>>()?;
    let grid = Grid::run(&reduced, &joint_ids, &variants)?;
    let datums = native::joint_features(&reduced, &split, &grid, observed.completion);
    let rows = native::joint_rows(&reduced, &datums, observed.completion, None);
    if rows.is_empty() {
        return Err(invalid(
            "no training groups produced meaningful native replay sensitivities",
        ));
    }
    let equality_rows: Vec<_> = rows.iter().filter(|r| !r.upper_only).cloned().collect();
    let joint_rank = rank(&equality_rows, 4);
    let tuned = model::identifiable(&rows);
    let fitted = |rows: &[stats::Row]| model::constrained(rows, tuned);
    let factors = fitted(&rows);
    let leave_shape = native::shape_errors(&reduced, &datums, observed.completion);

    let submit: BTreeMap<_, _> = MODES
        .into_iter()
        .filter_map(|mode| {
            model::submit_residual(&reduced, &split, mode, None)
                .map(|value| (mode.to_owned(), value))
        })
        .collect();
    let mut rng = Rng(seed);
    let seeds = (0..BOOTSTRAPS).map(|_| rng.next()).collect::<Vec<_>>();
    eprintln!(
        "Running {BOOTSTRAPS} seeded round/block refits on {} training rows.",
        rows.len()
    );
    let mut draws = Vec::with_capacity(BOOTSTRAPS);
    for draw in seeds {
        let points = reduced.scalar_points(&split, Some(draw));
        let draw_scalar = scalar(&points, mhz, Some(observed)).ok_or_else(|| {
            invalid(format!(
                "bootstrap draw {} lost the completion lattice ({} C2 points, seed {draw})",
                draws.len(),
                points.len()
            ))
        })?;
        let rows = native::joint_rows(&reduced, &datums, draw_scalar.completion, Some(draw));
        draws.push(Draw {
            scalar: draw_scalar,
            factors: fitted(&rows),
            submit_us: MODES.map(|mode| model::submit_residual(&reduced, &split, mode, Some(draw))),
            stages: stages
                .iter()
                .map(|stage| stage.refit(&reduced, draw_scalar, draw))
                .collect(),
        });
    }
    let scalar_draws: Vec<_> = draws.iter().map(|draw| draw.scalar).collect();
    let mut file = model::scaled(&scenario, factors);
    for (i, stage) in stages.iter_mut().enumerate() {
        stage.intervals = (0..stage.terms.len())
            .map(|j| stats::ci(draws.iter().map(|d| d.stages[i][j]).collect()))
            .collect();
        if stage.route.starts_with("dma.") {
            let samples = draws
                .iter()
                .map(|draw| 1024.0 / (draw.stages[i][2] * draw.factors[0]))
                .collect();
            stage.identify_rate(&mut file, samples);
        }
    }
    model::calibrated_completion(
        &mut file,
        observed,
        &scalar_draws,
        scalar_calls,
        lattice_calls,
    )?;
    scalar_param(
        &mut file,
        "fit.scalar.add",
        observed.add_cycles,
        scalar_draws.iter().map(|s| s.add_cycles).collect(),
        scalar_calls,
    );
    scalar_param(
        &mut file,
        "fit.scalar.loop",
        observed.loop_cycles,
        scalar_draws.iter().map(|s| s.loop_cycles).collect(),
        scalar_calls,
    );
    scalar_param(
        &mut file,
        "fit.scalar.stall",
        observed.stall_cycles,
        scalar_draws.iter().map(|s| s.stall_cycles).collect(),
        scalar_calls,
    );
    for (mode_idx, mode) in MODES.into_iter().enumerate() {
        if let Some(value) = submit.get(mode) {
            let values: Vec<_> = draws
                .iter()
                .filter_map(|draw| draw.submit_us[mode_idx])
                .map(|v| v * 1000.0)
                .collect();
            let calls = corpus
                .cases
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.entry.mode == mode
                        && split.train(&c.shape)
                        && matches!(c.entry.family(), "C1" | "C2" | "C7")
                        && c.window != "w3a"
                })
                .map(|(i, _)| reduced.observations[i].count(DRIVER))
                .sum::<usize>();
            model::measured(
                &mut file,
                &format!("host.{mode}.submit_residual_ns"),
                "ns",
                [0.0, 1_000_000.0],
                value * 1000.0,
                values,
                format!("NPU profiler minus matched driver window; {calls} training warm calls"),
            );
        }
    }
    if POLICIES[selected].waiting.is_none() {
        // The tested finite range is an engineering prior and no depth point
        // is needed by the unbounded replay policy.
        for (key, param) in &mut file.params {
            if key.starts_with("A.") || key.starts_with("Q.") {
                *param = Parameter {
                    estimate: None,
                    status: Status::Assumed,
                    ..param.clone()
                };
            }
        }
    }
    write_calibration(out, &file)?;
    let calibration = load(&file)?;

    let eval_ids: Vec<_> = reduced
        .groups
        .iter()
        .flat_map(|g| {
            if split.train(&reduced.case(g.cases[0]).shape) {
                native::anchors(&reduced, g)
            } else {
                g.cases.clone()
            }
        })
        .collect();
    eprintln!(
        "Calibration frozen. Scoring {} native replay cases plus W2 and F1.",
        eval_ids.len()
    );
    let final_grid = Grid::run(&reduced, &eval_ids, std::slice::from_ref(&calibration))?;
    let vision = external::vision(&root, &calibration, &submit)?;
    let phases = external::phases(&root)?;
    report::write(
        report_path,
        report::Inputs {
            root: &root,
            seed,
            split: &split,
            reduced: &reduced,
            calibration: &file,
            completion: observed,
            draws: &draws,
            factors,
            tuned,
            joint_rank,
            datums: &datums,
            rows: &rows,
            leave_shape: &leave_shape,
            stages: &stages,
            policies: &policies,
            selected,
            grid: &final_grid,
            submit: &submit,
            path_fits: &path_fits,
            path_score: &path_score,
            vision: &vision,
            phases: &phases,
        },
    )?;
    Ok(())
}
