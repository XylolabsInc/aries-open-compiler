// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use serde::Serialize;

use super::corpus::{Corpus, DmaCase};
use super::split::Split;
use super::stats::{BOOTSTRAPS, Rng, Row, ci, huber, mad, median, nnls, predict, rank};

const BREAK_BYTES: u64 = 16 << 20;

#[derive(Serialize)]
pub(super) struct PathFit {
    pub direction: String,
    pub effective: String,
    pub coefficients: Vec<f64>,
    pub intervals: Vec<[f64; 2]>,
    pub piecewise: bool,
    pub rows: usize,
    pub calls: usize,
    pub rank: usize,
    pub setup_us: Option<f64>,
    pub bootstrap: Vec<Vec<f64>>,
}

#[derive(Serialize)]
pub(super) struct PathScore {
    pub direction: String,
    pub effective: String,
    pub requested: String,
    pub bytes: u64,
    pub calls: usize,
    pub setup_us: f64,
    pub train: bool,
    pub actual_us: f64,
    pub predicted_us: Option<f64>,
    pub warm_mad_us: f64,
}

fn class(case: &DmaCase) -> String {
    if case.effective_path.starts_with("pinned_chunks=") {
        "pinned".into()
    } else {
        case.effective_path.clone()
    }
}

fn x(case: &DmaCase, piecewise: bool) -> Vec<f64> {
    let mib = (1 << 20) as f64;
    let chunks = case
        .effective_path
        .strip_prefix("pinned_chunks=")
        .and_then(|x| x.parse::<u64>().ok())
        .unwrap_or(1);
    let mut x = vec![1.0, case.bytes as f64 / mib];
    if class(case) == "pinned" {
        x.push(chunks.saturating_sub(1) as f64);
    }
    if piecewise {
        x.push(case.bytes.saturating_sub(BREAK_BYTES) as f64 / mib);
    }
    x
}

fn data(case: &DmaCase) -> Vec<f64> {
    // The runner times setup separately. The first transfer also includes any
    // lazy work on that path; the frozen warm fit uses the subsequent repeats.
    case.ns[1..].iter().map(|&ns| ns as f64 * 0.001).collect()
}

fn row(case: &DmaCase, piecewise: bool) -> Row {
    let warm = data(case);
    let y = median(warm.iter().copied()).unwrap();
    Row {
        x: x(case, piecewise),
        y,
        weight: 1.0,
        sigma: mad(&warm, y).max(1.0),
        upper_only: false,
    }
}

fn sampled(case: &DmaCase, seed: u64) -> f64 {
    let mut rng = Rng(seed);
    let warm = &case.ns[1..];
    let blocks: Vec<_> = warm.chunks(4).collect();
    median((0..blocks.len()).flat_map(|_| {
        let k = ((u128::from(rng.next()) * blocks.len() as u128) >> 64) as usize;
        blocks[k].iter().map(|&ns| ns as f64 * 0.001)
    }))
    .unwrap()
}

pub(super) fn fit(corpus: &Corpus, split: &Split, seed: u64) -> (Vec<PathFit>, Vec<PathScore>) {
    let mut groups = BTreeMap::<_, Vec<&DmaCase>>::new();
    for case in &corpus.dma {
        if split.train(&case.shape()) {
            groups
                .entry((case.dir.clone(), class(case)))
                .or_default()
                .push(case);
        }
    }
    let mut fitted = BTreeMap::new();
    for ((direction, effective), cases) in groups {
        let rows: Vec<_> = cases.iter().map(|c| row(c, false)).collect();
        let piece: Vec<_> = cases.iter().map(|c| row(c, true)).collect();
        let sufficient = cases.iter().filter(|c| c.bytes > BREAK_BYTES).count() >= 2
            && cases.iter().filter(|c| c.bytes <= BREAK_BYTES).count() >= 3;
        let mut width = rows[0].x.len();
        let mut coef = nnls(&rows, width);
        let loss = |rows: &[Row], point: &[f64]| {
            rows.iter()
                .map(|r| huber((predict(&r.x, point) - r.y) / r.sigma))
                .sum::<f64>()
        };
        let piecewise = if sufficient && rank(&piece, width + 1) == width + 1 {
            let better = nnls(&piece, width + 1);
            if loss(&piece, &better) + 2.0 < loss(&rows, &coef) {
                width += 1;
                coef = better;
                true
            } else {
                false
            }
        } else {
            false
        };
        let mut rows = if piecewise { piece } else { rows };
        let rank = rank(&rows, width);
        if rank < 2 {
            continue;
        }
        let mut rng = Rng(seed);
        let bootstrap: Vec<_> = (0..BOOTSTRAPS)
            .map(|_| {
                let draw = rng.next();
                for (case, r) in cases.iter().zip(&mut rows) {
                    r.y = sampled(case, draw);
                }
                nnls(&rows, width)
            })
            .collect();
        let intervals = (0..width)
            .map(|i| ci(bootstrap.iter().map(|p| p[i]).collect()))
            .collect();
        let setup_us = median(
            cases
                .iter()
                .filter(|c| c.setup_ns > 0)
                .map(|c| c.setup_ns as f64 * 0.001),
        );
        fitted.insert(
            (direction.clone(), effective.clone()),
            PathFit {
                direction,
                effective,
                coefficients: coef,
                intervals,
                piecewise,
                rows: cases.len(),
                calls: cases.iter().map(|c| c.ns.len() - 1).sum(),
                rank,
                setup_us,
                bootstrap,
            },
        );
    }
    let score = corpus
        .dma
        .iter()
        .map(|case| {
            let key = (case.dir.clone(), class(case));
            let actual = row(case, false);
            PathScore {
                direction: key.0.clone(),
                effective: case.effective_path.clone(),
                requested: case.method.clone(),
                bytes: case.bytes,
                calls: case.ns.len() - 1,
                setup_us: case.setup_ns as f64 * 0.001,
                train: split.train(&case.shape()),
                actual_us: actual.y,
                warm_mad_us: actual.sigma,
                predicted_us: fitted
                    .get(&key)
                    .map(|f| predict(&x(case, f.piecewise), &f.coefficients)),
            }
        })
        .collect();
    (fitted.into_values().collect(), score)
}
