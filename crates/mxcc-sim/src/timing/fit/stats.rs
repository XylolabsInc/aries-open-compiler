// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;

use super::corpus::{Batch, Sample};

pub(super) const TIMER_US: f64 = 1.0;
pub(super) const BOOTSTRAPS: usize = 2000;
const CALL_BLOCK: usize = 8;
pub(super) type Domains = [Option<f64>; Sample::DOMAINS];

pub(super) fn percentile(values: &mut [f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let i = (values.len() - 1) as f64 * p;
    let low = i.floor() as usize;
    let high = i.ceil() as usize;
    Some(values[low] + (values[high] - values[low]) * i.fract())
}

pub(super) fn median(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut values: Vec<_> = values.into_iter().collect();
    let len = values.len();
    if len == 0 {
        return None;
    }
    let (left, high, _) = values.select_nth_unstable_by(len / 2, f64::total_cmp);
    if len.is_multiple_of(2) {
        Some((*high + left.iter().copied().max_by(f64::total_cmp).unwrap()) * 0.5)
    } else {
        Some(*high)
    }
}

pub(super) fn mad(values: &[f64], center: f64) -> f64 {
    median(values.iter().map(|v| (v - center).abs())).unwrap_or(0.0)
}

pub(super) fn ci(mut values: Vec<f64>) -> [f64; 2] {
    [
        percentile(&mut values, 0.025).unwrap(),
        percentile(&mut values, 0.975).unwrap(),
    ]
}

pub(super) fn huber(residual: f64) -> f64 {
    let x = residual.abs();
    if x <= 1.345 {
        x * x * 0.5
    } else {
        1.345 * (x - 1.345 * 0.5)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rng(pub u64);

impl Rng {
    // SplitMix64. Each run and draw can be addressed independently.
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn index(&mut self, len: usize) -> usize {
        ((u128::from(self.next()) * len as u128) >> 64) as usize
    }
}

fn domain_medians(samples: &[Sample]) -> Domains {
    std::array::from_fn(|d| median(samples.iter().filter_map(|s| s.values()[d])))
}

pub(super) struct BlockedBatch {
    pub round: usize,
    pub cold: Domains,
    pub warm: Domains,
    warm_calls: Vec<Domains>,
    pub n: [usize; Sample::DOMAINS],
    pub warm_jitter_us: Domains,
}

impl BlockedBatch {
    pub fn new(batch: &Batch) -> Self {
        let (cold, warm) = batch.samples.split_first().unwrap();
        let mid = domain_medians(warm);
        Self {
            round: batch.round,
            cold: cold.values(),
            warm: mid,
            warm_calls: warm.iter().map(|call| call.values()).collect(),
            n: std::array::from_fn(|d| {
                warm.iter()
                    .filter(|call| call.values()[d].is_some())
                    .count()
            }),
            warm_jitter_us: std::array::from_fn(|d| {
                mid[d].and_then(|m| {
                    median(
                        warm.iter()
                            .filter_map(|s| s.values()[d])
                            .map(|v| (v - m).abs()),
                    )
                })
            }),
        }
    }

    fn sampled(&self, rng: Rng, domain: usize) -> Option<f64> {
        let mut rng = rng;
        let n = self.warm_calls.len().div_ceil(CALL_BLOCK);
        median((0..n).flat_map(|_| {
            let start = CALL_BLOCK * rng.index(n);
            let end = (start + CALL_BLOCK).min(self.warm_calls.len());
            self.warm_calls[start..end]
                .iter()
                .filter_map(|call| call[domain])
        }))
    }
}

pub(super) struct Observation {
    pub batches: Vec<BlockedBatch>,
    pub rounds: usize,
    pub salt: u64,
}

impl Observation {
    pub fn center(&self, domain: usize, cold: bool) -> Option<f64> {
        median(
            self.batches
                .iter()
                .filter_map(|b| if cold { b.cold[domain] } else { b.warm[domain] }),
        )
    }

    pub fn noise(&self, domain: usize) -> f64 {
        median(self.batches.iter().filter_map(|b| b.warm_jitter_us[domain]))
            .unwrap_or(0.0)
            .max(TIMER_US)
    }

    pub fn count(&self, domain: usize) -> usize {
        self.batches.iter().map(|b| b.n[domain]).sum()
    }

    pub fn sample(&self, seed: u64, domain: usize, cold: bool) -> Option<f64> {
        let mut round_rng = Rng(seed ^ self.salt);
        median((0..self.rounds).filter_map(|_| {
            let round = round_rng.index(self.rounds);
            let block_rng = Rng(round_rng.next());
            let b = self.batches.iter().find(|batch| batch.round == round)?;
            if cold {
                b.cold[domain]
            } else {
                b.sampled(block_rng, domain)
            }
        }))
    }
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Line {
    pub intercept: f64,
    pub slope: f64,
    pub ols_intercept: f64,
    pub ols_slope: f64,
    pub points: usize,
}

pub(super) fn line(points: &[(f64, f64)]) -> Option<Line> {
    let low = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let high = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    if !points.iter().any(|p| low < p.0 && p.0 < high) {
        return None;
    }
    let b = median(points.iter().enumerate().flat_map(|(i, &(x, y))| {
        points[i + 1..]
            .iter()
            .filter(move |&&(xx, _)| xx != x)
            .map(move |&(xx, yy)| (yy - y) / (xx - x))
    }))?;
    let a = median(points.iter().map(|&(x, y)| y - b * x))?;
    let len = points.len() as f64;
    let xbar = points.iter().map(|p| p.0).sum::<f64>() / len;
    let ybar = points.iter().map(|p| p.1).sum::<f64>() / len;
    let sxx = points.iter().map(|p| (p.0 - xbar).powi(2)).sum::<f64>();
    let b_ols = points
        .iter()
        .map(|p| (p.0 - xbar) * (p.1 - ybar))
        .sum::<f64>()
        / sxx;
    Some(Line {
        intercept: a,
        slope: b,
        ols_intercept: ybar - b_ols * xbar,
        ols_slope: b_ols,
        points: points.len(),
    })
}

/// Row weights encode family balance and measurement noise. Each parameter is
/// solved in scaled coordinates so bytes and constant terms have comparable steps.
#[derive(Clone)]
pub(super) struct Row {
    pub x: Vec<f64>,
    pub y: f64,
    pub weight: f64,
    pub sigma: f64,
    pub upper_only: bool,
}

impl Row {
    pub fn residual(&self, prediction: f64) -> f64 {
        self.active_residual(self.y - prediction)
    }

    fn active_residual(&self, residual: f64) -> f64 {
        if self.upper_only {
            residual.min(0.0)
        } else {
            residual
        }
    }

    pub fn loss(&self, prediction: f64) -> f64 {
        self.weight * huber(self.residual(prediction) / self.sigma)
    }
}

pub(super) fn nnls(rows: &[Row], width: usize) -> Vec<f64> {
    let mut point = vec![0.0; width];
    let mut residual: Vec<_> = rows.iter().map(|r| r.y).collect();
    let mut weights = vec![0.0; rows.len()];
    for _ in 0..4 {
        for ((p, r), &e) in weights.iter_mut().zip(rows).zip(&residual) {
            let robust = (1.345 * r.sigma / r.active_residual(e).abs().max(1e-12)).min(1.0);
            *p = r.weight * robust / r.sigma.powi(2);
        }
        for _ in 0..64 {
            let mut movement = 0.0f64;
            for (j, b) in point.iter_mut().enumerate() {
                let mut cov = 0.0;
                let mut norm = 0.0;
                for ((r, &w), &e) in rows.iter().zip(&weights).zip(&residual) {
                    let x = r.x[j];
                    // Use the full curvature as an upper bound even when the
                    // one-sided residual is currently inactive.
                    cov += w * x * r.active_residual(e);
                    norm += w * x * x;
                }
                if norm < 1e-24 {
                    continue;
                }
                let delta = (cov / norm).max(-*b);
                *b += delta;
                for (e, r) in residual.iter_mut().zip(rows) {
                    *e -= r.x[j] * delta;
                }
                movement = movement.max(delta.abs() * norm.sqrt());
            }
            if movement < 1e-6 {
                break;
            }
        }
    }
    point
}

pub(super) fn predict(x: &[f64], b: &[f64]) -> f64 {
    x.iter().zip(b).map(|(x, b)| x * b).sum()
}

pub(super) fn rank(rows: &[Row], width: usize) -> usize {
    let mut cols: Vec<Vec<f64>> = (0..width)
        .map(|j| {
            let col: Vec<_> = rows
                .iter()
                .map(|r| r.x[j] * r.weight.sqrt() / r.sigma)
                .collect();
            let norm = predict(&col, &col).sqrt().max(1e-30);
            col.into_iter().map(|x| x / norm).collect()
        })
        .collect();
    let mut count = 0;
    for j in 0..cols.len() {
        let mut col = cols[j].clone();
        for basis in &cols[..j] {
            let coef = predict(&col, basis);
            for (x, &b) in col.iter_mut().zip(basis) {
                *x -= coef * b;
            }
        }
        let norm = predict(&col, &col).sqrt();
        if norm <= 1e-7 {
            cols[j].fill(0.0);
        } else {
            count += 1;
            cols[j] = col.into_iter().map(|v| v / norm).collect();
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_slope_and_intercept_recover_with_an_outlier() {
        let mut points: Vec<_> = (1..=12)
            .map(|i| (i as f64, 2.5 + 1.75 * i as f64))
            .collect();
        points[3].1 *= 1000.0;
        let fit = line(&points).unwrap();
        assert!((fit.intercept - 2.5).abs() < 1e-12);
        assert!((fit.slope - 1.75).abs() < 1e-12);
    }

    #[test]
    fn rank_detects_indistinguishable_latency_and_tail() {
        let rows: Vec<_> = (1..10)
            .map(|i| Row {
                x: vec![1.0, 1.0, f64::from(i)],
                y: 4.0 + 2.0 * f64::from(i),
                weight: 1.0,
                sigma: 1.0,
                upper_only: false,
            })
            .collect();
        assert_eq!(rank(&rows, 3), 2);
        let b = nnls(&rows, 3);
        assert!((b[0] + b[1] - 4.0).abs() < 1e-3);
        assert!((b[2] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn first_completion_bin_penalizes_only_work_above_its_ceiling() {
        let bound = Row {
            x: vec![1.0],
            y: 3.0,
            weight: 1.0,
            sigma: 1.0,
            upper_only: true,
        };
        let center = |y| Row {
            y,
            upper_only: false,
            ..bound.clone()
        };
        assert!((nnls(&[center(1.0), bound.clone()], 1)[0] - 1.0).abs() < 1e-5);
        assert!((nnls(&[center(5.0), bound], 1)[0] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn bootstrap_reuses_seeded_rounds_and_blocks() {
        let observation = Observation {
            batches: (0..3)
                .map(|round| {
                    BlockedBatch::new(&Batch {
                        round,
                        mask: Some(2),
                        wrapped: false,
                        placement: None,
                        temperature_c: 43,
                        output_hash: None,
                        samples: (0..65)
                            .map(|i| Sample {
                                wall: (round * 50 + i) as f64,
                                ..Sample::default()
                            })
                            .collect(),
                    })
                })
                .collect(),
            rounds: 3,
            salt: 4,
        };
        let sample = |seed| {
            (0..BOOTSTRAPS)
                .map(|draw| observation.sample(seed ^ draw as u64, 0, false))
                .collect::<Vec<_>>()
        };
        assert_eq!(sample(5), sample(5));
        assert_ne!(sample(5), sample(6));
    }
}
