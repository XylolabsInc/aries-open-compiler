// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;

use super::super::CompletionModel;
use super::stats::{Row, huber, line, median, nnls};

#[derive(Clone, Copy)]
pub(super) struct ScalarCase {
    pub n: u64,
    pub adds: u64,
    pub stall: bool,
    pub driver_us: f64,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct ScalarFit {
    pub completion: CompletionModel,
    pub add_cycles: f64,
    pub loop_cycles: f64,
    pub stall_cycles: f64,
}

fn level(y: f64, phase: f64, period: f64) -> f64 {
    ((y - phase) / period).round().max(0.0)
}

pub(super) fn lattice(
    cases: &[ScalarCase],
    initial: Option<CompletionModel>,
) -> Option<(f64, f64)> {
    // The longest scalar body supplies the widest staircase. The remaining
    // bodies constrain work slopes without letting their terminal outliers
    // shift the common display lattice by a whole plateau.
    let adds = cases.iter().filter(|p| !p.stall).map(|p| p.adds).max()?;
    let cases: Vec<_> = cases
        .iter()
        .filter(|p| p.adds == adds && !p.stall)
        .collect();
    let mut best = (f64::INFINITY, 0.0, 0.0);
    let center = initial
        .map(|q| q.phase_ns / 1000.0)
        .or_else(|| median(cases.iter().filter(|p| p.n <= 2).map(|p| p.driver_us)))?;
    let (min_period, max_period) = initial.map_or((5.0, 20.0), |q| {
        (
            (q.period_ns / 1000.0 - 1.0).max(5.0),
            q.period_ns / 1000.0 + 1.0,
        )
    });
    for qi in (min_period * 10.0).ceil() as i32..=(max_period * 10.0).floor() as i32 {
        let period = f64::from(qi) / 10.0;
        for pi in -15..=15 {
            let phase = center + f64::from(pi) * 0.1;
            let mut loss = 0.0;
            let mut seen = 0u64;
            for p in &cases {
                let j = level(p.driver_us, phase, period);
                seen |= 1 << (j as u32).min(63);
                loss += huber(phase + j * period - p.driver_us);
            }
            // An observed plateau and two successive steps rule out lattice aliases.
            if (initial.is_some() || seen & 7 == 7) && (loss, -period) < (best.0, -best.2) {
                best = (loss, phase, period);
            }
        }
    }
    best.0.is_finite().then_some((best.1, best.2))
}

fn loop_prior(cases: &[ScalarCase], mhz: f64, period: f64) -> Vec<f64> {
    let mut rows = Vec::new();
    for (adds, stall) in [(1, false), (4, false), (16, false), (1, true)] {
        let points: Vec<_> = cases
            .iter()
            .filter(|p| p.n >= 16 && p.adds == adds && p.stall == stall)
            .map(|p| (p.n as f64, p.driver_us))
            .collect();
        if let Some(late) = line(&points) {
            let max_n = points.iter().map(|&(n, _)| n).fold(0.0, f64::max);
            let min_n = points.iter().map(|&(n, _)| n).fold(f64::INFINITY, f64::min);
            rows.push(Row {
                x: vec![adds as f64, 1.0, f64::from(stall)],
                y: late.slope * mhz,
                weight: 1.0,
                sigma: period * mhz / (max_n - min_n).max(1.0),
                upper_only: false,
            });
        }
    }
    nnls(&rows, 3)
}

pub(super) fn scalar(
    cases: &[ScalarCase],
    mhz: f64,
    initial: Option<ScalarFit>,
) -> Option<ScalarFit> {
    let (phase, period) = lattice(cases, initial.map(|p| p.completion))?;
    let prior = loop_prior(cases, mhz, period);
    let loss = |p: &[f64; 4]| {
        let errors: f64 = cases
            .iter()
            .map(|s| {
                let j = level(s.driver_us, phase, period);
                let hi = p[3] + j * period;
                let lo = if j == 0.0 { 0.0 } else { hi - period };
                let work =
                    s.n as f64 * (s.adds as f64 * p[0] + p[1] + f64::from(s.stall) * p[2]) / mhz;
                // Compare against the whole interval. A small center term breaks
                // ties between equivalent thresholds within the feasible region.
                let interval = (work - hi).max(lo - work).max(0.0);
                huber(interval)
                    + if j == 0.0 {
                        0.0
                    } else {
                        0.004 * huber(work - (hi + lo) * 0.5)
                    }
            })
            .sum();
        errors
            + (0..3)
                .map(|i| 0.01 * huber((p[i] - prior[i]) * 0.5))
                .sum::<f64>()
    };
    let mut best = (f64::INFINITY, [0.0; 4]);
    for fraction in [0.15, 0.4, 0.75] {
        let mut p = [
            prior[0].max(1.0),
            prior[1].max(1.0),
            prior[2],
            phase * fraction,
        ];
        for step in [2.0, 0.5, 0.125, 0.03125] {
            for _ in 0..8 {
                let mut changed = false;
                for i in 0..4 {
                    let center = p[i];
                    let lo = f64::from(i < 2);
                    let hi = if i == 3 { phase } else { 128.0 };
                    let mut best = (loss(&p), center);
                    for d in [-step, step] {
                        p[i] = (center + d).clamp(lo, hi);
                        let val = loss(&p);
                        if val < best.0 {
                            best = (val, p[i]);
                        }
                    }
                    p[i] = best.1;
                    changed |= center != best.1;
                }
                if !changed {
                    break;
                }
            }
        }
        if loss(&p) < best.0 {
            best = (loss(&p), p);
        }
    }
    Some(ScalarFit {
        completion: CompletionModel {
            period_ns: period * 1000.0,
            phase_ns: phase * 1000.0,
            threshold_ns: best.1[3] * 1000.0,
            tail_ns: None,
        },
        add_cycles: best.1[0],
        loop_cycles: best.1[1],
        stall_cycles: best.1[2],
    })
}

pub(super) fn work_interval(y: f64, model: CompletionModel) -> [f64; 2] {
    let period = model.period_ns * 0.001;
    let j = level(y, model.phase_ns * 0.001, period);
    let hi = model.threshold_ns * 0.001 + period * j;
    [if j == 0.0 { 0.0 } else { hi - period }, hi]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_recovers_levels_without_charging_busy_time() {
        let expected = CompletionModel {
            period_ns: 10_500.0,
            phase_ns: 11_500.0,
            threshold_ns: 4500.0,
            tail_ns: None,
        };
        let observations: Vec<_> = [1, 4, 16]
            .into_iter()
            .flat_map(|adds| {
                [0, 1, 2, 4, 8, 16, 64, 256, 1024]
                    .into_iter()
                    .map(move |n| ScalarCase {
                        n,
                        adds,
                        stall: false,
                        driver_us: expected.predict_ns(n as f64 * (adds as f64 * 5.0 + 9.0) * 0.8)
                            / 1000.0,
                    })
            })
            .collect();
        let fit = scalar(&observations, 1250.0, None).unwrap();
        assert!((fit.completion.period_ns - expected.period_ns).abs() < 101.0);
        assert!((fit.completion.phase_ns - expected.phase_ns).abs() < 101.0);
        let predicted = fit
            .completion
            .predict_ns(64.0 * (fit.add_cycles * 16.0 + fit.loop_cycles) * 0.8);
        assert!((predicted - 22_000.0).abs() < 300.0);
    }
}
