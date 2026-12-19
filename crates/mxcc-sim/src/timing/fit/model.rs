// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use serde::Serialize;

use super::super::calibration::{self, File, Parameter, Status};
use super::super::{Calibration, CompletionModel};
use super::completion::{ScalarCase, ScalarFit};
use super::corpus::{Case, Corpus, Entry, digest, is_carrier, is_numerics};
use super::split::{Fold, Split};
use super::stats::{BlockedBatch, Line, Observation, Row, ci, line, median, nnls, predict, rank};
use super::{Result, invalid};

pub(super) const HOST: usize = 0;
pub(super) const NPU: usize = 1;
pub(super) const DRIVER: usize = 2;
pub(super) const H2D: usize = 3;
pub(super) const D2H: usize = 4;
pub(super) const BAR4: usize = 5;
const SUBMIT_RESIDUAL: usize = 6;

pub(super) struct Series {
    pub cases: Vec<usize>,
    pub group: String,
}

pub(super) struct Reduced<'a> {
    pub corpus: &'a Corpus,
    pub observations: Vec<Observation>,
    pub groups: Vec<Series>,
}

impl<'a> Reduced<'a> {
    pub fn new(corpus: &'a Corpus) -> Result<Self> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        let mut rounds = BTreeMap::new();
        for (i, case) in corpus.cases.iter().enumerate() {
            let key = (case.window, case.run);
            let max_round = 1 + case.batches.iter().map(|b| b.round).max().unwrap();
            rounds
                .entry(key)
                .and_modify(|n: &mut usize| *n = (*n).max(max_round))
                .or_insert(max_round);
            let placement: std::collections::BTreeSet<_> = case
                .batches
                .iter()
                .map(|b| (b.mask, b.placement.as_ref().map(|ddr| ddr.base >> 32)))
                .collect();
            groups
                .entry((
                    key,
                    case.entry
                        .group(is_numerics(case.window) || is_carrier(case.window))?,
                    placement,
                    case.clock_mhz,
                ))
                .or_default()
                .push(i);
        }
        let observations = corpus
            .cases
            .iter()
            .map(|c| {
                let key = (c.window, c.run);
                let salt =
                    u64::from_str_radix(&digest(format!("{key:?}").as_bytes())[..16], 16).unwrap();
                Observation {
                    batches: c.batches.iter().map(BlockedBatch::new).collect(),
                    rounds: rounds[&key],
                    salt,
                }
            })
            .collect();
        let groups = groups
            .into_iter()
            .map(|((_, group, _, _), mut cases)| {
                cases.sort_by_key(|&i| corpus.cases[i].n());
                Series { cases, group }
            })
            .collect();
        Ok(Self {
            corpus,
            observations,
            groups,
        })
    }

    pub fn case(&self, i: usize) -> &Case {
        &self.corpus.cases[i]
    }

    pub fn value(&self, i: usize, domain: usize, cold: bool, draw: Option<u64>) -> Option<f64> {
        let obs = &self.observations[i];
        match draw {
            Some(seed) => obs.sample(seed, domain, cold),
            None => obs.center(domain, cold),
        }
    }

    pub fn points(
        &self,
        series: &Series,
        domain: usize,
        cold: bool,
        draw: Option<u64>,
    ) -> Vec<(f64, f64)> {
        series
            .cases
            .iter()
            .filter_map(|&i| Some((self.case(i).n()? as f64, self.value(i, domain, cold, draw)?)))
            .collect()
    }

    pub fn scalar_points(&self, split: &Split, draw: Option<u64>) -> Vec<ScalarCase> {
        self.corpus
            .cases
            .iter()
            .enumerate()
            .filter_map(|(i, case)| {
                if case.window != "w3a2"
                    || case.run != "run_a"
                    || case.entry.family() != "C2"
                    || !split.train(&case.shape)
                {
                    return None;
                }
                Some(ScalarCase {
                    n: case.n()?,
                    adds: case.entry.parameter("alu_adds")?,
                    stall: case.entry.operation() == "nop_stall",
                    driver_us: self.value(i, DRIVER, false, draw)?,
                })
            })
            .collect()
    }
}

pub(super) fn late(points: &[(f64, f64)]) -> Option<Line> {
    // An empirical slope is meaningful only once the response spans a completion step.
    let pts: Vec<_> = points.iter().copied().filter(|&(n, _)| n >= 16.0).collect();
    line(&pts).or_else(|| {
        line(
            &points
                .iter()
                .copied()
                .filter(|&(n, _)| n > 0.0)
                .collect::<Vec<_>>(),
        )
    })
}

#[derive(Serialize)]
pub(super) struct StageFit {
    pub family: &'static str,
    pub route: String,
    pub terms: Vec<&'static str>,
    pub estimates: Vec<f64>,
    pub intervals: Vec<[f64; 2]>,
    pub identified_columns: Vec<bool>,
    pub rank: usize,
    pub shapes: usize,
    pub slopes: usize,
    pub calls: usize,
    #[serde(skip)]
    design: Vec<(usize, Row)>,
}

impl StageFit {
    pub fn refit(&self, reduced: &Reduced<'_>, scalar: ScalarFit, draw: u64) -> Vec<f64> {
        let mhz = reduced.corpus.clock_mhz as f64;
        let rows: Vec<_> = self
            .design
            .iter()
            .filter_map(|(i, r)| {
                let fit = late(&reduced.points(&reduced.groups[*i], DRIVER, false, Some(draw)))?;
                Some(Row {
                    y: (fit.slope * mhz - scalar.add_cycles - scalar.loop_cycles).max(0.0),
                    ..r.clone()
                })
            })
            .collect();
        nnls(&rows, self.terms.len())
    }

    pub fn identify_rate(&self, file: &mut File, samples: Vec<f64>) {
        let key = format!("{}.rate", self.route);
        if !self.route.starts_with("dma.")
            || !self.identified_columns[2]
            || samples.iter().any(|s| !(0.0625..4096.0).contains(s))
        {
            return;
        }
        let point = file.params[&key].estimate.unwrap();
        if (0.0625..4096.0).contains(&point) {
            measured(
                file,
                &key,
                "B/cycle",
                [0.0625, 4096.0],
                point,
                samples,
                format!(
                    "Effective C4 payload service after loop correction across {} slopes and {} warm calls",
                    self.slopes, self.calls
                ),
            );
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Policy {
    pub waiting: Option<u16>,
    pub active: u16,
    pub early: bool,
}

impl Policy {
    pub fn name(self) -> String {
        let queues = self
            .waiting
            .map_or_else(|| "unbounded".into(), |q| format!("Q{q}/A{}", self.active));
        format!(
            "{queues}, {}",
            if self.early {
                "token start"
            } else {
                "completion"
            }
        )
    }

    pub fn set(self, file: &mut File) {
        file.policy.insert(
            "queues".into(),
            if self.waiting.is_some() {
                "finite"
            } else {
                "unbounded"
            }
            .into(),
        );
        file.policy.insert(
            "credit".into(),
            if self.early {
                "token_start"
            } else {
                "completion"
            }
            .into(),
        );
        if let Some(waiting) = self.waiting {
            for (name, p) in &mut file.params {
                if name.starts_with("Q.") {
                    p.estimate = Some(f64::from(waiting));
                } else if name.starts_with("A.") {
                    p.estimate = Some(f64::from(self.active));
                }
            }
        }
    }
}

pub(super) const POLICIES: [Policy; 5] = [
    Policy {
        waiting: None,
        active: 0,
        early: false,
    },
    Policy {
        waiting: Some(2),
        active: 1,
        early: false,
    },
    Policy {
        waiting: Some(8),
        active: 4,
        early: false,
    },
    Policy {
        waiting: Some(32),
        active: 8,
        early: false,
    },
    Policy {
        waiting: Some(8),
        active: 4,
        early: true,
    },
];

pub(super) fn load(file: &File) -> Result<Calibration> {
    Ok(calibration::load(
        &serde_json::to_vec(file)?,
        &file.platform,
    )?)
}

pub(super) fn set(file: &mut File, name: &str, value: f64) {
    let p = file.params.get_mut(name).expect("catalog parameter");
    p.estimate = Some(value);
    p.range[0] = p.range[0].min(value);
    p.range[1] = p.range[1].max(value);
}

pub(super) fn measured(
    file: &mut File,
    name: &str,
    unit: &str,
    range: [f64; 2],
    value: f64,
    bootstrap: Vec<f64>,
    evidence: String,
) {
    let interval = ci(bootstrap);
    file.params.insert(
        name.into(),
        Parameter {
            unit: unit.into(),
            range: [
                range[0].min(value).min(interval[0]),
                range[1].max(value).max(interval[1]),
            ],
            estimate: Some(value),
            ci95: Some(interval),
            status: Status::Fitted,
            evidence: vec![evidence],
        },
    );
}

pub(super) fn scenario(
    reduced: &Reduced<'_>,
    split: &Split,
    scalar: ScalarFit,
) -> Result<(File, Vec<StageFit>)> {
    let mut file: File =
        serde_json::from_slice(include_bytes!("../calibration/mla100_fw128_seed.json"))?;
    for (k, v) in [
        ("driver", "aries_open E34E5E4D466F9A20E8095AE"),
        ("runtime", "aries-open-runtime d9037c0"),
        ("compiler", "archived open probe stage manifest digests"),
        ("iommu", "DMA"),
        ("pcie", "Gen4 x8"),
        ("clock_trace", "sampled stable stratum"),
        ("host", "archived open runtime characterization host"),
        ("fit_rev", "archived-replay-v2"),
    ] {
        file.platform.0.insert(k.into(), v.into());
    }
    file.train = split.partition_digest(Fold::Train)?;
    file.holdout = split.partition_digest(Fold::Validation)?;
    for (name, p) in &mut file.params {
        let prior = match p.unit.as_str() {
            "count" => 8.0,
            "B/cycle" if name.starts_with("ddr.") => 64.0,
            "B/cycle" if name.starts_with("sram.") => 256.0,
            "B/cycle" => 64.0,
            "cycle"
                if p.range[0] == 1.0
                    || name.ends_with(".cmd_ii")
                    || name == "kick_ii"
                    || name.starts_with("mac.II.m0")
                    || name.starts_with("vec.II.v0")
                    || name.starts_with("out.II.out0")
                    || name == "sfu.II.f0" =>
            {
                1.0
            }
            _ => 0.0,
        };
        p.estimate = Some(prior);
        p.evidence
            .push("0 independently identifying observations. Value is a replay scenario.".into());
    }
    let mhz = reduced.corpus.clock_mhz as f64;
    file.params.insert(
        "clock.mhz".into(),
        Parameter {
            unit: "MHz".into(),
            range: [mhz, mhz],
            estimate: Some(mhz),
            ci95: None,
            status: Status::Fixed,
            evidence: vec![format!(
                "NPU telemetry stratum, {} samples, firmware CRC {:08x}",
                reduced
                    .corpus
                    .counts
                    .values()
                    .map(|c| c.telemetry)
                    .sum::<usize>(),
                reduced.corpus.fw_crc
            )],
        },
    );
    for name in ["scalar.II.48.0", "scalar.L.48.0"] {
        set(&mut file, name, scalar.add_cycles.round().max(1.0));
        // The loop identifies a marginal cost through max(issue, RAW).
        file.params
            .get_mut(name)
            .unwrap()
            .evidence
            .push("Conditional allocation of the C2 marginal ADD cost".into());
    }
    set(&mut file, "br_taken", scalar.loop_cycles.round().max(1.0));
    set(&mut file, "stall", scalar.stall_cycles.round());
    for name in [
        "kick_write",
        "kick_wake",
        "doorbell.local",
        "doorbell.global",
    ] {
        set(&mut file, name, 1.0);
    }

    let mut stages = Vec::new();
    for (family, route, terms) in specs() {
        let mut rows = Vec::new();
        let mut groups = Vec::new();
        let mut shapes = std::collections::BTreeSet::new();
        let mut calls = 0;
        for (group, s) in reduced.groups.iter().enumerate() {
            let case = reduced.case(s.cases[0]);
            if !split.train(&case.shape)
                || case.entry.family() != family
                || (matches!(family, "C3" | "C5")
                    && (case.window != "w3b2" || !matches!(case.run, "run_a" | "run_b")))
            {
                continue;
            }
            let Some(features) = stage_features(&case.entry, route) else {
                continue;
            };
            let points = reduced.points(s, DRIVER, false, None);
            let Some(fit) = late(&points) else { continue };
            let span = points.last().unwrap().0 - points[0].0;
            if fit.slope * span < scalar.completion.period_ns * 0.0008 {
                continue;
            }
            let loop_cost = scalar.add_cycles + scalar.loop_cycles;
            let sigma = (mhz / span.max(1.0)).max(1.0);
            rows.push(Row {
                x: features,
                y: (fit.slope * mhz - loop_cost).max(0.0),
                weight: 1.0,
                sigma,
                upper_only: false,
            });
            groups.push(group);
            shapes.insert(&case.shape);
            let late_only = fit.points == points.iter().filter(|&&(n, _)| n >= 16.0).count();
            let min_n = if late_only { 16 } else { 1 };
            calls += s
                .cases
                .iter()
                .filter(|&&i| reduced.case(i).n().unwrap_or(0) >= min_n)
                .map(|&i| reduced.observations[i].count(DRIVER))
                .sum::<usize>();
        }
        if rows.is_empty() {
            continue;
        }
        let estimate = nnls(&rows, terms.len());
        let full_rank = rank(&rows, terms.len());
        let identified_columns = (0..terms.len())
            .map(|j| {
                let without: Vec<_> = rows
                    .iter()
                    .map(|r| {
                        let mut r = r.clone();
                        r.x.remove(j);
                        r
                    })
                    .collect();
                rank(&without, terms.len() - 1) < full_rank
            })
            .collect();
        apply_stage(&mut file, route, &estimate);
        stages.push(StageFit {
            family,
            route: route.into(),
            terms: terms.to_vec(),
            estimates: estimate,
            intervals: Vec::new(),
            identified_columns,
            rank: full_rank,
            shapes: shapes.len(),
            slopes: rows.len(),
            calls,
            design: groups.into_iter().zip(rows).collect(),
        });
    }
    Ok((file, stages))
}

type StageSpec = (&'static str, &'static str, &'static [&'static str]);

fn specs() -> [StageSpec; 9] {
    [
        (
            "C4",
            "dma.u0.ddr.act",
            &[
                "command",
                "line",
                "KiB",
                "source_gap",
                "destination_gap",
                "pages",
            ],
        ),
        (
            "C4",
            "dma.u1.ddr.weight",
            &[
                "command",
                "line",
                "KiB",
                "source_gap",
                "destination_gap",
                "pages",
            ],
        ),
        (
            "C4",
            "dma.u1.ddr.param",
            &[
                "command",
                "line",
                "KiB",
                "source_gap",
                "destination_gap",
                "pages",
            ],
        ),
        (
            "C4",
            "dma.u5.act.ddr",
            &[
                "command",
                "line",
                "KiB",
                "source_gap",
                "destination_gap",
                "pages",
            ],
        ),
        (
            "C4",
            "dma.global.u0.scratch.broadcast_scratch",
            &[
                "command",
                "line",
                "KiB",
                "source_gap",
                "destination_gap",
                "pages",
            ],
        ),
        ("C3", "mac", &["command", "tile", "row", "row_tile"]),
        ("C5", "vec00", &["command", "pixel", "tap"]),
        ("C5", "vec18", &["command", "pixel", "tap"]),
        ("C5", "sfu", &["command", "tile"]),
    ]
}

fn stage_features(entry: &Entry, route: &str) -> Option<Vec<f64>> {
    let op = entry.operation();
    let n = |k| entry.parameter(k).unwrap_or(0) as f64;
    let lines = n("lines");
    let bytes = n("line_bytes");
    let pixels = n("output_width") * n("output_height");
    let f = match (route, op) {
        ("dma.u0.ddr.act", "act_load")
        | ("dma.u1.ddr.weight", "weight_load")
        | ("dma.u1.ddr.param", "param_load")
        | ("dma.u5.act.ddr", "act_store")
        | ("dma.global.u0.scratch.broadcast_scratch", "scratch_broadcast") => {
            let gaps = |side| (lines - 1.0).max(0.0) * f64::from(n(side) != bytes);
            let offset = n("ddr_source_offset") as u64;
            let stride = n(if op == "act_store" {
                "dst_stride"
            } else {
                "src_stride"
            }) as u64;
            let pages: u64 = (0..lines as u64)
                .map(|i| {
                    let addr = offset + i * stride;
                    (addr + bytes as u64 - 1) / 4096 - addr / 4096
                })
                .sum();
            vec![
                1.0,
                lines,
                bytes * lines / 1024.0,
                gaps("src_stride"),
                gaps("dst_stride"),
                pages as f64,
            ]
        }
        ("mac", "mac") => vec![1.0, n("k_tiles"), n("m"), n("k_tiles") * n("m")],
        ("vec00", "copy" | "maxpool") | ("vec18", "avgpool4x1" | "dwconv3x3") => {
            vec![1.0, pixels, pixels * n("kernel_width") * n("kernel_height")]
        }
        ("sfu", "fill") => vec![1.0, pixels],
        _ => return None,
    };
    Some(f)
}

fn apply_stage(file: &mut File, route: &str, fit: &[f64]) {
    match route {
        "mac" => {
            // Pool widths for the seed. Repeated stores and the output drain
            // confound this mapping to the array latency in the marginal fits.
            for w in [8, 4, 2] {
                for a in [8, 16] {
                    for o in [8, 16] {
                        for (term, value) in ["m0", "kt", "row", "rk"].into_iter().zip(fit) {
                            set(file, &format!("mac.L.{term}.W{w}.A{a}.O{o}"), *value);
                        }
                        set(file, &format!("mac.II.m0.W{w}.A{a}.O{o}"), 1.0);
                    }
                }
            }
        }
        "vec00" | "vec18" => {
            let flag = &route[3..];
            for (term, value) in ["v0", "pixel", "tap"].into_iter().zip(fit) {
                set(file, &format!("vec.L.{term}.{flag}"), *value);
            }
            set(file, &format!("vec.II.v0.{flag}"), 1.0);
        }
        "sfu" => {
            set(file, "sfu.L.f0", fit[0]);
            set(file, "sfu.L.tile", fit[1]);
            set(file, "sfu.II.f0", 1.0);
        }
        route => {
            for (term, value) in ["setup", "line", "src_gap", "dst_gap", "page"]
                .into_iter()
                .zip([fit[0], fit[1], fit[3], fit[4], fit[5]])
            {
                set(file, &format!("{route}.{term}"), value);
            }
            if fit[2] > 1e-6 {
                set(
                    file,
                    &format!("{route}.rate"),
                    (1024.0 / fit[2]).clamp(0.0625, 4096.0),
                );
            }
        }
    }
}

pub(super) const COMPONENTS: [&str; 4] = ["DMA", "MAC", "VEC/SFU", "control"];

pub(super) fn constrained(rows: &[Row], active: [bool; 4]) -> [f64; 4] {
    let width = active.iter().filter(|&&yes| yes).count();
    let rows: Vec<_> = rows
        .iter()
        .map(|r| Row {
            x: r.x
                .iter()
                .zip(active)
                .filter(|(_, yes)| *yes)
                .map(|(&x, _)| x)
                .collect(),
            y: r.y
                - r.x
                    .iter()
                    .zip(active)
                    .filter(|(_, yes)| !*yes)
                    .map(|(&x, _)| x)
                    .sum::<f64>(),
            sigma: r.sigma,
            weight: r.weight,
            upper_only: r.upper_only,
        })
        .collect();
    let mut fit = nnls(&rows, width).into_iter();
    active.map(|yes| if yes { fit.next().unwrap() } else { 1.0 })
}

pub(super) fn identifiable(rows: &[Row]) -> [bool; 4] {
    let loss = |point: [f64; 4]| {
        rows.iter()
            .map(|r| r.loss(predict(&r.x, &point)))
            .sum::<f64>()
    };
    let unconstrained = loss(constrained(rows, [true; 4]));
    std::array::from_fn(|i| {
        let mut active = [true; 4];
        active[i] = false;
        loss(constrained(rows, active)) - unconstrained > 1.0
    })
}

pub(super) fn scaled(file: &File, factors: [f64; 4]) -> File {
    let mut doc = file.clone();
    for (name, p) in &mut doc.params {
        let Some(value) = p.estimate else { continue };
        let next = match name.as_str() {
            n if n.starts_with("dma.") && n.ends_with(".rate") => {
                (value / factors[0].max(0.01)).clamp(0.0625, 4096.0)
            }
            n if n.starts_with("dma.") && !n.ends_with("_ii") => value * factors[0],
            n if n.starts_with("mac.L.") || n.starts_with("out.L.") => value * factors[1],
            n if n.starts_with("vec.L.") || n.starts_with("sfu.L.") => value * factors[2],
            n if n.starts_with("ctl70.")
                || n.starts_with("doorbell.")
                || n.starts_with("kick_w") =>
            {
                value * factors[3]
            }
            _ => continue,
        };
        p.estimate = Some(next);
        p.range[1] = p.range[1].max(next);
    }
    doc
}

pub(super) fn calibrated_completion(
    file: &mut File,
    scalar: ScalarFit,
    draws: &[ScalarFit],
    calls: usize,
    lattice_calls: usize,
) -> Result<()> {
    let model = scalar.completion;
    for (name, value, select) in [
        (
            "completion.period_ns",
            model.period_ns,
            (|q: CompletionModel| q.period_ns) as fn(CompletionModel) -> f64,
        ),
        (
            "completion.phase_ns",
            model.phase_ns,
            (|q: CompletionModel| q.phase_ns) as fn(CompletionModel) -> f64,
        ),
        (
            "completion.threshold_ns",
            model.threshold_ns,
            (|q: CompletionModel| q.threshold_ns) as fn(CompletionModel) -> f64,
        ),
    ] {
        let count = if name == "completion.threshold_ns" {
            calls
        } else {
            lattice_calls
        };
        measured(
            file,
            name,
            "ns",
            [0.0, 20_000.0],
            value,
            draws.iter().map(|d| select(d.completion)).collect(),
            format!(
                "W3a2 training ring medians over {count} warm calls. The widest C2 ladder determines period and phase."
            ),
        );
    }
    file.policy
        .insert("completion".into(), "quantized_halt".into());
    if load(file)?.completion.is_none() {
        return Err(invalid("completion calibration did not round-trip"));
    }
    Ok(())
}

pub(super) fn submit_residual(
    reduced: &Reduced<'_>,
    split: &Split,
    mode: &str,
    draw: Option<u64>,
) -> Option<f64> {
    median(
        reduced
            .corpus
            .cases
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                if c.entry.mode != mode
                    || !split.train(&c.shape)
                    || c.batches.is_empty()
                    || !matches!(c.entry.family(), "C1" | "C2" | "C7")
                    || (c.window == "w3a" && c.run == "run")
                {
                    return None;
                }
                reduced.value(i, SUBMIT_RESIDUAL, false, draw)
            }),
    )
}
