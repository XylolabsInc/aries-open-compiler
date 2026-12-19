// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::super::Calibration;
use super::corpus::{Event, checked_bytes, data_path, json};
use super::native;
use super::stats::{median, percentile};
use super::{Result, invalid};

#[derive(Deserialize)]
struct VisionRecord {
    mode: String,
    workers: usize,
    iters: usize,
    mean_job_us: f64,
    inferences_per_sec: f64,
    model: PathBuf,
}

#[derive(Deserialize)]
struct Trace {
    #[serde(rename = "traceEvents")]
    events: Vec<Event>,
}

#[derive(Serialize)]
pub(super) struct Vision {
    pub model: String,
    pub mode: String,
    pub workers: usize,
    pub calls: usize,
    pub npu: [f64; 3],
    pub h2d: Option<f64>,
    pub d2h: Option<f64>,
    pub lanes: BTreeMap<u64, f64>,
    pub wall_us: f64,
    pub throughput: f64,
    pub predicted_submit_us: Option<f64>,
    pub reason: String,
}

fn entries(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = fs::read_dir(root)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.sort_unstable();
    Ok(files)
}

pub(super) fn vision(
    root: &Path,
    cal: &Calibration,
    submit_us: &BTreeMap<String, f64>,
) -> Result<Vec<Vision>> {
    let root = root.join("mla100-corpus-w2");
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let work = root.join("mla100-corpus-w2-work");
    let stage = root.join("stage/stage-w2");
    let sums = fs::read_to_string(data_path(&stage, Path::new("SHA256SUMS.txt"))?)?
        .lines()
        .filter_map(|l| {
            let (hash, name) = l.split_once("  ")?;
            let name = name.strip_prefix("./").unwrap_or(name);
            name.starts_with("models/")
                .then(|| (PathBuf::from(name), hash.to_owned()))
        })
        .collect();
    let mut rows = Vec::new();
    for path in entries(&work)? {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.ends_with(".json")
            || name.ends_with(".trace.json")
            || name.ends_with(".profile.json")
            || name == "w2_summary.json"
        {
            continue;
        }
        let bench: VisionRecord = json(&data_path(&work, Path::new(name))?)?;
        let stem = name.strip_suffix(".json").unwrap();
        let trace: Trace = json(&data_path(&work, Path::new(&format!("{stem}.trace.json")))?)?;
        let (mut npu, mut h2d, mut d2h) = (Vec::new(), Vec::new(), Vec::new());
        let mut lanes = BTreeMap::<u64, Vec<f64>>::new();
        for event in trace.events.into_iter().filter(|e| e.ph == "X") {
            if !event.dur.is_finite() || event.dur < 0.0 {
                return Err(invalid("invalid W2 profiler duration"));
            }
            if event.pid == 1 {
                npu.push(event.dur);
                lanes.entry(event.tid).or_default().push(event.dur);
            } else if event.name == "dma_h2d" {
                h2d.push(event.dur);
            } else if event.name == "dma_d2h" {
                d2h.push(event.dur);
            }
        }
        let model = bench
            .model
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| invalid("missing W2 model file"))?;
        let stream = PathBuf::from("models").join(model);
        if npu.is_empty() || bench.iters == 0 {
            return Err(invalid(format!("no W2 dispatch spans for {stem}")));
        }
        let mut predicted = None;
        let reason = if bench.workers != 1 {
            "multi-worker lease/DDR replay unavailable".into()
        } else {
            let _ = checked_bytes(&stage, &sums, &stream)?;
            let path = data_path(&stage, &stream)?;
            match native::vision(&path, &bench.mode, cal) {
                Ok(point) => {
                    predicted =
                        cal.completion
                            .zip(submit_us.get(&bench.mode))
                            .map(|(q, residual)| {
                                q.predict_ns(point.warm_us * 1000.0) * 0.001 + residual
                            });
                    "conditional standalone mapping, zero input, warm dispatch".into()
                }
                Err(error) => error.to_string(),
            }
        };
        rows.push(Vision {
            model: model.trim_end_matches(".mxq").into(),
            mode: bench.mode,
            workers: bench.workers,
            calls: npu.len(),
            npu: [0.5, 0.9, 0.99].map(|p| percentile(&mut npu, p).unwrap()),
            h2d: median(h2d),
            d2h: median(d2h),
            lanes: lanes
                .into_iter()
                .filter_map(|(k, v)| Some((k, median(v)?)))
                .collect(),
            wall_us: bench.mean_job_us,
            throughput: bench.inferences_per_sec,
            predicted_submit_us: predicted,
            reason,
        });
    }
    Ok(rows)
}

#[derive(Deserialize)]
struct PackRun {
    pack: PathBuf,
    runtime_commit: String,
    prefill_overlap: bool,
    results: Vec<Prompt>,
}

#[derive(Deserialize)]
struct Prompt {
    id: String,
    prompt_tokens: usize,
    generated_tokens: usize,
    prefill_npu_ms: f64,
    prefill_ms: f64,
    prefill_host_ms: f64,
    decode_ms: f64,
    npu_ms_per_tok: f64,
    host_ms_per_tok: f64,
    decode_tok_s: f64,
    dispatch: Dispatches,
}

#[derive(Deserialize)]
struct Dispatches {
    prefill: PhaseCounts,
    decode: PhaseCounts,
}

#[derive(Deserialize)]
struct PhaseCounts {
    dispatches: usize,
    io_ms: f64,
    imem_ms: f64,
    dma_in_ms: Option<f64>,
    dma_out_ms: Option<f64>,
    quant_ms: Option<f64>,
    dequant_ms: Option<f64>,
}

#[derive(Serialize)]
pub(super) struct Phase {
    pub runtime: String,
    pub model: String,
    pub overlap: bool,
    pub prompt: usize,
    pub rounds: usize,
    pub generated_tokens: f64,
    pub prefill_ms: f64,
    pub prefill_npu_ms: f64,
    pub prefill_dispatches: f64,
    pub prefill_io_ms: f64,
    pub prefill_imem_ms: f64,
    pub prefill_dma_in_ms: Option<f64>,
    pub prefill_dma_out_ms: Option<f64>,
    pub prefill_quant_ms: Option<f64>,
    pub prefill_dequant_ms: Option<f64>,
    pub decode_ms: f64,
    pub decode_npu_ms: f64,
    pub decode_dispatches: f64,
    pub decode_io_ms: f64,
    pub decode_imem_ms: f64,
    pub decode_dma_in_ms: Option<f64>,
    pub decode_dma_out_ms: Option<f64>,
    pub decode_quant_ms: Option<f64>,
    pub decode_dequant_ms: Option<f64>,
    pub decode_tok_s: f64,
    pub prefill_reconcile_ms: f64,
    pub decode_reconcile_ms: f64,
}

#[derive(Default, Serialize)]
pub(super) struct Phases {
    pub rows: Vec<Phase>,
    pub rounds_by_runtime: BTreeMap<String, BTreeSet<String>>,
}

pub(super) fn phases(root: &Path) -> Result<Phases> {
    let root = root.join("mla100-corpus-f1");
    if !root.is_dir() {
        return Ok(Phases::default());
    }
    let mut archive = Phases::default();
    let mut cases = BTreeMap::<_, Vec<Prompt>>::new();
    for dir in entries(&root)?.into_iter().filter(|p| {
        p.is_dir()
            && p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.starts_with('r'))
    }) {
        let round = dir.file_name().unwrap().to_string_lossy();
        let mut seen = BTreeSet::new();
        for path in entries(&dir)? {
            if path.extension().is_none_or(|e| e != "json") {
                continue;
            }
            let relative = path.strip_prefix(&root).unwrap();
            let report: PackRun = json(&data_path(&root, relative)?)?;
            archive
                .rounds_by_runtime
                .entry(report.runtime_commit.clone())
                .or_default()
                .insert(round.to_string());
            let model = report
                .pack
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or_else(|| invalid("unknown pack name"))?;
            for point in report.results {
                if point.id.strip_prefix('L').and_then(|s| s.parse().ok())
                    != Some(point.prompt_tokens)
                    || !seen.insert((
                        model.to_owned(),
                        report.prefill_overlap,
                        point.prompt_tokens,
                    ))
                {
                    return Err(invalid(format!(
                        "duplicate or mismatched F1 prompt in {round}"
                    )));
                }
                cases
                    .entry((
                        report.runtime_commit.clone(),
                        model.to_owned(),
                        report.prefill_overlap,
                        point.prompt_tokens,
                    ))
                    .or_default()
                    .push(point);
            }
        }
    }
    archive.rows = cases
        .into_iter()
        .map(|((runtime, model, overlap, prompt), rows)| {
            let mid = |f: fn(&Prompt) -> f64| median(rows.iter().map(f)).unwrap();
            let attributed = |f: fn(&Prompt) -> Option<f64>| {
                let parts: Option<Vec<_>> = rows.iter().map(f).collect();
                median(parts?)
            };
            let steps = |p: &Prompt| p.generated_tokens.saturating_sub(1) as f64;
            Phase {
                runtime,
                model,
                overlap,
                prompt,
                rounds: rows.len(),
                generated_tokens: mid(|p| p.generated_tokens as f64),
                prefill_npu_ms: mid(|p| p.prefill_npu_ms),
                prefill_ms: mid(|p| p.prefill_ms),
                prefill_dispatches: mid(|p| p.dispatch.prefill.dispatches as f64),
                prefill_io_ms: mid(|p| p.dispatch.prefill.io_ms),
                prefill_imem_ms: mid(|p| p.dispatch.prefill.imem_ms),
                prefill_dma_in_ms: attributed(|p| p.dispatch.prefill.dma_in_ms),
                prefill_dma_out_ms: attributed(|p| p.dispatch.prefill.dma_out_ms),
                prefill_quant_ms: attributed(|p| p.dispatch.prefill.quant_ms),
                prefill_dequant_ms: attributed(|p| p.dispatch.prefill.dequant_ms),
                decode_npu_ms: mid(|p| {
                    p.npu_ms_per_tok * p.generated_tokens.saturating_sub(1) as f64
                }),
                decode_ms: mid(|p| p.decode_ms),
                decode_dispatches: mid(|p| p.dispatch.decode.dispatches as f64),
                decode_io_ms: mid(|p| p.dispatch.decode.io_ms),
                decode_imem_ms: mid(|p| p.dispatch.decode.imem_ms),
                decode_dma_in_ms: attributed(|p| p.dispatch.decode.dma_in_ms),
                decode_dma_out_ms: attributed(|p| p.dispatch.decode.dma_out_ms),
                decode_quant_ms: attributed(|p| p.dispatch.decode.quant_ms),
                decode_dequant_ms: attributed(|p| p.dispatch.decode.dequant_ms),
                decode_tok_s: mid(|p| p.decode_tok_s),
                prefill_reconcile_ms: mid(|p| p.prefill_ms - p.prefill_host_ms - p.prefill_npu_ms),
                decode_reconcile_ms: median(
                    rows.iter()
                        .map(|p| p.decode_ms - steps(p) * (p.npu_ms_per_tok + p.host_ms_per_tok)),
                )
                .unwrap(),
            }
        })
        .collect();
    Ok(archive)
}
