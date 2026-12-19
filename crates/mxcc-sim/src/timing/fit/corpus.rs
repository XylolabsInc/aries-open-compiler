// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{Result, invalid};
use crate::io::is_excluded_path;

const BASE_WINDOWS: &[(&str, &[&str])] = &[
    ("w1", &["run"]),
    ("w3a", &["run"]),
    ("w3a2", &["run_ca", "run_a"]),
    ("w3b2", &["run_ca", "run_a", "run_cb", "run_b"]),
];

const REFIT_WINDOWS: &[(&str, &[&str])] = &[
    ("w3c", &["run_c"]),
    ("w3c3", &["run_c"]),
    // Loop-count ladders of W3c3 programs. Every shape is already frozen, so these
    // records join their shapes' folds: most are training shapes, and the C5 8x8 copy
    // ladder is a validation shape. Only the manifest list grows.
    ("w3c4", &["run_c", "run_a"]),
    ("w4", &["run_c", "run_a"]),
    ("w4b", &["run_c", "run_a"]),
    ("w4c", &["run_c", "run_a"]),
    ("w5", &["run_c", "run_a"]),
    ("w5b", &["run_c"]),
    ("w5b2", &["run_c", "run_a"]),
];

/// W3c4 reruns W3c3 programs at other loop counts, so it takes the same standalone treatment
/// and per-window scores rather than joining the pooled train and validation rows.
pub(super) fn is_extension(window: &str) -> bool {
    matches!(window, "w3c" | "w3c3" | "w3c4")
}

pub(super) fn is_numerics(window: &str) -> bool {
    matches!(window, "w4" | "w4b" | "w4c")
}

pub(super) fn is_carrier(window: &str) -> bool {
    matches!(window, "w5" | "w5b" | "w5b2")
}

fn fault_boundary(window: &str) -> Option<(usize, &'static str)> {
    match window {
        "w3a" => Some((98, "C2_fence_n1")),
        "w3c" => Some((25, "C6_w3c_u0_u5_b64_q1_00_n1")),
        "w3c3" => Some((42, "C6_w3c_mac_u1_b64_q1_immediate_n1")),
        "w5b" => Some((39, "w5b_0039_canary_15_r28_200040")),
        _ => None,
    }
}

pub(super) fn digest(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

pub(super) fn data_path(root: &Path, relative: &Path) -> Result<PathBuf> {
    if relative
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
        || is_excluded_path(root, relative)
    {
        return Err(invalid(format!(
            "invalid archive path {}",
            relative.display()
        )));
    }
    let path = root.join(relative).canonicalize()?;
    if !path.starts_with(root) || is_excluded_path(root, &path) {
        return Err(invalid(format!("archive path escaped {}", root.display())));
    }
    if !path.is_file() {
        return Err(invalid(format!(
            "archive entry is not a file {}",
            path.display()
        )));
    }
    Ok(path)
}

pub(super) fn json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_reader(BufReader::new(File::open(path)?))
        .map_err(|err| invalid(format!("{}: {err}", path.display())))
}

fn jsonl<T: DeserializeOwned>(path: &Path) -> Result<impl Iterator<Item = Result<T>> + use<T>> {
    let path = path.to_owned();
    Ok(BufReader::new(File::open(&path)?)
        .lines()
        .enumerate()
        .map(move |(i, line)| {
            serde_json::from_str(&line?)
                .map_err(|err| invalid(format!("{} line {}: {err}", path.display(), i + 1)))
        }))
}

#[derive(Clone, Deserialize)]
pub(super) struct Entry {
    pub id: String,
    pub suite: String,
    pub family: Option<String>,
    pub mode: String,
    pub mxq: PathBuf,
    pub input: PathBuf,
    pub expected: Option<PathBuf>,
    pub warm_iters: usize,
    pub stream_bytes: u64,
    #[serde(default)]
    pub diagnostic: bool,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
}

impl Entry {
    pub fn family(&self) -> &str {
        self.family.as_deref().unwrap_or("W1")
    }

    pub fn parameter(&self, key: &str) -> Option<u64> {
        self.params.get(key)?.as_u64()
    }

    pub fn operation(&self) -> &str {
        self.params
            .get("operation")
            .and_then(Value::as_str)
            .unwrap_or("")
    }

    pub fn group(&self, per_entry: bool) -> Result<String> {
        let mut params = self.params.clone();
        params.remove("n");
        params.remove("mode");
        let id = if per_entry || self.parameter("n").is_none() {
            &self.id
        } else {
            ""
        };
        Ok(serde_json::to_string(&(
            self.family(),
            &self.mode,
            id,
            params,
        ))?)
    }

    pub fn shape(&self) -> String {
        let n = |key| self.parameter(key).unwrap_or(0);
        if let Some(src) = self.params.get("src").and_then(Value::as_str) {
            return w1_shape(src);
        }
        if let Some(carrier) = self.params.get("carrier").and_then(Value::as_str) {
            // The W5 row sweep extends the 128 B W1 LUT carrier. Different
            // input patterns and patch variants share their carrier's fold.
            if let Some(bytes) = self.parameter("row_bytes").filter(|&bytes| bytes != 128) {
                return format!("{}:row-bytes:{bytes}", w1_shape(carrier));
            }
            return w1_shape(carrier);
        }
        match self.family() {
            "C1" => "C1:shell".into(),
            "C2" => "C2:scalar-loop".into(),
            "C3" | "C7" if self.operation() == "mac" => {
                format!("mac:M{}:K{}", n("m"), n("k"))
            }
            "C4" | "C7" if n("line_bytes") != 0 => {
                format!("dma:{}x{}", n("line_bytes"), n("lines"))
            }
            "C5" | "N7" => format!("vec:{}x{}", n("width"), n("height")),
            // Pair comparisons also share the base shape of their isolated controls.
            "C6" if n("mac_k") != 0 => format!("mac:M{}:K{}", n("mac_m"), n("mac_k")),
            "C6" if n("line_bytes") != 0 => format!("dma:{}x{}", n("line_bytes"), n("lines")),
            "C6" | "C7" | "C8" => format!("{}:all-variants", self.family()),
            "W1" if n("k_dim") != 0 => format!("mac:M{}:K{}", n("m_rows"), n("k_dim")),
            "W1" => w1_shape(&self.id),
            _ if n("k") != 0 => format!("mac:M{}:K{}", n("m"), n("k")),
            name => name.to_owned(),
        }
    }
}

fn w1_shape(id: &str) -> String {
    for (prefix, shape) in [
        ("p1_00", "C1:shell"),
        ("p1_01", "W1:transfer-controls"),
        ("p1_02", "mac:M1:K64"),
        ("p1_03", "mac:M1:K64"),
        ("p1_04", "mac:M1:K64"),
        ("p1_05", "mac:M1:K256"),
        ("p1_06", "mac:M1:K256"),
        ("p1_07", "mac:M1:K256"),
        ("p1_08", "mac:M1:K4096"),
        ("p1_09", "mac:M1:K4096"),
        ("p2_17", "C7:all-variants"),
        ("p2_18", "C7:all-variants"),
        ("g2_14", "mac:M1:K4096"),
        ("g2_17", "C8:all-variants"),
        ("g2_18", "W1:large-ddr"),
        ("g2_19", "W1:output-tails"),
    ] {
        if id.starts_with(prefix) {
            return shape.to_owned();
        }
    }
    // W1's older P1/P2 manifest has no shape dictionary. Keep numbered
    // variants (e.g. p2_03a through p2_03g) together.
    let mut fields = id.split('_');
    format!(
        "W1:{}:{}",
        fields.next().unwrap_or(""),
        fields
            .next()
            .unwrap_or("")
            .trim_end_matches(|c: char| c.is_ascii_alphabetic())
    )
}

#[derive(Deserialize)]
struct Manifest {
    suite: String,
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
struct Meta {
    suite: String,
    manifest: PathBuf,
    rounds: usize,
    iters_scale: f64,
    mode: String,
}

#[derive(Deserialize)]
struct Summary {
    faulted: bool,
    budget_stop: bool,
    telemetry_samples: usize,
}

#[derive(Deserialize)]
struct Sensor {
    npu_clock_mhz: u64,
    temperature_c: i64,
    fw_crc: u64,
}

#[derive(Deserialize)]
struct Telemetry {
    t_us: u64,
    tel: Option<Sensor>,
}

#[derive(Deserialize)]
struct Record {
    round: usize,
    order: usize,
    id: String,
    suite: String,
    mode: String,
    diagnostic: bool,
    stream_bytes: u64,
    t_start_us: u64,
    cold_ns: u64,
    warm_ns: Vec<u64>,
    out_len: usize,
    expected_len: Option<usize>,
    cold_eq_expected: Option<bool>,
    warm_eq_expected_count: Option<usize>,
    distinct_outputs: usize,
    out_ids: Vec<u16>,
    out_hashes: Vec<String>,
    soak_ms: u64,
    budget_cut: bool,
    driver_ts: Vec<(u8, i64, i64)>,
    driver_ts_error: Option<String>,
    dispatches_issued: Option<usize>,
    driver_ts_truncated: Option<bool>,
    ddr_base_addr: Option<u64>,
    ddr_span_bytes: Option<u64>,
    ddr_replicas: Option<usize>,
    status: String,
}

#[derive(Deserialize)]
struct SpanRecord {
    round: usize,
    id: String,
    events: Vec<Event>,
}

#[derive(Deserialize)]
pub(super) struct Event {
    pub name: String,
    pub ph: String,
    pub pid: u8,
    #[serde(default)]
    pub tid: u64,
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub dur: f64,
    #[serde(default)]
    pub args: Value,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(super) struct Sample {
    pub wall: f64,
    pub npu: f64,
    pub driver: Option<f64>,
    pub h2d: f64,
    pub d2h: f64,
    pub bar4: f64,
    pub input_transfer: Option<Transfer>,
    pub output_transfer: Option<Transfer>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Transfer {
    pub bytes: u64,
    pub path: &'static str,
}

impl Event {
    fn transfer(&self) -> Option<Transfer> {
        Some(Transfer {
            bytes: self.args["bytes"].as_u64()?,
            path: match self.args["transfer_mode"].as_str()? {
                "polled" => "polled",
                "irq_sg" => "irq_sg",
                "pinned" => "pinned",
                "standard" => "standard",
                _ => "other",
            },
        })
    }
}

impl Sample {
    pub const DOMAINS: usize = 7;

    pub fn values(self) -> [Option<f64>; Self::DOMAINS] {
        [
            Some(self.wall),
            Some(self.npu),
            self.driver,
            Some(self.h2d),
            Some(self.d2h),
            Some(self.bar4),
            self.driver.map(|driver| (self.npu - driver).max(0.0)),
        ]
    }
}

#[derive(Clone, Serialize)]
pub(super) struct Placement {
    pub base: u64,
    pub span: u64,
    pub replicas: usize,
}

#[derive(Clone)]
pub(super) struct Batch {
    pub round: usize,
    pub samples: Vec<Sample>,
    pub mask: Option<u16>,
    pub wrapped: bool,
    pub placement: Option<Placement>,
    pub temperature_c: i64,
    pub output_hash: Option<String>,
}

pub(super) struct Case {
    pub window: &'static str,
    pub run: &'static str,
    pub manifest: String,
    pub stage: PathBuf,
    pub entry: Entry,
    pub shape: String,
    pub batches: Vec<Batch>,
    pub reference_diff: bool,
    pub clock_mhz: u64,
}

impl Case {
    pub fn n(&self) -> Option<u64> {
        self.entry.parameter("n")
    }

    pub fn output_hash(&self) -> Option<&str> {
        let hash = self.batches.first()?.output_hash.as_deref()?;
        self.batches
            .iter()
            .all(|b| b.output_hash.as_deref() == Some(hash))
            .then_some(hash)
    }
}

#[derive(Serialize)]
pub(super) struct Exclusion {
    window: &'static str,
    run: &'static str,
    round: usize,
    id: String,
    reason: String,
}

#[derive(Default, Serialize)]
pub(super) struct Counts {
    pub records: usize,
    pub exact: usize,
    pub shells: usize,
    pub diagnostic_diff: usize,
    pub varying_output: usize,
    pub calls: usize,
    pub driver_calls: usize,
    pub wrapped: usize,
    pub missing_mask: usize,
    pub telemetry: usize,
}

#[derive(Deserialize, Serialize)]
pub(super) struct DmaCase {
    pub dir: String,
    pub method: String,
    pub effective_path: String,
    pub bytes: u64,
    pub reps: usize,
    pub setup_ns: u64,
    pub ns: Vec<u64>,
    verified: bool,
}

impl DmaCase {
    pub fn shape(&self) -> String {
        let size = if self.bytes.abs_diff(16 << 20) <= 4096 {
            16 << 20
        } else {
            self.bytes
        };
        format!("host-dma:{size}")
    }
}

pub(super) struct Corpus {
    pub cases: Vec<Case>,
    pub manifests: BTreeMap<String, String>,
    pub sums: BTreeMap<PathBuf, BTreeMap<PathBuf, String>>,
    pub counts: BTreeMap<&'static str, Counts>,
    pub excluded: Vec<Exclusion>,
    pub dma: Vec<DmaCase>,
    pub poll_threshold: u64,
    pub clock_mhz: u64,
    pub fw_crc: u64,
}

impl Corpus {
    pub fn load(root: &Path) -> Result<Self> {
        let mut corpus = Self {
            cases: Vec::new(),
            manifests: BTreeMap::new(),
            sums: BTreeMap::new(),
            counts: BTreeMap::new(),
            excluded: Vec::new(),
            dma: Vec::new(),
            poll_threshold: 0,
            clock_mhz: 0,
            fw_crc: 0,
        };
        for ((window, runs), optional) in BASE_WINDOWS
            .iter()
            .map(|&run| (run, false))
            .chain(REFIT_WINDOWS.iter().map(|&run| (run, true)))
        {
            let dirname = format!("mla100-corpus-{window}");
            if optional && !root.join(&dirname).try_exists()? {
                continue;
            }
            let stage = root
                .join(&dirname)
                .join("stage")
                .join(format!("stage-{window}"));
            let mut sums = BTreeMap::new();
            for line in fs::read_to_string(data_path(&stage, Path::new("SHA256SUMS.txt"))?)?.lines()
            {
                if let Some((hash, name)) = line.split_once("  ") {
                    let name = name.strip_prefix("./").unwrap_or(name);
                    if !name.starts_with("bin/") && !is_excluded_path(&stage, Path::new(name)) {
                        sums.insert(PathBuf::from(name), hash.to_owned());
                    }
                }
            }
            for &run in runs {
                let work = root
                    .join(&dirname)
                    .join(format!("{dirname}-work"))
                    .join(run);
                corpus.read_run(window, run, &work, &stage, &sums)?;
                if window == "w1" {
                    corpus.read_dma(&work)?;
                }
            }
            corpus.sums.insert(stage, sums);
        }
        Ok(corpus)
    }

    fn read_run(
        &mut self,
        window: &'static str,
        run: &'static str,
        work: &Path,
        stage: &Path,
        sums: &BTreeMap<PathBuf, String>,
    ) -> Result<()> {
        let meta: Meta = json(&data_path(work, Path::new("meta.json"))?)?;
        let summary: Summary = json(&data_path(work, Path::new("summary.json"))?)?;
        let name = meta
            .manifest
            .file_name()
            .ok_or_else(|| invalid("empty manifest name"))?;
        let name = Path::new(name);
        if !matches!(
            name.to_str(),
            Some(
                "char_manifest.json"
                    | "manifest_a.json"
                    | "manifest_b.json"
                    | "manifest_ca.json"
                    | "manifest_cb.json"
                    | "manifest_c.json"
            )
        ) {
            return Err(invalid("unexpected manifest name"));
        }
        let manifest_bytes = checked_bytes(stage, sums, name)?;
        let hash = digest(&manifest_bytes);
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
        if meta.suite != manifest.suite || !meta.mode.eq_ignore_ascii_case("live") {
            return Err(invalid(format!("{window}/{run}: unexpected run identity")));
        }
        self.manifests
            .insert(format!("{window}/{run}"), hash.clone());

        let all: Vec<Telemetry> =
            jsonl(&data_path(work, Path::new("telemetry.jsonl"))?)?.collect::<Result<_>>()?;
        let telemetry: Vec<_> = all
            .iter()
            .filter_map(|row| {
                let sensor = row.tel.as_ref()?;
                (sensor.npu_clock_mhz > 0).then_some((row.t_us, sensor))
            })
            .collect();
        if telemetry.is_empty()
            || all.len() != summary.telemetry_samples
            || !telemetry.windows(2).all(|w| w[0].0 <= w[1].0)
        {
            return Err(invalid(format!("{window}/{run}: invalid clock telemetry")));
        }
        let sensor = telemetry[0].1;
        if self.clock_mhz == 0 {
            self.clock_mhz = sensor.npu_clock_mhz;
            self.fw_crc = sensor.fw_crc;
        }
        if telemetry.iter().any(|(_, sensor)| {
            sensor.npu_clock_mhz != self.clock_mhz || sensor.fw_crc != self.fw_crc
        }) {
            return Err(invalid(format!(
                "{window}/{run}: clock/firmware changes require a separate stratum"
            )));
        }
        let count = self.counts.entry(window).or_default();
        count.telemetry += telemetry.len();

        let mut cases = BTreeMap::new();
        for entry in manifest.entries {
            let id = entry.id.clone();
            if cases
                .insert(
                    id.clone(),
                    Case {
                        window,
                        run,
                        manifest: hash.clone(),
                        stage: stage.to_owned(),
                        shape: entry.shape(),
                        entry,
                        batches: Vec::new(),
                        reference_diff: false,
                        clock_mhz: self.clock_mhz,
                    },
                )
                .is_some()
            {
                return Err(invalid(format!("duplicate manifest ID {id}")));
            }
        }
        let total = cases.len();
        let result_rows = jsonl::<Record>(&data_path(work, Path::new("results.jsonl"))?)?;
        let mut span_rows =
            jsonl::<SpanRecord>(&data_path(work, Path::new("spans.jsonl"))?)?.peekable();
        let mut seen = BTreeSet::new();
        let mut fatal = false;
        let mut retained = 0;
        let boundary = fault_boundary(window);
        let mut known_fault = false;
        let numerics = is_numerics(window);
        let carrier = is_carrier(window);
        for (order, row) in result_rows.enumerate() {
            let rec = row?;
            count.records += 1;
            let case = cases
                .get_mut(&rec.id)
                .ok_or_else(|| invalid(format!("unknown ID {}", rec.id)))?;
            let ctx = format!("{window}/{run}/{} round {}", rec.id, rec.round);
            if rec.order != order
                || rec.round != order / total
                || rec.round >= meta.rounds
                || !seen.insert((rec.round, rec.id.clone()))
                || rec.mode != case.entry.mode
                || rec.suite != case.entry.suite
                || rec.stream_bytes != case.entry.stream_bytes
                || rec.diagnostic != case.entry.diagnostic
            {
                return Err(invalid(format!("{ctx}: mismatched manifest/round/order")));
            }
            let spans = match span_rows.peek() {
                Some(Ok(s)) if s.round == rec.round && s.id == rec.id => {
                    span_rows.next().transpose()?
                }
                Some(Err(_)) => span_rows.next().transpose()?,
                _ => None,
            };
            let exclude = |reason: &str| Exclusion {
                window,
                run,
                round: rec.round,
                id: rec.id.clone(),
                reason: reason.into(),
            };
            if fatal {
                self.excluded.push(exclude("after first fault or DIFF"));
                continue;
            }
            if rec.status.starts_with("FAULT")
                || matches!(rec.status.as_str(), "LOAD_ERROR" | "DIFF")
            {
                fatal = true;
                known_fault = boundary == Some((order, rec.id.as_str()))
                    && (window == "w3a" || retained == order)
                    && rec.status.starts_with("FAULT");
                self.excluded.push(exclude(&rec.status));
                continue;
            }
            if (rec.status == "DIAG_DIFF" && !numerics)
                || (rec.distinct_outputs != 1 && !carrier && !numerics)
            {
                self.excluded.push(exclude(if rec.status == "DIAG_DIFF" {
                    "DIAG_DIFF"
                } else {
                    "nonrepeatable"
                }));
                continue;
            }
            let calls = rec.warm_ns.len() + 1;
            if rec.dispatches_issued.unwrap_or(calls) != calls
                || (rec.soak_ms == 0
                    && !rec.budget_cut
                    && rec.warm_ns.len()
                        != ((case.entry.warm_iters as f64 * meta.iters_scale).round() as usize)
                            .max(1))
                || rec.out_hashes.is_empty()
                || rec.out_hashes.len() != rec.distinct_outputs
                || rec
                    .out_ids
                    .iter()
                    .any(|&id| usize::from(id) >= rec.distinct_outputs)
                || rec.out_ids.len() != calls.min(if rec.soak_ms == 0 { usize::MAX } else { 4097 })
            {
                return Err(invalid(format!("{ctx}: dispatch/output count")));
            }
            match rec.status.as_str() {
                "EXACT"
                    if case.entry.expected.is_some()
                        && rec.distinct_outputs == 1
                        && rec.expected_len == Some(rec.out_len)
                        && rec.cold_eq_expected == Some(true)
                        && rec.warm_eq_expected_count == Some(rec.out_ids.len() - 1) =>
                {
                    count.exact += 1
                }
                "DIAG_DIFF"
                    if numerics
                        && rec.diagnostic
                        && case.entry.expected.is_some()
                        && rec.expected_len == Some(rec.out_len) =>
                {
                    count.diagnostic_diff += 1;
                    case.reference_diff = true;
                }
                "NO_EXPECTED" if case.entry.expected.is_none() => count.shells += 1,
                status => return Err(invalid(format!("{ctx}: untrusted status {status}"))),
            }
            let output_hash = (rec.distinct_outputs == 1).then(|| rec.out_hashes[0].clone());
            count.varying_output += usize::from(output_hash.is_none());
            if !numerics
                && case.entry.expected.is_some()
                && !case.batches.is_empty()
                && case.output_hash() != output_hash.as_deref()
            {
                return Err(invalid(format!(
                    "{ctx}: EXACT output changed across rounds"
                )));
            }
            let (driver, mask, wrapped) =
                driver_calls(&rec).map_err(|err| invalid(format!("{ctx}: {err}")))?;
            let events = spans
                .ok_or_else(|| invalid(format!("{ctx}: missing profiler spans")))?
                .events;
            let samples =
                join_spans(&rec, events, driver).map_err(|err| invalid(format!("{ctx}: {err}")))?;
            count.calls += calls;
            count.driver_calls += samples.iter().filter(|v| v.driver.is_some()).count();
            count.wrapped += usize::from(wrapped);
            count.missing_mask += usize::from(mask.is_none());
            let point = telemetry
                .partition_point(|x| x.0 <= rec.t_start_us)
                .saturating_sub(1);
            let placement = match (rec.ddr_base_addr, rec.ddr_span_bytes, rec.ddr_replicas) {
                (Some(base), Some(span), Some(replicas))
                    if (8..16).contains(&(base >> 32)) && span > 0 && replicas > 0 =>
                {
                    Some(Placement {
                        base,
                        span,
                        replicas,
                    })
                }
                (None, None, None) => None,
                _ => return Err(invalid(format!("{ctx}: invalid DDR placement"))),
            };
            case.batches.push(Batch {
                round: rec.round,
                samples,
                mask,
                wrapped,
                placement,
                temperature_c: telemetry[point].1.temperature_c,
                output_hash,
            });
            retained += 1;
        }
        if span_rows.next().is_some()
            || (boundary.is_some() && !known_fault)
            || (!summary.faulted && !summary.budget_stop && seen.len() != total * meta.rounds)
            || (fatal && !summary.faulted && window != "w3a")
        {
            return Err(invalid(format!(
                "{window}/{run}: archive counts do not reconcile"
            )));
        }
        for (_, case) in cases {
            if !case.batches.is_empty() {
                self.cases.push(case);
            }
        }
        Ok(())
    }

    fn read_dma(&mut self, work: &Path) -> Result<()> {
        let mut rows = jsonl::<Value>(&data_path(work, Path::new("dma_sweep.jsonl"))?)?;
        let meta = rows
            .next()
            .transpose()?
            .ok_or_else(|| invalid("empty W1 DMA sweep"))?;
        self.poll_threshold = meta["poll_threshold"]
            .as_u64()
            .ok_or_else(|| invalid("DMA polling threshold"))?;
        let sizes: BTreeSet<u64> = serde_json::from_value(meta["sizes"].clone())?;
        let expected: usize = sizes
            .iter()
            .map(|&size| if size <= 65_536 { 6 } else { 4 })
            .sum();
        let mut seen = BTreeSet::new();
        for row in rows {
            let row = row?;
            if row["kind"] != "dma" {
                return Err(invalid("incomplete W1 DMA sweep"));
            }
            let case: DmaCase = serde_json::from_value(row)?;
            if !case.verified
                || !sizes.contains(&case.bytes)
                || !matches!(case.dir.as_str(), "h2d" | "d2h")
                || !matches!(case.method.as_str(), "std" | "pinned" | "fast")
                || !seen.insert((case.dir.clone(), case.bytes, case.method.clone()))
                || case.reps != case.ns.len()
                || case.reps < 2
                || case.ns.contains(&0)
                || case.effective_path.is_empty()
            {
                return Err(invalid("invalid W1 DMA observation"));
            }
            self.dma.push(case);
        }
        if seen.len() != expected {
            return Err(invalid("missing W1 DMA combinations"));
        }
        Ok(())
    }
}

pub(super) fn checked_bytes(
    stage: &Path,
    sums: &BTreeMap<PathBuf, String>,
    name: &Path,
) -> Result<Vec<u8>> {
    let bytes = fs::read(data_path(stage, name)?)?;
    if sums.get(name) != Some(&digest(&bytes)) {
        return Err(invalid(format!(
            "stage hash mismatch for {}",
            name.display()
        )));
    }
    Ok(bytes)
}

type DriverJoin = (Vec<Option<f64>>, Option<u16>, bool);

fn driver_calls(rec: &Record) -> Result<DriverJoin> {
    let calls = rec.warm_ns.len() + 1;
    let mut windows = vec![None; calls];
    let mut per_core = BTreeMap::<u8, Vec<(i64, i64)>>::new();
    for &(core, begin, end) in &rec.driver_ts {
        if core >= 10 || begin <= 0 || end < begin {
            return Err(invalid("invalid driver µs timestamp"));
        }
        per_core.entry(core).or_default().push((begin, end));
    }
    let cores = match rec.mode.as_str() {
        "single" => 1,
        "global4" => 5,
        "global8" => 10,
        _ => return Err(invalid("unsupported monitor mode")),
    };
    let observed_wrap = per_core.values().any(|v| v.len() == 128);
    if rec
        .driver_ts_truncated
        .is_some_and(|flag| flag != observed_wrap)
    {
        return Err(invalid("driver ring truncation flag mismatch"));
    }
    let count = calls.min(128);
    if rec.driver_ts_error.is_some()
        || per_core.len() != cores
        || per_core.values().any(|v| v.len() != count)
    {
        // An incomplete lane cannot be matched by position. Keep its profiler observations.
        return Ok((windows, None, observed_wrap));
    }
    for timestamps in per_core.values_mut() {
        timestamps.sort_unstable();
        if timestamps.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(invalid("overlapping driver calls on one lane"));
        }
    }
    let mask = per_core.keys().map(|core| 1u16 << core).sum();
    let mut previous = 0;
    for i in 0..count {
        let begin = per_core.values().map(|v| v[i].0).min().unwrap();
        let end = per_core.values().map(|v| v[i].1).max().unwrap();
        if begin < previous {
            return Err(invalid("ambiguous driver lane join"));
        }
        previous = end;
        windows[calls - count + i] = Some((end - begin) as f64);
    }
    Ok((windows, Some(mask), observed_wrap))
}

fn join_spans(rec: &Record, events: Vec<Event>, driver: Vec<Option<f64>>) -> Result<Vec<Sample>> {
    let mut groups: [Vec<Event>; 4] = Default::default();
    for event in events.into_iter().filter(|e| e.ph == "X") {
        if !event.dur.is_finite() || event.dur < 0.0 || !event.ts.is_finite() || event.ts < 0.0 {
            return Err(invalid("invalid profiler µs duration"));
        }
        let index = match (event.pid, event.name.as_str()) {
            (1, _) => 0,
            (2, "dma_h2d") => 1,
            (2, "dma_d2h") => 2,
            (2, "bar4_rmi") => 3,
            _ => continue,
        };
        groups[index].push(event);
    }
    let [mut npu, mut h2d, mut d2h, mut bar] = groups;
    let calls = driver.len();
    if [npu.len(), h2d.len(), d2h.len()] != [calls; 3] || bar.len() > calls {
        return Err(invalid(format!(
            "profiler call count ({} NPU, {} H2D, {} D2H, {} BAR4, expected {calls})",
            npu.len(),
            h2d.len(),
            d2h.len(),
            bar.len()
        )));
    }
    for spans in [&mut npu, &mut h2d, &mut d2h, &mut bar] {
        spans.sort_by(|a, b| a.ts.total_cmp(&b.ts));
    }
    let mut bar = bar.iter().peekable();
    std::iter::once(rec.cold_ns).chain(rec.warm_ns.iter().copied())
        .zip(npu.into_iter().zip(h2d).zip(d2h).zip(driver))
        .map(|(ns, (((npu, h2d), d2h), driver))| {
            let wall = ns as f64 * 0.001;
            let mut bar4 = 0.0;
            while let Some(event) = bar.peek().filter(|e| e.ts < npu.ts) {
                if event.ts < h2d.ts || event.ts + event.dur > npu.ts + 0.01 {
                    return Err(invalid("ambiguous BAR4 call join"));
                }
                bar4 += event.dur;
                bar.next();
            }
            if wall <= 0.0 || h2d.ts + h2d.dur > npu.ts + 0.01
                || npu.ts + npu.dur > d2h.ts + 0.01
                || d2h.ts + d2h.dur - h2d.ts > wall + 1.0
                || driver.is_some_and(|d| d > npu.dur + 2.0)
            {
                return Err(invalid(format!("clock units or stage boundaries disagree: wall {wall:.3}, NPU {:.3}, driver {driver:?}, stage span {:.3}", npu.dur, d2h.ts + d2h.dur - h2d.ts)));
            }
            Ok(Sample {
                wall, npu: npu.dur, driver, h2d: h2d.dur, d2h: d2h.dur, bar4,
                input_transfer: h2d.transfer(), output_transfer: d2h.transfer(),
            })
        })
        .collect::<Result<Vec<_>>>()
        .and_then(|samples| {
            if bar.next().is_some() { Err(invalid("unpaired BAR4 span")) } else { Ok(samples) }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_lanes_keep_first_retained_call_and_skew() {
        let mut raw = serde_json::json!({
            "round": 0, "order": 0, "id": "x", "suite": "x", "mode": "global4",
            "diagnostic": false, "stream_bytes": 0, "t_start_us": 0,
            "cold_ns": 20000, "warm_ns": vec![20000; 130], "out_len": 0,
            "distinct_outputs": 1, "out_ids": [], "out_hashes": [], "soak_ms": 0,
            "budget_cut": false, "driver_ts": [], "driver_ts_truncated": true, "status": "NO_EXPECTED"
        });
        let events: Vec<_> = (3..131)
            .flat_map(|i| {
                (0..5).map(move |core| (core, 1000 + 20 * i + core, 1008 + 20 * i + core))
            })
            .collect();
        raw["driver_ts"] = serde_json::json!(events);
        let record = serde_json::from_value(raw).unwrap();
        let (calls, mask, wrapped) = driver_calls(&record).unwrap();
        assert_eq!(mask, Some(31));
        assert!(wrapped);
        assert_eq!(&calls[..4], &[None, None, None, Some(12.0)]);
        assert_eq!(calls.iter().flatten().count(), 128);
    }
}
