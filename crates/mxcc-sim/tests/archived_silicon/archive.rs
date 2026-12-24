// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use crate::paths::canonical;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use mxcc_container::MxqFile;
use mxcc_target::CharMode;
use serde::Deserialize;

pub(super) type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Deserialize)]
struct Manifest {
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
pub(super) struct Entry {
    pub id: String,
    #[serde(default)]
    pub family: String,
    pub mode: CharMode,
    pub mxq: PathBuf,
    input: PathBuf,
    pub expected: Option<PathBuf>,
    warm_iters: usize,
    #[serde(default)]
    pub params: serde_json::Value,
}

#[derive(Deserialize)]
pub(super) struct Record {
    pub id: String,
    mode: CharMode,
    pub round: usize,
    status: String,
    #[serde(flatten)]
    pub calls: Calls,
}

#[derive(Deserialize)]
pub(super) struct Calls {
    pub order: usize,
    pub out_ids: Vec<usize>,
    pub out_hashes: Vec<String>,
    pub distinct_outputs: usize,
    warm_ns: Vec<u64>,
    dispatches_issued: Option<usize>,
    budget_cut: bool,
}

pub(super) struct Replay {
    pub run_suffix: &'static str,
    pub entry: Arc<Entry>,
    /// Canonical run directory holding `results.jsonl` and `outputs/`.
    pub run: PathBuf,
    pub dump: PathBuf,
    pub record: Record,
    pub context: String,
}

impl Replay {
    pub fn mxq(&self) -> Result<MxqFile> {
        parse_mxq(&self.entry.mxq).map_err(|err| self.error(err))
    }

    pub fn input(&self) -> Result<Vec<u8>> {
        read(&self.entry.input).map_err(|err| self.error(err))
    }

    pub fn dumps(&self) -> Result<Vec<Vec<i8>>> {
        self.record
            .calls
            .out_hashes
            .iter()
            .take(4)
            .enumerate()
            .map(|(id, expected)| {
                let path = self.dump.with_file_name(format!(
                    "r{}_{}.out{id}.bin",
                    self.record.round, self.entry.id
                ));
                let bytes = self.read_output(&path).map_err(|err| self.error(err))?;
                let signed: Vec<_> = bytes.into_iter().map(|b| b as i8).collect();
                if hash(&signed) != *expected {
                    return Err(
                        self.error(format!("{}: recorded output hash mismatch", path.display()))
                    );
                }
                Ok(signed)
            })
            .collect()
    }

    /// Read an output dump through [`under_root`] on the run directory: it must resolve to a
    /// regular file below the run directory, and neither the dump path nor its resolved target
    /// may pass through a directory listed in `MLA100_EXCLUDED_DIRS`.
    pub fn read_output(&self, path: &Path) -> Result<Vec<u8>> {
        let file = under_root(&self.run, path)?;
        fs::read(&file).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    pub fn error(&self, msg: impl std::fmt::Display) -> Box<dyn Error + Send + Sync> {
        format!("{}: {msg}", self.context).into()
    }
}

pub(super) fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(canonical(path)?).map_err(|e| format!("{}: {e}", path.display()).into())
}

pub(super) fn parse_mxq(path: &Path) -> Result<MxqFile> {
    MxqFile::parse(&read(path)?).map_err(|e| format!("{}: {e}", path.display()).into())
}

fn configured_root(get: impl Fn(&str) -> Option<OsString>) -> Result<Option<PathBuf>> {
    let root = get("MLA100_CORPUS_DIR");
    if root.as_ref().is_some_and(|v| v.is_empty()) {
        return Err("MLA100_CORPUS_DIR is empty".into());
    }
    for key in [
        "MLA100_W4C_CORPUS_DIR",
        "MLA100_ALL_DIFFS",
        "MLA100_RULE5_EXTRA_CORPUS_DIR",
    ] {
        if let Some(value) = get(key)
            && (root.is_none() || value.is_empty())
        {
            return Err(format!("{key} requires nonempty {key} and MLA100_CORPUS_DIR").into());
        }
    }
    Ok(root.map(PathBuf::from))
}

pub(super) fn corpus_root() -> Result<Option<PathBuf>> {
    let root = configured_root(|k| std::env::var_os(k))?;
    if root.is_none() {
        writeln!(
            std::io::stderr().lock(),
            "SKIP archived MLA100 replay: MLA100_CORPUS_DIR is unset"
        )?;
    }
    Ok(root)
}

pub(super) fn hash(data: &[i8]) -> String {
    let h = data.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b as u8)).wrapping_mul(0x100000001b3)
    });
    format!("{h:016x}")
}

#[derive(Clone, Copy)]
enum Selection {
    All,
    Prefix(usize),
    Indices(&'static [usize]),
}

#[derive(Clone, Copy)]
pub(super) struct Run {
    suffix: &'static str,
    entries: usize,
    rounds: usize,
    calls: usize,
    selection: Selection,
    fault: Option<&'static str>,
}

// The initial capture stopped at its first cold fault. These are the zero-based
// positions of the entries actually selected from its larger manifest.
const W3A_ENTRIES: &[usize] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 15, 24, 33, 42, 43, 51, 60, 69, 77, 85, 92, 99, 106, 113, 122, 131,
    140, 149, 157, 165, 173, 182, 191, 200, 209, 218, 227, 236, 245, 254, 263, 272, 281, 290, 299,
    308, 317, 326, 335, 344, 353, 362, 371, 380, 389, 398, 407, 416, 425, 434, 443, 452, 461, 470,
    479, 488, 497, 506, 515, 524, 533, 542, 551, 560, 569, 579, 588, 597, 606, 616, 625, 634, 643,
    979, 980, 981, 982, 983, 984, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 995, 996,
];

const fn run(suffix: &'static str, entries: usize, rounds: usize) -> Run {
    Run {
        suffix,
        entries,
        rounds,
        calls: entries * rounds * 31,
        selection: Selection::All,
        fault: None,
    }
}

const W3A: Run = Run {
    calls: 98_805,
    selection: Selection::Indices(W3A_ENTRIES),
    fault: Some("C2_fence_n1"),
    ..run("", 997, 1)
};
const W5B: Run = Run {
    calls: 39 * 31,
    selection: Selection::Prefix(40),
    fault: Some("w5b_0039_canary_15_r28_200040"),
    ..run("_c", 116, 1)
};

pub(super) const W3: &[&str] = &["w3a", "w3a2", "w3b2"];

pub(super) const RUNS: &[(&str, &[Run])] = &[
    (
        "w1",
        &[Run {
            calls: 120_152,
            ..run("", 79, 8)
        }],
    ),
    ("w3a", &[W3A]),
    (
        "w3a2",
        &[
            run("_ca", 4, 1),
            Run {
                calls: 370_866,
                ..run("_a", 879, 3)
            },
        ],
    ),
    (
        "w3b2",
        &[
            run("_ca", 4, 1),
            run("_cb", 3, 1),
            run("_a", 152, 3),
            run("_b", 149, 3),
        ],
    ),
    ("w4", &[run("_c", 9, 1), run("_a", 67, 3)]),
    ("w4b", &[run("_c", 3, 1), run("_a", 29, 3)]),
    ("w4c", &[run("_c", 2, 1), run("_a", 9, 3)]),
    ("w5", &[run("_c", 71, 1), run("_a", 2317, 2)]),
    ("w5b", &[W5B]),
    ("w5b2", &[run("_c", 114, 1), run("_a", 4521, 1)]),
    ("w5c", &[run("_c", 53, 1), run("_a", 2525, 1)]),
    ("w5d", &[run("_c", 134, 1), run("_a", 786, 1)]),
    (
        "w6w",
        &[
            run("_c1", 16, 1),
            run("_a1", 1024, 1),
            run("_c2", 6, 1),
            run("_a2", 384, 1),
        ],
    ),
    // Architecture probes (2026-12-21): arch-mac and arch-dma, then the arch-gap follow-ups.
    (
        "amac",
        &[
            run("_a", 44, 2),
            run("_b", 40, 2),
            run("_c", 11, 1),
            run("_d", 10, 1),
        ],
    ),
    (
        "adma",
        &[
            run("_a1", 68, 2),
            run("_a2", 16, 2),
            run("_c0", 10, 1),
            run("_c1", 7, 1),
            run("_c2", 4, 1),
        ],
    ),
    (
        "dma2",
        &[
            run("_a", 56, 2),
            run("_c0", 2, 1),
            run("_c1", 3, 1),
            run("_c2", 9, 1),
        ],
    ),
    (
        "mac2",
        &[run("_a", 96, 2), run("_c0", 6, 1), run("_c1", 18, 1)],
    ),
    (
        "o8k",
        &[run("_a", 16, 2), run("_c0", 1, 1), run("_c1", 3, 1)],
    ),
    (
        "mac2n",
        &[
            run("_a", 60, 2),
            run("_c0", 3, 1),
            run("_c1", 2, 1),
            run("_c2", 2, 1),
            run("_c3", 8, 1),
        ],
    ),
    // aries-offload ISA windows (2026-12-21): SFU F3 tables, VEC column max, two-plane E0 and E8.
    ("off-f3sm", &[run("_c", 3, 1), run("_a", 32, 1)]),
    ("off-cmax", &[run("_c", 9, 1)]),
    ("off-e0", &[run("_c", 8, 1), run("_a", 48, 1)]),
    ("off-e8", &[run("_c", 9, 1), run("_a", 56, 1)]),
    ("off-v10", &[run("_c", 3, 1), run("_a", 5, 1)]),
    ("off-v12", &[run("_c", 3, 1), run("_a", 3, 1)]),
    ("off-v38", &[run("_c", 2, 1), run("_a", 4, 1)]),
    // aries-gscale windows (2026-12-22): record fields that do nothing, the regs[0] bit 14 chunk
    // shift and the regs[9] tile shift.
    ("gs-fsb", &[run("_c", 3, 1), run("_a", 9, 1)]),
    (
        "gs-b14s",
        &[
            run("_c", 3, 1),
            run("_h1", 4, 1),
            run("_b14", 4, 1),
            run("_m9", 3, 1),
        ],
    ),
    ("gs-acc", &[run("_c", 5, 1), run("_a", 7, 1)]),
    ("gs-b14x", &[run("_c", 2, 1), run("_a", 7, 1)]),
    ("gs-b14p", &[run("_c", 2, 1), run("_a", 3, 1)]),
    ("gs-pp", &[run("_c", 3, 1), run("_a", 6, 1)]),
    ("gs-pp2", &[run("_c", 2, 1), run("_a", 3, 1)]),
    ("gs-a8s", &[run("_c", 2, 1), run("_a", 4, 1)]),
    ("gs-dw", &[run("_c", 3, 1), run("_a", 7, 1)]),
    ("gs-dwh", &[run("_c", 2, 1), run("_a", 7, 1)]),
    ("gs-gbp", &[run("_c", 2, 1), run("_a", 5, 1)]),
    (
        "gs-gbt",
        &[
            run("_c", 6, 1),
            Run {
                calls: 28 * 301,
                ..run("_a", 4, 7)
            },
        ],
    ),
    // Our own start-up words (2026-12-22). start3 is the form that also starts VEC and SFU, in
    // programs that keep the older completion, loader and controller: one Single, one Global8,
    // 1,001 calls each. start8 is the plain form with its own completion, loader and controller
    // next to the older one, in all three core modes, 201 calls each. start9 is start3's form with
    // that completion, loader and controller, once per core mode, 201 calls each.
    (
        "start3",
        &[Run {
            calls: 2 * 1001,
            ..run("_a", 2, 1)
        }],
    ),
    (
        "start8",
        &[Run {
            calls: 9 * 201,
            ..run("_a", 9, 1)
        }],
    ),
    (
        "start9",
        &[Run {
            calls: 3 * 201,
            ..run("_a", 3, 1)
        }],
    ),
    // The start-up for VEC and SFU as the compiler has written it since 2026-12-23: its first load
    // no longer waits for the load unit's own credit. Once per core mode, 501 calls in Single and
    // 3,001 in each cluster mode.
    (
        "ship1",
        &[Run {
            calls: 501 + 2 * 3001,
            ..run("_a", 3, 1)
        }],
    ),
    // Programs with the compiler's own register plan (2026-12-24): six carriers converted to it and
    // 26 GEMMs compiled with it, in all three core modes, one cold and one warm call each.
    (
        "plan1",
        &[
            Run {
                calls: 6 * 2,
                ..run("_r", 6, 1)
            },
            Run {
                calls: 26 * 2,
                ..run("_c", 26, 1)
            },
        ],
    ),
    // Replayed GEMMs in the core modes, widths, rows and K that models use (2026-12-22), one
    // window per hold.
    (
        "grid2",
        &[
            run("_c", 1, 1),
            run("_served", 20, 1),
            run("_decode", 39, 1),
            run("_batched", 22, 1),
        ],
    ),
    ("grid2-long", &[run("_c", 1, 1), run("_long", 11, 1)]),
    // The census also includes the completed prefixes of the two W3c runs.
    (
        "w3c",
        &[Run {
            calls: 25 * 31,
            selection: Selection::Prefix(26),
            fault: Some("C6_w3c_u0_u5_b64_q1_00_n1"),
            ..run("_c", 218, 1)
        }],
    ),
    (
        "w3c3",
        &[Run {
            calls: 42 * 31,
            selection: Selection::Prefix(43),
            fault: Some("C6_w3c_mac_u1_b64_q1_immediate_n1"),
            ..run("_c", 180, 1)
        }],
    ),
];

fn runs(window: &str) -> Result<&'static [Run]> {
    RUNS.iter()
        .find(|(name, _)| *name == window)
        .map(|(_, runs)| *runs)
        .ok_or_else(|| format!("no archived replay specification for {window}").into())
}

pub(super) fn collect(root: &Path, windows: &[&str]) -> Result<Vec<Replay>> {
    let mut jobs = Vec::new();
    for &window in windows {
        let name = format!("mla100-corpus-{window}");
        let directory = root.join(&name);
        let extra = match window {
            "w4c" => std::env::var_os("MLA100_W4C_CORPUS_DIR"),
            "w3c" | "w3c3" => std::env::var_os("MLA100_RULE5_EXTRA_CORPUS_DIR"),
            _ => None,
        };
        let directory = if !directory.is_dir()
            && let Some(root) = extra
        {
            PathBuf::from(root).join(&name)
        } else {
            directory
        };
        if !directory.is_dir() {
            return Err(format!("missing required archive window {}", directory.display()).into());
        }
        let stage = canonical(&directory.join(format!("stage-{window}")))?;
        let work = directory.join(format!("{name}-work"));
        for &spec in runs(window)? {
            let dir = canonical(&work.join(format!("run{}", spec.suffix)))?;
            let manifest = if spec.suffix.is_empty() {
                stage.join("char_manifest.json")
            } else {
                stage.join(format!("manifest{}.json", spec.suffix))
            };
            let data: Manifest = serde_json::from_slice(&read(&under_root(&stage, &manifest)?)?)
                .map_err(|err| format!("{}: {err}", manifest.display()))?;
            let entries = manifest_entries(&stage, data, spec)
                .map_err(|err| format!("{}: {err}", manifest.display()))?;
            let results = dir.join("results.jsonl");
            let file = File::open(under_root(&dir, &results)?)
                .map_err(|err| format!("{}: {err}", results.display()))?;
            jobs.extend(read_records(
                BufReader::new(file),
                &results,
                entries,
                spec,
                window,
            )?);
        }
    }
    Ok(jobs)
}

/// Resolve `path` and require a regular file below the canonical `root` (a stage or run
/// directory). Neither `path` as given nor its resolved target may pass through a directory
/// below `root` listed in `MLA100_EXCLUDED_DIRS`, so a listed directory is refused even when
/// it is a symlink into an unlisted one.
fn under_root(root: &Path, path: &Path) -> Result<PathBuf> {
    let list = std::env::var(mxcc_sim::io::EXCLUDED_DIRS_ENV).unwrap_or_default();
    under_root_excluding(root, path, &list)
}

/// [`under_root`] with the excluded directory names given as a comma-separated `list`.
fn under_root_excluding(root: &Path, path: &Path, list: &str) -> Result<PathBuf> {
    let resolved = canonical(path)?;
    if !resolved.starts_with(root)
        || !resolved.is_file()
        || mxcc_sim::io::path_has_listed_dir(root, path, list)
        || mxcc_sim::io::path_has_listed_dir(root, &resolved, list)
    {
        return Err(format!("{} is not a file within {}", path.display(), root.display()).into());
    }
    Ok(resolved)
}

fn manifest_entries(
    stage: &Path,
    data: Manifest,
    spec: Run,
) -> Result<BTreeMap<String, Arc<Entry>>> {
    if data.entries.len() != spec.entries {
        return Err(format!(
            "expected {} manifest entries, found {}",
            spec.entries,
            data.entries.len()
        )
        .into());
    }
    let mut ids = BTreeSet::new();
    let mut entries = BTreeMap::new();
    for (i, mut entry) in data.entries.into_iter().enumerate() {
        if entry.id.is_empty()
            || !entry
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return Err(format!("invalid manifest ID {:?}", entry.id).into());
        }
        if !ids.insert(entry.id.clone()) {
            return Err(format!("duplicate manifest ID {}", entry.id).into());
        }
        let included = match spec.selection {
            Selection::All => true,
            Selection::Prefix(n) => i < n,
            Selection::Indices(indices) => indices.binary_search(&i).is_ok(),
        };
        if included {
            // W5d pipelines also have a recorded prediction for comparison.
            let prediction = entry.expected.as_mut().filter(|_| entry.family == "W5d");
            for path in [&mut entry.mxq, &mut entry.input]
                .into_iter()
                .chain(prediction)
            {
                if path.as_os_str().is_empty()
                    || !path.components().all(|c| matches!(c, Component::Normal(_)))
                    || mxcc_sim::io::is_excluded_path(stage, path)
                {
                    return Err(format!(
                        "{} has invalid relative path {}",
                        entry.id,
                        path.display()
                    )
                    .into());
                }
                // A stopped capture can omit the faulting program's files.
                if Some(entry.id.as_str()) != spec.fault {
                    *path = under_root(stage, &stage.join(&path))?;
                }
            }
            entries.insert(entry.id.clone(), Arc::new(entry));
        }
    }
    Ok(entries)
}

fn read_records(
    reader: impl BufRead,
    results: &Path,
    entries: BTreeMap<String, Arc<Entry>>,
    spec: Run,
    window: &str,
) -> Result<Vec<Replay>> {
    let mut pending = BTreeSet::new();
    for id in entries.keys() {
        pending.extend((0..spec.rounds).map(|round| (round, id.as_str())));
    }
    let mut sorted = entries.keys();
    let mut jobs = Vec::new();
    let mut faults = 0;
    let mut dispatches = 0;
    for (order, line) in reader.lines().enumerate() {
        let location = format!("{}:{}", results.display(), order + 1);
        let record: Record =
            serde_json::from_str(&line.map_err(|err| format!("{location}: {err}"))?)
                .map_err(|err| format!("{location}: invalid record: {err}"))?;
        let context = format!("{location} record {} round {}", record.id, record.round);
        let Some(entry) = entries.get(&record.id) else {
            return Err(
                format!("{context}: record is outside the expected manifest selection").into(),
            );
        };
        if !pending.remove(&(record.round, entry.id.as_str())) {
            return Err(format!("{context}: duplicate record or unexpected round").into());
        }
        if record.calls.order != order || entry.mode != record.mode {
            return Err(format!("{context}: unexpected capture order or mode").into());
        }
        if window == "w5c"
            && (sorted.next() != Some(&record.id)
                || !record.id.starts_with("w5c_")
                || record.id.contains("_10_r23_"))
        {
            return Err(format!(
                "{context}: expected capture order from the filtered W5c manifest"
            )
            .into());
        }
        if matches!(window, "w5b" | "w5b2") && !record.id.starts_with(&format!("w5b_{order:04}_")) {
            return Err(format!("{context}: expected ascending W5b capture order").into());
        }

        let calls = &record.calls;
        let known_fault = Some(entry.id.as_str()) == spec.fault && record.round == 0;
        let issued = if known_fault {
            0
        } else {
            1 + calls.warm_ns.len()
        };
        if calls.budget_cut || (window != "w1" && calls.dispatches_issued != Some(issued)) {
            return Err(format!("{context}: incomplete dispatch record").into());
        }
        dispatches += issued;
        if record.status.starts_with("FAULT") || known_fault {
            if !known_fault
                || record.status != "FAULT_COLD"
                || !calls.out_ids.is_empty()
                || !calls.out_hashes.is_empty()
                || !calls.warm_ns.is_empty()
                || calls.distinct_outputs != 0
                || !pending.is_empty()
            {
                return Err(format!(
                    "{context}: unexpected fault status or payload ({})",
                    record.status
                )
                .into());
            }
            faults += 1;
            continue;
        }

        if window == "w5d" {
            let role = if spec.suffix == "_c" {
                "canary"
            } else {
                ["seed", "pipeline", "read_e0"][order % 3]
            };
            if !entry.id.starts_with(&format!("w5d_{order:04}_{role}_"))
                || entry.params["role"] != role
                || entry.family != "W5d"
                || entry.warm_iters != 30
                || (role == "pipeline") != entry.expected.is_some()
                || (role == "pipeline" && record.status != "EXACT")
            {
                return Err(format!(
                    "{context}: expected W5d {role} in capture order with exact pipelines"
                )
                .into());
            }
        }
        let status_ok = if entry.expected.is_some() {
            matches!(record.status.as_str(), "EXACT" | "DIAG_DIFF")
        } else {
            record.status == "NO_EXPECTED"
        };
        if !status_ok {
            return Err(format!("{context}: invalid status {}", record.status).into());
        }
        let expected_calls = calls.warm_ns.len() + 1;
        let proof_calls = if entry.family == "P0" {
            expected_calls.min(4097)
        } else {
            expected_calls
        };
        let mut seen = 0;
        let valid_ids = calls.out_ids.iter().all(|&id| {
            if id == seen {
                seen += 1;
            }
            id < seen && id < calls.distinct_outputs
        });
        if calls.out_ids.len() != proof_calls
            || !valid_ids
            || seen != calls.distinct_outputs
            || seen != calls.out_hashes.len()
            || calls
                .out_hashes
                .iter()
                .any(|h| h.len() != 16 || !h.bytes().all(|b| b.is_ascii_hexdigit()))
            || (entry.family != "P0" && calls.warm_ns.len() != entry.warm_iters)
            || (entry.family == "P0" && calls.warm_ns.is_empty())
        {
            return Err(format!("{context}: incomplete or malformed call records").into());
        }
        let dump =
            results.with_file_name(format!("outputs/r{}_{}.out0.bin", record.round, record.id));
        jobs.push(Replay {
            run_suffix: spec.suffix,
            run: results.parent().unwrap_or(Path::new("")).to_path_buf(),
            entry: Arc::clone(entry),
            dump,
            record,
            context,
        });
    }
    if let Some((round, id)) = pending.first() {
        return Err(format!(
            "{}: missing {} records, first is {id} round {round}",
            results.display(),
            pending.len()
        )
        .into());
    }
    if faults != usize::from(spec.fault.is_some()) {
        return Err(format!("{}: missing expected cold fault", results.display()).into());
    }
    if dispatches != spec.calls {
        return Err(format!(
            "{}: expected {} dispatches, found {dispatches}",
            results.display(),
            spec.calls
        )
        .into());
    }
    println!(
        "{} records={} whitelisted_faults={faults}",
        results.display(),
        jobs.len() + faults
    );
    Ok(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_or_empty_archive_configuration_is_an_error() {
        assert!(configured_root(|_| None).unwrap().is_none());
        for key in [
            "MLA100_CORPUS_DIR",
            "MLA100_W4C_CORPUS_DIR",
            "MLA100_ALL_DIFFS",
            "MLA100_RULE5_EXTRA_CORPUS_DIR",
        ] {
            assert!(configured_root(|k| (k == key).then(OsString::new)).is_err());
            if key != "MLA100_CORPUS_DIR" {
                assert!(configured_root(|k| (k == key).then(|| OsString::from("value"))).is_err());
                assert!(
                    configured_root(|k| match k {
                        "MLA100_CORPUS_DIR" => Some(OsString::from("root")),
                        k if k == key => Some(OsString::new()),
                        _ => None,
                    })
                    .is_err()
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn manifest_cannot_escape_the_stage_via_symlink() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("archive-check-{}", std::process::id()));
        let stage = dir.join("stage");
        fs::create_dir_all(&stage)?;
        fs::write(dir.join("outside.mxq"), [])?;
        fs::write(stage.join("in.bin"), [])?;
        std::os::unix::fs::symlink("../outside.mxq", stage.join("p.mxq"))?;
        let data = serde_json::from_str(
            r#"{"entries":[{"id":"probe","mode":"single","mxq":"p.mxq","input":"in.bin","warm_iters":0}]}"#,
        )?;
        let err = manifest_entries(&canonical(&stage)?, data, run("", 1, 1))
            .err()
            .unwrap();
        assert!(err.to_string().contains("not a file within"), "{err}");
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn results_and_outputs_cannot_escape_the_run_dir_via_symlink() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("archive-run-{}", std::process::id()));
        let run = dir.join("run_a");
        let outside = dir.join("outside");
        fs::create_dir_all(run.join("real"))?;
        fs::create_dir_all(&outside)?;
        fs::write(run.join("real/r0_probe.out0.bin"), [1])?;
        fs::write(outside.join("r0_probe.out0.bin"), [2])?;
        fs::write(outside.join("results.jsonl"), [])?;
        std::os::unix::fs::symlink("../outside", run.join("outputs"))?;
        std::os::unix::fs::symlink("../outside/results.jsonl", run.join("results.jsonl"))?;
        let run = canonical(&run)?;
        assert!(under_root(&run, &run.join("real/r0_probe.out0.bin")).is_ok());
        for escaped in ["outputs/r0_probe.out0.bin", "results.jsonl"] {
            let err = under_root(&run, &run.join(escaped)).err().unwrap();
            assert!(err.to_string().contains("not a file within"), "{err}");
        }
        assert!(under_root(&run, &run.join("real")).is_err());

        // A listed `outputs` that is a symlink into an unlisted directory of the same run
        // directory is refused; unlisted, the same file is read.
        let run_b = dir.join("run_b");
        fs::create_dir_all(run_b.join("data"))?;
        fs::write(run_b.join("data/r0_probe.out0.bin"), [3])?;
        std::os::unix::fs::symlink("data", run_b.join("outputs"))?;
        let run_b = canonical(&run_b)?;
        let dump = run_b.join("outputs/r0_probe.out0.bin");
        assert!(under_root_excluding(&run_b, &dump, "").is_ok());
        assert!(under_root_excluding(&run_b, &dump, "private").is_ok());
        let err = under_root_excluding(&run_b, &dump, "outputs")
            .err()
            .unwrap();
        assert!(err.to_string().contains("not a file within"), "{err}");
        assert!(under_root_excluding(&run_b, &dump, "data").is_err());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn fixture(status: &str) -> String {
        serde_json::json!({
            "id": "probe",
            "mode": "single",
            "status": status,
            "round": 0,
            "order": 0,
            "out_ids": [0],
            "out_hashes": ["cbf29ce484222325"],
            "distinct_outputs": 1,
            "warm_ns": [],
            "budget_cut": false, "dispatches_issued": 1,
        })
        .to_string()
    }

    fn parse(bytes: &[u8], rounds: usize) -> Result<Vec<Replay>> {
        let spec = Run {
            calls: rounds,
            ..run("", 1, rounds)
        };
        let manifest: Manifest = serde_json::from_str(
            r#"{"entries":[{"id":"probe","mode":"single","mxq":"p.mxq","input":"in.bin","warm_iters":0}]}"#,
        )?;
        let entries = manifest
            .entries
            .into_iter()
            .map(|e| (e.id.clone(), Arc::new(e)))
            .collect();
        read_records(bytes, Path::new("results.jsonl"), entries, spec, "fixture")
    }

    #[test]
    fn missing_window_fails_with_location() {
        match collect(Path::new("results.jsonl"), &["w3a"]) {
            Err(err) => assert!(err.to_string().contains("missing required archive window")),
            Ok(_) => panic!("accepted missing window"),
        }
    }

    #[test]
    fn incomplete_rounds_and_truncated_records_are_errors() {
        assert!(parse(fixture("NO_EXPECTED").as_bytes(), 1).is_ok());
        let missing = parse(fixture("NO_EXPECTED").as_bytes(), 2)
            .err()
            .unwrap()
            .to_string();
        assert!(
            missing.contains("results.jsonl") && missing.contains("probe round 1"),
            "{missing}"
        );
        let truncated = parse(b"{", 1).err().unwrap().to_string();
        assert!(
            truncated.contains("results.jsonl:1: invalid record"),
            "{truncated}"
        );
    }

    #[test]
    fn missing_manifest_entries_and_truncated_call_lists_fail() {
        let short = Manifest { entries: vec![] };
        assert!(manifest_entries(Path::new("stage"), short, run("", 1, 1)).is_err());
        let mut data: serde_json::Value = serde_json::from_str(&fixture("NO_EXPECTED")).unwrap();
        data["out_ids"] = serde_json::json!([]);
        assert!(parse(data.to_string().as_bytes(), 1).is_err());
        data["out_ids"] = serde_json::json!([0]);
        data["dispatches_issued"] = serde_json::json!(2);
        assert!(parse(data.to_string().as_bytes(), 1).is_err());
    }

    #[test]
    fn unexpected_fault_is_rejected() {
        let error = parse(fixture("FAULT_COLD").as_bytes(), 1)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("results.jsonl:1 record probe round 0")
                && error.contains("unexpected fault"),
            "{error}"
        );
    }
}
