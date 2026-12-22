// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Regenerate rule 5 precedent from the clean probe archive and clean packs.
//! Unpack stage.tar alongside the archived *-work/run*/results.jsonl.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use mxcc_container::MxqFile;
use mxcc_ext::mxqpack::MxqPackReader;
use mxcc_sim::vm::rule5::Census;
#[path = "../tests/support/paths.rs"]
mod paths;
// The census consumes the reconciled programs, without replaying their outputs.
#[allow(dead_code)]
#[path = "../tests/archived_silicon/archive.rs"]
mod archive;

#[path = "../tests/support/rule5_packs.rs"]
mod rule5_packs;
use rule5_packs::{Result, pack_paths, ran_subgraphs, read_subgraph};

const DATA_HEADER: &str =
    "# Generated from MLA100 probe captures, 13 model packs and 12 rule 5b probe packs.
# See docs/simulator.md for the rule 5 census command.
# Replays are [core mode, weight bits, input bits, output bits, [opcode, M, K, r52, r53, r56, r60, r61]].";

fn clean_programs(root: &Path) -> Result<BTreeSet<PathBuf>> {
    let mut programs = BTreeSet::new();
    for &(window, _) in archive::RUNS {
        let mut clean = BTreeSet::new();
        for job in archive::collect(root, &[window])? {
            if job.entry.mxq.extension().is_none_or(|ext| ext != "mxq") {
                return Err(job.error("expected an MXQ program"));
            }
            clean.insert(job.entry.mxq.clone());
        }
        println!("{window} clean programs={}", clean.len());
        programs.extend(clean);
    }
    Ok(programs)
}

fn write_clean(clean: &Census, output: &Path) -> Result<()> {
    if output.try_exists()? {
        clean.check_existing(&fs::read_to_string(output)?)?;
    }
    let mut data = Vec::new();
    writeln!(data, "{DATA_HEADER}\n")?;
    clean.write_clean_data(&mut data)?;
    // Keep the old file intact if serialization or the write fails.
    let temporary = output.with_added_extension(format!("{}.new", std::process::id()));
    let mut file = File::create_new(&temporary)?;
    let result = file
        .write_all(&data)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&temporary, output));
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    Ok(result?)
}

fn program_files(dir: &Path, files: &mut BTreeSet<PathBuf>) -> io::Result<()> {
    for item in fs::read_dir(dir)? {
        let item = item?;
        let kind = item.file_type()?;
        if kind.is_dir() && !mxcc_sim::io::is_excluded_dir(&item.file_name()) {
            program_files(&item.path(), files)?;
        } else if kind.is_file() && item.path().extension().is_some_and(|ext| ext == "mxq") {
            files.insert(item.path());
        }
    }
    Ok(())
}

fn inspect(census: &mut Census, path: &Path) -> Result<()> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mxq = MxqFile::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    census
        .inspect(&mxq)
        .map_err(|e| format!("{}: {e}", path.display()).into())
}

fn inspect_pack(census: &mut Census, path: &Path) -> Result<usize> {
    let pack = MxqPackReader::from_file(File::open(path)?)?;
    let names = ran_subgraphs(path, &pack)?;
    for &(name, ran) in &names {
        let mxq = read_subgraph(&pack, name, ran)?;
        census
            .inspect(&mxq)
            .map_err(|err| format!("{name}: {err}"))?;
    }
    Ok(names.len())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut output = None;
    let mut candidate_dir = None;
    while let Some(arg) = args.next() {
        if arg == "--write-clean" && output.is_none() {
            output = Some(PathBuf::from(
                args.next().ok_or("--write-clean requires a path")?,
            ));
        } else if !arg.to_string_lossy().starts_with('-') && candidate_dir.is_none() {
            candidate_dir = Some(PathBuf::from(arg));
        } else {
            return Err("usage: rule5_census [--write-clean DATA_FILE] [PROGRAM_DIRECTORY]".into());
        }
    }
    let pack_paths = pack_paths()?;
    if output.is_some() && pack_paths.is_none() {
        return Err(
            "--write-clean requires MLA100_RULE5_PACKS and MLA100_RULE5_PACK_INVENTORY".into(),
        );
    }
    let root = archive::corpus_root()?.ok_or("set MLA100_CORPUS_DIR")?;
    let programs = clean_programs(&root)?;
    let mut clean = Census::default();
    for path in &programs {
        inspect(&mut clean, path)?;
    }
    println!("Clean programs={}. {}", programs.len(), clean.summary());

    for path in pack_paths.into_iter().flatten() {
        let count =
            inspect_pack(&mut clean, &path).map_err(|err| format!("{}: {err}", path.display()))?;
        println!("{}: subgraphs={count}", path.display());
    }
    println!("Clean programs and packs. {}", clean.summary());

    if let Some(output) = output {
        write_clean(&clean, &output)?;
    }
    if let Some(dir) = candidate_dir {
        let mut paths = BTreeSet::new();
        program_files(&dir, &mut paths)?;
        let mut total = 0;
        for path in &paths {
            let mut candidate = Census::default();
            inspect(&mut candidate, path)?;
            let mut report = Vec::new();
            let count = candidate.write_unseen(&clean, &mut report)?;
            if count != 0 {
                print!("{}\n{}", path.display(), String::from_utf8(report)?);
            }
            total += count;
        }
        println!("R5c programs={} UNSEEN={total}", paths.len());
    }
    Ok(())
}
