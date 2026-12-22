// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;
use std::error::Error;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::paths;

use mxcc_container::{BlobKind, MxqFile, TailSection};
use mxcc_ext::mxqpack::{EntryKind, MxqPackReader};
use mxcc_ext::{hex_encode, sha256_bytes};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const REQUIRED_PACKS: usize = 25;

/// The variants of a subgraph that ran on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ran {
    All,
    OneRow,
    Batched,
}

/// Probe packs that ran only in part, by fingerprint: four Qwen3.8-27B layers in W2, W4 and W6,
/// and six SmolVLA projections.
const PARTIAL_PACKS: [(&str, &[(&str, Ran)]); 2] = [
    (
        "05e1b4d9e9e77378dbb2c582fc42aeff7724025c0631d0de3221fe552ab2617a",
        &[
            ("layer_00_gdn_in_proj.mxq", Ran::OneRow),
            ("layer_01_gdn_in_proj.mxq", Ran::OneRow),
            ("layer_02_gdn_in_proj.mxq", Ran::OneRow),
            ("layer_03_qkv_proj.mxq", Ran::OneRow),
            ("layer_00_down_proj.mxq", Ran::OneRow),
            ("layer_01_down_proj.mxq", Ran::OneRow),
            ("layer_02_down_proj.mxq", Ran::OneRow),
        ],
    ),
    (
        "0921ed7540864131f1501a9b696939537dfc4535726bb29011f8dc9a3930f060",
        &[
            ("action_in.mxq", Ran::All),
            ("expert_01_k.mxq", Ran::All),
            ("action_out.mxq", Ran::Batched),
            ("vision_connector.mxq", Ran::Batched),
            ("prefix_00_down.mxq", Ran::Batched),
            ("vision_00_down.mxq", Ran::Batched),
        ],
    ),
];

pub fn parse_pack_paths(value: &OsStr) -> Result<Vec<PathBuf>> {
    let paths: Vec<_> = std::env::split_paths(value).collect();
    if paths.len() != REQUIRED_PACKS
        || paths.iter().any(|path| path.as_os_str().is_empty())
        || paths.iter().collect::<BTreeSet<_>>().len() != REQUIRED_PACKS
    {
        return Err(format!(
            "MLA100_RULE5_PACKS requires {REQUIRED_PACKS} distinct nonempty paths"
        )
        .into());
    }
    Ok(paths)
}

pub fn pack_paths() -> Result<Option<Vec<PathBuf>>> {
    let paths = configured_packs(
        std::env::var_os("MLA100_RULE5_PACKS").as_deref(),
        std::env::var_os("MLA100_RULE5_PACK_INVENTORY").as_deref(),
    )?;
    if let Some(paths) = &paths {
        // A rebuilt copy of a partial pack would otherwise count as one that ran in full.
        let found: BTreeSet<_> = paths
            .iter()
            .map(|p| fingerprint(p))
            .collect::<Result<_>>()?;
        if let Some((id, _)) = PARTIAL_PACKS.iter().find(|(id, _)| !found.contains(*id)) {
            return Err(format!("the pack list lacks the partial pack {id}").into());
        }
    }
    Ok(paths)
}

fn configured_packs(
    value: Option<&OsStr>,
    inventory: Option<&OsStr>,
) -> Result<Option<Vec<PathBuf>>> {
    let Some(value) = value else {
        if inventory.is_some() {
            return Err("MLA100_RULE5_PACK_INVENTORY requires MLA100_RULE5_PACKS".into());
        }
        return Ok(None);
    };
    let paths = parse_pack_paths(value)?;
    let inventory = inventory
        .filter(|p| !p.is_empty())
        .ok_or("set MLA100_RULE5_PACK_INVENTORY to the reviewed pack inventory")?;
    let inventory = paths::canonical(Path::new(inventory))?;
    let data =
        fs::read_to_string(&inventory).map_err(|err| format!("{}: {err}", inventory.display()))?;
    let mut remaining = BTreeSet::new();
    for line in data.lines().map(str::trim).filter(|line| !line.is_empty()) {
        if line.len() != 64 || !line.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("{}: invalid pack fingerprint", inventory.display()).into());
        }
        if !remaining.insert(line.to_ascii_lowercase()) {
            return Err(format!("{}: duplicate pack fingerprint", inventory.display()).into());
        }
    }
    if remaining.len() != REQUIRED_PACKS {
        return Err(format!(
            "{}: expected {REQUIRED_PACKS} fingerprints",
            inventory.display()
        )
        .into());
    }
    let mut canonical = BTreeSet::new();
    for path in paths {
        let path = paths::canonical(&path)?;
        let fingerprint = fingerprint(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        if !remaining.remove(&fingerprint) || !canonical.insert(path.clone()) {
            return Err(format!(
                "{}: unexpected or repeated pack fingerprint",
                path.display()
            )
            .into());
        }
    }
    Ok(Some(canonical.into_iter().collect()))
}

fn fingerprint(path: &Path) -> Result<String> {
    let mut bytes = Vec::new();
    File::open(path)?.take(1 << 20).read_to_end(&mut bytes)?;
    Ok(hex_encode(&sha256_bytes(&bytes)))
}

/// The subgraphs of a pack that ran on the card, and which of their variants did.
pub fn ran_subgraphs<'a>(path: &Path, pack: &'a MxqPackReader<'_>) -> Result<Vec<(&'a str, Ran)>> {
    let names = subgraph_names(pack)?;
    let fingerprint = fingerprint(path)?;
    let Some((_, legs)) = PARTIAL_PACKS.iter().find(|(id, _)| *id == fingerprint) else {
        return Ok(names.into_iter().map(|name| (name, Ran::All)).collect());
    };
    let ran: Vec<_> = names
        .iter()
        .filter_map(|&name| {
            let (_, ran) = legs.iter().find(|(leg, _)| *leg == name)?;
            Some((name, *ran))
        })
        .collect();
    if ran.len() != legs.len() {
        return Err(format!("expected the subgraphs {legs:?} in {names:?}").into());
    }
    Ok(ran)
}

fn subgraph_names<'a>(pack: &'a MxqPackReader<'_>) -> Result<Vec<&'a str>> {
    let names: Vec<_> = pack
        .manifest
        .entries
        .iter()
        .filter(|entry| entry.kind == EntryKind::MxqSubgraph)
        .map(|entry| entry.name.as_str())
        .collect();
    if names.is_empty() {
        return Err("pack has no MxqSubgraph entries".into());
    }
    Ok(names)
}

/// Read a subgraph with only the variants that ran.
pub fn read_subgraph(pack: &MxqPackReader<'_>, name: &str, ran: Ran) -> Result<MxqFile> {
    let bytes = pack
        .read_entry(name)
        .map_err(|err| format!("{name}: {err}"))?;
    let mut mxq = MxqFile::parse(&bytes).map_err(|err| format!("{name}: {err}"))?;
    if ran == Ran::All {
        return Ok(mxq);
    }
    for bundle in &mut mxq.bundles {
        let TailSection::V8InbIvg { inb, ivg } = &mut bundle.tail else {
            return Err(format!("{name}: no variants to choose from").into());
        };
        let streams = [BlobKind::Bootstrap, BlobKind::Instructions];
        if bundle.blobs.iter().any(|blob| streams.contains(&blob.kind)) {
            return Err(format!("{name}: streams outside the variant table").into());
        }
        let mut kept = BTreeSet::new();
        for dispatch in ivg {
            // One row has no condition, or the condition rows = 1.
            dispatch.variants.retain(|variant| {
                let one_row = variant.conds.iter().all(|cond| cond.value == 1);
                one_row == (ran == Ran::OneRow)
            });
            kept.extend(dispatch.variants.iter().map(|variant| variant.variant_idx));
        }
        inb.retain(|entry| kept.contains(&entry.variant_id));
        if kept.is_empty() {
            return Err(format!("{name}: no {ran:?} variant").into());
        }
    }
    Ok(mxq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_configuration_requires_a_complete_matching_inventory() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("pack-check-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let list: Vec<_> = (0..REQUIRED_PACKS)
            .map(|i| dir.join(format!("p{i}")))
            .collect();
        let mut fingerprints = Vec::new();
        for (i, path) in list.iter().enumerate() {
            fs::write(path, i.to_string())?;
            fingerprints.push(fingerprint(path)?);
        }
        let inventory = dir.join("inventory");
        let paths = std::env::join_paths(&list)?;
        let inv = Some(inventory.as_os_str());
        let configured = || configured_packs(Some(&paths), inv);
        assert!(configured_packs(None, None)?.is_none());
        assert!(configured_packs(None, inv).is_err());
        assert!(configured_packs(Some(&paths), None).is_err());
        assert!(configured_packs(Some(OsStr::new("")), inv).is_err());
        assert!(configured_packs(Some(&paths), Some(OsStr::new(""))).is_err());
        assert!(configured().is_err());
        for bad in [
            "not a fingerprint".to_owned(),
            fingerprints[1..].join("\n"),
            fingerprints[0].repeat(2),
        ] {
            fs::write(&inventory, bad)?;
            assert!(configured().is_err());
        }
        fs::write(&inventory, fingerprints.join("\n"))?;
        assert_eq!(configured()?.unwrap().len(), REQUIRED_PACKS);
        fs::write(&list[1], "changed")?;
        assert!(configured().is_err());
        assert!(
            paths::canonical(Path::new(""))
                .unwrap_err()
                .to_string()
                .contains("invalid corpus path")
        );
        #[cfg(unix)]
        {
            fs::remove_file(&list[1])?;
            std::os::unix::fs::symlink(&list[0], &list[1])?;
            assert!(configured().is_err());
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
