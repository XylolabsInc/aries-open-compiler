// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;
use std::error::Error;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::paths;

use mxcc_container::MxqFile;
use mxcc_ext::mxqpack::{EntryKind, MxqPackReader};
use mxcc_ext::{hex_encode, sha256_bytes};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const REQUIRED_PACKS: usize = 12;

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
    configured_packs(
        std::env::var_os("MLA100_RULE5_PACKS").as_deref(),
        std::env::var_os("MLA100_RULE5_PACK_INVENTORY").as_deref(),
    )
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

pub fn subgraph_names<'a>(pack: &'a MxqPackReader<'_>) -> Result<Vec<&'a str>> {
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

pub fn read_subgraph(pack: &MxqPackReader<'_>, name: &str) -> Result<MxqFile> {
    let bytes = pack
        .read_entry(name)
        .map_err(|err| format!("{name}: {err}"))?;
    MxqFile::parse(&bytes).map_err(|err| format!("{name}: {err}").into())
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
            paths::canonical(Path::new("nda/pack"))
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
