// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::corpus::{Corpus, digest};
use super::{Result, invalid};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Fold {
    Train,
    Validation,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Split {
    version: u32,
    seed: u64,
    pub manifests: BTreeMap<String, String>,
    pub shapes: BTreeMap<String, Fold>,
    external: BTreeMap<String, String>,
    protocol: String,
    pub digest: String,
}

impl Split {
    pub fn new(corpus: &Corpus, seed: u64) -> Result<Self> {
        let shapes = corpus
            .cases
            .iter()
            .map(|c| c.shape.clone())
            .chain(corpus.dma.iter().map(|c| c.shape()))
            .map(|shape| {
                let hash = Sha256::digest(format!("mla100-shape-v1:{seed}:{shape}"));
                let fold = if u16::from_be_bytes([hash[0], hash[1]]) < 13_107 {
                    Fold::Validation
                } else {
                    Fold::Train
                };
                (shape, fold)
            })
            .collect();
        let mut split = Self {
            version: 1, seed, manifests: corpus.manifests.clone(), shapes,
            external: [
                ("W2", "frozen external: vision"),
                ("F1", "frozen external: LLM"),
                ("W6", "reserved: unseen"),
                ("vendor", "external transfer only"),
            ].into_iter().map(|(k, v)| (k.into(), v.into())).collect(),
            protocol: "§7 gates; exclude warm DMA first use; actual path/chunks; 1 us driver timer floor; independent external scoring".into(),
            digest: String::new(),
        };
        if ![Fold::Train, Fold::Validation]
            .into_iter()
            .all(|fold| split.shapes.values().any(|&f| f == fold))
        {
            return Err(invalid(
                "a frozen split needs both training and validation shapes",
            ));
        }
        split.digest = digest(&serde_json::to_vec(&split)?);
        Ok(split)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        Ok(())
    }

    pub fn read(path: &Path, corpus: &Corpus, seed: u64) -> Result<Self> {
        let stored: Self = serde_json::from_slice(&fs::read(path)?)?;
        stored.verify(&Self::new(corpus, seed)?)?;
        Ok(stored)
    }

    fn verify(&self, expected: &Self) -> Result<()> {
        if self != expected {
            return Err(invalid(
                "frozen split differs from the manifest digests or complete family assignment",
            ));
        }
        Ok(())
    }

    pub fn partition_digest(&self, fold: Fold) -> Result<String> {
        let shapes: Vec<_> = self
            .shapes
            .iter()
            .filter(|(_, assigned)| **assigned == fold)
            .map(|(shape, _)| shape)
            .collect();
        Ok(digest(&serde_json::to_vec(&(&self.digest, fold, shapes))?))
    }

    pub fn train(&self, shape: &str) -> bool {
        self.shapes[shape] == Fold::Train
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::fit::corpus::Entry;

    #[test]
    fn n_width_mode_and_placement_variants_share_a_split_family() {
        let entry = |id, mode, params| -> Entry {
            serde_json::from_value(serde_json::json!({
                "id": id, "suite": "C4", "family": "C4", "mode": mode,
                "mxq": "a.mxq", "input": "a.bin", "warm_iters": 10, "stream_bytes": 0,
                "params": params
            }))
            .unwrap()
        };
        let a = entry(
            "N1",
            "single",
            serde_json::json!({"n":1,"line_bytes":256,"lines":4,"src_stride":256}),
        );
        let b = entry(
            "N1024",
            "global8",
            serde_json::json!({"n":1024,"line_bytes":256,"lines":4,"src_stride":512,"src_bank":9}),
        );
        assert_eq!(a.shape(), b.shape());
        assert_ne!(a.group(false).unwrap(), b.group(false).unwrap());

        let canonical = Split {
            version: 1,
            seed: 7,
            manifests: BTreeMap::new(),
            shapes: [(a.shape(), Fold::Train)].into_iter().collect(),
            external: BTreeMap::new(),
            protocol: String::new(),
            digest: String::new(),
        };
        let mut split: Split =
            serde_json::from_slice(&serde_json::to_vec(&canonical).unwrap()).unwrap();
        split
            .shapes
            .insert(b.group(false).unwrap(), Fold::Validation);
        assert!(split.verify(&canonical).is_err());
    }

    #[test]
    fn w3c4_split_adds_manifests_and_keeps_every_frozen_fold() {
        let parse = |text: &str| -> Split { serde_json::from_str(text).unwrap() };
        let base = include_str!("../calibration/mla100_fw128_split.json");
        let w3c4 = include_str!("../calibration/mla100_fw128_split_w3c4.json");
        for text in [base, w3c4] {
            let unsigned = Split {
                digest: String::new(),
                ..parse(text)
            };
            assert_eq!(
                digest(&serde_json::to_vec(&unsigned).unwrap()),
                parse(text).digest
            );
        }
        let (base, w3c4) = (parse(base), parse(w3c4));
        assert_eq!(base.shapes, w3c4.shapes);
        let mut added = w3c4.manifests.clone();
        added.retain(|run, hash| base.manifests.get(run) != Some(hash));
        assert_eq!(
            added.keys().collect::<Vec<_>>(),
            ["w3c4/run_a", "w3c4/run_c"]
        );
        assert_eq!(base.manifests.len() + 2, w3c4.manifests.len());
        // The base split cannot be read against an archive that includes W3c4.
        assert!(base.verify(&w3c4).is_err());

        // W3c4 entries map onto shapes that both files already freeze.
        for (family, params) in [
            (
                "C2",
                serde_json::json!({"operation": "alu_add", "body_adds": 16, "n": 4}),
            ),
            (
                "C4",
                serde_json::json!({"operation": "dma", "unit": 0, "line_bytes": 256, "lines": 16, "n": 4}),
            ),
            (
                "C4",
                serde_json::json!({"operation": "dma", "unit": 5, "line_bytes": 4096, "lines": 1, "n": 4}),
            ),
            (
                "C5",
                serde_json::json!({"operation": "copy", "width": 8, "height": 8, "n": 256}),
            ),
            (
                "C5",
                serde_json::json!({"operation": "maxpool", "width": 4, "height": 9, "n": 4}),
            ),
        ] {
            let entry: Entry = serde_json::from_value(serde_json::json!({
                "id": "w3c4", "suite": family, "family": family, "mode": "single",
                "mxq": "a.mxq", "input": "a.bin", "warm_iters": 30, "stream_bytes": 0,
                "params": params
            }))
            .unwrap();
            assert!(
                base.shapes.contains_key(&entry.shape()),
                "{}",
                entry.shape()
            );
        }
    }
}
