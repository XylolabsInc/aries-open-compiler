// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Structural and 64-bit ISA stream differ for `.MXQ` containers.

use mxcc_container::{BlobKind, MxqFile};

use crate::isa::decode_stream;

#[derive(Debug, Clone)]
pub struct DiffEntry {
    pub path: String,
    pub detail: String,
}

/// Compare two `.MXQ` containers and optionally compare their 64-bit ISA streams word-by-word.
pub fn diff_containers(a: &MxqFile, b: &MxqFile, include_isa: bool) -> Vec<DiffEntry> {
    let mut diffs = Vec::new();
    if a.header.format_version != b.header.format_version {
        diffs.push(DiffEntry {
            path: "header.format_version".into(),
            detail: format!("{} vs {}", a.header.format_version, b.header.format_version),
        });
    }
    if a.header.target_arch != b.header.target_arch {
        diffs.push(DiffEntry {
            path: "header.target_arch".into(),
            detail: format!("{} vs {}", a.header.target_arch, b.header.target_arch),
        });
    }
    if a.bundles.len() != b.bundles.len() {
        diffs.push(DiffEntry {
            path: "@BDY.len".into(),
            detail: format!("{} vs {}", a.bundles.len(), b.bundles.len()),
        });
        return diffs;
    }

    for (bi, (ba, bb)) in a.bundles.iter().zip(&b.bundles).enumerate() {
        if ba.cores.len() != bb.cores.len() {
            diffs.push(DiffEntry {
                path: format!("bundle[{bi}].@CRE.len"),
                detail: format!("{} vs {}", ba.cores.len(), bb.cores.len()),
            });
        }
        if ba.inputs.len() != bb.inputs.len() {
            diffs.push(DiffEntry {
                path: format!("bundle[{bi}].@IPT.len"),
                detail: format!("{} vs {}", ba.inputs.len(), bb.inputs.len()),
            });
        }
        if ba.outputs.len() != bb.outputs.len() {
            diffs.push(DiffEntry {
                path: format!("bundle[{bi}].@OPT.len"),
                detail: format!("{} vs {}", ba.outputs.len(), bb.outputs.len()),
            });
        }
        if ba.blobs.len() != bb.blobs.len() {
            diffs.push(DiffEntry {
                path: format!("bundle[{bi}].@BIN.len"),
                detail: format!("{} vs {}", ba.blobs.len(), bb.blobs.len()),
            });
            continue;
        }
        for (idx, (xa, xb)) in ba.blobs.iter().zip(&bb.blobs).enumerate() {
            if xa.kind != xb.kind || xa.data.len() != xb.data.len() || xa.checksum != xb.checksum {
                diffs.push(DiffEntry {
                    path: format!("bundle[{bi}].@BIN[{idx}]"),
                    detail: format!(
                        "{} ({}B, csum=0x{:08x}) vs {} ({}B, csum=0x{:08x})",
                        xa.kind.label(),
                        xa.data.len(),
                        xa.checksum,
                        xb.kind.label(),
                        xb.data.len(),
                        xb.checksum,
                    ),
                });
                if include_isa
                    && matches!(xa.kind, BlobKind::Instructions | BlobKind::Bootstrap)
                    && xa.kind == xb.kind
                    && let (Ok(ia), Ok(ib)) = (decode_stream(&xa.data), decode_stream(&xb.data))
                {
                    let n = ia.len().min(ib.len());
                    let mut shown = 0usize;
                    for w in 0..n {
                        if ia[w] != ib[w] {
                            diffs.push(DiffEntry {
                                path: format!("bundle[{bi}].@BIN[{idx}][word 0x{w:x}]"),
                                detail: format!("{}  !=  {}", ia[w].decode(), ib[w].decode()),
                            });
                            shown += 1;
                            if shown >= 16 {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    diffs
}
