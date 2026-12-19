// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::io;
use std::path::{Path, PathBuf};

pub fn canonical(path: &Path) -> io::Result<PathBuf> {
    let check = |p: &Path| {
        if p.as_os_str().is_empty() || mxcc_sim::io::is_excluded_path(p) {
            return Err(io::Error::other(format!(
                "invalid corpus path {}",
                p.display()
            )));
        }
        Ok(())
    };
    check(path)?;
    let resolved = path
        .canonicalize()
        .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
    check(&resolved)?;
    Ok(resolved)
}
