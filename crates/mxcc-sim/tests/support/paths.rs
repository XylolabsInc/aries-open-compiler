// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::io;
use std::path::{Path, PathBuf};

/// Resolve a corpus or pack path. Excluded directories are checked by the callers that know
/// the root a path lies under, so the parents of a root never match.
pub fn canonical(path: &Path) -> io::Result<PathBuf> {
    if path.as_os_str().is_empty() {
        return Err(io::Error::other(format!(
            "invalid corpus path {}",
            path.display()
        )));
    }
    path.canonicalize()
        .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))
}
