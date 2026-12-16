// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Static safety and consistency validator for `.MXQ` containers and ARIES instruction streams.

use mxcc_container::{
    ARIES_DRAM_BASE_ADDR, BinBlob, BlobKind, MxqFile, RlcPatch, RlcRegion, TailSection, TargetLoc,
};

use crate::isa::{DecodedOp, decode_stream};

const L2_C0_START: u64 = 0x0000_0001_0900_0000;
const L2_C0_END: u64 = 0x0000_0001_0a00_0000;
const L2_C1_START: u64 = 0x0000_0001_1900_0000;
const L2_C1_END: u64 = 0x0000_0001_1a00_0000;
const BAR4_START: u64 = 0x0000_0001_0000_0000;
const BAR4_END: u64 = 0x0000_0001_2000_0000;
const MAX_DDR_ADDR: u64 = ARIES_DRAM_BASE_ADDR + (32u64 << 30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub severity: Severity,
    pub location: String,
    pub message: String,
}

#[derive(Debug, Clone, Default)]
pub struct ValidationReport {
    pub findings: Vec<Finding>,
    pub streams_checked: usize,
    pub instructions_checked: usize,
    pub relocations_checked: usize,
}

impl ValidationReport {
    pub fn errors(&self) -> impl Iterator<Item = &Finding> {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
    }

    pub fn warnings(&self) -> impl Iterator<Item = &Finding> {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Warning)
    }

    pub fn is_ok(&self) -> bool {
        self.errors().next().is_none()
    }

    fn err(&mut self, loc: impl Into<String>, msg: impl Into<String>) {
        self.findings.push(Finding {
            severity: Severity::Error,
            location: loc.into(),
            message: msg.into(),
        });
    }

    fn warn(&mut self, loc: impl Into<String>, msg: impl Into<String>) {
        self.findings.push(Finding {
            severity: Severity::Warning,
            location: loc.into(),
            message: msg.into(),
        });
    }
}

fn check_npu_addr(addr: u64, size: u64, loc: &str, report: &mut ValidationReport) {
    let end = addr.saturating_add(size);
    let in_ddr = addr >= ARIES_DRAM_BASE_ADDR && end <= MAX_DDR_ADDR;
    let in_bar4 = addr >= BAR4_START && end <= BAR4_END;
    if !in_ddr && !in_bar4 {
        report.err(
            loc,
            format!(
                "NPU address range [0x{addr:010x}..0x{end:010x}) outside valid DDR and BAR4 windows"
            ),
        );
        return;
    }
    let hits_l2_c0 = addr < L2_C0_END && end > L2_C0_START;
    let hits_l2_c1 = addr < L2_C1_END && end > L2_C1_START;
    if hits_l2_c0 || hits_l2_c1 {
        report.err(
            loc,
            format!("NPU address range [0x{addr:010x}..0x{end:010x}) overlaps host-forbidden L2 SRAM window"),
        );
    }
}

fn validate_isa_blob(
    blob: &BinBlob,
    patches: Option<&[RlcPatch]>,
    has_params_blob: bool,
    loc_label: &str,
    report: &mut ValidationReport,
) {
    let Ok(insts) = decode_stream(&blob.data) else {
        report.err(
            loc_label,
            format!(
                "instruction blob size {} is not 8-byte aligned",
                blob.data.len()
            ),
        );
        return;
    };
    if insts.is_empty() {
        report.err(loc_label, "empty instruction stream");
        return;
    }
    report.streams_checked += 1;
    report.instructions_checked += insts.len();

    let is_bootstrap = blob.kind == BlobKind::Bootstrap;
    let mut has_halt = false;
    let mut has_branch = false;
    let byte_len = blob.data.len() as u32;

    for (idx, inst) in insts.iter().enumerate() {
        match inst.decode() {
            DecodedOp::Halt => has_halt = true,
            DecodedOp::Branch { target_byte_pc, .. } => {
                has_branch = true;
                if !target_byte_pc.is_multiple_of(8) {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        format!("branch target 0x{target_byte_pc:x} is not 8-byte aligned"),
                    );
                } else if !is_bootstrap && target_byte_pc >= byte_len {
                    report.warn(
                        format!("{loc_label}[word {idx}]"),
                        format!(
                            "branch target 0x{target_byte_pc:x} exceeds stream len 0x{byte_len:x}"
                        ),
                    );
                }
            }
            _ => {}
        }
    }

    if !is_bootstrap && !has_halt {
        report.warn(
            loc_label,
            "instruction stream has no HALT (0x7c) terminator",
        );
    }
    if is_bootstrap && !has_branch {
        report.warn(loc_label, "IMEM bootstrap has no BRANCH (0x68) jump");
    }

    // Enforce verified local-core u=1 (DMA_SYS_LOAD) and Global-local (GLOCAL) ISA contracts.
    if !is_bootstrap {
        let is_gctrl = insts
            .iter()
            .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
        let is_glocal = !is_gctrl && insts.iter().any(|w| w.major_opcode() == 0x70);

        if is_glocal {
            for (idx, inst) in insts.iter().enumerate() {
                if inst.hi == 0x0400_0000 && inst.lo == 0x0042_0042 {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        "GLOCAL stream uses SINGLE-only u=1 weight DEP 04000000_00420042; fence via 04000000_08400042 -> DMA_2D(u=1) -> 70000000_08400840 -> 04000000_00420840 -> DMA_SYNC(u=1)",
                    );
                } else if inst.hi == 0x0400_0000 && inst.lo == 0x0020_0278 {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        "GLOCAL stream uses SINGLE-only engine-init drain 04000000_00200278 instead of 04000000_00200a78",
                    );
                } else if inst.hi == 0x0400_0000 && inst.lo == 0x0040_0440 {
                    report.err(
                        format!("{loc_label}[word {idx}]"),
                        "GLOCAL stream uses SINGLE-only epilogue DEP 04000000_00400440 instead of 0x70 completion handshake",
                    );
                }
            }
        }

        if is_gctrl && has_params_blob {
            let has_param_bcast = insts
                .iter()
                .any(|w| w.major_opcode() == 0x20 && w.lo == 0x0b90_0000);
            if !has_param_bcast {
                report.err(
                    loc_label,
                    "GCTRL stream in container with 0xFF44 Params blob is missing cold Param SRAM broadcast to 0x0b90_0000",
                );
            }
        }

        if !is_gctrl {
            let mut active_ch0_dep: Option<(usize, u32)> = None;
            let mut regs: [Option<u32>; 64] = [None; 64];
            let mut seen_engine_init = false;
            for (idx, inst) in insts.iter().enumerate() {
                let op = inst.major_opcode();
                match op {
                    0x20 => {
                        regs[(inst.hi & 0x3f) as usize] = Some(inst.lo);
                    }
                    0x24 => {
                        let r_hi = ((inst.hi >> 6) & 0x3f) as usize;
                        let r_lo = (inst.hi & 0x3f) as usize;
                        regs[r_hi] = Some(inst.lo >> 16);
                        regs[r_lo] = Some(inst.lo & 0xffff);
                    }
                    0x2c => {
                        regs[(inst.hi & 0x3f) as usize] = None;
                        regs[((inst.hi >> 6) & 0x3f) as usize] = None;
                    }
                    0x2e | 0x30 | 0x32 | 0x48 | 0x49 | 0x4c | 0x4d | 0x50 | 0x54 | 0x56 => {
                        regs[(inst.hi & 0x3f) as usize] = None;
                    }
                    _ => {}
                }
                if op == 0x04 && ((inst.hi >> 20) & 0xf) == 0 {
                    active_ch0_dep = Some((idx, inst.lo));
                    if inst.hi == 0x0400_0000 && matches!(inst.lo, 0x0020_0278 | 0x0020_0a78) {
                        seen_engine_init = true;
                    }
                } else if op == 0x0c {
                    let u = ((inst.hi >> 21) & 0x7) as u8;
                    let is_sync = (inst.hi & 0x001f_ffff) == 0 && inst.lo == 0x0001_0000;
                    let dep_taken = active_ch0_dep.take();
                    if !is_sync && u == 1 {
                        let dst_reg = ((inst.lo >> 23) & 0x3f) as usize;
                        if let Some(dst_addr) = regs[dst_reg]
                            && (0x0090_0000..0x0092_0000).contains(&dst_addr)
                        {
                            if regs[54] != Some(0x0060_0040) {
                                report.err(
                                    format!("{loc_label}[word {idx}]"),
                                    format!(
                                        "u=1 Param SRAM DMA_2D to 0x{dst_addr:08x} executes with r54={:?} instead of 0x00600040",
                                        regs[54].map(|v| format!("0x{v:08x}"))
                                    ),
                                );
                            }
                            if is_glocal && seen_engine_init && dst_addr == 0x0090_0000 {
                                let dep_lo = dep_taken.map(|(_, lo)| lo).unwrap_or(0);
                                if (dep_lo & 0x0240) != 0x0240 {
                                    report.err(
                                        format!("{loc_label}[word {idx}]"),
                                        format!(
                                            "GLOCAL body Param SRAM DMA_2D to 0x00900000 uses wait=0x{:04x} without u=4+u=1 barrier (0x0240)",
                                            dep_lo & 0xffff
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    if let Some((dep_idx, dep_lo)) = dep_taken {
                        if !is_sync && u == 1 && (dep_lo >> 16) == 0x0140 {
                            report.err(
                                format!("{loc_label}[word {dep_idx}]"),
                                format!(
                                    "u=1 DEP 04000000_{dep_lo:08x} attached directly to DMA_2D at word {idx}; emit DEP(0x0040, wait) -> DMA_2D(u=1) -> DEP(0x0140, 0x0040) -> DMA_SYNC(u=1)"
                                ),
                            );
                        }
                        if is_glocal && !is_sync && u == 1 && dep_lo == 0x0840_0042 {
                            // Verify ordered local CTRL_70 weight-load fence before next MAC/DMA/HALT.
                            let mut stage = 0u8;
                            for tail in insts.iter().skip(idx + 1).take(16) {
                                if stage == 0 && tail.hi == 0x7000_0000 && tail.lo == 0x0840_0840 {
                                    stage = 1;
                                } else if stage == 1
                                    && tail.hi == 0x0400_0000
                                    && tail.lo == 0x0042_0840
                                {
                                    stage = 2;
                                } else if stage == 2
                                    && tail.hi == 0x0c20_0000
                                    && tail.lo == 0x0001_0000
                                {
                                    stage = 3;
                                    break;
                                } else if matches!(tail.major_opcode(), 0x10..=0x13 | 0x7c) {
                                    break;
                                }
                            }
                            if stage < 3 {
                                report.err(
                                    format!("{loc_label}[word {idx}]"),
                                    "GLOCAL u=1 weight DMA_2D (04000000_08400042) missing complete local fence 70000000_08400840 -> 04000000_00420840 -> DMA_SYNC(u=1)",
                                );
                            }
                        }
                    }
                } else if matches!(op, 0x14..=0x1b | 0x6c | 0x7c) {
                    active_ch0_dep = None;
                }
            }
        }
    }

    if let Some(patch_list) = patches {
        for p in patch_list {
            for &word_idx in &p.movi_sites {
                report.relocations_checked += 1;
                let wi = word_idx as usize;
                if wi >= insts.len() {
                    report.err(
                        loc_label,
                        format!(
                            "L0 MOVI relocation index {wi} out of bounds (len={})",
                            insts.len()
                        ),
                    );
                } else if !matches!(insts[wi].decode(), DecodedOp::Movi { .. }) {
                    // Bootstrap or extended forms may patch another immediate op; flag as warning.
                    report.warn(
                        format!("{loc_label}[word {wi}]"),
                        format!(
                            "L0 relocation targets {} instead of MOVI(0x20)",
                            insts[wi].decode().mnemonic()
                        ),
                    );
                }
            }
            for (list_name, list) in [
                ("L1 DMA_LOAD", &p.dma_load_sites),
                ("L2 DMA_STORE", &p.dma_store_sites),
            ] {
                for &word_idx in list {
                    report.relocations_checked += 1;
                    let wi = word_idx as usize;
                    if wi >= insts.len() {
                        report.err(
                            loc_label,
                            format!(
                                "{list_name} relocation index {wi} out of bounds (len={})",
                                insts.len()
                            ),
                        );
                    }
                }
            }
        }
    }
}

fn check_regions(regions: &[RlcRegion], loc: &str, report: &mut ValidationReport) {
    let mut intervals: Vec<(u64, u64, u32)> = regions
        .iter()
        .filter(|r| r.size > 0)
        .map(|r| (r.npu_addr, r.npu_addr.saturating_add(r.size), r.kind))
        .collect();
    intervals.sort_by_key(|&(s, e, _)| (s, e));
    for w in intervals.windows(2) {
        if w[0].1 > w[1].0 {
            report.warn(
                loc,
                format!(
                    "overlapping relocation regions [0x{:x}..0x{:x}) and [0x{:x}..0x{:x})",
                    w[0].0, w[0].1, w[1].0, w[1].1
                ),
            );
        }
    }
}

fn check_locs(locs: &[TargetLoc], size: u64, loc: &str, report: &mut ValidationReport) {
    for (i, tl) in locs.iter().enumerate() {
        check_npu_addr(tl.npu_addr, size, &format!("{loc}.loc[{i}]"), report);
    }
}

/// Validate an entire parsed `.MXQ` container before runtime loading or silicon execution.
pub fn validate_container(file: &MxqFile) -> ValidationReport {
    let mut report = ValidationReport::default();

    if file.header.flags != 0 {
        report.warn(
            "header.flags",
            format!("non-zero container flags 0x{:08x}", file.header.flags),
        );
    }
    if file.bundles.is_empty() {
        report.err("@BDY", "container has zero bundles");
        return report;
    }

    for (bi, b) in file.bundles.iter().enumerate() {
        let btag = format!("bundle[{bi}]");
        for (ti, t) in b.inputs.iter().enumerate() {
            let bytes = u64::from(t.padded_shape[0])
                * u64::from(t.padded_shape[1])
                * u64::from(t.padded_shape[2]);
            check_locs(&t.locs, bytes, &format!("{btag}.@IPT[{ti}]"), &mut report);
            if t.scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                report.err(
                    format!("{btag}.@IPT[{ti}]"),
                    "input tensor contains non-finite or non-positive scale",
                );
            }
        }
        for (ti, t) in b.outputs.iter().enumerate() {
            let bytes = u64::from(t.padded_shape[0])
                * u64::from(t.padded_shape[1])
                * u64::from(t.padded_shape[2]);
            check_locs(&t.locs, bytes, &format!("{btag}.@OPT[{ti}]"), &mut report);
            if t.scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                report.err(
                    format!("{btag}.@OPT[{ti}]"),
                    "output tensor contains non-finite or non-positive scale",
                );
            }
        }

        // Collect ISA/bootstrap blobs in order (MXQv7 @RLC groups correspond 1:1 to them even when
        // distinct core modes reuse the same DDR offset).
        let has_params_blob = b.blobs.iter().any(|blob| blob.kind == BlobKind::Params);
        let mut isa_blob_indices: Vec<usize> = Vec::new();
        for (idx, blob) in b.blobs.iter().enumerate() {
            check_locs(
                &blob.locs,
                blob.data.len() as u64,
                &format!("{btag}.@BIN[{idx}]"),
                &mut report,
            );
            if matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap) {
                isa_blob_indices.push(idx);
            }
        }

        match &b.tail {
            TailSection::V7Rlc(groups) => {
                let mut checked_blob_indices = std::collections::BTreeSet::new();
                for (gi, g) in groups.iter().enumerate() {
                    check_regions(&g.regions, &format!("{btag}.@RLC[{gi}]"), &mut report);
                    if let Some(tb) = g.target_blobs.first() {
                        // Prefer exact positional match if address matches, else find first unchecked matching addr
                        let matched_bidx = isa_blob_indices
                            .get(gi)
                            .copied()
                            .filter(|&bi| {
                                b.blobs[bi]
                                    .locs
                                    .first()
                                    .is_some_and(|l| l.npu_addr == tb.blob_addr)
                            })
                            .or_else(|| {
                                isa_blob_indices.iter().copied().find(|&bi| {
                                    !checked_blob_indices.contains(&bi)
                                        && b.blobs[bi]
                                            .locs
                                            .first()
                                            .is_some_and(|l| l.npu_addr == tb.blob_addr)
                                })
                            });
                        if let Some(bidx) = matched_bidx {
                            checked_blob_indices.insert(bidx);
                            validate_isa_blob(
                                &b.blobs[bidx],
                                Some(&g.patches),
                                has_params_blob,
                                &format!("{btag}.@BIN[{bidx}]"),
                                &mut report,
                            );
                        }
                    }
                }
                for &idx in &isa_blob_indices {
                    if !checked_blob_indices.contains(&idx) {
                        validate_isa_blob(
                            &b.blobs[idx],
                            None,
                            has_params_blob,
                            &format!("{btag}.@BIN[{idx}]"),
                            &mut report,
                        );
                    }
                }
            }
            TailSection::V8InbIvg { inb, ivg } => {
                for (ii, entry) in inb.iter().enumerate() {
                    check_locs(
                        &entry.blob.locs,
                        entry.blob.data.len() as u64,
                        &format!("{btag}.@INB[{ii}]"),
                        &mut report,
                    );
                    check_regions(&entry.regions, &format!("{btag}.@INB[{ii}]"), &mut report);
                    if matches!(
                        entry.blob.kind,
                        BlobKind::Instructions | BlobKind::Bootstrap
                    ) {
                        validate_isa_blob(
                            &entry.blob,
                            Some(&entry.patches),
                            has_params_blob,
                            &format!("{btag}.@INB[{ii}]"),
                            &mut report,
                        );
                    }
                }
                if ivg.is_empty() && !inb.is_empty() {
                    report.warn(
                        format!("{btag}.@IVG"),
                        "MXQv8 has @INB entries but empty @IVG",
                    );
                }
            }
        }
    }

    report
}
