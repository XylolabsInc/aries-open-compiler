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

    // Enforce Single-mode MXQv7 ISA compliance invariants:
    // 1. Cold Param SRAM (0x0090_0000) u=1 DMA_2D loads 4096 B pages (>= 4096 B total).
    // 2. Output SRAM_08 ch=0xd never precedes input SRAM_08 ch=0x9 (order: 9, a, d, e).
    // 3. Streams with single_core_engine_init emit CTRL_77 r45=0 and r44=1 afterwards.
    if !is_bootstrap {
        let is_gctrl = insts
            .iter()
            .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
        let is_glocal = !is_gctrl && insts.iter().any(|w| w.major_opcode() == 0x70);

        if !is_gctrl && !is_glocal {
            let mut regs: [Option<u32>; 64] = [None; 64];
            let mut seen_single_engine_init = false;
            let mut seen_post_ctrl77_r45 = false;
            let mut seen_post_ctrl77_r44 = false;
            let mut first_sram08_ch9: Option<usize> = None;
            let mut first_sram08_chd: Option<usize> = None;

            for (idx, inst) in insts.iter().enumerate() {
                let op = inst.major_opcode();
                match op {
                    0x04 => {
                        if inst.hi == 0x0400_0000 && inst.lo == 0x0020_0278 {
                            seen_single_engine_init = true;
                        }
                    }
                    0x08 => {
                        let ch = ((inst.hi >> 20) & 0xf) as u8;
                        if ch == 0x9 && first_sram08_ch9.is_none() {
                            first_sram08_ch9 = Some(idx);
                        } else if ch == 0xd && first_sram08_chd.is_none() {
                            first_sram08_chd = Some(idx);
                        }
                    }
                    0x0c => {
                        let u = ((inst.hi >> 21) & 0x7) as u8;
                        let is_sync = (inst.hi & 0x001f_ffff) == 0 && inst.lo == 0x0001_0000;
                        if !is_sync && u == 1 && !seen_single_engine_init {
                            let dst_reg = ((inst.lo >> 23) & 0x3f) as usize;
                            if regs[dst_reg] == Some(0x0090_0000) {
                                let len_reg = ((inst.hi >> 3) & 0x3f) as usize;
                                let lines_reg = ((((inst.hi & 0x7) << 3) | ((inst.lo >> 29) & 0x7))
                                    as usize)
                                    & 0x3f;
                                if let Some(line_bytes) = regs[len_reg] {
                                    let lines = regs[lines_reg].unwrap_or(1).max(1);
                                    let total_bytes = u64::from(line_bytes) * u64::from(lines);
                                    if line_bytes != 4096 || total_bytes < 4096 {
                                        report.err(
                                            format!("{loc_label}[word {idx}]"),
                                            format!(
                                                "SINGLE cold Param SRAM DMA_2D loads {lines}x{line_bytes}B ({total_bytes}B); expected 4096B page transfer (>= 4096B)"
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                    }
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
                    0x77 if seen_single_engine_init => {
                        if inst.hi == 0x7700_002d && inst.lo == 0 {
                            seen_post_ctrl77_r45 = true;
                        } else if inst.hi == 0x7700_002c && inst.lo == 1 {
                            seen_post_ctrl77_r44 = true;
                        }
                    }
                    _ => {}
                }
            }

            if let (Some(i9), Some(id)) = (first_sram08_ch9, first_sram08_chd)
                && id < i9
            {
                report.err(
                    format!("{loc_label}[word {id}]"),
                    format!(
                        "SINGLE stream declares output SRAM_08 ch=0xd at word {id} before input ch=0x9 at word {i9}; emit ch=0x9/0xa before ch=0xd"
                    ),
                );
            }
            if seen_single_engine_init && (!seen_post_ctrl77_r45 || !seen_post_ctrl77_r44) {
                report.err(
                    loc_label,
                    "SINGLE stream with engine_init is missing post-init CTRL_77 r45=0 (7700002d_00000000) and r44=1 (7700002c_00000001)",
                );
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

fn check_regions(
    regions: &[RlcRegion],
    blobs: &[&BinBlob],
    mode_nibble: Option<u32>,
    loc: &str,
    report: &mut ValidationReport,
) {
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
    for r in regions {
        if (r.kind == 1 || r.kind == 2) && !r.npu_addr.is_multiple_of(4096) {
            report.err(
                loc,
                format!(
                    "I/O relocation region kind={} at 0x{:010x} is not 4 KiB-aligned",
                    r.kind, r.npu_addr
                ),
            );
        }
        for blob in blobs {
            let matched = blob.locs.iter().any(|l| {
                l.npu_addr == r.npu_addr && mode_nibble.is_none_or(|mn| (l.mode_mask & 0x0f) == mn)
            });
            if !matched {
                continue;
            }
            match blob.kind {
                BlobKind::Weights if r.kind != 5 && r.kind != 6 => {
                    report.err(
                        loc,
                        format!(
                            "Weights blob at 0x{:010x} mapped to relocation kind={} instead of kind=5/6",
                            r.npu_addr, r.kind
                        ),
                    );
                }
                BlobKind::Params | BlobKind::Lut | BlobKind::Instructions if r.kind != 6 => {
                    report.err(
                        loc,
                        format!(
                            "{:?} blob at 0x{:010x} mapped to relocation kind={} instead of kind=6",
                            blob.kind, r.npu_addr, r.kind
                        ),
                    );
                }
                _ => {}
            }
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

        let bundle_blobs: Vec<&BinBlob> = b.blobs.iter().collect();
        match &b.tail {
            TailSection::V7Rlc(groups) => {
                let mut checked_blob_indices = std::collections::BTreeSet::new();
                for (gi, g) in groups.iter().enumerate() {
                    let mode_nibble = g.target_blobs.first().map(|tb| tb.blob_slot & 0x0f);
                    check_regions(
                        &g.regions,
                        &bundle_blobs,
                        mode_nibble,
                        &format!("{btag}.@RLC[{gi}]"),
                        &mut report,
                    );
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
                    let mut inb_blobs = bundle_blobs.clone();
                    inb_blobs.push(&entry.blob);
                    let mode_nibble = entry.blob.locs.first().map(|l| l.mode_mask & 0x0f);
                    check_regions(
                        &entry.regions,
                        &inb_blobs,
                        mode_nibble,
                        &format!("{btag}.@INB[{ii}]"),
                        &mut report,
                    );
                    if matches!(
                        entry.blob.kind,
                        BlobKind::Instructions | BlobKind::Bootstrap
                    ) {
                        validate_isa_blob(
                            &entry.blob,
                            Some(&entry.patches),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{
        DEP_DMA_SYS_LOAD, DEP_MAC_OUT, Instruction, SRAM_ACT_0A, SRAM_ACT_1A, SRAM_DUMMY_SCRATCH,
        SRAM_PARAM_BASE, emit_imem_bootstrap, encode_stream,
    };
    use mxcc_container::{
        Bundle, CoreConfig, MxqHeader, RlcGroup, RlcTargetBlob, TARGET_ARCH_ARIES_RB, TensorDesc,
    };

    const IN_ADDR: u64 = ARIES_DRAM_BASE_ADDR;
    const OUT_ADDR: u64 = ARIES_DRAM_BASE_ADDR + 0x1000;
    const W_ADDR: u64 = ARIES_DRAM_BASE_ADDR + 0x2000;
    const P_ADDR: u64 = ARIES_DRAM_BASE_ADDR + 0x3000;
    const ISA_ADDR: u64 = ARIES_DRAM_BASE_ADDR + 0x4000;

    fn single_loc(npu_addr: u64) -> TargetLoc {
        TargetLoc {
            core_id: 1,
            cluster_id: 1,
            mode_mask: 0x20,
            mem_flags: 0x3f,
            reserved: 0,
            npu_addr,
        }
    }

    fn build_single_mxq(insts: Vec<Instruction>, regions: Vec<RlcRegion>) -> MxqFile {
        let isa_bytes = encode_stream(&insts);
        let isa_len = isa_bytes.len();
        let boot_bytes =
            emit_imem_bootstrap((ISA_ADDR - ARIES_DRAM_BASE_ADDR) as u32, isa_len, false).to_vec();
        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(W_ADDR)], vec![0u8; 4096]),
            BinBlob::new(BlobKind::Params, vec![single_loc(P_ADDR)], vec![0u8; 4096]),
            BinBlob::new(
                BlobKind::Instructions,
                vec![single_loc(ISA_ADDR)],
                isa_bytes,
            ),
            BinBlob::new(
                BlobKind::Bootstrap,
                vec![single_loc(0x0000_0001_0080_0000)],
                boot_bytes,
            ),
        ];
        let mut ipt = TensorDesc {
            name: "input".to_string(),
            locs: vec![single_loc(IN_ADDR)],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 1, 64],
            logical_shape: [1, 1, 64],
            padded_shape: [1, 1, 64],
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![1.0],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: None,
        };
        ipt.recompute_checksums();
        let mut opt = ipt.clone();
        opt.name = "output".to_string();
        opt.locs = vec![single_loc(OUT_ADDR)];
        opt.recompute_checksums();

        let rlc_groups = vec![
            RlcGroup {
                regions: regions.clone(),
                patches: vec![],
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: ISA_ADDR,
                    blob_slot: 0,
                }],
            },
            RlcGroup {
                regions,
                patches: vec![],
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: 0x0000_0001_0080_0000,
                    blob_slot: 0x14,
                }],
            },
        ];

        let mut file = MxqFile {
            header: MxqHeader {
                reserved0: 0,
                format_version: 7,
                target_arch: TARGET_ARCH_ARIES_RB,
                compiler_patch: 0,
                compiler_minor: 1,
                compiler_major: 0,
                flags: 0,
                file_checksum: 0,
                components: vec![],
            },
            mma: vec![],
            gcx: None,
            bundles: vec![Bundle {
                mta: [0, 0],
                cores: vec![CoreConfig {
                    core_id: 1,
                    cluster_id: 1,
                    mode_mask: 0x20,
                }],
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs,
                rmi: vec![],
                cad: vec![],
                tail: TailSection::V7Rlc(rlc_groups),
            }],
        };
        file.recompute_checksums();
        file
    }

    fn compliant_regions() -> Vec<RlcRegion> {
        vec![
            RlcRegion {
                npu_addr: IN_ADDR,
                size: 64,
                kind: 1,
            },
            RlcRegion {
                npu_addr: OUT_ADDR,
                size: 64,
                kind: 2,
            },
            RlcRegion {
                npu_addr: W_ADDR,
                size: 4096,
                kind: 5,
            },
            RlcRegion {
                npu_addr: P_ADDR,
                size: 4096,
                kind: 6,
            },
            RlcRegion {
                npu_addr: ISA_ADDR,
                size: 4096,
                kind: 6,
            },
        ]
    }

    fn compliant_single_insts(
        param_line_bytes: u16,
        include_ctrl77: bool,
        init_r5: bool,
        chd_before_ch9: bool,
    ) -> Vec<Instruction> {
        let mut insts = vec![
            Instruction::nop_stall(),
            Instruction::nop_stall(),
            Instruction::nop_stall(),
            Instruction::nop_stall(),
            Instruction::nop_stall(),
            Instruction::nop_stall(),
            Instruction::branch(0, 0x40),
            Instruction::fence(),
            Instruction::movi(54, SRAM_DUMMY_SCRATCH),
            Instruction::movi(22, SRAM_PARAM_BASE),
            Instruction::movi(26, (P_ADDR - ARIES_DRAM_BASE_ADDR) as u32),
            Instruction::movi_pair(7, 6, 1, param_line_bytes),
            Instruction::dep_first(0x0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD),
            Instruction::dma_load_1d(26, 22, 7, 6),
        ];
        insts.extend(Instruction::single_core_engine_init());
        if include_ctrl77 {
            insts.push(Instruction::ctrl_77(45, 0));
            insts.push(Instruction::ctrl_77(44, 1));
        }
        if init_r5 {
            insts.push(Instruction::movi(5, 0));
        }
        insts.push(Instruction::movi(36, SRAM_ACT_0A));
        insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
        insts.push(Instruction::movi(29, 64));
        insts.push(Instruction::movi(43, SRAM_ACT_1A));
        insts.push(Instruction::movi(35, 0x20));
        insts.push(Instruction::movi(38, 64));
        if chd_before_ch9 {
            insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));
            insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
        } else {
            insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
            insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));
        }
        insts.push(Instruction::halt());
        insts
    }

    #[test]
    fn validate_rejects_bad_rlc_region_kinds_and_sub4k_io_alignment() {
        let ok = build_single_mxq(
            compliant_single_insts(4096, true, true, false),
            compliant_regions(),
        );
        let ok_rep = validate_container(&ok);
        assert!(
            ok_rep.is_ok(),
            "clean container failed: {:?}",
            ok_rep.findings
        );

        // Sub-4 KiB output I/O region
        let mut regs_io = compliant_regions();
        regs_io[1].npu_addr = IN_ADDR + 0x40;
        let rep_io = validate_container(&build_single_mxq(
            compliant_single_insts(4096, true, true, false),
            regs_io,
        ));
        assert!(
            rep_io
                .errors()
                .any(|f| f.message.contains("not 4 KiB-aligned")),
            "expected 4 KiB I/O error, got {:?}",
            rep_io.findings
        );

        // Weights mapped to kind=3 (kv_cache)
        let mut regs_w = compliant_regions();
        regs_w[2].kind = 3;
        let rep_w = validate_container(&build_single_mxq(
            compliant_single_insts(4096, true, true, false),
            regs_w,
        ));
        assert!(
            rep_w
                .errors()
                .any(|f| f.message.contains("Weights blob") && f.message.contains("kind=3")),
            "expected Weights kind error, got {:?}",
            rep_w.findings
        );

        // Params mapped to kind=4 (aux)
        let mut regs_p = compliant_regions();
        regs_p[3].kind = 4;
        let rep_p = validate_container(&build_single_mxq(
            compliant_single_insts(4096, true, true, false),
            regs_p,
        ));
        assert!(
            rep_p
                .errors()
                .any(|f| f.message.contains("Params blob") && f.message.contains("kind=4")),
            "expected Params kind error, got {:?}",
            rep_p.findings
        );
    }

    #[test]
    fn validate_rejects_single_sram08_chd_before_ch9() {
        let bad = build_single_mxq(
            compliant_single_insts(4096, true, true, true),
            compliant_regions(),
        );
        let rep = validate_container(&bad);
        assert!(
            rep.errors()
                .any(|f| f.message.contains("ch=0xd") && f.message.contains("before input ch=0x9")),
            "expected SRAM_08 order error, got {:?}",
            rep.findings
        );
    }

    #[test]
    fn validate_rejects_single_sub4k_cold_param_load() {
        let bad = build_single_mxq(
            compliant_single_insts(512, true, true, false),
            compliant_regions(),
        );
        let rep = validate_container(&bad);
        assert!(
            rep.errors()
                .any(|f| f.message.contains("expected 4096B page transfer")),
            "expected 4096B cold ParamLoad error, got {:?}",
            rep.findings
        );
    }

    #[test]
    fn validate_rejects_single_missing_post_init_ctrl77() {
        let bad = build_single_mxq(
            compliant_single_insts(4096, false, true, false),
            compliant_regions(),
        );
        let rep = validate_container(&bad);
        assert!(
            rep.errors()
                .any(|f| f.message.contains("missing post-init CTRL_77")),
            "expected missing post-init CTRL_77 error, got {:?}",
            rep.findings
        );
    }
}
