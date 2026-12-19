// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! ARIES 6-register 2D strided DMA engine (`opcode 0x0c`), sync ops, doorbells, and MMIO kickoffs.

pub use mxcc_isa::silicon::LOCAL_CORE_KICK_MMIO_BASE;
use mxcc_isa::silicon::local_core_kick;
use mxcc_isa::{Instruction, SRAM_DONE_DOORBELL};

use crate::SimError;
use crate::ddr::DdrMemory;
use crate::sram::{ClusterSram, LocalSram};

/// Decoded form of an ARIES `0x0c` DMA/control instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaDecoded {
    /// `DMA_SYNC(unit)`: scoreboard synchronization with no data movement.
    Sync { unit: u8 },
    /// Local core completion doorbell write (`0x0081_ffc0`).
    LocalDoorbell { unit: u8, dst_reg: u8 },
    /// Cluster Global Core completion doorbell (`0x0c00_0000_0101_0801`).
    GlobalDoorbell,
    /// Cluster Global Core intra-cluster sync helper (`0x0c00_0410_2005_0001`).
    GlobalSyncHelper,
    /// Global Core MMIO write kicking or pulsing a cluster local core (`0..4`).
    LocalCoreKickMmio { core_idx: usize, pulse_value: u32 },
    /// General 6-register 2D strided transfer between DDR (`bank 8..15`), local SRAM (`bank 0`),
    /// or cluster SRAM/IMEM (`bank 1`).
    Transfer2d {
        unit: u8,
        src_reg: u8,
        src_stride_reg: u8,
        chunk_len_reg: u8,
        num_lines_reg: u8,
        dst_reg: u8,
        dst_stride_reg: u8,
        bank_src: u8,
        bank_dst: u8,
    },
}

/// Summary of one executed DMA data transfer (for stats & approximate latency/trace modeling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaTransferMetrics {
    pub unit: u8,
    pub total_bytes: u64,
    pub num_lines: u32,
    pub bank_src: u8,
    pub bank_dst: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct DmaRegisters {
    pub src: u8,
    pub src_stride: u8,
    pub len: u8,
    pub lines: u8,
    pub dst: u8,
    pub dst_stride: u8,
}

impl DmaRegisters {
    pub fn decode(hi: u32, lo: u32) -> Self {
        Self {
            src: ((hi >> 15) & 63) as u8,
            src_stride: ((hi >> 9) & 63) as u8,
            len: ((hi >> 3) & 63) as u8,
            lines: (((hi & 7) << 3) | (lo >> 29)) as u8,
            dst: ((lo >> 23) & 63) as u8,
            dst_stride: ((lo >> 17) & 63) as u8,
        }
    }

    pub fn indices(self) -> [usize; 6] {
        [
            self.src,
            self.src_stride,
            self.len,
            self.lines,
            self.dst,
            self.dst_stride,
        ]
        .map(usize::from)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaGeometry {
    pub src: u32,
    pub src_stride: u32,
    pub len: u32,
    pub lines: u32,
    pub dst: u32,
    pub dst_stride: u32,
}

impl DmaGeometry {
    pub(crate) fn resolve(r: DmaRegisters, regs: &[u32; 64]) -> Self {
        let [src, src_stride, len, lines, dst, dst_stride] = r.indices().map(|i| regs[i]);
        Self {
            src,
            src_stride,
            len,
            lines,
            dst,
            dst_stride,
        }
    }

    pub(crate) fn addresses(self, line: u32) -> (u32, u32) {
        (
            self.src.wrapping_add(line.wrapping_mul(self.src_stride)),
            self.dst.wrapping_add(line.wrapping_mul(self.dst_stride)),
        )
    }
}

/// The controller's on-chip address decoder is shared with native trace capture.
pub(crate) enum GlobalEndpoint {
    WorkerImem(usize, u32),
    BroadcastParam(u32),
    Cluster(u32),
}

pub(crate) fn global_endpoint(addr: u32, len: usize, write: bool) -> GlobalEndpoint {
    if let Some((worker, local_addr)) = ClusterSram::decode_local_imem_aperture(addr, len) {
        GlobalEndpoint::WorkerImem(worker, local_addr)
    } else if write && let Some(local_addr) = ClusterSram::decode_bcast_param_aperture(addr, len) {
        GlobalEndpoint::BroadcastParam(local_addr)
    } else {
        GlobalEndpoint::Cluster(addr)
    }
}

/// Strictly decode an `opcode 0x0c` instruction word using the core's register file.
///
/// Unknown `bit16 == 1` control encodings or invalid bank codes fail loudly with
/// `SimError::UnsupportedSubOp` rather than silently no-oping.
pub fn decode_dma_op(
    core_name: &str,
    pc: u32,
    hi: u32,
    lo: u32,
    regs: &[u32; 64],
    is_global_core: bool,
) -> Result<DmaDecoded, SimError> {
    let unit = ((hi >> 21) & 0x7) as u8;
    let bit16 = (lo >> 16) & 1;

    // 1. DMA_SYNC(unit): hi low 21 bits zero, lo == 0x0001_0000 or 0x0001_0001
    if (hi & 0x001f_ffff) == 0 && (lo == 0x0001_0000 || lo == 0x0001_0001) {
        return Ok(DmaDecoded::Sync { unit });
    }

    // 2. Global Core completion doorbell (0x0c00_0000_0101_0801)
    if is_global_core && hi == 0x0c00_0000 && lo == 0x0101_0801 {
        return Ok(DmaDecoded::GlobalDoorbell);
    }

    // 3. Global Core intra-cluster barrier helper (0x0c00_0410_2005_0001)
    if is_global_core && hi == 0x0c00_0410 && lo == 0x2005_0001 {
        return Ok(DmaDecoded::GlobalSyncHelper);
    }

    // 4. Local Core completion doorbell (u=1, bit16=1, bank_src=8, bank_dst=0, dst=0x0081_ffc0)
    if !is_global_core && hi == 0x0c20_0000 && (lo & 0x0001_0fff) == 0x0001_0800 {
        let dst_reg = ((lo >> 23) & 0x3f) as u8;
        if regs[usize::from(dst_reg)] == SRAM_DONE_DOORBELL {
            return Ok(DmaDecoded::LocalDoorbell { unit, dst_reg });
        }
        return Err(SimError::MalformedDescriptor {
            core: core_name.to_string(),
            pc,
            message: format!(
                "local doorbell DMA targeted r{dst_reg}=0x{:08x} instead of SRAM_DONE_DOORBELL (0x{SRAM_DONE_DOORBELL:08x})",
                regs[usize::from(dst_reg)]
            ),
        });
    }

    if bit16 != 0 {
        return Err(SimError::UnsupportedSubOp {
            core: core_name.to_string(),
            pc,
            unit: "DMA",
            detail: format!("unrecognized bit16=1 DMA control word (unit={unit})"),
            raw_hi: hi,
            raw_lo: lo,
        });
    }

    let DmaRegisters {
        src: src_reg,
        src_stride: src_stride_reg,
        len: chunk_len_reg,
        lines: num_lines_reg,
        dst: dst_reg,
        dst_stride: dst_stride_reg,
    } = DmaRegisters::decode(hi, lo);
    let bank_src = ((lo >> 8) & 0xf) as u8;
    let bank_dst = (lo & 0xf) as u8;

    if is_global_core
        && let Some(core_idx) =
            local_core_kick(Instruction::new(hi, lo), regs[usize::from(dst_reg)])
    {
        return Ok(DmaDecoded::LocalCoreKickMmio {
            core_idx,
            pulse_value: regs[usize::from(chunk_len_reg)],
        });
    }

    let valid_bank = |b: u8| b == 0 || (is_global_core && b == 1) || b >= 8;
    if !valid_bank(bank_src) || !valid_bank(bank_dst) {
        return Err(SimError::UnsupportedSubOp {
            core: core_name.to_string(),
            pc,
            unit: "DMA",
            detail: format!("unsupported DMA bank pair src={bank_src}, dst={bank_dst}"),
            raw_hi: hi,
            raw_lo: lo,
        });
    }

    Ok(DmaDecoded::Transfer2d {
        unit,
        src_reg,
        src_stride_reg,
        chunk_len_reg,
        num_lines_reg,
        dst_reg,
        dst_stride_reg,
        bank_src,
        bank_dst,
    })
}

/// Execute a 2D strided DMA transfer on a local core (`bank 0` = local SRAM, `bank 8..15` = DDR).
#[allow(clippy::too_many_arguments)]
pub fn execute_local_dma_2d(
    core_name: &str,
    unit: u8,
    regs: &[u32; 64],
    src_reg: u8,
    src_stride_reg: u8,
    chunk_len_reg: u8,
    num_lines_reg: u8,
    dst_reg: u8,
    dst_stride_reg: u8,
    bank_src: u8,
    bank_dst: u8,
    ddr: &mut DdrMemory,
    local_sram: &mut LocalSram,
) -> Result<DmaTransferMetrics, SimError> {
    let geometry = DmaGeometry::resolve(
        DmaRegisters {
            src: src_reg,
            src_stride: src_stride_reg,
            len: chunk_len_reg,
            lines: num_lines_reg,
            dst: dst_reg,
            dst_stride: dst_stride_reg,
        },
        regs,
    );
    let chunk_len = geometry.len as usize;
    let num_lines = geometry.lines;
    let mut line_buf = vec![0u8; chunk_len];
    for line in 0..num_lines {
        let (s_off, d_off) = geometry.addresses(line);

        if bank_src >= 8 {
            let phys = (u64::from(bank_src) << 32) | u64::from(s_off);
            ddr.dma_read(phys, &mut line_buf)?;
        } else {
            local_sram.read(core_name, s_off, &mut line_buf)?;
        }

        if bank_dst >= 8 {
            let phys = (u64::from(bank_dst) << 32) | u64::from(d_off);
            ddr.dma_write(phys, &line_buf)?;
        } else {
            local_sram.write(core_name, d_off, &line_buf)?;
        }
    }

    Ok(DmaTransferMetrics {
        unit,
        total_bytes: (chunk_len as u64) * u64::from(num_lines),
        num_lines,
        bank_src,
        bank_dst,
    })
}

/// Execute a 2D strided DMA transfer on a cluster Global Core (`bank 1` = cluster SRAM or
/// local-core IMEM aperture `0x0080_0000 + (c << 24)`, `bank 8..15` = DDR).
#[allow(clippy::too_many_arguments)]
pub fn execute_global_dma_2d(
    core_name: &str,
    unit: u8,
    regs: &[u32; 64],
    src_reg: u8,
    src_stride_reg: u8,
    chunk_len_reg: u8,
    num_lines_reg: u8,
    dst_reg: u8,
    dst_stride_reg: u8,
    bank_src: u8,
    bank_dst: u8,
    ddr: &mut DdrMemory,
    cluster_sram: &mut ClusterSram,
    local_srams: &mut [LocalSram; 4],
    local_core_names: &[String; 4],
) -> Result<DmaTransferMetrics, SimError> {
    let geometry = DmaGeometry::resolve(
        DmaRegisters {
            src: src_reg,
            src_stride: src_stride_reg,
            len: chunk_len_reg,
            lines: num_lines_reg,
            dst: dst_reg,
            dst_stride: dst_stride_reg,
        },
        regs,
    );
    let chunk_len = geometry.len as usize;
    let num_lines = geometry.lines;
    let mut line_buf = vec![0u8; chunk_len];
    for line in 0..num_lines {
        let (s_off, d_off) = geometry.addresses(line);

        if bank_src >= 8 {
            let phys = (u64::from(bank_src) << 32) | u64::from(s_off);
            ddr.dma_read(phys, &mut line_buf)?;
        } else {
            match global_endpoint(s_off, chunk_len, false) {
                GlobalEndpoint::WorkerImem(c, addr) => {
                    local_srams[c].read(&local_core_names[c], addr, &mut line_buf)?
                }
                GlobalEndpoint::Cluster(addr) => {
                    cluster_sram.read(core_name, addr, &mut line_buf)?
                }
                GlobalEndpoint::BroadcastParam(_) => unreachable!("broadcast is write only"),
            }
        }

        if bank_dst >= 8 {
            let phys = (u64::from(bank_dst) << 32) | u64::from(d_off);
            ddr.dma_write(phys, &line_buf)?;
        } else {
            match global_endpoint(d_off, chunk_len, true) {
                GlobalEndpoint::WorkerImem(c, addr) => {
                    local_srams[c].write(&local_core_names[c], addr, &line_buf)?
                }
                GlobalEndpoint::BroadcastParam(addr) => {
                    for c in 0..4 {
                        local_srams[c].write(&local_core_names[c], addr, &line_buf)?;
                    }
                }
                GlobalEndpoint::Cluster(addr) => cluster_sram.write(core_name, addr, &line_buf)?,
            }
        }
    }

    Ok(DmaTransferMetrics {
        unit,
        total_bytes: (chunk_len as u64) * u64::from(num_lines),
        num_lines,
        bank_src,
        bank_dst,
    })
}
