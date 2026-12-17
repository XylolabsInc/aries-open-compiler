// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Per-core local SRAM and per-cluster shared SRAM address-space models.

use std::collections::HashMap;

use crate::SimError;

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_MASK: usize = PAGE_SIZE - 1;

// Local core SRAM region bounds.
// Live silicon capacity probes (`g2_17a..e`) confirm each of the 6 ActSRAM slots
// (`0A`, `1A`, `2A`, `0B`, `1B`, `2B` at `0x0000_0000 .. 0x0050_0000`, stride `0x0010_0000`)
// is backed by exactly 128 KiB (`0x0002_0000` bytes; total 768 KiB local ActSRAM per core).
pub const LOCAL_ACT_START: u32 = 0x0000_0000;
pub const LOCAL_ACT_END: u32 = 0x0060_0000;
pub const LOCAL_ACT_SLOT_BYTES: u32 = 0x0002_0000;
pub const LOCAL_DUMMY_START: u32 = 0x0060_0000;
pub const LOCAL_DUMMY_END: u32 = 0x0062_0000;
pub const LOCAL_IMEM_START: u32 = 0x0080_0000;
pub const LOCAL_IMEM_END: u32 = 0x0082_0000;
pub const LOCAL_PARAM_START: u32 = 0x0090_0000;
pub const LOCAL_PARAM_END: u32 = 0x0092_0000;
pub const LOCAL_LUT_START: u32 = 0x00a0_0000;
pub const LOCAL_LUT_END: u32 = 0x00b0_0000;
pub const LOCAL_WEIGHT_START: u32 = 0x00b0_0000;
pub const LOCAL_WEIGHT_END: u32 = 0x00b4_0000;

// Cluster Global Core SRAM region bounds (bank = 1)
pub const GLOBAL_IMEM_START: u32 = 0x0880_0000;
pub const GLOBAL_IMEM_END: u32 = 0x0882_0000;
pub const GLOBAL_SCRATCH_START: u32 = 0x08c0_0000;
pub const GLOBAL_SCRATCH_END: u32 = 0x08c2_0000;
pub const CLUSTER_L2_START: u32 = 0x0900_0000;
pub const CLUSTER_L2_END: u32 = 0x0a00_0000;
pub const BCAST_PARAM_START: u32 = 0x0b90_0000;
pub const BCAST_PARAM_END: u32 = 0x0b92_0000;
pub const BCAST_SCRATCH_START: u32 = 0x0bc0_0000;
pub const BCAST_SCRATCH_END: u32 = 0x0bc2_0000;

/// Sparse 4 KiB-paged backing store for SRAM regions.
#[derive(Debug, Clone, Default)]
struct PagedSram {
    pages: HashMap<u32, Box<[u8; PAGE_SIZE]>>,
}

impl PagedSram {
    fn write(&mut self, addr: u32, src: &[u8]) {
        let mut cur = addr;
        let mut off = 0usize;
        while off < src.len() {
            let page_idx = cur >> PAGE_SHIFT;
            let in_page = (cur as usize) & PAGE_MASK;
            let take = (PAGE_SIZE - in_page).min(src.len() - off);
            let page = self
                .pages
                .entry(page_idx)
                .or_insert_with(|| Box::new([0u8; PAGE_SIZE]));
            page[in_page..in_page + take].copy_from_slice(&src[off..off + take]);
            cur = cur.wrapping_add(take as u32);
            off += take;
        }
    }

    fn read(&self, addr: u32, dst: &mut [u8]) {
        let mut cur = addr;
        let mut off = 0usize;
        while off < dst.len() {
            let page_idx = cur >> PAGE_SHIFT;
            let in_page = (cur as usize) & PAGE_MASK;
            let take = (PAGE_SIZE - in_page).min(dst.len() - off);
            if let Some(page) = self.pages.get(&page_idx) {
                dst[off..off + take].copy_from_slice(&page[in_page..in_page + take]);
            } else {
                dst[off..off + take].fill(0);
            }
            cur = cur.wrapping_add(take as u32);
            off += take;
        }
    }
}

/// Validates that `[addr, addr + len)` fits strictly inside a single mapped window.
fn in_any_window(addr: u32, len: usize, windows: &[(u32, u32)]) -> bool {
    let Ok(len_u32) = u32::try_from(len) else {
        return false;
    };
    let Some(end) = addr.checked_add(len_u32) else {
        return false;
    };
    windows.iter().any(|&(s, e)| addr >= s && end <= e)
}

const LOCAL_WINDOWS: [(u32, u32); 11] = [
    (0x0000_0000, LOCAL_ACT_SLOT_BYTES),
    (0x0010_0000, 0x0010_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0020_0000, 0x0020_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0030_0000, 0x0030_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0040_0000, 0x0040_0000 + LOCAL_ACT_SLOT_BYTES),
    (0x0050_0000, 0x0050_0000 + LOCAL_ACT_SLOT_BYTES),
    (LOCAL_DUMMY_START, LOCAL_DUMMY_END),
    (LOCAL_IMEM_START, LOCAL_IMEM_END),
    (LOCAL_PARAM_START, LOCAL_PARAM_END),
    (LOCAL_LUT_START, LOCAL_LUT_END),
    (LOCAL_WEIGHT_START, LOCAL_WEIGHT_END),
];

const CLUSTER_WINDOWS: [(u32, u32); 4] = [
    (GLOBAL_IMEM_START, GLOBAL_IMEM_END),
    (GLOBAL_SCRATCH_START, GLOBAL_SCRATCH_END),
    (CLUSTER_L2_START, CLUSTER_L2_END),
    (BCAST_SCRATCH_START, BCAST_SCRATCH_END),
];

/// Modeled local SRAM banks of one ARIES local compute core (Act, Dummy, IMEM, Param, LUT, Weight).
#[derive(Debug, Clone, Default)]
pub struct LocalSram {
    store: PagedSram,
}

impl LocalSram {
    pub fn write(&mut self, core_name: &str, addr: u32, src: &[u8]) -> Result<(), SimError> {
        if !in_any_window(addr, src.len(), &LOCAL_WINDOWS) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: src.len(),
            });
        }
        self.store.write(addr, src);
        Ok(())
    }

    pub fn read(&self, core_name: &str, addr: u32, dst: &mut [u8]) -> Result<(), SimError> {
        if !in_any_window(addr, dst.len(), &LOCAL_WINDOWS) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: dst.len(),
            });
        }
        self.store.read(addr, dst);
        Ok(())
    }

    /// Fetch one 64-bit little-endian instruction from local IMEM (`0x0080_0000 + pc`).
    pub fn fetch_imem_word(&self, core_name: &str, byte_pc: u32) -> Result<[u8; 8], SimError> {
        if !byte_pc.is_multiple_of(8) {
            return Err(SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            });
        }
        let addr = LOCAL_IMEM_START
            .checked_add(byte_pc)
            .ok_or_else(|| SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            })?;
        if addr + 8 > LOCAL_IMEM_END {
            return Err(SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            });
        }
        let mut buf = [0u8; 8];
        self.store.read(addr, &mut buf);
        Ok(buf)
    }

    /// Load raw bytes into local IMEM at offset `0`.
    pub fn load_imem(&mut self, core_name: &str, bytes: &[u8]) -> Result<(), SimError> {
        self.write(core_name, LOCAL_IMEM_START, bytes)
    }
}

/// Modeled cluster-level SRAM for one ARIES cluster Global Core (Global IMEM, Scratch, L2, Bcast).
#[derive(Debug, Clone, Default)]
pub struct ClusterSram {
    store: PagedSram,
}

impl ClusterSram {
    pub fn write(&mut self, core_name: &str, addr: u32, src: &[u8]) -> Result<(), SimError> {
        if !in_any_window(addr, src.len(), &CLUSTER_WINDOWS) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: src.len(),
            });
        }
        self.store.write(addr, src);
        Ok(())
    }

    pub fn read(&self, core_name: &str, addr: u32, dst: &mut [u8]) -> Result<(), SimError> {
        if !in_any_window(addr, dst.len(), &CLUSTER_WINDOWS) {
            return Err(SimError::InvalidSramAddress {
                core: core_name.to_string(),
                addr,
                len: dst.len(),
            });
        }
        self.store.read(addr, dst);
        Ok(())
    }

    /// Fetch one 64-bit little-endian instruction from Global IMEM (`0x0880_0000 + pc`).
    pub fn fetch_imem_word(&self, core_name: &str, byte_pc: u32) -> Result<[u8; 8], SimError> {
        if !byte_pc.is_multiple_of(8) {
            return Err(SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            });
        }
        let addr = GLOBAL_IMEM_START
            .checked_add(byte_pc)
            .ok_or_else(|| SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            })?;
        if addr + 8 > GLOBAL_IMEM_END {
            return Err(SimError::InvalidPc {
                core: core_name.to_string(),
                pc: byte_pc,
            });
        }
        let mut buf = [0u8; 8];
        self.store.read(addr, &mut buf);
        Ok(buf)
    }

    /// Load raw bytes into Global IMEM at offset `0`.
    pub fn load_imem(&mut self, core_name: &str, bytes: &[u8]) -> Result<(), SimError> {
        self.write(core_name, GLOBAL_IMEM_START, bytes)
    }

    /// If `addr` targets one of the cluster's 4 local core IMEM apertures
    /// (`0x0080_0000 + (c << 24)` for `c in 0..4`), returns `Some((c, local_addr))`.
    pub fn decode_local_imem_aperture(addr: u32, len: usize) -> Option<(usize, u32)> {
        let core_idx = (addr >> 24) as usize;
        if core_idx >= 4 {
            return None;
        }
        let local_addr = addr & 0x00ff_ffff;
        let len_u32 = u32::try_from(len).ok()?;
        let end = local_addr.checked_add(len_u32)?;
        if local_addr >= LOCAL_IMEM_START && end <= LOCAL_IMEM_END {
            Some((core_idx, local_addr))
        } else {
            None
        }
    }

    /// If `addr` targets the cluster Param SRAM broadcast aperture
    /// (`0x0b90_0000..0x0b92_0000`), returns the corresponding local Param SRAM address
    /// (`0x0090_0000 + offset`) written simultaneously to all 4 local cores in the cluster.
    pub fn decode_bcast_param_aperture(addr: u32, len: usize) -> Option<u32> {
        let len_u32 = u32::try_from(len).ok()?;
        let end = addr.checked_add(len_u32)?;
        if addr >= BCAST_PARAM_START && end <= BCAST_PARAM_END {
            Some(LOCAL_PARAM_START + (addr - BCAST_PARAM_START))
        } else {
            None
        }
    }
}
