// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! Mobilint ARIES 64-bit instruction encoding, decoding, and disassembly.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Raw 64-bit little-endian ARIES instruction word `(lo, hi)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Instruction {
    pub lo: u32,
    pub hi: u32,
}

impl Instruction {
    #[inline]
    pub const fn new(hi: u32, lo: u32) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub fn from_le_bytes(b: [u8; 8]) -> Self {
        let lo = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let hi = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        Self { lo, hi }
    }

    #[inline]
    pub fn to_le_bytes(self) -> [u8; 8] {
        let l = self.lo.to_le_bytes();
        let h = self.hi.to_le_bytes();
        [l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]]
    }

    /// Major opcode byte in `hi[31:24]`.
    #[inline]
    pub const fn major_opcode(self) -> u8 {
        (self.hi >> 24) as u8
    }

    /// Decode this 64-bit word into its structured `DecodedOp`.
    pub fn decode(self) -> DecodedOp {
        match self.major_opcode() {
            0x20 => DecodedOp::Movi {
                reg: (self.hi & 0x3f) as u8,
                imm: self.lo,
                extra_flags: (self.hi >> 6) & 0x3_ffff,
            },
            0x24 => DecodedOp::MoviPair {
                reg_hi: ((self.hi >> 6) & 0x3f) as u8,
                reg_lo: (self.hi & 0x3f) as u8,
                imm_hi: (self.lo >> 16) as u16,
                imm_lo: (self.lo & 0xffff) as u16,
            },
            0x04 => DecodedOp::DmaCfg {
                subop: self.hi & 0x00ff_ffff,
                cfg: self.lo,
            },
            0x06 => DecodedOp::ConvCfg {
                subop: self.hi & 0x00ff_ffff,
                cfg: self.lo,
            },
            0x0c => DecodedOp::DmaXfer {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
                is_store_hint: (self.lo & 0x00ff) == 0x08,
            },
            0x08 => DecodedOp::CoreSync {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x10 => DecodedOp::MacExec {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x14 => DecodedOp::VecPoolExec {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            op @ (0x2c | 0x2e | 0x30 | 0x32) => DecodedOp::LoopAgen {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x48 => DecodedOp::AluImm {
                raw_hi: self.hi & 0x00ff_ffff,
                imm: self.lo,
            },
            op @ (0x4c | 0x4d) => DecodedOp::AluReg {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            op @ (0x54 | 0x56) => DecodedOp::ParamCfg {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x68 => {
                if self.hi == 0x6800_0040 && self.lo == 0 {
                    DecodedOp::NopStall
                } else {
                    DecodedOp::Branch {
                        cond: self.hi & 0x00ff_ffff,
                        target_byte_pc: self.lo,
                    }
                }
            }
            0x6c => DecodedOp::Fence {
                flags: self.hi & 0x00ff_ffff,
                mask: self.lo,
            },
            0x70 => DecodedOp::Ctrl {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x7c => DecodedOp::Halt,
            0x00 if self.hi == 0 && self.lo == 0 => DecodedOp::ZeroPad,
            op => DecodedOp::Unknown {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
        }
    }

    // --- Verified exact constructors ---

    pub const fn movi(reg: u8, imm: u32) -> Self {
        Self::new(0x2000_0000 | ((reg as u32) & 0x3f), imm)
    }

    pub const fn movi_pair(reg_hi: u8, reg_lo: u8, imm_hi: u16, imm_lo: u16) -> Self {
        let hi = 0x2400_0000 | ((((reg_hi as u32) & 0x3f) << 6) | ((reg_lo as u32) & 0x3f));
        let lo = ((imm_hi as u32) << 16) | (imm_lo as u32);
        Self::new(hi, lo)
    }

    pub const fn dma_cfg(subop: u32, cfg: u32) -> Self {
        Self::new(0x0400_0000 | (subop & 0x00ff_ffff), cfg)
    }

    pub const fn conv_cfg(subop: u32, cfg: u32) -> Self {
        Self::new(0x0600_0000 | (subop & 0x00ff_ffff), cfg)
    }

    pub const fn dma_xfer(raw_hi: u32, raw_lo: u32) -> Self {
        Self::new(0x0c00_0000 | (raw_hi & 0x00ff_ffff), raw_lo)
    }

    /// Encode a verified 6-register 2D strided ARIES DMA transfer (`opcode = 0x0c`).
    ///
    /// - `unit = 1`: `DMA_LOAD` (DDR `b_src=8` -> local SRAM/IMEM `b_dst=0`)
    /// - `unit = 5`: `DMA_STORE` (local SRAM `b_src=0` -> DDR `b_dst=8`)
    #[allow(clippy::too_many_arguments)]
    pub const fn dma_2d(
        unit: u8,
        src_reg: u8,
        src_stride_reg: u8,
        chunk_len_reg: u8,
        num_lines_reg: u8,
        dst_reg: u8,
        dst_stride_reg: u8,
        bank_src: u8,
        bank_dst: u8,
    ) -> Self {
        let u = (unit as u32) & 0x7;
        let a = (src_reg as u32) & 0x3f;
        let b = (src_stride_reg as u32) & 0x3f;
        let c = (chunk_len_reg as u32) & 0x3f;
        let d = (num_lines_reg as u32) & 0x3f;
        let e = (dst_reg as u32) & 0x3f;
        let f = (dst_stride_reg as u32) & 0x3f;
        let bs = (bank_src as u32) & 0xf;
        let bd = (bank_dst as u32) & 0xf;

        let hi = 0x0c00_0000 | (u << 21) | (a << 15) | (b << 9) | (c << 3) | (d >> 3);
        let lo = ((d & 0x7) << 29) | (e << 23) | (f << 17) | (bs << 8) | bd;
        Self::new(hi, lo)
    }

    /// Encode a contiguous 1D `DMA_LOAD` on unit 1 (DDR `[src_reg]` -> IMEM/Params/Weights `[dst_reg]`).
    pub const fn dma_load_1d(src_reg: u8, dst_reg: u8, num_lines_reg: u8, chunk_len_reg: u8) -> Self {
        Self::dma_2d(1, src_reg, chunk_len_reg, chunk_len_reg, num_lines_reg, dst_reg, chunk_len_reg, 8, 0)
    }

    /// Encode a contiguous 1D `DMA_LOAD` on unit 0 (DDR `[src_reg]` -> Activation SRAM `0x0010_0000` `[dst_reg]`).
    pub const fn dma_load_act_1d(src_reg: u8, dst_reg: u8, num_lines_reg: u8, chunk_len_reg: u8) -> Self {
        Self::dma_2d(0, src_reg, chunk_len_reg, chunk_len_reg, num_lines_reg, dst_reg, chunk_len_reg, 8, 0)
    }

    /// Encode a contiguous 1D `DMA_STORE` (local SRAM `[src_reg]` -> DDR `[dst_reg]`).
    pub const fn dma_store_1d(src_reg: u8, dst_reg: u8, num_lines_reg: u8, chunk_len_reg: u8) -> Self {
        Self::dma_2d(5, src_reg, chunk_len_reg, chunk_len_reg, num_lines_reg, dst_reg, chunk_len_reg, 0, 8)
    }

    /// Exact 6-word single-core completion epilogue observed in public ARIES `.mxq` streams
    /// (`AlexNet`, `MobileNet_V2`, `ResNet50`, `YOLO11s`): drains pending DMA stores and writes
    /// the local IMEM top doorbell (`0x0081_ffc0`) so firmware toggles `NPU_DONE_TOGGLE`.
    pub const fn single_core_done_epilogue() -> [Self; 6] {
        [
            Self::movi(54, 0x0060_0040),
            Self::dma_cfg(0, 0x0440_0400),
            Self::dma_xfer(0xa0_0000, 0x0001_0000),
            Self::dma_cfg(0, 0x0040_0440),
            Self::movi(7, 0x0081_ffc0),
            Self::dma_xfer(0x20_0000, 0x0381_0800),
        ]
    }

    pub const fn mac_exec(raw_hi: u32, raw_lo: u32) -> Self {
        Self::new((0x10u32 << 24) | (raw_hi & 0x00ff_ffff), raw_lo)
    }

    pub const fn vec_pool_exec(raw_hi: u32, raw_lo: u32) -> Self {
        Self::new(0x1400_0000 | (raw_hi & 0x00ff_ffff), raw_lo)
    }

    pub const fn nop_stall() -> Self {
        Self::new(0x6800_0040, 0)
    }

    pub const fn branch(cond: u32, target_byte_pc: u32) -> Self {
        Self::new(0x6800_0000 | (cond & 0x00ff_ffff), target_byte_pc)
    }

    pub const fn fence() -> Self {
        Self::new(0x6c00_0000, 0)
    }

    pub const fn halt() -> Self {
        Self::new(0x7c00_0000, 0)
    }

    pub const fn zero_pad() -> Self {
        Self::new(0, 0)
    }
}

/// Structured view of a decoded 64-bit ARIES instruction.
///
/// Operations marked `needs_silicon_confirmation() == true` have verified major opcodes
/// from public `.mxq` streams, while their internal bit-fields await live MLA100 confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodedOp {
    Movi {
        reg: u8,
        imm: u32,
        extra_flags: u32,
    },
    MoviPair {
        reg_hi: u8,
        reg_lo: u8,
        imm_hi: u16,
        imm_lo: u16,
    },
    DmaCfg {
        subop: u32,
        cfg: u32,
    },
    ConvCfg {
        subop: u32,
        cfg: u32,
    },
    DmaXfer {
        raw_hi: u32,
        raw_lo: u32,
        is_store_hint: bool,
    },
    CoreSync {
        raw_hi: u32,
        raw_lo: u32,
    },
    MacExec {
        raw_hi: u32,
        raw_lo: u32,
    },
    VecPoolExec {
        raw_hi: u32,
        raw_lo: u32,
    },
    LoopAgen {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    AluImm {
        raw_hi: u32,
        imm: u32,
    },
    AluReg {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    ParamCfg {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    NopStall,
    Branch {
        cond: u32,
        target_byte_pc: u32,
    },
    Fence {
        flags: u32,
        mask: u32,
    },
    Ctrl {
        raw_hi: u32,
        raw_lo: u32,
    },
    Halt,
    ZeroPad,
    Unknown {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
}

impl DecodedOp {
    pub fn mnemonic(&self) -> &'static str {
        match self {
            Self::Movi { .. } => "MOVI",
            Self::MoviPair { .. } => "MOVI_PAIR",
            Self::DmaCfg { .. } => "DMA_CFG",
            Self::ConvCfg { .. } => "CONV_CFG",
            Self::DmaXfer { is_store_hint, .. } => {
                if *is_store_hint {
                    "DMA_STORE"
                } else {
                    "DMA_LOAD"
                }
            }
            Self::CoreSync { .. } => "CORE_SYNC",
            Self::MacExec { .. } => "MAC_EXEC",
            Self::VecPoolExec { .. } => "VEC_POOL_EXEC",
            Self::LoopAgen { .. } => "LOOP_AGEN",
            Self::AluImm { .. } => "ALU_IMM",
            Self::AluReg { .. } => "ALU_REG",
            Self::ParamCfg { .. } => "PARAM_CFG",
            Self::NopStall => "NOP_STALL",
            Self::Branch { .. } => "BRANCH",
            Self::Fence { .. } => "FENCE",
            Self::Ctrl { .. } => "CTRL",
            Self::Halt => "HALT",
            Self::ZeroPad => "ZERO_PAD",
            Self::Unknown { .. } => "RAW_OP",
        }
    }

    /// True if internal sub-bitfields are still pending live MLA100 silicon confirmation.
    pub fn needs_silicon_confirmation(&self) -> bool {
        matches!(
            self,
            Self::DmaXfer { .. }
                | Self::CoreSync { .. }
                | Self::MacExec { .. }
                | Self::VecPoolExec { .. }
                | Self::LoopAgen { .. }
                | Self::AluImm { .. }
                | Self::AluReg { .. }
                | Self::ParamCfg { .. }
                | Self::Ctrl { .. }
                | Self::Unknown { .. }
        )
    }
}

impl fmt::Display for DecodedOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Movi { reg, imm, .. } => write!(f, "MOVI       r{reg:<2}, 0x{imm:08x}"),
            Self::MoviPair {
                reg_hi,
                reg_lo,
                imm_hi,
                imm_lo,
            } => write!(
                f,
                "MOVI_PAIR  r{reg_hi:<2}=0x{imm_hi:04x}, r{reg_lo:<2}=0x{imm_lo:04x}"
            ),
            Self::DmaCfg { subop, cfg } => {
                write!(f, "DMA_CFG    sub=0x{subop:06x}, cfg=0x{cfg:08x}")
            }
            Self::ConvCfg { subop, cfg } => {
                write!(f, "CONV_CFG   sub=0x{subop:06x}, cfg=0x{cfg:08x}")
            }
            Self::DmaXfer {
                raw_hi,
                raw_lo,
                is_store_hint,
            } => write!(
                f,
                "{:<10} hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x} [silicon-verify]",
                if is_store_hint { "DMA_STORE" } else { "DMA_LOAD" }
            ),
            Self::CoreSync { raw_hi, raw_lo } => {
                write!(f, "CORE_SYNC  hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x} [silicon-verify]")
            }
            Self::MacExec { raw_hi, raw_lo } => {
                write!(f, "MAC_EXEC   hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x} [silicon-verify]")
            }
            Self::VecPoolExec { raw_hi, raw_lo } => {
                write!(f, "VEC_EXEC   hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x} [silicon-verify]")
            }
            Self::LoopAgen { op, raw_hi, raw_lo } => {
                write!(f, "LOOP_0x{op:02x}  hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x} [silicon-verify]")
            }
            Self::AluImm { raw_hi, imm } => {
                write!(f, "ALU_IMM    hi=0x{raw_hi:06x}, imm=0x{imm:08x}")
            }
            Self::AluReg { op, raw_hi, raw_lo } => {
                write!(f, "ALU_0x{op:02x}   hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}")
            }
            Self::ParamCfg { op, raw_hi, raw_lo } => {
                write!(f, "PARAM_0x{op:02x} hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}")
            }
            Self::NopStall => write!(f, "NOP_STALL"),
            Self::Branch {
                cond,
                target_byte_pc,
            } => write!(
                f,
                "BRANCH     cond=0x{cond:06x}, pc=0x{target_byte_pc:08x} (word 0x{:x})",
                target_byte_pc / 8
            ),
            Self::Fence { flags, mask } => {
                write!(f, "FENCE      flags=0x{flags:06x}, mask=0x{mask:08x}")
            }
            Self::Ctrl { raw_hi, raw_lo } => {
                write!(f, "CTRL       hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}")
            }
            Self::Halt => write!(f, "HALT"),
            Self::ZeroPad => write!(f, "ZERO_PAD"),
            Self::Unknown { op, raw_hi, raw_lo } => {
                write!(f, "OP_0x{op:02x}    hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x} [unknown]")
            }
        }
    }
}

/// Decode a byte slice into a vector of 64-bit ARIES instructions.
pub fn decode_stream(bytes: &[u8]) -> Result<Vec<Instruction>, String> {
    if !bytes.len().is_multiple_of(8) {
        return Err(format!(
            "instruction stream length {} is not a multiple of 8 bytes",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for ch in bytes.as_chunks::<8>().0 {
        out.push(Instruction::from_le_bytes(*ch));
    }
    Ok(out)
}

/// Encode a slice of 64-bit ARIES instructions into little-endian bytes.
pub fn encode_stream(insts: &[Instruction]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insts.len() * 8);
    for &i in insts {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

/// Emit the exact 128-byte `0xFF14` IMEM bootstrap micro-program observed on ARIES (`aries-rb`).
///
/// Word 1 holds the 32-bit DDR low offset of the `0xFF40` program stream (`L0` patch index 1),
/// and Word 6 is the DMA load instruction (`L1` patch index 6).
pub fn emit_imem_bootstrap(
    ddr_prog_offset: u32,
    prog_len_bytes: usize,
    is_global_core: bool,
) -> [u8; 128] {
    let chunks_4k = prog_len_bytes.div_ceil(4096).clamp(1, u16::MAX as usize) as u16;
    let words: [Instruction; 16] = if is_global_core {
        [
            Instruction::branch(0, 0x40),
            Instruction::movi(4, ddr_prog_offset),
            Instruction::nop_stall(),
            Instruction::movi_pair(2, 3, 0x1000, chunks_4k),
            Instruction::movi(5, 0x0880_0000),
            Instruction::dma_cfg(0, 0x0001_0000),
            Instruction::dma_xfer(0x02_0410, 0x6284_0801),
            Instruction::fence(),
            Instruction::branch(0, 0x08),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
        ]
    } else {
        [
            Instruction::branch(0, 0x40),
            Instruction::movi(8, ddr_prog_offset),
            Instruction::nop_stall(),
            Instruction::movi_pair(6, 7, 0x1000, chunks_4k),
            Instruction::movi(9, 0x0080_0000),
            Instruction::dma_cfg(0, 0x0040_0000),
            Instruction::dma_xfer(0x24_0c30, 0xe48c_0800),
            Instruction::fence(),
            Instruction::branch(0, 0x08),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
            Instruction::zero_pad(),
        ]
    };

    let mut out = [0u8; 128];
    for (idx, w) in words.iter().enumerate() {
        out[idx * 8..(idx + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}
