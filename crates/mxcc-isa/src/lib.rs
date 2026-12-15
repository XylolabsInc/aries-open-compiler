// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! ARIES 64-bit instruction decoder, encoder, bootstrap emitter, static validator, and differ.

pub mod diff;
pub mod isa;
pub mod validate;

pub use diff::{DiffEntry, diff_containers};
pub use isa::{DecodedOp, Instruction, decode_stream, emit_imem_bootstrap, encode_stream};
pub use validate::{Finding, Severity, ValidationReport, validate_container};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movi_and_movi_pair_roundtrip() {
        let i1 = Instruction::movi(40, 0x0004_2340);
        assert_eq!(i1.hi, 0x2000_0028);
        assert_eq!(i1.lo, 0x0004_2340);
        assert_eq!(
            i1.decode(),
            DecodedOp::Movi {
                reg: 40,
                imm: 0x0004_2340,
                extra_flags: 0,
            }
        );

        let i2 = Instruction::movi_pair(6, 7, 0x1000, 4);
        assert_eq!(i2.hi, 0x2400_0187);
        assert_eq!(i2.lo, (0x1000u32 << 16) | 4);
        assert_eq!(
            i2.decode(),
            DecodedOp::MoviPair {
                reg_hi: 6,
                reg_lo: 7,
                imm_hi: 0x1000,
                imm_lo: 4,
            }
        );
    }

    #[test]
    fn bootstrap_matches_observed_single_core_encoding() {
        let boot = emit_imem_bootstrap(0x03ac_49c0, 13568, false);
        let words = decode_stream(&boot).expect("decode 128B");
        assert_eq!(words.len(), 16);
        assert_eq!(words[0], Instruction::new(0x6800_0000, 0x0000_0040));
        assert_eq!(words[1], Instruction::new(0x2000_0008, 0x03ac_49c0));
        assert_eq!(words[2], Instruction::new(0x6800_0040, 0x0000_0000));
        assert_eq!(words[3], Instruction::new(0x2400_0187, (0x1000u32 << 16) | 4));
        assert_eq!(words[4], Instruction::new(0x2000_0009, 0x0080_0000));
        assert_eq!(words[5], Instruction::new(0x0400_0000, 0x0040_0000));
        assert_eq!(words[6], Instruction::new(0x0c24_0c30, 0xe48c_0800));
        assert_eq!(words[7], Instruction::new(0x6c00_0000, 0x0000_0000));
        assert_eq!(words[8], Instruction::new(0x6800_0000, 0x0000_0008));
    }

    #[test]
    fn dma_2d_and_done_epilogue_match_public_mxq_streams() {
        // AlexNet IMEM bootstrap word 6: DDR[r8] -> IMEM[r9], lines=r7, chunk=r6
        assert_eq!(
            Instruction::dma_load_1d(8, 9, 7, 6),
            Instruction::new(0x0c24_0c30, 0xe48c_0800)
        );
        // AlexNet BIN[1] word 14: DDR[r26] -> SRAM[r22], lines=r7, chunk=r6
        assert_eq!(
            Instruction::dma_load_1d(26, 22, 7, 6),
            Instruction::new(0x0c2d_0c30, 0xeb0c_0800)
        );
        // MobileNetV2 BIN[2] word 18: DDR[r27] -> SRAM[r23], lines=r7, chunk=r6
        assert_eq!(
            Instruction::dma_load_1d(27, 23, 7, 6),
            Instruction::new(0x0c2d_8c30, 0xeb8c_0800)
        );
        // DMA_STORE has unit=5 (0xa0_0000), b_src=0, b_dst=8
        let st = Instruction::dma_store_1d(22, 27, 7, 6);
        assert_eq!(st.major_opcode(), 0x0c);
        assert_eq!((st.hi >> 21) & 0x7, 5);
        assert_eq!(st.lo & 0xf, 8);
        assert_eq!((st.lo >> 8) & 0xf, 0);

        let ep = Instruction::single_core_done_epilogue();
        assert_eq!(ep[0], Instruction::new(0x2000_0036, 0x0060_0040));
        assert_eq!(ep[4], Instruction::new(0x2000_0007, 0x0081_ffc0));
        assert_eq!(ep[5], Instruction::new(0x0c20_0000, 0x0381_0800));
    }
}
