// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! ARIES 64-bit instruction decoder, encoder, bootstrap emitter, static validator, and differ.

pub mod diff;
pub mod isa;
pub mod mac_pairing;
pub mod scalar;
pub mod silicon;
pub mod validate;

pub use diff::{DiffEntry, diff_containers};
pub use isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG,
    DEP_MAC_OUT, DEP_MAC0, DEP_MAC1, DEP_SFU, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT,
    DEP_VEC, DecodedOp, Instruction, MAC_WEIGHT_W2_FLAG, MAC_WEIGHT_W4_FLAG, SRAM_ACT_0A,
    SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A, SRAM_ACT_2B, SRAM_BCAST_SCRATCH,
    SRAM_CLUSTER_L2_BASE, SRAM_DONE_DOORBELL, SRAM_DUMMY_SCRATCH, SRAM_GLOBAL_IMEM_BASE,
    SRAM_GLOBAL_SCRATCH, SRAM_IMEM_BASE, SRAM_LUT_BASE, SRAM_PARAM_BASE, SRAM_WEIGHT_B0,
    SRAM_WEIGHT_B1, decode_stream, emit_imem_bootstrap, encode_stream,
};
pub use validate::{
    Finding, SRAM_REGION_MIN_ALIGN, Severity, ValidationReport, dma_sync_u0_in_counted_loop,
    fence_in_counted_loop, find_sub_line_strided_dmas, find_unaligned_sram_regions,
    find_unprecedented_sram_regions, is_dma_sync_u0, sram_region_precedented, sub_line_strided,
    validate_container,
};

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
        assert_eq!(
            words[3],
            Instruction::new(0x2400_0187, (0x1000u32 << 16) | 4)
        );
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

    #[test]
    fn mac_exec_10_sram_region_and_engine_init_match_public_streams() {
        // Engine init dummy MAC word observed verbatim across AlexNet, MobileNetV2, Qwen2.5
        let init_mac = Instruction::mac_exec_10([0, 7, 1, 0, 0, 0, 0, 0, 6, 0], 0x20);
        assert_eq!(
            init_mac,
            Instruction::new((0x10u32 << 24) | 0x0007_0800, 0x0000_c020)
        );

        // MobileNetV2 [0x00d6] single-tile 1x1 MAC (r0, r29, r26, r0, r0, r30, r31, r0, r0, r0)
        let mob_mac = Instruction::mac_exec_10([0, 29, 26, 0, 0, 30, 31, 0, 0, 0], 0x00);
        assert_eq!(
            mob_mac,
            Instruction::new((0x10u32 << 24) | 0x001d_d001, 0xef80_0000)
        );
        assert_eq!(
            mob_mac.decode(),
            DecodedOp::MacExec {
                regs: [0, 29, 26, 0, 0, 30, 31, 0, 0, 0],
                flags: 0x00,
                raw_hi: 0x001d_d001,
                raw_lo: 0xef80_0000,
            }
        );

        // Qwen2.5 [0x02c0] W4 k_proj MAC_13 (r31, r1, r23, r0, r5, r24, r26, r0, r25, r0)
        let qwen_w4 = Instruction::mac_exec_10([31, 1, 23, 0, 5, 24, 26, 0, 25, 0], 0x00);
        assert_eq!(qwen_w4, Instruction::new(0x13e1_b80b, 0x8d03_2000));

        // Qwen2.5 [0x0264] SRAM_08 ch=0x9 slot=r38 umask=r35 zero=r0 sram=r46 len=r45
        let s8 = Instruction::sram_region(0x9, 38, 35, 0, 46, 45);
        assert_eq!(s8, Instruction::new(0x0899_a302, 0xeb40_0801));

        // Engine init is exact 48 words ending with DEP_06 ch=0x9 sig=0x0003 wait=0x0003
        let init = Instruction::single_core_engine_init();
        assert_eq!(init.len(), 48);
        assert_eq!(
            init[23],
            Instruction::new((0x10u32 << 24) | 0x0007_0800, 0x0000_c020)
        );
        assert_eq!(init[47], Instruction::new(0x0690_0000, 0x0003_0003));
    }

    #[test]
    fn phase2_isa_encoders_match_public_mxq_words() {
        // Qwen2.5 w579: DYN_DEP_00 ch=0 sig=r46 wait=r45
        assert_eq!(
            Instruction::dyn_dep(false, 0x0, 46, 45),
            Instruction::new(0x0000_000b, 0xaeba_db6d)
        );
        // Qwen2.5 w98: SFU_EXEC fl=0x12 regs=[30, 27, 1, 29, 31, 27, 27, 0, 0, 0]
        assert_eq!(
            Instruction::sfu_exec_10([30, 27, 1, 29, 31, 27, 27, 0, 0, 0], 0x12),
            Instruction::new(0x1bdb_0f7f, 0xbd80_0012)
        );
        // AlexNet: ALU_REG 0x4c mul (sub=0x20, rd=r37, rs1=r22, rs2=r23)
        assert_eq!(
            Instruction::alu_reg_4c(0x20, 37, 22, 23),
            Instruction::new(0x4c81_75a5, 0x0000_0000)
        );
        // Qwen2.5 w104: ALU_REG 0x4d sub (sub=0x00, rd=r47, rs1=r27, rs2=r47)
        assert_eq!(
            Instruction::alu_reg_4d(0x00, 47, 27, 47),
            Instruction::new(0x4d02_f6ef, 0x0000_0000)
        );
        // Qwen2.5 w80: CTRL 0x77 r45, mode=0
        assert_eq!(
            Instruction::ctrl_77(45, 0),
            Instruction::new(0x7700_002d, 0x0000_0000)
        );
    }
}
