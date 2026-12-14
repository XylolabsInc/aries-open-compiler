// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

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
}
