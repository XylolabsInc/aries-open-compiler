// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use mxcc_isa::{encode_stream, silicon::LOCAL_CORE_KICK_MMIO_BASE};

fn run_local(words: &[Instruction]) -> Result<(), SimError> {
    let mut vm = AriesVm::new(VmConfig::default())?;
    vm.clusters[0].local_srams[0].load_imem("test", &encode_stream(words))?;
    vm.clusters[0].local_cores[0].state = CoreRunState::Running;
    vm.run_scheduler(LatencyExecMode::Single, &mut Vec::new(), None)
}

#[test]
fn rule5_context_reaches_past_padding_and_tracks_imem_rewrites() {
    let mut sram = LocalSram::default();
    let mut contexts = rule5::ImemContexts::default();
    let mut words = [
        Instruction::branch(0, 16),
        Instruction::zero_pad(),
        Instruction::nop_stall(),
        Instruction::branch_lt(1, 10, 16),
    ];
    sram.load_imem("test", &encode_stream(&words)).unwrap();
    assert_eq!(
        contexts.at(&sram, "test", 16).unwrap(),
        rule5::Context::Loop
    );
    words[3] = Instruction::halt();
    sram.load_imem("test", &encode_stream(&words)).unwrap();
    assert_eq!(
        contexts.at(&sram, "test", 16).unwrap(),
        rule5::Context::Target
    );
}

#[test]
fn sram_region_address_with_adjacent_selector_is_safe_to_decode() {
    let mut words = [
        Instruction::movi(28, 0x10_0000),
        Instruction::sram_region(3, 0, 0, 2, 28, 36),
        Instruction::halt(),
    ];
    run_local(&words).unwrap();
    words[0] = Instruction::movi(28, 0x10_0040);
    assert!(matches!(
        run_local(&words),
        Err(SimError::UnsupportedSubOp {
            unit: "SRAM_08",
            pc: 8,
            ..
        })
    ));
}

#[test]
fn controller_mmio_kick_has_no_transfer_geometry() {
    let mut vm = AriesVm::new(VmConfig::default()).unwrap();
    let kick = Instruction::new(0x0c60_0009, 0x0200_0000);
    let c = &mut vm.clusters[0];
    c.global_sram
        .load_imem("test", &encode_stream(&[kick]))
        .unwrap();
    c.global_core.regs[4] = LOCAL_CORE_KICK_MMIO_BASE;
    c.global_core.regs[8] = 2;
    vm.step_global_core(
        0,
        &LatencyCalibration::default(),
        1.0,
        1,
        StepSinks {
            legacy: None,
            native: None,
        },
    )
    .unwrap();
    assert_eq!(vm.clusters[0].barrier.local_kicked_mask, 1);
}

#[test]
fn vm_guard_follows_reachable_control_flow() {
    for guarded in [Instruction::fence(), Instruction::dma_sync(0)] {
        let mut words = [
            guarded,
            Instruction::branch(0, 32),
            Instruction::halt(),
            Instruction::zero_pad(),
            Instruction::branch_eq(1, 1, 0),
            Instruction::halt(),
        ];
        assert!(matches!(
            run_local(&words), Err(SimError::UnsupportedSubOp { pc: 0, detail, .. })
            if detail.contains("counted loop")
        ));
        words[1] = Instruction::branch(0, 40);
        run_local(&words).unwrap();
    }
}

/// Run one or two GEMM passes of one K tile each. Each pass is `regs[0]`, `regs[9]` and the
/// weight bits of `regs[6]`; `r63` and the row count hold for all.
fn run_mac(passes: &[(u32, u32, u32)], rows: u32, r63: u32, flags: u8) -> Result<(), SimError> {
    run_mac_columns(passes, rows, 1, r63, flags)
}

fn run_mac_columns(
    passes: &[(u32, u32, u32)],
    rows: u32,
    columns: u32,
    r63: u32,
    flags: u8,
) -> Result<(), SimError> {
    let mut words = vec![
        Instruction::movi(51, 1),
        Instruction::movi(54, 64 * passes.len() as u32),
        Instruction::movi(58, mxcc_isa::SRAM_ACT_1A),
        Instruction::movi(59, mxcc_isa::SRAM_ACT_2A),
        Instruction::movi(60, 64),
        Instruction::movi(61, 64),
        Instruction::movi(63, r63),
        Instruction::movi(2, rows),
        Instruction::movi(3, columns),
        Instruction::movi(5, 64 * passes.len() as u32),
    ];
    for (i, &(reg0, reg9, reg6)) in passes.iter().enumerate() {
        words.extend([
            Instruction::movi(6, reg0),
            Instruction::movi(7, i as u32),
            Instruction::movi(8, reg6),
            Instruction::movi(9, reg9),
            Instruction::movi(50, u32::from(i + 1 == passes.len())),
            Instruction::mac_exec_10([6, 2, 3, 7, 0, 5, 8, 0, 0, 9], flags),
        ]);
    }
    words.push(Instruction::halt());
    run_local(&words)
}

#[test]
fn input_shifts_run_only_in_measured_forms() {
    const W4: u32 = 0x4000;
    const W2: u32 = 0x8000;
    let refused = |result: Result<(), SimError>| match result {
        Err(SimError::UnsupportedSubOp { detail, .. }) => {
            detail.contains("never ran") || detail.contains("unsupported MAC_EXEC regs[9]")
        }
        _ => false,
    };
    // A8 shift: the second and last pass of W2 with O8 output, one row, shift 1, 2, 4 or 8.
    let a8 = |shift: u32, w: u32, rows, r63, flags| {
        let reg0 = if r63 == 0 { 0 } else { 0x1000 };
        run_mac(&[(reg0, 0, w), (reg0, shift << 11, w)], rows, r63, flags)
    };
    for shift in [1, 2, 4, 8] {
        a8(shift, W2, 1, 0, 0).unwrap();
    }
    for shift in [3, 5, 9, 16] {
        assert!(refused(a8(shift, W2, 1, 0, 0)), "shift {shift}");
    }
    assert!(refused(a8(2, W4, 1, 0, 0)));
    assert!(refused(a8(2, 0, 1, 0, 0)));
    assert!(refused(a8(2, W2, 2, 0, 0)));
    assert!(refused(a8(2, W2, 1, 0x1_0000, 0)));
    assert!(refused(a8(2, W2, 1, 0, 1)));
    // Not on the first pass, nor on a third.
    assert!(refused(run_mac(&[(0, 2 << 11, W2), (0, 0, W2)], 1, 0, 0)));
    let third = [(0, 0, W2), (0, 0, W2), (0, 2 << 11, W2)];
    assert!(refused(run_mac(&third, 1, 0, 0)));

    // A16 shift: the same value on every pass of a chain, W8 or W4 with O16 output.
    let a16 = |first: u32, second: u32, w: u32| {
        let pass = |shift: u32| (0x3000, 0x1_0080 | shift << 11, w);
        run_mac(&[pass(first), pass(second)], 1, 0x1_0001, 0)
    };
    a16(2, 2, 0).unwrap();
    a16(2, 2, W4).unwrap();
    assert!(refused(a16(2, 2, W2)));
    assert!(refused(a16(2, 4, 0)));
    assert!(refused(a16(3, 3, 0)));
    assert!(refused(run_mac(&[(0x3000, 0x1_1080, 0)], 1, 0x1_0001, 0)));

    // Shift table: 8 rows of W4 A8 with one K tile in one pass, O16 output.
    run_mac(&[(0x5002, 0, W4)], 8, 8 << 16, 0).unwrap();
    assert!(refused(run_mac(&[(0x5002, 0, W4)], 4, 4 << 16, 0)));
    assert!(refused(run_mac_columns(
        &[(0x5002, 0, W4)],
        8,
        2,
        8 << 16,
        0
    )));
    assert!(refused(run_mac(&[(0x5002, 0, 0)], 8, 8 << 16, 0)));
    assert!(refused(run_mac(&[(0x4002, 0, W4)], 8, 0, 0)));
    assert!(refused(run_mac(&[(0x5002, 0, W4); 2], 8, 8 << 16, 0)));
}

/// Run VEC 0x18 over 16-bit pixels `x[k][c]` and return what it wrote: `record`, `r63`, W, H, row
/// step in lines, output step, kernel word. Tap `k` of lane `c` is 1 for `k == c % taps`, else 0,
/// and the record passes `x` on for O16 and `x / 4` for O8.
fn run_wide_vec(
    [record, r63, w, h, step, out_step, kernel]: [u32; 7],
    inline_table: bool,
) -> Result<[u8; 128], SimError> {
    let taps = (w * h) as usize;
    let mut lut = vec![0u8; 512 + 64 * taps];
    lut[192..256].fill(1);
    lut[320..384].fill(1);
    lut[496] = if record & 0x1000 != 0 { 15 } else { 9 } | u8::from(inline_table) << 7;
    let words = [
        Instruction::movi(10, record),
        Instruction::movi(2, w),
        Instruction::movi(3, h),
        Instruction::movi(4, mxcc_isa::SRAM_ACT_1A),
        Instruction::movi(5, mxcc_isa::SRAM_ACT_2A),
        Instruction::movi(6, step),
        Instruction::movi(7, out_step),
        Instruction::movi(9, kernel),
        Instruction::movi(63, r63),
        Instruction::vec_exec_10([10, 2, 3, 4, 5, 6, 7, 0, 9, 0], 0x18),
        Instruction::halt(),
    ];
    let mut vm = AriesVm::new(VmConfig::default())?;
    let sram = &mut vm.clusters[0].local_srams[0];
    for k in 0..taps {
        lut[512 + 64 * k..][..64]
            .iter_mut()
            .enumerate()
            .for_each(|(c, tap)| *tap = u8::from(c % taps == k));
        let line = if h == 1 { k as u32 } else { k as u32 * step };
        let at = mxcc_isa::SRAM_ACT_1A + 64 * line;
        // The high plane is 1 on odd taps, the low plane is 4 * k - 64.
        sram.write("test", at, &[(k % 2) as u8; 64])?;
        sram.write(
            "test",
            at + 64 * (r63 & 0xffff),
            &[(4 * k) as u8 ^ 0xc0; 64],
        )?;
    }
    sram.write("test", mxcc_isa::SRAM_LUT_BASE, &lut)?;
    sram.load_imem("test", &encode_stream(&words))?;
    vm.clusters[0].local_cores[0].state = CoreRunState::Running;
    vm.run_scheduler(LatencyExecMode::Single, &mut Vec::new(), None)?;
    let mut out = [0; 128];
    vm.clusters[0].local_srams[0].read("test", mxcc_isa::SRAM_ACT_2A, &mut out)?;
    Ok(out)
}

#[test]
fn vec_windows_over_16_bit_pixels_match_the_measured_forms() {
    let down = |record, r63, n: u32| [record, r63, 1, n, 64, 1, (n - 1) << 16];
    let row = [0x2000, 8, 8, 1, 8, 1, 7 << 24];
    let pixel = |k: usize| 256 * (k as i32 % 2) + i32::from(((4 * k) as u8 ^ 0xc0) as i8);
    for form in [row, down(0x2000, 1, 8)] {
        let out = run_wide_vec(form, false).unwrap();
        for (c, &lane) in out[..64].iter().enumerate() {
            assert_eq!(
                i32::from(lane as i8),
                pixel(c % 8) / 4,
                "{form:x?} lane {c}"
            );
        }
        assert_eq!(out[64..], [0; 64]);
    }
    for n in [2, 8, 16, 32] {
        let out = run_wide_vec(down(0x3000, 0x1_0001, n), false).unwrap();
        let (high, low) = out.split_at(64);
        for (c, (&high, &low)) in high.iter().zip(low).enumerate() {
            let got = 256 * i32::from(high as i8) + i32::from(low as i8);
            assert_eq!(got, pixel(c % n as usize), "{n} taps, lane {c}");
        }
    }

    let refused = |form: [u32; 7], inline_table| {
        let err = run_wide_vec(form, inline_table).unwrap_err().to_string();
        assert!(err.contains("never ran"), "{form:x?}: {err}");
    };
    refused(row, true);
    refused(down(0x2000, 1, 8), true);
    refused([0x2000, 16, 16, 1, 16, 1, 15 << 24], false);
    refused([0x2000, 9, 8, 1, 8, 1, 7 << 24], false);
    refused([0x2000, 8, 8, 1, 8, 1, 3 << 24 | 7 << 8], false);
    refused(down(0x2000, 1, 16), false);
    refused(down(0x3000, 0x1_0001, 4), false);
    refused(down(0x3000, 0x2_0001, 8), false);
    refused(down(0x3000, 1, 8), false);
    refused([0x3000, 0x1_0001, 1, 8, 32, 1, 7 << 16], false);
    refused([0x3000, 0x1_0001, 1, 8, 64, 2, 7 << 16], false);
    refused([0x3000, 0x1_0001, 1, 8, 64, 1, 7 << 16 | 1], false);
}
