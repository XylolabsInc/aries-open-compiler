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
