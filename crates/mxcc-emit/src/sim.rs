// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Compatibility facade forwarding host simulation APIs to the standalone `mxcc-sim` crate.

pub use mxcc_sim::{
    AriesVm, SimError, SimOutput, SimTensor, VmConfig, VmMode, VmOutputTensor, VmRunResult,
    load_sim_plan, requant_post_mac_with_legacy, runtime_order, simulate_mxq, simulate_outputs,
};

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_quant::ARIES_POST_MAC_SHIFT_OFFSET;

    #[test]
    fn signed_requantization_uses_both_stripes_and_rounds_ties_away() {
        let p = mxcc_quant::PostMacChannelParam {
            bias_i24: 0,
            mult_pos: 32768,
            mult_neg: 49152,
            shift_hi: 1,
            shift_lo: 0,
            base_shift_hw: ARIES_POST_MAC_SHIFT_OFFSET as u8,
        };
        assert_eq!(requant_post_mac_with_legacy(1, p, 0, false), 1);
        assert_eq!(requant_post_mac_with_legacy(-1, p, 0, false), 0);
        assert_eq!(requant_post_mac_with_legacy(-4, p, 0, false), -2);
        assert_eq!(requant_post_mac_with_legacy(-1000, p, 0, false), -128);
        assert_eq!(requant_post_mac_with_legacy(1000, p, 0, false), 127);
        assert_eq!(requant_post_mac_with_legacy(1, p, 0, true), 1);
        assert_eq!(requant_post_mac_with_legacy(-4, p, 0, true), -2);
    }

    #[test]
    fn aries_vm_matches_sim_plan_bit_exact_across_synthetic_2layer_llama_subgraphs() {
        use crate::llm::{
            CompileLlmOptions, LlamaConfig, SyntheticLlamaModel, compile_llama_to_mxqpack,
        };
        use mxcc_calib::TensorF32;
        use mxcc_container::MxqFile;
        use mxcc_ext::MxqPackReader;

        let src = SyntheticLlamaModel::generate(LlamaConfig::synthetic_tiny(), 42);
        let opts = CompileLlmOptions::default();
        let (pack_bytes, summary) = compile_llama_to_mxqpack(&src, &opts, None).unwrap();
        assert_eq!(summary.subgraphs_emitted, 15);

        let reader = MxqPackReader::parse(&pack_bytes).unwrap();
        let mut tested = 0usize;
        for entry in &reader.manifest.entries {
            if !entry.name.ends_with(".mxq") {
                continue;
            }
            let raw = reader.read_entry(&entry.name).unwrap();
            let mxq = MxqFile::parse(&raw).unwrap();
            let ipt = &mxq.bundles[0].inputs[0];
            let k = ipt.logical_shape[2] as usize;
            let in_scale = ipt.scales[0];
            let x_i8: Vec<i8> = (0..k)
                .map(|i| (((i as i32 * 11 + tested as i32 * 7) % 41) - 20) as i8)
                .collect();

            let mut vm = AriesVm::new(VmConfig::default()).unwrap();
            let vm_res = vm.run_mxq_i8(&mxq, &[&x_i8]).unwrap();

            let x_f32: Vec<f32> = x_i8.iter().map(|&v| f32::from(v) * in_scale).collect();
            let plan_out = simulate_mxq(
                &mxq,
                &TensorF32 {
                    shape: vec![1, k],
                    data: x_f32,
                },
            )
            .unwrap();
            let out_scale = mxq.bundles[0].outputs[0].scales[0];
            let plan_i8: Vec<i8> = plan_out
                .data
                .iter()
                .map(|&v| (v / out_scale).round().clamp(-128.0, 127.0) as i8)
                .collect();

            assert_eq!(
                vm_res.outputs[0].data_i8, plan_i8,
                "LLM subgraph {} VM vs SimPlan max_err != 0",
                entry.name
            );
            tested += 1;
        }
        assert_eq!(tested, 15);
    }
}
