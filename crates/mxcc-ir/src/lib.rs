// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SSA graph IR, ONNX frontend lowering, static shape inference, and fusion passes.

pub mod from_onnx;
pub mod ir;
pub mod passes;

pub use from_onnx::{IrError, Result, from_onnx, infer_shapes};
pub use ir::*;
pub use passes::{OptSummary, optimize};

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_onnx::{generate_synthetic_onnx, load_bytes};

    #[test]
    fn conv_bn_relu_fuses_cleanly() {
        let bytes = generate_synthetic_onnx("conv-bn-relu").expect("gen");
        let model = load_bytes(&bytes).expect("parse");
        let mut g = from_onnx(&model).expect("ir");
        let summary = optimize(&mut g).expect("opt");
        assert_eq!(summary.conv_bn_fused, 1);
        assert_eq!(summary.activations_fused, 1);
        assert!(matches!(
            g.nodes[0].op,
            Op::Conv2d {
                act: FusedAct::Relu,
                ..
            }
        ));
    }

    #[test]
    fn transformer_block_fuses_rmsnorm_gqa_swiglu() {
        let bytes = generate_synthetic_onnx("transformer").expect("gen");
        let model = load_bytes(&bytes).expect("parse");
        let mut g = from_onnx(&model).expect("ir");
        let summary = optimize(&mut g).expect("opt");
        assert_eq!(summary.rmsnorm_fused, 2);
        assert_eq!(summary.gqa_fused, 1);
        assert_eq!(summary.swiglu_fused, 1);
    }
}
