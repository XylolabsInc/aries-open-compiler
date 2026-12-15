// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! SSA graph IR, ONNX frontend lowering, static shape inference, and fusion passes.

pub mod from_onnx;
pub mod ir;
mod spatial;
pub use spatial::Spatial;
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

    #[test]
    fn constant_relu6_and_bad_depthwise_group() {
        let mut m = load_bytes(&generate_synthetic_onnx("inverted").unwrap()).unwrap();
        let mut graph = from_onnx(&m).unwrap();
        optimize(&mut graph).unwrap();
        assert!(matches!(
            graph.nodes[0].op,
            Op::Conv2d {
                act: FusedAct::Clip { min: 0., max: 6. },
                groups: 2,
                ..
            }
        ));
        m.nodes[0]
            .attrs
            .insert("group".into(), mxcc_onnx::AttrValue::Int(3));
        assert!(from_onnx(&m).is_err());
        m.nodes[0]
            .attrs
            .insert("group".into(), mxcc_onnx::AttrValue::Int(2));
        m.initializers.remove("hi");
        assert!(from_onnx(&m).is_err());
    }
}
