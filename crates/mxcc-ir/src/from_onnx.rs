// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! ONNX -> `mxcc-ir` lowering and static shape inference.

use std::collections::HashMap;

use mxcc_onnx::{AttrValue, OnnxModel, OnnxNode, OnnxTensor};
use thiserror::Error;

use crate::ir::*;

#[derive(Debug, Error)]
pub enum IrError {
    #[error("unsupported ONNX op {op_type:?} in node {node:?}")]
    UnsupportedOp { op_type: String, node: String },

    #[error("missing tensor {name:?} referenced by node {node:?}")]
    MissingTensor { name: String, node: String },

    #[error("shape inference error at node {node:?}: {message}")]
    ShapeError { node: String, message: String },
}

pub type Result<T> = std::result::Result<T, IrError>;

fn attr_int(n: &OnnxNode, key: &str, default: i64) -> i64 {
    match n.attrs.get(key) {
        Some(AttrValue::Int(v)) => *v,
        _ => default,
    }
}

fn attr_float(n: &OnnxNode, key: &str, default: f32) -> f32 {
    match n.attrs.get(key) {
        Some(AttrValue::Float(v)) => *v,
        _ => default,
    }
}

fn attr_ints(n: &OnnxNode, key: &str) -> Option<Vec<i64>> {
    match n.attrs.get(key) {
        Some(AttrValue::Ints(v)) => Some(v.clone()),
        _ => None,
    }
}

fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

fn to_weight(t: &OnnxTensor) -> WeightTensor {
    WeightTensor {
        dims: t.dims.clone(),
        data: t.f32_data.clone(),
    }
}

/// Convert a parsed `OnnxModel` into an SSA `Graph` and run static shape inference.
pub fn from_onnx(model: &OnnxModel) -> Result<Graph> {
    let mut graph = Graph {
        name: if model.graph_name.is_empty() {
            "model".to_string()
        } else {
            model.graph_name.clone()
        },
        opset: model.opset,
        values: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        nodes: Vec::new(),
    };

    let mut name_to_val: HashMap<String, ValueId> = HashMap::new();

    if model.inputs.len() != 1 || model.outputs.is_empty() {
        return Err(IrError::ShapeError {
            node: graph.name.clone(),
            message: "expected one data input and at least one output".into(),
        });
    }
    for inp in &model.inputs {
        if inp.dims.len() == 4 && inp.elem_type != mxcc_onnx::DTYPE_FLOAT {
            return Err(IrError::ShapeError {
                node: inp.name.clone(),
                message: "expected a float32 image input".into(),
            });
        }
        if inp.dims.is_empty()
            || inp
                .dims
                .iter()
                .try_fold(1u64, |size, &dim| size.checked_mul(dim.max(1) as u64))
                .is_none_or(|n| n > u32::MAX as u64)
        {
            return Err(IrError::ShapeError {
                node: inp.name.clone(),
                message: "invalid input size".into(),
            });
        }
        if inp.dims.iter().skip(1).any(|&d| d <= 0) || (inp.dims.len() == 4 && inp.dims[0] > 1) {
            return Err(IrError::ShapeError {
                node: inp.name.clone(),
                message: "expected static dimensions and batch one for NCHW".into(),
            });
        }
        let shape: Vec<usize> = inp
            .dims
            .iter()
            .map(|&d| if d <= 0 { 1 } else { d as usize })
            .collect();
        let layout = if shape.len() == 4 {
            Layout::Nchw
        } else {
            Layout::RowMajor
        };
        let vid = graph.add_value(
            inp.name.clone(),
            TensorType {
                shape,
                dtype: DType::F32,
                layout,
            },
        );
        name_to_val.insert(inp.name.clone(), vid);
        graph.inputs.push(vid);
    }

    let get_val = |name: &str,
                   node_name: &str,
                   graph: &mut Graph,
                   name_to_val: &mut HashMap<String, ValueId>|
     -> Result<ValueId> {
        if let Some(&vid) = name_to_val.get(name) {
            return Ok(vid);
        }
        if let Some(init) = model.initializers.get(name) {
            let wt = to_weight(init);
            let vid = graph.add_value(
                name.to_string(),
                TensorType {
                    shape: wt.dims.clone(),
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                },
            );
            graph.nodes.push(Node {
                name: format!("const_{name}"),
                op: Op::Constant(wt),
                inputs: vec![],
                output: vid,
            });
            name_to_val.insert(name.to_string(), vid);
            return Ok(vid);
        }
        Err(IrError::MissingTensor {
            name: name.to_string(),
            node: node_name.to_string(),
        })
    };

    for n in &model.nodes {
        let node_name = if n.name.is_empty() {
            format!("{}_{}", n.op_type, graph.nodes.len())
        } else {
            n.name.clone()
        };
        let out_name = n
            .outputs
            .first()
            .cloned()
            .unwrap_or_else(|| format!("{node_name}_out"));

        let invalid = |reason: &str| IrError::ShapeError {
            node: node_name.clone(),
            message: reason.into(),
        };
        let minimum = match n.op_type.as_str() {
            "BatchNormalization" => 5,
            "Conv" | "Gemm" | "MatMul" | "Reshape" | "Add" | "Mul" | "Sub" | "Div" | "Pow" => 2,
            "Constant" => 0,
            _ => 1,
        };
        if n.inputs.len() < minimum || n.outputs.is_empty() {
            return Err(invalid("missing required operator input or output"));
        }
        if matches!(n.op_type.as_str(), "Conv" | "MaxPool" | "AveragePool") {
            if let Some(AttrValue::String(padding)) = n.attrs.get("auto_pad")
                && !matches!(padding.as_str(), "NOTSET" | "VALID" | "")
            {
                return Err(invalid("expected explicit padding"));
            }
            for key in ["kernel_shape", "strides", "dilations", "pads"] {
                if let Some(v) = attr_ints(n, key)
                    && (v.len() != if key == "pads" { 4 } else { 2 }
                        || v.iter()
                            .any(|&x| x < i64::from(key != "pads") || x > u32::MAX as i64))
                {
                    return Err(invalid("invalid spatial attributes"));
                }
            }
            if attr_int(n, "group", 1) < 1
                || attr_int(n, "ceil_mode", 0) != 0
                || attr_int(n, "count_include_pad", 0) != 0
                || (n.op_type != "Conv"
                    && (attr_ints(n, "kernel_shape").is_none()
                        || attr_ints(n, "dilations").is_some_and(|v| v != [1, 1])))
            {
                return Err(invalid("unsupported group or pool attributes"));
            }
        }
        if n.op_type == "Split" {
            let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
            if !matches!(attr_int(n, "axis", 0), 1 | -3) {
                return Err(invalid("only NCHW channel Split is supported"));
            }
            let sizes = attr_ints(n, "split")
                .or_else(|| {
                    n.inputs
                        .get(1)
                        .and_then(|name| model.initializers.get(name))
                        .map(|t| t.i64_data.clone())
                })
                .ok_or_else(|| invalid("Split needs constant lengths"))?;
            if sizes.len() != n.outputs.len() || sizes.iter().any(|&v| v < 1) {
                return Err(invalid("invalid Split lengths"));
            }
            let total = sizes
                .iter()
                .try_fold(0usize, |n, &v| n.checked_add(v as usize))
                .ok_or_else(|| invalid("Split length overflow"))?;
            let mut start = 0;
            for (name, size) in n.outputs.iter().zip(sizes) {
                let end = start + size as usize;
                let output = graph.add_value(name.clone(), graph.value(x).ty.clone());
                graph.nodes.push(Node {
                    name: format!("{node_name}_{start}"),
                    op: Op::Spatial(crate::Spatial::ChannelSlice { start, end, total }),
                    inputs: vec![x],
                    output,
                });
                name_to_val.insert(name.clone(), output);
                start = end;
            }
            continue;
        }
        let (op, inputs) =
            match n.op_type.as_str() {
                "Concat" => {
                    if !matches!(attr_int(n, "axis", 0), 1 | -3) {
                        return Err(invalid("only NCHW channel Concat is supported"));
                    }
                    let inputs = n
                        .inputs
                        .iter()
                        .map(|name| get_val(name, &node_name, &mut graph, &mut name_to_val))
                        .collect::<Result<_>>()?;
                    (Op::Spatial(crate::Spatial::ConcatChannels), inputs)
                }
                "Resize" => {
                    let input = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let text = |key: &str| match n.attrs.get(key) {
                        Some(AttrValue::String(s)) => s.as_str(),
                        _ => "",
                    };
                    if text("mode") != "nearest"
                        || text("coordinate_transformation_mode") != "asymmetric"
                        || text("nearest_mode") != "floor"
                    {
                        return Err(invalid("expected asymmetric nearest Resize with floor"));
                    }
                    let Some(&[1., 1., y, x]) = n
                        .inputs
                        .get(2)
                        .and_then(|k| model.initializers.get(k))
                        .map(|t| t.f32_data.as_slice())
                    else {
                        return Err(invalid("expected constant spatial Resize scales"));
                    };
                    if [y, x]
                        .iter()
                        .any(|&v| v < 1. || v.fract() != 0. || v > u32::MAX as f32)
                    {
                        return Err(invalid("expected positive integer Resize factors"));
                    }
                    (
                        Op::Spatial(crate::Spatial::Nearest {
                            y: y as usize,
                            x: x as usize,
                        }),
                        vec![input],
                    )
                }
                "Conv" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let w_init = model.initializers.get(&n.inputs[1]).ok_or_else(|| {
                        IrError::MissingTensor {
                            name: n.inputs[1].clone(),
                            node: node_name.clone(),
                        }
                    })?;
                    let bias = if n.inputs.len() > 2 && !n.inputs[2].is_empty() {
                        Some(
                            model
                                .initializers
                                .get(&n.inputs[2])
                                .ok_or_else(|| IrError::MissingTensor {
                                    name: n.inputs[2].clone(),
                                    node: node_name.clone(),
                                })?
                                .f32_data
                                .clone(),
                        )
                    } else {
                        None
                    };
                    let st = attr_ints(n, "strides").unwrap_or_else(|| vec![1, 1]);
                    let pd = attr_ints(n, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
                    let dl = attr_ints(n, "dilations").unwrap_or_else(|| vec![1, 1]);
                    let groups = attr_int(n, "group", 1).max(1) as usize;
                    (
                        Op::Conv2d {
                            weight: to_weight(w_init),
                            bias,
                            strides: [st[0] as usize, *st.get(1).unwrap_or(&st[0]) as usize],
                            pads: [
                                pd[0] as usize,
                                *pd.get(1).unwrap_or(&0) as usize,
                                *pd.get(2).unwrap_or(&pd[0]) as usize,
                                *pd.get(3).unwrap_or(&pd[1]) as usize,
                            ],
                            dilations: [dl[0] as usize, *dl.get(1).unwrap_or(&dl[0]) as usize],
                            groups,
                            act: FusedAct::None,
                        },
                        vec![x],
                    )
                }
                "Gemm" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let w_init = model.initializers.get(&n.inputs[1]).ok_or_else(|| {
                        IrError::MissingTensor {
                            name: n.inputs[1].clone(),
                            node: node_name.clone(),
                        }
                    })?;
                    if attr_int(n, "transA", 0) != 0 || w_init.dims.len() != 2 {
                        return Err(invalid("Gemm requires transA=0 and a matrix initializer"));
                    }
                    let trans_b = attr_int(n, "transB", 0) != 0;
                    let alpha = attr_float(n, "alpha", 1.0);
                    let beta = attr_float(n, "beta", 1.0);
                    let (oc, ic, mut w_data) = if trans_b {
                        (w_init.dims[0], w_init.dims[1], w_init.f32_data.clone())
                    } else {
                        let rows = w_init.dims[0];
                        let cols = w_init.dims[1];
                        (cols, rows, transpose_2d(&w_init.f32_data, rows, cols))
                    };
                    if (alpha - 1.0).abs() > 1e-7 {
                        for v in &mut w_data {
                            *v *= alpha;
                        }
                    }
                    let bias = if n.inputs.len() > 2 && !n.inputs[2].is_empty() {
                        let mut b = model
                            .initializers
                            .get(&n.inputs[2])
                            .ok_or_else(|| IrError::MissingTensor {
                                name: n.inputs[2].clone(),
                                node: node_name.clone(),
                            })?
                            .f32_data
                            .clone();
                        if (beta - 1.0).abs() > 1e-7 {
                            for v in &mut b {
                                *v *= beta;
                            }
                        }
                        Some(b)
                    } else {
                        None
                    };
                    (
                        Op::Linear {
                            weight: WeightTensor {
                                dims: vec![oc, ic],
                                data: w_data,
                            },
                            bias,
                            act: FusedAct::None,
                        },
                        vec![x],
                    )
                }
                "MatMul" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    if let Some(w_init) = model.initializers.get(&n.inputs[1])
                        && w_init.dims.len() == 2
                    {
                        // ONNX MatMul(x, W[IC, OC]) -> Linear(weight[OC, IC])
                        let ic = w_init.dims[0];
                        let oc = w_init.dims[1];
                        let w_t = transpose_2d(&w_init.f32_data, ic, oc);
                        (
                            Op::Linear {
                                weight: WeightTensor {
                                    dims: vec![oc, ic],
                                    data: w_t,
                                },
                                bias: None,
                                act: FusedAct::None,
                            },
                            vec![a],
                        )
                    } else {
                        let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                        (Op::MatMul, vec![a, b])
                    }
                }
                "BatchNormalization" => {
                    if attr_int(n, "training_mode", 0) != 0 {
                        return Err(invalid("training BatchNormalization is unsupported"));
                    }
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let get_init = |idx: usize| -> Result<Vec<f32>> {
                        Ok(model
                            .initializers
                            .get(&n.inputs[idx])
                            .ok_or_else(|| IrError::MissingTensor {
                                name: n.inputs[idx].clone(),
                                node: node_name.clone(),
                            })?
                            .f32_data
                            .clone())
                    };
                    (
                        Op::BatchNorm {
                            scale: get_init(1)?,
                            bias: get_init(2)?,
                            mean: get_init(3)?,
                            var: get_init(4)?,
                            eps: attr_float(n, "epsilon", 1e-5),
                        },
                        vec![x],
                    )
                }
                "Relu" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Relu, vec![x])
                }
                "Clip" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let bound = |i: usize, key: &str, default: f32| -> Result<f32> {
                        let Some(name) = n.inputs.get(i).filter(|s| !s.is_empty()) else {
                            return Ok(attr_float(n, key, default));
                        };
                        match model.initializers.get(name).map(|t| t.f32_data.as_slice()) {
                            Some([v]) => Ok(*v),
                            _ => Err(invalid("Clip requires static scalar bounds")),
                        }
                    };
                    // Finite sentinels survive the JSON/MessagePack plan round trip.
                    let min = bound(1, "min", f32::MIN)?;
                    let max = bound(2, "max", f32::MAX)?;
                    let min = if min == f32::NEG_INFINITY {
                        f32::MIN
                    } else {
                        min
                    };
                    let max = if max == f32::INFINITY { f32::MAX } else { max };
                    if !min.is_finite() || !max.is_finite() || min > max {
                        return Err(invalid("invalid Clip interval"));
                    }
                    (Op::Clip { min, max }, vec![x])
                }
                "Gelu" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Gelu, vec![x])
                }
                "Silu" | "Swish" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Silu, vec![x])
                }
                "Sigmoid" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Sigmoid, vec![x])
                }
                "Softmax" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (
                        Op::Softmax {
                            axis: attr_int(n, "axis", -1) as i32,
                        },
                        vec![x],
                    )
                }
                "MaxPool" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let ks = attr_ints(n, "kernel_shape").unwrap_or_else(|| vec![2, 2]);
                    let st = attr_ints(n, "strides").unwrap_or_else(|| vec![1, 1]);
                    let pd = attr_ints(n, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
                    (
                        Op::MaxPool2d {
                            kernel: [ks[0] as usize, *ks.get(1).unwrap_or(&ks[0]) as usize],
                            strides: [st[0] as usize, *st.get(1).unwrap_or(&st[0]) as usize],
                            pads: [
                                pd[0] as usize,
                                *pd.get(1).unwrap_or(&0) as usize,
                                *pd.get(2).unwrap_or(&pd[0]) as usize,
                                *pd.get(3).unwrap_or(&pd[1]) as usize,
                            ],
                        },
                        vec![x],
                    )
                }
                "AveragePool" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let ks = attr_ints(n, "kernel_shape").unwrap_or_else(|| vec![2, 2]);
                    let st = attr_ints(n, "strides").unwrap_or_else(|| vec![1, 1]);
                    let pd = attr_ints(n, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
                    (
                        Op::AvgPool2d {
                            kernel: [ks[0] as usize, *ks.get(1).unwrap_or(&ks[0]) as usize],
                            strides: [st[0] as usize, *st.get(1).unwrap_or(&st[0]) as usize],
                            pads: [
                                pd[0] as usize,
                                *pd.get(1).unwrap_or(&0) as usize,
                                *pd.get(2).unwrap_or(&pd[0]) as usize,
                                *pd.get(3).unwrap_or(&pd[1]) as usize,
                            ],
                        },
                        vec![x],
                    )
                }
                "GlobalAveragePool" => {
                    let x = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::GlobalAvgPool, vec![x])
                }
                "Add" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Add, vec![a, b])
                }
                "Sub" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Sub, vec![a, b])
                }
                "Mul" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Mul, vec![a, b])
                }
                "Div" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Div, vec![a, b])
                }
                "Pow" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let b = get_val(&n.inputs[1], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Pow, vec![a, b])
                }
                "Sqrt" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Sqrt, vec![a])
                }
                "ReduceMean" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let axes = if let Some(ax) = attr_ints(n, "axes") {
                        ax
                    } else if n.inputs.len() > 1 {
                        model
                            .initializers
                            .get(&n.inputs[1])
                            .map(|t| t.i64_data.clone())
                            .ok_or_else(|| invalid("ReduceMean requires constant axes"))?
                    } else {
                        vec![]
                    };
                    let keepdims = attr_int(n, "keepdims", 1) != 0;
                    (Op::ReduceMean { axes, keepdims }, vec![a])
                }
                "Flatten" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let axis = usize::try_from(attr_int(n, "axis", 1))
                        .map_err(|_| invalid("negative Flatten axis is unsupported"))?;
                    (Op::Flatten { axis }, vec![a])
                }
                "Reshape" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let target = model
                        .initializers
                        .get(&n.inputs[1])
                        .map(|t| t.i64_data.clone())
                        .ok_or_else(|| invalid("Reshape requires a constant shape"))?;
                    if attr_int(n, "allowzero", 0) != 0 {
                        return Err(invalid("allowzero is unsupported"));
                    }
                    (Op::Reshape { target }, vec![a])
                }
                "Transpose" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let perm = attr_ints(n, "perm")
                        .unwrap_or_default()
                        .into_iter()
                        .map(|v| v as usize)
                        .collect();
                    (Op::Transpose { perm }, vec![a])
                }
                "Identity" | "Dropout" | "Cast" => {
                    if n.op_type == "Cast"
                        && attr_int(n, "to", 0) != i64::from(mxcc_onnx::DTYPE_FLOAT)
                    {
                        return Err(invalid("only Cast to float32 is supported"));
                    }
                    if n.op_type == "Dropout" && n.inputs.get(2).is_some_and(|s| !s.is_empty()) {
                        return Err(invalid("expected inference Dropout without training input"));
                    }
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Identity, vec![a])
                }
                "Constant" => {
                    let wt = match n.attrs.get("value") {
                        Some(AttrValue::Tensor(t)) => to_weight(t),
                        _ => return Err(invalid("missing Constant data")),
                    };
                    (Op::Constant(wt), vec![])
                }
                other => {
                    return Err(IrError::UnsupportedOp {
                        op_type: other.to_string(),
                        node: node_name,
                    });
                }
            };

        let out_id = graph.add_value(
            out_name.clone(),
            TensorType {
                shape: vec![],
                dtype: DType::F32,
                layout: Layout::RowMajor,
            },
        );
        name_to_val.insert(out_name, out_id);
        graph.nodes.push(Node {
            name: node_name,
            op,
            inputs,
            output: out_id,
        });
    }

    for out in &model.outputs {
        if let Some(&vid) = name_to_val.get(&out.name) {
            graph.outputs.push(vid);
        } else {
            return Err(IrError::MissingTensor {
                name: out.name.clone(),
                node: graph.name.clone(),
            });
        }
    }

    infer_shapes(&mut graph)?;
    // Some exports use ReduceMean over H and W in place of adaptive average pooling.
    let mut lowered = Vec::with_capacity(graph.nodes.len());
    for mut node in std::mem::take(&mut graph.nodes) {
        if let Op::ReduceMean { axes, keepdims } = &node.op
            && graph.value(node.inputs[0]).ty.shape.len() == 4
            && axes.len() == 2
            && axes.iter().any(|&a| matches!(a, 2 | -2))
            && axes.iter().any(|&a| matches!(a, 3 | -1))
        {
            if *keepdims {
                node.op = Op::GlobalAvgPool;
            } else {
                let mut ty = graph.value(node.output).ty.clone();
                ty.shape.extend([1, 1]);
                ty.layout = Layout::Nchw;
                let name = format!("{}_gap", node.name);
                let output = graph.add_value(name.clone(), ty);
                lowered.push(Node {
                    name,
                    op: Op::GlobalAvgPool,
                    inputs: node.inputs,
                    output,
                });
                node.inputs = vec![output];
                node.op = Op::Flatten { axis: 1 };
            }
        }
        lowered.push(node);
    }
    graph.nodes = lowered;
    Ok(graph)
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for i in 0..rank {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        if da != db && da != 1 && db != 1 {
            return None;
        }
        out[rank - 1 - i] = da.max(db);
    }
    Some(out)
}

/// Static shape & layout inference over all nodes in topological order.
pub fn infer_shapes(graph: &mut Graph) -> Result<()> {
    for idx in 0..graph.nodes.len() {
        let node = &graph.nodes[idx];
        let invalid = |message: &str| IrError::ShapeError {
            node: node.name.clone(),
            message: message.into(),
        };
        let extent = |d: usize, k: usize, l: usize, r: usize, s: usize| -> Result<usize> {
            d.checked_add(l)
                .and_then(|v| v.checked_add(r))
                .and_then(|v| v.checked_sub(k))
                .and_then(|v| v.checked_div(s))
                .map(|v| v + 1)
                .ok_or_else(|| invalid("invalid kernel, stride or spatial extent"))
        };
        let out_ty = match &node.op {
            Op::Spatial(op) => {
                let shapes: Vec<_> = node
                    .inputs
                    .iter()
                    .map(|&id| graph.value(id).ty.shape.as_slice())
                    .collect();
                TensorType {
                    shape: op
                        .shape(&shapes)
                        .ok_or_else(|| invalid("invalid channel split, concat or resize"))?,
                    dtype: DType::F32,
                    layout: Layout::Nchw,
                }
            }
            Op::Constant(w) => TensorType {
                shape: w.dims.clone(),
                dtype: DType::F32,
                layout: Layout::RowMajor,
            },
            Op::Conv2d {
                weight,
                strides,
                pads,
                dilations,
                groups,
                bias,
                ..
            } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                if in_sh.len() != 4 {
                    return Err(IrError::ShapeError {
                        node: node.name.clone(),
                        message: format!("Conv2d expects 4D input, got {in_sh:?}"),
                    });
                }
                if weight.dims.len() != 4
                    || weight.dims.contains(&0)
                    || *groups == 0
                    || weight.dims[1].checked_mul(*groups) != Some(in_sh[1])
                    || !weight.dims[0].is_multiple_of(*groups)
                    || bias.as_ref().is_some_and(|b| b.len() != weight.dims[0])
                {
                    return Err(invalid("invalid Conv weight, bias or group geometry"));
                }
                let (n, _c, h, w) = (in_sh[0], in_sh[1], in_sh[2], in_sh[3]);
                let (oc, kh, kw) = (weight.dims[0], weight.dims[2], weight.dims[3]);
                let eff_kh = dilations[0] * (kh - 1) + 1;
                let eff_kw = dilations[1] * (kw - 1) + 1;
                let oh = extent(h, eff_kh, pads[0], pads[2], strides[0])?;
                let ow = extent(w, eff_kw, pads[1], pads[3], strides[1])?;
                TensorType {
                    shape: vec![n, oc, oh, ow],
                    dtype: DType::F32,
                    layout: Layout::Nchw,
                }
            }
            Op::Linear { weight, bias, .. } => {
                let mut sh = graph.value(node.inputs[0]).ty.shape.clone();
                if weight.dims.len() != 2
                    || weight.dims.contains(&0)
                    || sh.last() != weight.dims.get(1)
                    || bias.as_ref().is_some_and(|b| b.len() != weight.dims[0])
                {
                    return Err(invalid("linear input, weight or bias mismatch"));
                }
                if let Some(last) = sh.last_mut() {
                    *last = weight.dims[0];
                }
                TensorType {
                    shape: sh,
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::SwiGlu { w_down, .. } => {
                let mut sh = graph.value(node.inputs[0]).ty.shape.clone();
                if let Some(last) = sh.last_mut() {
                    *last = w_down.dims[0];
                }
                TensorType {
                    shape: sh,
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::MatMul => {
                let a = &graph.value(node.inputs[0]).ty.shape;
                let b = &graph.value(node.inputs[1]).ty.shape;
                let mut sh = a.clone();
                if sh.len() >= 2 && b.len() >= 2 {
                    let last = sh.len() - 1;
                    sh[last] = b[b.len() - 1];
                }
                TensorType {
                    shape: sh,
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::GqaAttention { .. } => graph.value(node.inputs[0]).ty.clone(),
            Op::MaxPool2d {
                kernel,
                strides,
                pads,
            }
            | Op::AvgPool2d {
                kernel,
                strides,
                pads,
            } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                if in_sh.len() != 4 {
                    return Err(invalid("pool requires NCHW input"));
                }
                let (n, c, h, w) = (in_sh[0], in_sh[1], in_sh[2], in_sh[3]);
                let oh = extent(h, kernel[0], pads[0], pads[2], strides[0])?;
                let ow = extent(w, kernel[1], pads[1], pads[3], strides[1])?;
                TensorType {
                    shape: vec![n, c, oh, ow],
                    dtype: DType::F32,
                    layout: Layout::Nchw,
                }
            }
            Op::GlobalAvgPool => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                if in_sh.len() != 4 {
                    return Err(invalid("global pool requires NCHW input"));
                }
                TensorType {
                    shape: vec![in_sh[0], in_sh[1], 1, 1],
                    dtype: DType::F32,
                    layout: Layout::Nchw,
                }
            }
            Op::Flatten { axis } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                if *axis > in_sh.len() {
                    return Err(invalid("Flatten axis out of range"));
                }
                let d0: usize = in_sh[..*axis].iter().product();
                let d1: usize = in_sh[*axis..].iter().product();
                TensorType {
                    shape: vec![d0.max(1), d1.max(1)],
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::Reshape { target } => {
                let total = graph.value(node.inputs[0]).ty.numel();
                let input = &graph.value(node.inputs[0]).ty.shape;
                let mut out = Vec::with_capacity(target.len());
                let mut neg_idx = None;
                let mut known = 1usize;
                for (i, &d) in target.iter().enumerate() {
                    let size = match d {
                        -1 if neg_idx.is_none() => {
                            neg_idx = Some(i);
                            1
                        }
                        0 => *input
                            .get(i)
                            .ok_or_else(|| invalid("Reshape zero out of range"))?,
                        1.. => d as usize,
                        _ => return Err(invalid("invalid Reshape dimension")),
                    };
                    known = known
                        .checked_mul(size)
                        .ok_or_else(|| invalid("Reshape overflow"))?;
                    out.push(size);
                }
                if !total.is_multiple_of(known) || (neg_idx.is_none() && known != total) {
                    return Err(invalid("Reshape changes the element count"));
                }
                if let Some(i) = neg_idx {
                    out[i] = total / known;
                }
                TensorType {
                    shape: out,
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::Transpose { perm } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                if !perm.is_empty()
                    && (perm.len() != in_sh.len() || (0..in_sh.len()).any(|i| !perm.contains(&i)))
                {
                    return Err(invalid("invalid Transpose permutation"));
                }
                let out: Vec<usize> = if perm.is_empty() {
                    in_sh.iter().copied().rev().collect()
                } else {
                    perm.iter().map(|&p| in_sh[p]).collect()
                };
                TensorType {
                    shape: out,
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::BatchNorm {
                scale,
                bias,
                mean,
                var,
                ..
            } => {
                let ty = &graph.value(node.inputs[0]).ty;
                if ty.shape.len() != 4
                    || [scale, bias, mean, var]
                        .iter()
                        .any(|v| v.len() != ty.shape[1])
                {
                    return Err(invalid(
                        "expected NCHW BatchNormalization with channel parameters",
                    ));
                }
                ty.clone()
            }
            Op::ReduceMean { axes, keepdims } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                let rank = in_sh.len() as i64;
                let norm_axes: Vec<usize> = axes
                    .iter()
                    .map(|&a| (if a < 0 { a + rank } else { a }) as usize)
                    .collect();
                if norm_axes.is_empty() || norm_axes.iter().any(|&a| a >= in_sh.len()) {
                    return Err(invalid("ReduceMean requires explicit in-range axes"));
                }
                let mut out = Vec::new();
                for (i, &d) in in_sh.iter().enumerate() {
                    if norm_axes.contains(&i) {
                        if *keepdims {
                            out.push(1);
                        }
                    } else {
                        out.push(d);
                    }
                }
                TensorType {
                    shape: out,
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow => {
                let a = &graph.value(node.inputs[0]).ty;
                let b = &graph.value(node.inputs[1]).ty;
                TensorType {
                    shape: broadcast_shape(&a.shape, &b.shape)
                        .ok_or_else(|| invalid("incompatible broadcast dimensions"))?,
                    dtype: DType::F32,
                    layout: a.layout,
                }
            }
            _ => graph.value(node.inputs[0]).ty.clone(),
        };
        if out_ty
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .is_none_or(|n| n == 0 || n > u32::MAX as usize)
        {
            return Err(invalid("unsupported tensor size"));
        }
        graph.value_mut(node.output).ty = out_ty;
    }
    Ok(())
}
