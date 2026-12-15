// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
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

    for inp in &model.inputs {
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

        let (op, inputs) =
            match n.op_type.as_str() {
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
                    let min = if n.inputs.len() > 1 && !n.inputs[1].is_empty() {
                        model
                            .initializers
                            .get(&n.inputs[1])
                            .and_then(|t| t.f32_data.first().copied())
                            .unwrap_or(f32::NEG_INFINITY)
                    } else {
                        attr_float(n, "min", f32::NEG_INFINITY)
                    };
                    let max = if n.inputs.len() > 2 && !n.inputs[2].is_empty() {
                        model
                            .initializers
                            .get(&n.inputs[2])
                            .and_then(|t| t.f32_data.first().copied())
                            .unwrap_or(f32::INFINITY)
                    } else {
                        attr_float(n, "max", f32::INFINITY)
                    };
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
                    let st = attr_ints(n, "strides").unwrap_or_else(|| ks.clone());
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
                    let st = attr_ints(n, "strides").unwrap_or_else(|| ks.clone());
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
                            .unwrap_or_else(|| vec![-1])
                    } else {
                        vec![-1]
                    };
                    let keepdims = attr_int(n, "keepdims", 1) != 0;
                    (Op::ReduceMean { axes, keepdims }, vec![a])
                }
                "Flatten" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let axis = attr_int(n, "axis", 1).max(0) as usize;
                    (Op::Flatten { axis }, vec![a])
                }
                "Reshape" => {
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    let target = model
                        .initializers
                        .get(&n.inputs[1])
                        .map(|t| t.i64_data.clone())
                        .unwrap_or_default();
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
                    let a = get_val(&n.inputs[0], &node_name, &mut graph, &mut name_to_val)?;
                    (Op::Identity, vec![a])
                }
                "Constant" => {
                    let wt = match n.attrs.get("value") {
                        Some(AttrValue::Tensor(t)) => to_weight(t),
                        _ => WeightTensor {
                            dims: vec![1],
                            data: vec![0.0],
                        },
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
        }
    }

    infer_shapes(&mut graph)?;
    Ok(graph)
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for i in 0..rank {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        out[rank - 1 - i] = da.max(db);
    }
    out
}

/// Static shape & layout inference over all nodes in topological order.
pub fn infer_shapes(graph: &mut Graph) -> Result<()> {
    for idx in 0..graph.nodes.len() {
        let node = graph.nodes[idx].clone();
        let out_ty = match &node.op {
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
                ..
            } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                if in_sh.len() != 4 {
                    return Err(IrError::ShapeError {
                        node: node.name,
                        message: format!("Conv2d expects 4D input, got {in_sh:?}"),
                    });
                }
                let (n, _c, h, w) = (in_sh[0], in_sh[1], in_sh[2], in_sh[3]);
                let (oc, kh, kw) = (weight.dims[0], weight.dims[2], weight.dims[3]);
                let eff_kh = dilations[0] * (kh - 1) + 1;
                let eff_kw = dilations[1] * (kw - 1) + 1;
                let oh = (h + pads[0] + pads[2] - eff_kh) / strides[0] + 1;
                let ow = (w + pads[1] + pads[3] - eff_kw) / strides[1] + 1;
                TensorType {
                    shape: vec![n, oc, oh, ow],
                    dtype: DType::F32,
                    layout: Layout::Nchw,
                }
            }
            Op::Linear { weight, .. } => {
                let mut sh = graph.value(node.inputs[0]).ty.shape.clone();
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
                let (n, c, h, w) = (in_sh[0], in_sh[1], in_sh[2], in_sh[3]);
                let oh = (h + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
                let ow = (w + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
                TensorType {
                    shape: vec![n, c, oh, ow],
                    dtype: DType::F32,
                    layout: Layout::Nchw,
                }
            }
            Op::GlobalAvgPool => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                TensorType {
                    shape: vec![in_sh[0], in_sh[1], 1, 1],
                    dtype: DType::F32,
                    layout: Layout::Nchw,
                }
            }
            Op::Flatten { axis } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                let d0: usize = in_sh[..(*axis).min(in_sh.len())].iter().product();
                let d1: usize = in_sh[(*axis).min(in_sh.len())..].iter().product();
                TensorType {
                    shape: vec![d0.max(1), d1.max(1)],
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::Reshape { target } => {
                let total = graph.value(node.inputs[0]).ty.numel();
                let mut out = vec![0usize; target.len()];
                let mut neg_idx = None;
                let mut known = 1usize;
                for (i, &d) in target.iter().enumerate() {
                    if d < 0 {
                        neg_idx = Some(i);
                    } else if d == 0 {
                        let v = graph.value(node.inputs[0]).ty.shape[i];
                        out[i] = v;
                        known *= v;
                    } else {
                        out[i] = d as usize;
                        known *= d as usize;
                    }
                }
                if let Some(ni) = neg_idx {
                    out[ni] = total / known.max(1);
                }
                TensorType {
                    shape: out,
                    dtype: DType::F32,
                    layout: Layout::RowMajor,
                }
            }
            Op::Transpose { perm } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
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
            Op::ReduceMean { axes, keepdims } => {
                let in_sh = &graph.value(node.inputs[0]).ty.shape;
                let rank = in_sh.len() as i64;
                let norm_axes: Vec<usize> = axes
                    .iter()
                    .map(|&a| (if a < 0 { a + rank } else { a }) as usize)
                    .collect();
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
                    shape: broadcast_shape(&a.shape, &b.shape),
                    dtype: DType::F32,
                    layout: a.layout,
                }
            }
            _ => graph.value(node.inputs[0]).ty.clone(),
        };
        graph.value_mut(node.output).ty = out_ty;
    }
    Ok(())
}
