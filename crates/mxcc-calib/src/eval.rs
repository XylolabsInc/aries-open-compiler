// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust FP32 reference graph evaluator and calibration observer.

use std::collections::HashMap;

use mxcc_ir::{FusedAct, Graph, Op, ValueId};
use mxcc_quant::{ActQuantMethod, compute_activation_scale};
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct TensorF32 {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[inline]
pub fn apply_fused_act(x: f32, act: FusedAct) -> f32 {
    match act {
        FusedAct::None => x,
        FusedAct::Relu => x.max(0.0),
        FusedAct::Clip { min, max } => x.clamp(min, max),
        FusedAct::Gelu => {
            let c = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
        }
        FusedAct::Silu => x / (1.0 + (-x).exp()),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_conv2d(
    x: &TensorF32,
    w_dims: &[usize],
    w_data: &[f32],
    bias: Option<&[f32]>,
    strides: [usize; 2],
    pads: [usize; 4],
    dilations: [usize; 2],
    groups: usize,
    act: FusedAct,
) -> TensorF32 {
    let (n, ic, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (oc, ic_g, kh, kw) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3]);
    let oc_g = oc / groups;
    let eff_kh = dilations[0] * (kh - 1) + 1;
    let eff_kw = dilations[1] * (kw - 1) + 1;
    let oh = (ih + pads[0] + pads[2] - eff_kh) / strides[0] + 1;
    let ow = (iw + pads[1] + pads[3] - eff_kw) / strides[1] + 1;

    let conv = crate::conv::ConvPlane {
        input: [ih, iw],
        output: [oh, ow],
        kernel: [kh, kw],
        strides,
        dilations,
        pads,
    };
    let mut out = vec![0.0f32; n * oc * oh * ow];
    let hw_out = oh * ow;

    out.par_chunks_mut(hw_out)
        .enumerate()
        .for_each(|(no_idx, plane)| {
            let b = no_idx / oc;
            let o = no_idx % oc;
            let g = o / oc_g;
            let ic_start = g * ic_g;
            let bval = bias.map(|bb| bb[o]).unwrap_or(0.0);
            let w_off_o = o * ic_g * kh * kw;

            let start = (b * ic + ic_start) * ih * iw;
            plane.fill(bval);
            conv.accumulate(
                &x.data[start..start + ic_g * ih * iw],
                &w_data[w_off_o..w_off_o + ic_g * kh * kw],
                plane,
            );
            for v in plane {
                *v = apply_fused_act(*v, act);
            }
        });

    TensorF32 {
        shape: vec![n, oc, oh, ow],
        data: out,
    }
}

fn eval_linear(
    x: &TensorF32,
    w_dims: &[usize],
    w_data: &[f32],
    bias: Option<&[f32]>,
    act: FusedAct,
) -> TensorF32 {
    let (oc, ic) = (w_dims[0], w_dims[1]);
    let rows = x.data.len() / ic;
    let mut out_shape = x.shape.clone();
    if let Some(last) = out_shape.last_mut() {
        *last = oc;
    }
    let mut out = vec![0.0f32; rows * oc];
    out.par_chunks_mut(oc).enumerate().for_each(|(r, row_out)| {
        let x_row = &x.data[r * ic..(r + 1) * ic];
        for o in 0..oc {
            let w_row = &w_data[o * ic..(o + 1) * ic];
            let mut acc = bias.map(|b| b[o]).unwrap_or(0.0);
            for k in 0..ic {
                acc += x_row[k] * w_row[k];
            }
            row_out[o] = apply_fused_act(acc, act);
        }
    });
    TensorF32 {
        shape: out_shape,
        data: out,
    }
}

fn eval_matmul(a: &TensorF32, b: &TensorF32) -> TensorF32 {
    let rank = a.shape.len();
    let m = a.shape[rank - 2];
    let k = a.shape[rank - 1];
    let n = b.shape[b.shape.len() - 1];
    let batch: usize = a.shape[..rank - 2].iter().product::<usize>().max(1);
    let b_batch: usize = b.shape[..b.shape.len() - 2]
        .iter()
        .product::<usize>()
        .max(1);
    let mut out_shape = a.shape[..rank - 2].to_vec();
    out_shape.push(m);
    out_shape.push(n);
    let mut out = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        let a_off = bi * m * k;
        let b_off = (bi % b_batch) * k * n;
        let o_off = bi * m * n;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a.data[a_off + i * k + p] * b.data[b_off + p * n + j];
                }
                out[o_off + i * n + j] = acc;
            }
        }
    }
    TensorF32 {
        shape: out_shape,
        data: out,
    }
}

fn eval_broadcast_binop(a: &TensorF32, b: &TensorF32, f: impl Fn(f32, f32) -> f32) -> TensorF32 {
    let rank = a.shape.len().max(b.shape.len());
    let mut out_shape = vec![1usize; rank];
    let mut a_ext = vec![1usize; rank];
    let mut b_ext = vec![1usize; rank];
    for i in 0..rank {
        if i < a.shape.len() {
            a_ext[rank - 1 - i] = a.shape[a.shape.len() - 1 - i];
        }
        if i < b.shape.len() {
            b_ext[rank - 1 - i] = b.shape[b.shape.len() - 1 - i];
        }
        out_shape[rank - 1 - i] = a_ext[rank - 1 - i].max(b_ext[rank - 1 - i]);
    }
    let total: usize = out_shape.iter().product::<usize>().max(1);
    let mut a_str = vec![0usize; rank];
    let mut b_str = vec![0usize; rank];
    let mut sa = 1usize;
    let mut sb = 1usize;
    for i in (0..rank).rev() {
        a_str[i] = if a_ext[i] == 1 { 0 } else { sa };
        b_str[i] = if b_ext[i] == 1 { 0 } else { sb };
        sa *= a_ext[i];
        sb *= b_ext[i];
    }

    let mut out = vec![0.0f32; total];
    for (idx, slot) in out.iter_mut().enumerate().take(total) {
        let mut rem = idx;
        let mut ai = 0usize;
        let mut bi = 0usize;
        for d in (0..rank).rev() {
            let coord = rem % out_shape[d];
            rem /= out_shape[d];
            ai += coord * a_str[d];
            bi += coord * b_str[d];
        }
        *slot = f(a.data[ai], b.data[bi]);
    }
    TensorF32 {
        shape: out_shape,
        data: out,
    }
}

/// Evaluate an `mxcc-ir::Graph` in FP32 and return all intermediate `ValueId` tensors.
pub fn eval_graph_f32(
    graph: &Graph,
    inputs: &HashMap<ValueId, TensorF32>,
) -> Result<HashMap<ValueId, TensorF32>, String> {
    let mut env = inputs.clone();

    for node in &graph.nodes {
        let get = |i: usize| -> Result<&TensorF32, String> {
            let vid = node.inputs[i];
            env.get(&vid)
                .ok_or_else(|| format!("missing value {vid:?} for node {}", node.name))
        };

        let out = match &node.op {
            Op::Constant(wt) => TensorF32 {
                shape: wt.dims.clone(),
                data: wt.data.clone(),
            },
            Op::Identity => get(0)?.clone(),
            Op::Spatial(op) => {
                let tensors = (0..node.inputs.len())
                    .map(get)
                    .collect::<Result<Vec<_>, _>>()?;
                let inputs: Vec<_> = tensors
                    .iter()
                    .map(|t| (t.shape.as_slice(), t.data.as_slice()))
                    .collect();
                TensorF32 {
                    shape: graph.value(node.output).ty.shape.clone(),
                    data: op.apply(&inputs, |_, v| v)?,
                }
            }
            Op::Conv2d {
                weight,
                bias,
                strides,
                pads,
                dilations,
                groups,
                act,
            } => eval_conv2d(
                get(0)?,
                &weight.dims,
                &weight.data,
                bias.as_deref(),
                *strides,
                *pads,
                *dilations,
                *groups,
                *act,
            ),
            Op::Linear { weight, bias, act } => {
                eval_linear(get(0)?, &weight.dims, &weight.data, bias.as_deref(), *act)
            }
            Op::MatMul => eval_matmul(get(0)?, get(1)?),
            Op::BatchNorm {
                scale,
                bias,
                mean,
                var,
                eps,
            } => {
                let x = get(0)?;
                let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let mut data = x.data.clone();
                for bi in 0..n {
                    for ch in 0..c {
                        let f = scale[ch] / (var[ch] + eps).sqrt();
                        let off = (bi * c + ch) * h * w;
                        for k in 0..h * w {
                            data[off + k] = (data[off + k] - mean[ch]) * f + bias[ch];
                        }
                    }
                }
                TensorF32 {
                    shape: x.shape.clone(),
                    data,
                }
            }
            Op::LayerNorm { gamma, beta, eps } => {
                let x = get(0)?;
                let d = *x.shape.last().unwrap_or(&1);
                let mut data = vec![0.0f32; x.data.len()];
                for (r, row) in x.data.chunks_exact(d).enumerate() {
                    let mean = row.iter().sum::<f32>() / d as f32;
                    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                    let inv = 1.0 / (var + eps).sqrt();
                    for j in 0..d {
                        let b = beta.as_ref().map(|bb| bb[j]).unwrap_or(0.0);
                        data[r * d + j] = (row[j] - mean) * inv * gamma[j] + b;
                    }
                }
                TensorF32 {
                    shape: x.shape.clone(),
                    data,
                }
            }
            Op::RmsNorm { gamma, eps } => {
                let x = get(0)?;
                let d = *x.shape.last().unwrap_or(&1);
                let mut data = vec![0.0f32; x.data.len()];
                for (r, row) in x.data.chunks_exact(d).enumerate() {
                    let ms = row.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                    let denom = (ms + eps).sqrt();
                    for j in 0..d {
                        data[r * d + j] = (row[j] / denom) * gamma[j];
                    }
                }
                TensorF32 {
                    shape: x.shape.clone(),
                    data,
                }
            }
            Op::RoPE { head_dim, theta } => {
                let x = get(0)?;
                let mut data = x.data.clone();
                let half = head_dim / 2;
                let seq = x
                    .shape
                    .get(x.shape.len().saturating_sub(2))
                    .copied()
                    .unwrap_or(1);
                for (row_idx, row) in data.chunks_exact_mut(*head_dim).enumerate() {
                    let pos = (row_idx % seq) as f32;
                    for i in 0..half {
                        let freq = pos / theta.powf((2 * i) as f32 / *head_dim as f32);
                        let (s, c) = freq.sin_cos();
                        let x0 = row[i];
                        let x1 = row[i + half];
                        row[i] = x0 * c - x1 * s;
                        row[i + half] = x0 * s + x1 * c;
                    }
                }
                TensorF32 {
                    shape: x.shape.clone(),
                    data,
                }
            }
            Op::GqaAttention { scale, .. } => {
                let q = get(0)?;
                let k = get(1)?;
                let v = get(2)?;
                // Compute Softmax(Q @ K^T * scale) @ V
                let rank = k.shape.len();
                let mut perm: Vec<usize> = (0..rank).collect();
                perm.swap(rank - 2, rank - 1);
                let kt = eval_transpose(k, &perm);
                let mut scores = eval_matmul(q, &kt);
                if (*scale - 1.0).abs() > 1e-7 {
                    for s in &mut scores.data {
                        *s *= *scale;
                    }
                }
                let probs = eval_softmax(&scores);
                eval_matmul(&probs, v)
            }
            Op::SwiGlu {
                w_gate,
                w_up,
                w_down,
            } => {
                let x = get(0)?;
                let g = eval_linear(x, &w_gate.dims, &w_gate.data, None, FusedAct::Silu);
                let u = eval_linear(x, &w_up.dims, &w_up.data, None, FusedAct::None);
                let hid = TensorF32 {
                    shape: g.shape.clone(),
                    data: g.data.iter().zip(&u.data).map(|(&a, &b)| a * b).collect(),
                };
                eval_linear(&hid, &w_down.dims, &w_down.data, None, FusedAct::None)
            }
            Op::Relu => {
                let x = get(0)?;
                TensorF32 {
                    shape: x.shape.clone(),
                    data: x.data.iter().map(|&v| v.max(0.0)).collect(),
                }
            }
            Op::Clip { min, max } => {
                let x = get(0)?;
                TensorF32 {
                    shape: x.shape.clone(),
                    data: x.data.iter().map(|&v| v.clamp(*min, *max)).collect(),
                }
            }
            Op::Gelu => {
                let x = get(0)?;
                TensorF32 {
                    shape: x.shape.clone(),
                    data: x
                        .data
                        .iter()
                        .map(|&v| apply_fused_act(v, FusedAct::Gelu))
                        .collect(),
                }
            }
            Op::Silu => {
                let x = get(0)?;
                TensorF32 {
                    shape: x.shape.clone(),
                    data: x
                        .data
                        .iter()
                        .map(|&v| apply_fused_act(v, FusedAct::Silu))
                        .collect(),
                }
            }
            Op::Sigmoid => {
                let x = get(0)?;
                TensorF32 {
                    shape: x.shape.clone(),
                    data: x.data.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
                }
            }
            Op::Softmax { .. } => eval_softmax(get(0)?),
            Op::MaxPool2d {
                kernel,
                strides,
                pads,
            } => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oh = (ih + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
                let mut out = vec![0.0f32; n * c * oh * ow];
                for b in 0..n {
                    for ch in 0..c {
                        let in_base = (b * c + ch) * ih * iw;
                        let out_base = (b * c + ch) * oh * ow;
                        for y in 0..oh {
                            for xp in 0..ow {
                                let mut m = f32::NEG_INFINITY;
                                for ky in 0..kernel[0] {
                                    let iy = (y * strides[0] + ky) as isize - pads[0] as isize;
                                    if iy < 0 || iy >= ih as isize {
                                        continue;
                                    }
                                    for kx in 0..kernel[1] {
                                        let ix = (xp * strides[1] + kx) as isize - pads[1] as isize;
                                        if ix < 0 || ix >= iw as isize {
                                            continue;
                                        }
                                        m = m.max(x.data[in_base + iy as usize * iw + ix as usize]);
                                    }
                                }
                                out[out_base + y * ow + xp] = m;
                            }
                        }
                    }
                }
                TensorF32 {
                    shape: vec![n, c, oh, ow],
                    data: out,
                }
            }
            Op::AvgPool2d {
                kernel,
                strides,
                pads,
            } => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oh = (ih + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
                let mut out = vec![0.0f32; n * c * oh * ow];
                for b in 0..n {
                    for ch in 0..c {
                        let in_base = (b * c + ch) * ih * iw;
                        let out_base = (b * c + ch) * oh * ow;
                        for y in 0..oh {
                            for xp in 0..ow {
                                let mut sum = 0.0f32;
                                let mut cnt = 0usize;
                                for ky in 0..kernel[0] {
                                    let iy = (y * strides[0] + ky) as isize - pads[0] as isize;
                                    if iy < 0 || iy >= ih as isize {
                                        continue;
                                    }
                                    for kx in 0..kernel[1] {
                                        let ix = (xp * strides[1] + kx) as isize - pads[1] as isize;
                                        if ix < 0 || ix >= iw as isize {
                                            continue;
                                        }
                                        sum += x.data[in_base + iy as usize * iw + ix as usize];
                                        cnt += 1;
                                    }
                                }
                                out[out_base + y * ow + xp] = sum / cnt.max(1) as f32;
                            }
                        }
                    }
                }
                TensorF32 {
                    shape: vec![n, c, oh, ow],
                    data: out,
                }
            }
            Op::GlobalAvgPool => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let hw = (ih * iw).max(1);
                let mut out = vec![0.0f32; n * c];
                for b in 0..n {
                    for ch in 0..c {
                        let base = (b * c + ch) * hw;
                        out[b * c + ch] = x.data[base..base + hw].iter().sum::<f32>() / hw as f32;
                    }
                }
                TensorF32 {
                    shape: vec![n, c, 1, 1],
                    data: out,
                }
            }
            Op::Add => eval_broadcast_binop(get(0)?, get(1)?, |a, b| a + b),
            Op::Sub => eval_broadcast_binop(get(0)?, get(1)?, |a, b| a - b),
            Op::Mul => eval_broadcast_binop(get(0)?, get(1)?, |a, b| a * b),
            Op::Div => eval_broadcast_binop(get(0)?, get(1)?, |a, b| a / b),
            Op::Pow => eval_broadcast_binop(get(0)?, get(1)?, |a, b| a.powf(b)),
            Op::Sqrt => {
                let x = get(0)?;
                TensorF32 {
                    shape: x.shape.clone(),
                    data: x.data.iter().map(|&v| v.sqrt()).collect(),
                }
            }
            Op::ReduceMean { .. } => {
                let x = get(0)?;
                let d = *x.shape.last().unwrap_or(&1);
                let mut out_shape = x.shape.clone();
                if let Some(last) = out_shape.last_mut() {
                    *last = 1;
                }
                let data: Vec<f32> = x
                    .data
                    .chunks_exact(d)
                    .map(|row| row.iter().sum::<f32>() / d as f32)
                    .collect();
                TensorF32 {
                    shape: out_shape,
                    data,
                }
            }
            Op::Flatten { axis } => {
                let x = get(0)?;
                let d0: usize = x.shape[..(*axis).min(x.shape.len())].iter().product();
                let d1: usize = x.shape[(*axis).min(x.shape.len())..].iter().product();
                TensorF32 {
                    shape: vec![d0.max(1), d1.max(1)],
                    data: x.data.clone(),
                }
            }
            Op::Reshape { .. } => {
                let x = get(0)?;
                let target = graph.value(node.output).ty.shape.clone();
                TensorF32 {
                    shape: target,
                    data: x.data.clone(),
                }
            }
            Op::Transpose { perm } => eval_transpose(get(0)?, perm),
        };
        env.insert(node.output, out);
    }

    Ok(env)
}

fn eval_softmax(x: &TensorF32) -> TensorF32 {
    let d = *x.shape.last().unwrap_or(&1);
    let mut data = vec![0.0f32; x.data.len()];
    for (r, row) in x.data.chunks_exact(d).enumerate() {
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let exps: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
        for j in 0..d {
            data[r * d + j] = exps[j] / sum;
        }
    }
    TensorF32 {
        shape: x.shape.clone(),
        data,
    }
}

fn eval_transpose(x: &TensorF32, perm: &[usize]) -> TensorF32 {
    let rank = x.shape.len();
    let p: Vec<usize> = if perm.is_empty() {
        (0..rank).rev().collect()
    } else {
        perm.to_vec()
    };
    let out_shape: Vec<usize> = p.iter().map(|&ax| x.shape[ax]).collect();
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * x.shape[i + 1];
    }
    let total = x.data.len();
    let mut out = vec![0.0f32; total];
    for (out_idx, slot) in out.iter_mut().enumerate().take(total) {
        let mut rem = out_idx;
        let mut in_idx = 0usize;
        for d in (0..rank).rev() {
            let coord = rem % out_shape[d];
            rem /= out_shape[d];
            in_idx += coord * in_strides[p[d]];
        }
        *slot = x.data[in_idx];
    }
    TensorF32 {
        shape: out_shape,
        data: out,
    }
}

/// Collected calibration statistics for quantization (activation scales, SmoothQuant max, GPTQ Hessians).
#[derive(Debug, Clone, Default)]
pub struct CalibrationStats {
    pub value_scales: HashMap<ValueId, f32>,
    pub value_ch_absmax: HashMap<ValueId, Vec<f32>>,
    pub linear_hessians: HashMap<usize, Vec<f64>>,
    pub value_means: HashMap<ValueId, Vec<f32>>,
}

/// Generate deterministic calibration inputs with Gaussian-like distribution matching `shape`.
pub fn generate_synthetic_calib(shape: &[usize], num_samples: usize, seed: u64) -> Vec<TensorF32> {
    let numel: usize = shape.iter().product::<usize>().max(1);
    let mut st = seed.wrapping_add(0x517c_c1b7_2722_0a95);
    let mut next_u = || {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((st >> 32) as f32) / (u32::MAX as f32 * 0.5) - 1.0
    };
    (0..num_samples)
        .map(|_| {
            // Sum of three centered uniforms, scaled into [-1.5, 1.5]
            let data: Vec<f32> = (0..numel)
                .map(|_| (next_u() + next_u() + next_u()) * 0.5)
                .collect();
            TensorF32 {
                shape: shape.to_vec(),
                data,
            }
        })
        .collect()
}

/// Run FP32 calibration across `samples` to collect activation scales, per-channel absmax, and Hessians.
pub fn calibrate(
    graph: &Graph,
    samples: &[TensorF32],
    act_method: ActQuantMethod,
    collect_hessians: bool,
) -> Result<CalibrationStats, String> {
    let mut pooled: HashMap<ValueId, Vec<f32>> = HashMap::new();
    let mut ch_absmax: HashMap<ValueId, Vec<f32>> = HashMap::new();
    let mut hessians: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut means_acc: HashMap<ValueId, (Vec<f64>, usize)> = HashMap::new();

    let inp_id = *graph
        .inputs
        .first()
        .ok_or_else(|| "graph has no inputs".to_string())?;

    if samples.is_empty() {
        return Err("empty calibration set".into());
    }
    // Cap storage independently of image count. MinMax observes every element.
    let quota = (65536 / samples.len()).clamp(1, 16384);
    for (sample_idx, sample) in samples.iter().enumerate() {
        if sample.shape != graph.value(inp_id).ty.shape
            || sample.data.len() != graph.value(inp_id).ty.numel()
        {
            return Err(format!(
                "calibration sample {sample_idx} does not match {:?}",
                graph.value(inp_id).ty.shape
            ));
        }
        let mut feed = HashMap::new();
        feed.insert(inp_id, sample.clone());
        let env = eval_graph_f32(graph, &feed)?;

        for (&vid, t) in &env {
            let entry = pooled.entry(vid).or_default();
            if t.data.iter().any(|x| !x.is_finite()) {
                return Err(format!(
                    "non-finite calibration value at {}",
                    graph.value(vid).name
                ));
            }
            if !matches!(act_method, ActQuantMethod::MinMax) {
                let stride = t.data.len().div_ceil(quota).max(1);
                entry.extend(
                    t.data
                        .iter()
                        .skip(sample_idx % stride)
                        .step_by(stride)
                        .copied(),
                );
            }

            // Track per-channel absmax and mean (C is dim 1 for 4D NCHW, last dim otherwise)
            let c_dim = if t.shape.len() == 4 {
                t.shape[1]
            } else {
                *t.shape.last().unwrap_or(&1)
            };
            let am = ch_absmax.entry(vid).or_insert_with(|| vec![0.0; c_dim]);
            let (ma, mc) = means_acc
                .entry(vid)
                .or_insert_with(|| (vec![0.0; c_dim], 0));
            if t.shape.len() == 4 {
                let hw = t.shape[2] * t.shape[3];
                for ch in 0..c_dim {
                    let sl = &t.data[ch * hw..(ch + 1) * hw];
                    let mut m = am[ch];
                    let mut s = 0.0f64;
                    for &v in sl {
                        m = m.max(v.abs());
                        s += f64::from(v);
                    }
                    am[ch] = m;
                    ma[ch] += s / hw.max(1) as f64;
                }
                *mc += 1;
            } else if let Some(rows) = t.data.len().checked_div(c_dim) {
                for row in t.data.chunks_exact(c_dim) {
                    for j in 0..c_dim {
                        am[j] = am[j].max(row[j].abs());
                        ma[j] += f64::from(row[j]);
                    }
                }
                *mc += rows;
            }
        }

        if collect_hessians {
            for (ni, node) in graph.nodes.iter().enumerate() {
                if let Op::Linear { weight, .. } = &node.op {
                    let ic = weight.dims[1];
                    if ic <= 1536
                        && let Some(x) = env.get(&node.inputs[0])
                    {
                        let h = hessians.entry(ni).or_insert_with(|| vec![0.0f64; ic * ic]);
                        for row in x.data.chunks_exact(ic) {
                            for i in 0..ic {
                                let xi = f64::from(row[i]);
                                for j in i..ic {
                                    let prod = xi * f64::from(row[j]);
                                    h[i * ic + j] += prod;
                                    if i != j {
                                        h[j * ic + i] += prod;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut value_scales = HashMap::new();
    for (vid, vals) in pooled {
        let observations = if matches!(act_method, ActQuantMethod::MinMax) {
            &ch_absmax[&vid]
        } else {
            &vals
        };
        value_scales.insert(vid, compute_activation_scale(observations, act_method));
    }
    // Views preserve the input bytes. Use the same scale for the following MAC.
    for n in &graph.nodes {
        if matches!(
            n.op,
            Op::Flatten { .. } | Op::Transpose { .. } | Op::Reshape { .. } | Op::Identity
        ) {
            value_scales.insert(n.output, value_scales[&n.inputs[0]]);
        }
    }
    let mut value_means = HashMap::new();
    for (vid, (sums, cnt)) in means_acc {
        let denom = cnt.max(1) as f64;
        value_means.insert(vid, sums.into_iter().map(|s| (s / denom) as f32).collect());
    }

    Ok(CalibrationStats {
        value_scales,
        value_ch_absmax: ch_absmax,
        linear_hessians: hessians,
        value_means,
    })
}
