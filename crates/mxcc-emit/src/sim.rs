// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! Functional ARIES INT8/INT4 host simulator executing directly from packed `.MXQ` container blobs.

use std::collections::HashMap;

use mxcc_calib::{TensorF32, apply_fused_act};
use mxcc_container::MxqFile;
use mxcc_ir::FusedAct;
use mxcc_quant::{
    decode_post_mac_params, unpack_weights_aries_int4, unpack_weights_aries_int4_with_interleave,
    unpack_weights_aries_int8,
};
use mxcc_target::{SimOpKind, SimPlan};
use rayon::prelude::*;

#[inline]
fn quantize_f32_to_i8(x: f32, scale: f32) -> i8 {
    (x / scale.max(1e-8)).round().clamp(-127.0, 127.0) as i8
}

#[inline]
fn requant_fixed(acc_i64: i64, mult_q16: u16, total_shift: i32) -> i8 {
    // Fixed-point: round(acc * mult_q16 / 2^(16 + total_shift))
    let scaled = (acc_i64 as f64) * (f64::from(mult_q16) / 65536.0) * 2.0f64.powi(-total_shift);
    scaled.round().clamp(-128.0, 127.0) as i8
}

#[derive(Debug, Clone)]
struct SimTensor {
    shape: Vec<usize>,
    /// Quantized INT8 activations (dequantized value = `q[i] as f32 * scale`).
    q: Vec<i8>,
    scale: f32,
}

impl SimTensor {
    fn from_f32(t: &TensorF32, scale: f32) -> Self {
        let q = t
            .data
            .iter()
            .map(|&v| quantize_f32_to_i8(v, scale))
            .collect();
        Self {
            shape: t.shape.clone(),
            q,
            scale,
        }
    }

    fn to_f32(&self) -> TensorF32 {
        TensorF32 {
            shape: self.shape.clone(),
            data: self.q.iter().map(|&v| f32::from(v) * self.scale).collect(),
        }
    }
}

/// Extract the `SimPlan` from `@MMA["mxcc_sim"]`.
pub fn load_sim_plan(mxq: &MxqFile) -> Result<SimPlan, String> {
    let mma = mxq
        .mma
        .first()
        .ok_or_else(|| "MXQ file has no @MMA metadata".to_string())?;
    let json = mma.decode_json().map_err(|e| e.to_string())?;
    let sim_val = json.get("mxcc_sim").ok_or_else(|| {
        "MXQ @MMA has no mxcc_sim execution metadata (not compiled by mxcc)".to_string()
    })?;
    serde_json::from_value(sim_val.clone()).map_err(|e| e.to_string())
}

/// Execute a compiled `.MXQ` container on the host using its packed `0xFF4C` weights,
/// `0xFF44` post-MAC parameter stripes, and `0xFF48` activation LUTs.
pub fn simulate_mxq(mxq: &MxqFile, input: &TensorF32) -> Result<TensorF32, String> {
    let plan = load_sim_plan(mxq)?;
    let bundle = mxq
        .bundles
        .first()
        .ok_or_else(|| "MXQ has no bundles".to_string())?;

    let in_scale = bundle
        .inputs
        .first()
        .and_then(|t| t.scales.first().copied())
        .unwrap_or(plan.input_scale);
    let out_scales_final: Vec<f32> = bundle
        .outputs
        .first()
        .filter(|t| !t.scales.is_empty())
        .map(|t| t.scales.clone())
        .unwrap_or_else(|| vec![plan.output_scale]);

    let params_bytes: &[u8] = plan
        .params_blob_idx
        .and_then(|idx| bundle.blobs.get(idx))
        .map(|b| b.data.as_slice())
        .unwrap_or(&[]);
    let lut_bytes: &[u8] = plan
        .lut_blob_idx
        .and_then(|idx| bundle.blobs.get(idx))
        .map(|b| b.data.as_slice())
        .unwrap_or(&[]);

    let mut env: HashMap<usize, SimTensor> = HashMap::new();
    env.insert(plan.input_vid, SimTensor::from_f32(input, in_scale));

    for op in &plan.ops {
        let get = |idx: usize| -> Result<&SimTensor, String> {
            let vid = op.inputs[idx];
            env.get(&vid)
                .ok_or_else(|| format!("sim missing value {vid} for op {}", op.name))
        };

        let out_t = match &op.kind {
            SimOpKind::Conv2d {
                weight_blob_idx,
                param_byte_offset,
                base_shift,
                lut_byte_offset,
                oc,
                ic,
                kh,
                kw,
                strides,
                pads,
                dilations,
                groups,
                bits,
                act,
                ..
            } => {
                let x = get(0)?;
                let (n, x_ic, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oc_g = *oc / (*groups).max(1);
                let eff_kh = dilations[0] * (kh - 1) + 1;
                let eff_kw = dilations[1] * (kw - 1) + 1;
                let oh = (ih + pads[0] + pads[2] - eff_kh) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - eff_kw) / strides[1] + 1;

                let w_blob = &bundle.blobs[*weight_blob_idx].data;
                let w_q = if *bits == 4 {
                    unpack_weights_aries_int4(w_blob, *oc, *ic, *kh, *kw)
                } else {
                    unpack_weights_aries_int8(w_blob, *oc, *ic, *kh, *kw, false)
                };
                let p_slice = &params_bytes[*param_byte_offset..];
                let ch_params = decode_post_mac_params(p_slice, *oc);
                let lut = lut_byte_offset.map(|off| &lut_bytes[off..off + 256]);

                let hw_out = oh * ow;
                let mut q_out = vec![0i8; n * (*oc) * hw_out];
                q_out
                    .par_chunks_mut(hw_out)
                    .enumerate()
                    .for_each(|(no_idx, plane)| {
                        let b = no_idx / *oc;
                        let o = no_idx % *oc;
                        let g = o / oc_g;
                        let ic_start = g * *ic;
                        let w_off_o = o * (*ic) * (*kh) * (*kw);
                        let p = ch_params[o];
                        let total_shift = if p.base_shift_hw > 0 {
                            p.total_q16_shift()
                        } else {
                            *base_shift + i32::from(p.shift_lo)
                        };

                        for y in 0..oh {
                            let iy_base = (y * strides[0]) as isize - pads[0] as isize;
                            for xp in 0..ow {
                                let ix_base = (xp * strides[1]) as isize - pads[1] as isize;
                                let mut acc = i64::from(p.bias_i24);
                                for c_local in 0..*ic {
                                    let ic_idx = ic_start + c_local;
                                    let in_ch_base = (b * x_ic + ic_idx) * ih * iw;
                                    let w_ch_base = w_off_o + c_local * (*kh) * (*kw);
                                    for ky in 0..*kh {
                                        let iy = iy_base + (ky * dilations[0]) as isize;
                                        if iy < 0 || iy >= ih as isize {
                                            continue;
                                        }
                                        let in_row = in_ch_base + (iy as usize) * iw;
                                        let w_row = w_ch_base + ky * (*kw);
                                        for kx in 0..*kw {
                                            let ix = ix_base + (kx * dilations[1]) as isize;
                                            if ix < 0 || ix >= iw as isize {
                                                continue;
                                            }
                                            acc += i64::from(x.q[in_row + ix as usize])
                                                * i64::from(w_q[w_row + kx]);
                                        }
                                    }
                                }
                                let mut qv = requant_fixed(acc, p.mult_pos, total_shift);
                                if let Some(l) = lut {
                                    qv = l[qv as u8 as usize] as i8;
                                } else if *act == FusedAct::Relu {
                                    qv = qv.max(0);
                                }
                                plane[y * ow + xp] = qv;
                            }
                        }
                    });

                SimTensor {
                    shape: vec![n, *oc, oh, ow],
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Linear {
                weight_blob_idx,
                param_byte_offset,
                base_shift,
                lut_byte_offset,
                oc,
                ic,
                bits,
                bank_interleaved,
                act,
                smooth_scales,
                ..
            } => {
                let x = get(0)?;
                let rows = x.q.len() / *ic;
                let w_blob = &bundle.blobs[*weight_blob_idx].data;
                let w_q = if *bits == 4 {
                    unpack_weights_aries_int4_with_interleave(
                        w_blob,
                        *oc,
                        *ic,
                        1,
                        1,
                        *bank_interleaved,
                    )
                } else {
                    unpack_weights_aries_int8(w_blob, *oc, *ic, 1, 1, *bank_interleaved)
                };
                let p_slice = &params_bytes[*param_byte_offset..];
                let ch_params = decode_post_mac_params(p_slice, *oc);
                let lut = lut_byte_offset.map(|off| &lut_bytes[off..off + 256]);

                let mut q_out = vec![0i8; rows * (*oc)];
                if rows == 1 && *oc >= 256 {
                    let x_row = &x.q[..*ic];
                    q_out.par_iter_mut().enumerate().for_each(|(o, dst)| {
                        let w_row = &w_q[o * (*ic)..(o + 1) * (*ic)];
                        let p = ch_params[o];
                        let total_shift = if p.base_shift_hw > 0 {
                            p.total_q16_shift()
                        } else {
                            *base_shift + i32::from(p.shift_lo)
                        };
                        let acc: i64 = if let Some(sm) = smooth_scales {
                            let mut f_acc = f64::from(p.bias_i24);
                            for k in 0..*ic {
                                f_acc +=
                                    (f64::from(x_row[k]) / f64::from(sm[k])) * f64::from(w_row[k]);
                            }
                            f_acc.round() as i64
                        } else {
                            let mut a = i64::from(p.bias_i24);
                            for k in 0..*ic {
                                a += i64::from(x_row[k]) * i64::from(w_row[k]);
                            }
                            a
                        };
                        let mut qv = requant_fixed(acc, p.mult_pos, total_shift);
                        if let Some(l) = lut {
                            qv = l[qv as u8 as usize] as i8;
                        } else if *act == FusedAct::Relu {
                            qv = qv.max(0);
                        }
                        *dst = qv;
                    });
                } else {
                    q_out
                        .par_chunks_mut(*oc)
                        .enumerate()
                        .for_each(|(r, row_out)| {
                            let x_row = &x.q[r * (*ic)..(r + 1) * (*ic)];
                            for o in 0..*oc {
                                let w_row = &w_q[o * (*ic)..(o + 1) * (*ic)];
                                let p = ch_params[o];
                                let total_shift = if p.base_shift_hw > 0 {
                                    p.total_q16_shift()
                                } else {
                                    *base_shift + i32::from(p.shift_lo)
                                };
                                let acc: i64 = if let Some(sm) = smooth_scales {
                                    let mut f_acc = f64::from(p.bias_i24);
                                    for k in 0..*ic {
                                        f_acc += (f64::from(x_row[k]) / f64::from(sm[k]))
                                            * f64::from(w_row[k]);
                                    }
                                    f_acc.round() as i64
                                } else {
                                    let mut a = i64::from(p.bias_i24);
                                    for k in 0..*ic {
                                        a += i64::from(x_row[k]) * i64::from(w_row[k]);
                                    }
                                    a
                                };
                                let mut qv = requant_fixed(acc, p.mult_pos, total_shift);
                                if let Some(l) = lut {
                                    qv = l[qv as u8 as usize] as i8;
                                } else if *act == FusedAct::Relu {
                                    qv = qv.max(0);
                                }
                                row_out[o] = qv;
                            }
                        });
                }

                SimTensor {
                    shape: op.out_shape.clone(),
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::SwiGlu {
                gate_blob_idx,
                up_blob_idx,
                down_blob_idx,
                gate_scales,
                up_scales,
                down_scales,
                d,
                ff,
                bits,
            } => {
                let x = get(0)?;
                let rows = x.q.len() / *d;
                let unpack = |bidx: usize, oc: usize, ic: usize| -> Vec<i8> {
                    let b = &bundle.blobs[bidx].data;
                    if *bits == 4 {
                        unpack_weights_aries_int4(b, oc, ic, 1, 1)
                    } else {
                        unpack_weights_aries_int8(b, oc, ic, 1, 1, false)
                    }
                };
                let wg = unpack(*gate_blob_idx, *ff, *d);
                let wu = unpack(*up_blob_idx, *ff, *d);
                let wd = unpack(*down_blob_idx, *d, *ff);

                let mut out_f = vec![0.0f32; rows * (*d)];
                for r in 0..rows {
                    let xr = &x.q[r * (*d)..(r + 1) * (*d)];
                    let mut hid = vec![0.0f32; *ff];
                    for f in 0..*ff {
                        let mut ag = 0i64;
                        let mut au = 0i64;
                        for j in 0..*d {
                            let xj = i64::from(xr[j]);
                            ag += xj * i64::from(wg[f * (*d) + j]);
                            au += xj * i64::from(wu[f * (*d) + j]);
                        }
                        let g_f = (ag as f32) * x.scale * gate_scales[f];
                        let u_f = (au as f32) * x.scale * up_scales[f];
                        hid[f] = apply_fused_act(g_f, FusedAct::Silu) * u_f;
                    }
                    let h_max = hid.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let h_sc = (h_max / 127.0).max(1e-6);
                    let h_q: Vec<i8> = hid.iter().map(|&v| quantize_f32_to_i8(v, h_sc)).collect();
                    for o in 0..*d {
                        let mut ad = 0i64;
                        for f in 0..*ff {
                            ad += i64::from(h_q[f]) * i64::from(wd[o * (*ff) + f]);
                        }
                        out_f[r * (*d) + o] = (ad as f32) * h_sc * down_scales[o];
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out_f,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::MaxPool2d {
                kernel,
                strides,
                pads,
            } => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oh = (ih + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
                let mut q_out = vec![0i8; n * c * oh * ow];
                for b in 0..n {
                    for ch in 0..c {
                        let in_b = (b * c + ch) * ih * iw;
                        let out_b = (b * c + ch) * oh * ow;
                        for y in 0..oh {
                            for xp in 0..ow {
                                let mut m = i8::MIN;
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
                                        m = m.max(x.q[in_b + iy as usize * iw + ix as usize]);
                                    }
                                }
                                q_out[out_b + y * ow + xp] = m;
                            }
                        }
                    }
                }
                SimTensor {
                    shape: vec![n, c, oh, ow],
                    q: q_out,
                    scale: x.scale,
                }
            }
            SimOpKind::AvgPool2d {
                kernel,
                strides,
                pads,
            } => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let oh = (ih + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
                let mut q_out = vec![0i8; n * c * oh * ow];
                for b in 0..n {
                    for ch in 0..c {
                        let in_b = (b * c + ch) * ih * iw;
                        let out_b = (b * c + ch) * oh * ow;
                        for y in 0..oh {
                            for xp in 0..ow {
                                let mut s = 0i32;
                                let mut cnt = 0i32;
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
                                        s += i32::from(x.q[in_b + iy as usize * iw + ix as usize]);
                                        cnt += 1;
                                    }
                                }
                                let f = (s as f32 / cnt.max(1) as f32) * x.scale;
                                q_out[out_b + y * ow + xp] = quantize_f32_to_i8(f, op.out_scale);
                            }
                        }
                    }
                }
                SimTensor {
                    shape: vec![n, c, oh, ow],
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::GlobalAvgPool => {
                let x = get(0)?;
                let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let hw = (ih * iw).max(1);
                let mut q_out = vec![0i8; n * c];
                for b in 0..n {
                    for ch in 0..c {
                        let base = (b * c + ch) * hw;
                        let s: i32 = x.q[base..base + hw].iter().map(|&v| i32::from(v)).sum();
                        let f = (s as f32 / hw as f32) * x.scale;
                        q_out[b * c + ch] = quantize_f32_to_i8(f, op.out_scale);
                    }
                }
                SimTensor {
                    shape: vec![n, c, 1, 1],
                    q: q_out,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Flatten { .. } | SimOpKind::Reshape | SimOpKind::Identity => {
                let x = get(0)?;
                SimTensor {
                    shape: op.out_shape.clone(),
                    q: x.q.clone(),
                    scale: x.scale,
                }
            }
            SimOpKind::Transpose { perm } => {
                let x = get(0)?;
                let rank = x.shape.len();
                let p: Vec<usize> = if perm.is_empty() {
                    (0..rank).rev().collect()
                } else {
                    perm.clone()
                };
                let mut in_strides = vec![1usize; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    in_strides[i] = in_strides[i + 1] * x.shape[i + 1];
                }
                let mut q_out = vec![0i8; x.q.len()];
                for (out_idx, slot) in q_out.iter_mut().enumerate() {
                    let mut rem = out_idx;
                    let mut in_idx = 0usize;
                    for d in (0..rank).rev() {
                        let coord = rem % op.out_shape[d];
                        rem /= op.out_shape[d];
                        in_idx += coord * in_strides[p[d]];
                    }
                    *slot = x.q[in_idx];
                }
                SimTensor {
                    shape: op.out_shape.clone(),
                    q: q_out,
                    scale: x.scale,
                }
            }
            SimOpKind::RmsNorm { gamma, eps } => {
                let xf = get(0)?.to_f32();
                let d = *xf.shape.last().unwrap_or(&1);
                let mut out = vec![0.0f32; xf.data.len()];
                for (r, row) in xf.data.chunks_exact(d).enumerate() {
                    let ms = row.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                    let inv = 1.0 / (ms + eps).sqrt();
                    for j in 0..d {
                        out[r * d + j] = row[j] * inv * gamma[j];
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::LayerNorm { gamma, beta, eps } => {
                let xf = get(0)?.to_f32();
                let d = *xf.shape.last().unwrap_or(&1);
                let mut out = vec![0.0f32; xf.data.len()];
                for (r, row) in xf.data.chunks_exact(d).enumerate() {
                    let mean = row.iter().sum::<f32>() / d as f32;
                    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                    let inv = 1.0 / (var + eps).sqrt();
                    for j in 0..d {
                        let b = beta.as_ref().map(|bb| bb[j]).unwrap_or(0.0);
                        out[r * d + j] = (row[j] - mean) * inv * gamma[j] + b;
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::GqaAttention { scale } => {
                let qf = get(0)?.to_f32();
                let kf = get(1)?.to_f32();
                let vf = get(2)?.to_f32();
                let rank = qf.shape.len();
                let seq = qf.shape[rank - 2];
                let dim = qf.shape[rank - 1];
                let batch: usize = qf.shape[..rank - 2].iter().product::<usize>().max(1);
                let mut out = vec![0.0f32; batch * seq * dim];
                for bi in 0..batch {
                    let off = bi * seq * dim;
                    for i in 0..seq {
                        let mut scores = vec![0.0f32; seq];
                        let mut m = f32::NEG_INFINITY;
                        for j in 0..seq {
                            let mut s = 0.0f32;
                            for k in 0..dim {
                                s += qf.data[off + i * dim + k] * kf.data[off + j * dim + k];
                            }
                            s *= *scale;
                            scores[j] = s;
                            m = m.max(s);
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - m).exp();
                            sum += *s;
                        }
                        for j in 0..seq {
                            let p = scores[j] / sum.max(1e-12);
                            for k in 0..dim {
                                out[off + i * dim + k] += p * vf.data[off + j * dim + k];
                            }
                        }
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data: out,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Add | SimOpKind::Sub | SimOpKind::Mul | SimOpKind::Div => {
                let a = get(0)?.to_f32();
                let b = get(1)?.to_f32();
                let data: Vec<f32> = a
                    .data
                    .iter()
                    .zip(b.data.iter().cycle())
                    .map(|(&x, &y)| match op.kind {
                        SimOpKind::Add => x + y,
                        SimOpKind::Sub => x - y,
                        SimOpKind::Mul => x * y,
                        _ => x / y,
                    })
                    .collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Relu => {
                let x = get(0)?;
                SimTensor {
                    shape: x.shape.clone(),
                    q: x.q.iter().map(|&v| v.max(0)).collect(),
                    scale: x.scale,
                }
            }
            SimOpKind::Clip { min, max } => {
                let xf = get(0)?.to_f32();
                let data = xf.data.iter().map(|&v| v.clamp(*min, *max)).collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Gelu | SimOpKind::Silu | SimOpKind::Sigmoid => {
                let xf = get(0)?.to_f32();
                let data = xf
                    .data
                    .iter()
                    .map(|&v| match op.kind {
                        SimOpKind::Gelu => apply_fused_act(v, FusedAct::Gelu),
                        SimOpKind::Silu => apply_fused_act(v, FusedAct::Silu),
                        _ => 1.0 / (1.0 + (-v).exp()),
                    })
                    .collect();
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Softmax => {
                let xf = get(0)?.to_f32();
                let d = *xf.shape.last().unwrap_or(&1);
                let mut data = vec![0.0f32; xf.data.len()];
                for (r, row) in xf.data.chunks_exact(d).enumerate() {
                    let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let exps: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
                    let s: f32 = exps.iter().sum::<f32>().max(1e-12);
                    for j in 0..d {
                        data[r * d + j] = exps[j] / s;
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: xf.shape,
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::RoPE { head_dim, theta } => {
                let mut xf = get(0)?.to_f32();
                let half = head_dim / 2;
                let seq = xf
                    .shape
                    .get(xf.shape.len().saturating_sub(2))
                    .copied()
                    .unwrap_or(1);
                for (ri, row) in xf.data.chunks_exact_mut(*head_dim).enumerate() {
                    let pos = (ri % seq) as f32;
                    for i in 0..half {
                        let freq = pos / theta.powf((2 * i) as f32 / *head_dim as f32);
                        let (s, c) = freq.sin_cos();
                        let x0 = row[i];
                        let x1 = row[i + half];
                        row[i] = x0 * c - x1 * s;
                        row[i + half] = x0 * s + x1 * c;
                    }
                }
                SimTensor::from_f32(&xf, op.out_scale)
            }
            SimOpKind::MatMul => {
                let af = get(0)?.to_f32();
                let bf = get(1)?.to_f32();
                let rank = af.shape.len();
                let m = af.shape[rank - 2];
                let k = af.shape[rank - 1];
                let n = bf.shape[bf.shape.len() - 1];
                let batch: usize = af.shape[..rank - 2].iter().product::<usize>().max(1);
                let mut data = vec![0.0f32; batch * m * n];
                for bi in 0..batch {
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = 0.0f32;
                            for p in 0..k {
                                acc += af.data[bi * m * k + i * k + p]
                                    * bf.data[bi * k * n + p * n + j];
                            }
                            data[bi * m * n + i * n + j] = acc;
                        }
                    }
                }
                SimTensor::from_f32(
                    &TensorF32 {
                        shape: op.out_shape.clone(),
                        data,
                    },
                    op.out_scale,
                )
            }
            SimOpKind::Constant { shape, data } => SimTensor::from_f32(
                &TensorF32 {
                    shape: shape.clone(),
                    data: data.clone(),
                },
                op.out_scale,
            ),
        };

        env.insert(op.output, out_t);
    }

    let final_t = env
        .get(&plan.output_vid)
        .ok_or_else(|| "sim output tensor missing".to_string())?;
    let mut out = final_t.to_f32();
    // Ensure output scale(s) match @OPT descriptor (supports both scalar and per-channel scales)
    if out_scales_final.len() > 1 {
        let oc = out_scales_final.len();
        out.data = final_t
            .q
            .iter()
            .enumerate()
            .map(|(i, &v)| f32::from(v) * out_scales_final[i % oc])
            .collect();
    } else {
        let out_scale_final = out_scales_final[0];
        if (final_t.scale - out_scale_final).abs() > 1e-12 {
            out.data = final_t
                .q
                .iter()
                .map(|&v| f32::from(v) * out_scale_final)
                .collect();
        }
    }
    Ok(out)
}
