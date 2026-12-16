// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Functional ARIES INT8/INT4 host simulator executing directly from packed `.MXQ` container blobs.

use std::collections::HashMap;

use mxcc_calib::{TensorF32, apply_fused_act};
use mxcc_container::{BlobKind, MxqFile};
use mxcc_ir::FusedAct;
use mxcc_quant::{
    ARIES_POST_MAC_SHIFT_OFFSET, decode_post_mac_params, unpack_weights_aries_int2_with_interleave,
    unpack_weights_aries_int4, unpack_weights_aries_int4_with_interleave,
    unpack_weights_aries_int8,
};
use mxcc_target::{SimOpKind, SimPlan};
use rayon::prelude::*;

#[inline]
fn quantize_f32_to_i8(x: f32, scale: f32) -> i8 {
    (x / scale.max(1e-8)).round().clamp(-128.0, 127.0) as i8
}

/// Reference convention pending silicon confirmation. Round nearest, ties away
/// from zero, with a single saturation after accumulating all inputs.
fn rounded(n: i128, d: i128) -> i8 {
    let mag = (n.abs() + d / 2) / d;
    (n.signum() * mag).clamp(-128, 127) as i8
}

#[inline]
fn requant_fixed(acc: i64, p: mxcc_quant::PostMacChannelParam, base: i32, paired: bool) -> i8 {
    let (mult, shift) = if acc < 0 {
        (p.mult_neg, p.shift_hi)
    } else {
        (p.mult_pos, p.shift_lo)
    };
    let eff_base = if paired || p.base_shift_hw > 0 {
        i32::from(p.base_shift_hw) - ARIES_POST_MAC_SHIFT_OFFSET
    } else {
        base
    };
    let bits = 16 + eff_base + i32::from(shift);
    let n = i128::from(acc) * i128::from(mult);
    if bits > 0 {
        rounded(n, 1i128 << bits)
    } else {
        (n << (-bits)).clamp(-128, 127) as i8
    }
}

const ONE: i128 = 1 << 32;
fn factor(src: f32, dst: f32) -> i128 {
    (f64::from(src) / f64::from(dst) * ONE as f64).round() as i64 as i128
}
fn rescale(q: i8, scale: i128) -> i8 {
    if scale == ONE {
        q
    } else {
        rounded(i128::from(q) * scale, ONE)
    }
}

fn broadcast_index(mut index: usize, shape: &[usize], out: &[usize]) -> usize {
    if shape == out {
        return index;
    }
    let mut offset = 0;
    let mut stride = 1;
    for (&dim, &width) in shape.iter().rev().zip(out.iter().rev()) {
        if dim != 1 {
            offset += (index % width) * stride;
        }
        stride *= dim;
        index /= width;
    }
    offset
}

#[derive(Debug, Clone)]
pub struct SimTensor {
    pub shape: Vec<usize>,
    /// Quantized INT8 activations (dequantized value = `q[i] as f32 * scale`).
    pub q: Vec<i8>,
    pub scale: f32,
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

    pub fn to_f32(&self) -> TensorF32 {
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
    let outputs = simulate_outputs(mxq, input)?;
    match outputs.as_slice() {
        [single] => Ok(single.to_f32()),
        _ => Err("multiple outputs, use simulate_outputs".into()),
    }
}

/// Convert one NCHW tensor to the logical HWC order of infer_f32, before
/// the runtime applies @IPT scatter or after it has applied @OPT gather.
pub fn runtime_order<T: Copy>(shape: &[usize], data: &[T]) -> Vec<T> {
    let [1, c, h, w] = shape else {
        return data.to_vec();
    };
    let mut out = Vec::with_capacity(data.len());
    for i in 0..h * w {
        for channel in 0..*c {
            out.push(data[channel * h * w + i]);
        }
    }
    out
}

/// Logical output in ONNX order. Scale vectors always follow the logical C
/// axis, even if the physical HWC descriptor folds channel tiles into W.
#[derive(Debug, Clone)]
pub struct SimOutput {
    pub shape: Vec<usize>,
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
}

impl SimOutput {
    pub fn to_f32(&self) -> TensorF32 {
        if self.scales.len() > 1 && self.shape.len() == 2 && self.scales.len() == self.shape[1] {
            let oc = self.scales.len();
            return TensorF32 {
                shape: self.shape.clone(),
                data: self
                    .q
                    .iter()
                    .enumerate()
                    .map(|(i, &q)| f32::from(q) * self.scales[i % oc])
                    .collect(),
            };
        }
        let plane = self.q.len() / self.scales.len();
        TensorF32 {
            shape: self.shape.clone(),
            data: self
                .q
                .iter()
                .enumerate()
                .map(|(i, &q)| f32::from(q) * self.scales[i / plane])
                .collect(),
        }
    }
}

/// Return every signed INT8 output without a float round trip.
pub fn simulate_outputs(mxq: &MxqFile, input: &TensorF32) -> Result<Vec<SimOutput>, String> {
    let plan = load_sim_plan(mxq)?;
    if input.shape != plan.input_shape
        || input.data.len() != plan.input_shape.iter().product::<usize>()
        || input.data.iter().any(|x| !x.is_finite())
    {
        return Err(format!("expected finite input {:?}", plan.input_shape));
    }
    let bundle = mxq
        .bundles
        .first()
        .ok_or_else(|| "MXQ has no bundles".to_string())?;

    let in_scale = bundle
        .inputs
        .first()
        .and_then(|t| t.scales.first().copied())
        .unwrap_or(plan.input_scale);
    let ids = if plan.output_vids.is_empty() {
        std::slice::from_ref(&plan.output_vid)
    } else {
        &plan.output_vids
    };
    if ids.len() != bundle.outputs.len() {
        return Err("output descriptor count mismatch".into());
    }
    // Older plans had no slots. For new files overwrite a slot on reuse,
    // so a use after the last reader cannot silently read a stale activation.
    let address = |vid: usize| -> Result<u64, String> {
        if plan.addresses.is_empty() {
            return Ok(vid as u64);
        }
        plan.addresses
            .get(vid)
            .copied()
            .filter(|&a| a >= mxcc_container::ARIES_DRAM_BASE_ADDR)
            .ok_or_else(|| format!("missing DDR slot for {vid}"))
    };

    let blob = |idx: usize, kind: BlobKind| {
        bundle
            .blobs
            .get(idx)
            .filter(|b| b.kind == kind)
            .map(|b| b.data.as_slice())
            .ok_or_else(|| format!("missing {kind:?} blob {idx}"))
    };
    let params_bytes = plan
        .params_blob_idx
        .map(|i| blob(i, BlobKind::Params))
        .transpose()?
        .unwrap_or(&[]);
    let lut_bytes = plan
        .lut_blob_idx
        .map(|i| blob(i, BlobKind::Lut))
        .transpose()?
        .unwrap_or(&[]);
    let table = |off: usize| {
        lut_bytes
            .get(off..)
            .and_then(|s| s.get(..256))
            .ok_or("missing activation LUT")
    };
    let params = |data: &[u8], off: usize, oc: usize, base: i32| {
        if !(-30..=60).contains(&base) {
            return Err("out-of-range post-MAC shift");
        }
        let bytes = data
            .get(off..)
            .and_then(|s| s.get(..oc.div_ceil(64) * 512))
            .ok_or("truncated post-MAC stripes")?;
        let mut decoded = decode_post_mac_params(bytes, oc);
        if plan.paired_shifts {
            let min_hw = (base + ARIES_POST_MAC_SHIFT_OFFSET).clamp(0, 255) as u8;
            let blocks = bytes.as_chunks::<512>().0;
            let actual_min = blocks.iter().map(|block| block[496]).min();
            if actual_min != Some(min_hw)
                || blocks.iter().any(|block| {
                    block[480..496].iter().any(|&b| b != 0)
                        || block[497..512].iter().any(|&b| b != 0)
                })
            {
                return Err("post-MAC shift disagrees with plan");
            }
        } else {
            for (i, p) in decoded.iter_mut().enumerate() {
                let v = bytes[i / 64 * 512 + 448 + i % 64];
                p.shift_lo = v & 15;
                p.shift_hi = v >> 4;
            }
        }
        Ok(decoded)
    };
    let weights =
        |idx: usize, oc: usize, ic: usize, kh: usize, kw: usize, bits: u8, interleave: bool| {
            let data = blob(idx, BlobKind::Weights)?;
            if !matches!(bits, 2 | 4 | 8)
                || data.len()
                    != oc.div_ceil(64) * ic.div_ceil(64) * kh * kw * 512 * usize::from(bits)
            {
                return Err(format!("incorrect weight size in blob {idx}"));
            }
            Ok(match bits {
                2 => unpack_weights_aries_int2_with_interleave(data, oc, ic, kh, kw, interleave),
                4 => unpack_weights_aries_int4_with_interleave(data, oc, ic, kh, kw, interleave),
                _ => unpack_weights_aries_int8(data, oc, ic, kh, kw, interleave),
            })
        };

    let mut env: HashMap<u64, (usize, SimTensor)> = HashMap::new();
    env.insert(
        address(plan.input_vid)?,
        (plan.input_vid, SimTensor::from_f32(input, in_scale)),
    );

    for op in &plan.ops {
        let get = |idx: usize| -> Result<&SimTensor, String> {
            let vid = *op
                .inputs
                .get(idx)
                .ok_or_else(|| format!("missing input {idx} for {}", op.name))?;
            env.get(&address(vid)?)
                .filter(|(owner, _)| *owner == vid)
                .map(|(_, t)| t)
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

                let (w_q, ch_params) = if let Some(idx) = weight_blob_idx {
                    (
                        weights(*idx, *oc, *ic, *kh, *kw, *bits, false)?,
                        params(params_bytes, *param_byte_offset, *oc, *base_shift)?,
                    )
                } else {
                    let layout = mxcc_quant::DepthwiseLayout::new(*kh, *kw, *act)
                        .filter(|_| *bits == 8 && *ic == 1 && oc == groups)
                        .ok_or("invalid depthwise geometry")?;
                    let (w, stripes) = lut_bytes
                        .get(*param_byte_offset..)
                        .and_then(|s| layout.unpack(s, *oc))
                        .ok_or("truncated depthwise record")?;
                    (w, params(&stripes, 0, *oc, *base_shift)?)
                };
                let lut = lut_byte_offset.map(table).transpose()?;

                let conv = mxcc_calib::conv::ConvPlane {
                    input: [ih, iw],
                    output: [oh, ow],
                    kernel: [*kh, *kw],
                    strides: *strides,
                    dilations: *dilations,
                    pads: *pads,
                };
                let hw_out = oh * ow;
                let mut q_out = vec![0i8; n * (*oc) * hw_out];
                q_out.par_chunks_mut(hw_out).enumerate().for_each_init(
                    || vec![0i64; hw_out],
                    |acc, (no_idx, plane)| {
                        let b = no_idx / *oc;
                        let o = no_idx % *oc;
                        let g = o / oc_g;
                        let ic_start = g * *ic;
                        let w_off_o = o * (*ic) * (*kh) * (*kw);
                        let p = ch_params[o];

                        let start = (b * x_ic + ic_start) * ih * iw;
                        acc.fill(i64::from(p.bias_i24));
                        conv.accumulate(
                            &x.q[start..start + ic * ih * iw],
                            &w_q[w_off_o..w_off_o + ic * kh * kw],
                            acc,
                        );
                        for (v, &sum) in plane.iter_mut().zip(acc.iter()) {
                            let q = requant_fixed(sum, p, *base_shift, plan.paired_shifts);
                            *v = if let Some(l) = lut {
                                l[q as u8 as usize] as i8
                            } else if *act == FusedAct::Relu {
                                q.max(0)
                            } else {
                                q
                            };
                        }
                    },
                );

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
                let w_q = weights(*weight_blob_idx, *oc, *ic, 1, 1, *bits, *bank_interleaved)?;
                let ch_params = params(params_bytes, *param_byte_offset, *oc, *base_shift)?;
                let lut = lut_byte_offset.map(table).transpose()?;

                let mut q_out = vec![0i8; rows * (*oc)];
                if rows == 1 && *oc >= 256 {
                    let x_row = &x.q[..*ic];
                    q_out.par_iter_mut().enumerate().for_each(|(o, dst)| {
                        let w_row = &w_q[o * (*ic)..(o + 1) * (*ic)];
                        let p = ch_params[o];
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
                        let mut qv = requant_fixed(acc, p, *base_shift, plan.paired_shifts);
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
                                let mut qv = requant_fixed(acc, p, *base_shift, plan.paired_shifts);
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
                                q_out[out_b + y * ow + xp] =
                                    rescale(m, factor(x.scale, op.out_scale));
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
                                q_out[out_b + y * ow + xp] = rounded(
                                    i128::from(s) * factor(x.scale, op.out_scale),
                                    i128::from(cnt.max(1)) * ONE,
                                );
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
            SimOpKind::Spatial(spatial) => {
                let tensors = (0..op.inputs.len())
                    .map(get)
                    .collect::<Result<Vec<_>, _>>()?;
                let inputs: Vec<_> = tensors
                    .iter()
                    .map(|t| (t.shape.as_slice(), t.q.as_slice()))
                    .collect();
                let factors: Vec<_> = tensors
                    .iter()
                    .map(|t| factor(t.scale, op.out_scale))
                    .collect();
                let q = spatial.apply(&inputs, |i, v| rescale(v, factors[i]))?;
                SimTensor {
                    shape: op.out_shape.clone(),
                    q,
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
                        q_out[b * c + ch] = rounded(
                            i128::from(s) * factor(x.scale, op.out_scale),
                            hw as i128 * ONE,
                        );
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
                    scale: op.out_scale,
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
                    scale: op.out_scale,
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
                let (a, b) = (get(0)?, get(1)?);
                let sa = factor(a.scale, op.out_scale);
                let sb = factor(b.scale, op.out_scale);
                let product = factor(a.scale * b.scale, op.out_scale);
                let q = (0..op.out_shape.iter().product())
                    .map(|i| {
                        let x = a.q[broadcast_index(i, &a.shape, &op.out_shape)];
                        let y = b.q[broadcast_index(i, &b.shape, &op.out_shape)];
                        match op.kind {
                            SimOpKind::Add => rounded(i128::from(x) * sa + i128::from(y) * sb, ONE),
                            SimOpKind::Sub => rounded(i128::from(x) * sa - i128::from(y) * sb, ONE),
                            SimOpKind::Mul => rounded(i128::from(x) * i128::from(y) * product, ONE),
                            _ => quantize_f32_to_i8(
                                (f32::from(x) * a.scale) / (f32::from(y) * b.scale),
                                op.out_scale,
                            ),
                        }
                    })
                    .collect();
                SimTensor {
                    shape: op.out_shape.clone(),
                    q,
                    scale: op.out_scale,
                }
            }
            SimOpKind::Relu => {
                let x = get(0)?;
                let ratio = factor(x.scale, op.out_scale);
                SimTensor {
                    shape: x.shape.clone(),
                    q: x.q.iter().map(|&v| rescale(v.max(0), ratio)).collect(),
                    scale: op.out_scale,
                }
            }
            SimOpKind::Lut { byte_offset } => {
                let lut = table(*byte_offset)?;
                let x = get(0)?;
                SimTensor {
                    shape: x.shape.clone(),
                    q: x.q.iter().map(|&v| lut[v as u8 as usize] as i8).collect(),
                    scale: op.out_scale,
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

        if out_t.shape != op.out_shape || out_t.q.len() != op.out_shape.iter().product::<usize>() {
            return Err(format!("invalid output geometry at {}", op.name));
        }
        env.insert(address(op.output)?, (op.output, out_t));
    }
    ids.iter()
        .zip(&bundle.outputs)
        .map(|(&vid, desc)| {
            let (_, tensor) = env
                .remove(&address(vid)?)
                .filter(|(owner, _)| *owner == vid)
                .ok_or("sim output tensor missing")?;
            if desc
                .logical_shape
                .iter()
                .map(|&v| v as usize)
                .product::<usize>()
                != tensor.q.len()
            {
                return Err("output length disagrees with @OPT".into());
            }
            if desc.scales.len() != 1
                && !matches!(tensor.shape.as_slice(), [1, c, _, _] if *c == desc.scales.len())
                && !matches!(tensor.shape.as_slice(), [_, c] if *c == desc.scales.len())
                || desc.scales.iter().any(|&s| s <= 0. || !s.is_finite())
            {
                return Err("invalid output scales".into());
            }
            Ok(SimOutput {
                shape: tensor.shape,
                q: tensor.q,
                scales: desc.scales.clone(),
            })
        })
        .collect()
}

/// Pre-unpacked single-op ARIES linear projection matching `simulate_mxq` bit-for-bit while
/// amortizing `0xFF4C` weight unpacking and `0xFF44` parameter decoding across batches of tokens.
pub(crate) struct CachedAriesLinear {
    pub(crate) oc: usize,
    pub(crate) ic: usize,
    pub(crate) in_scale: f32,
    pub(crate) out_scales: Vec<f32>,
    w_q: Vec<i8>,
    ch_params: Vec<mxcc_quant::PostMacChannelParam>,
    base_shift: i32,
    paired_shifts: bool,
    act: FusedAct,
    lut: Option<Vec<u8>>,
}

impl CachedAriesLinear {
    pub(crate) fn from_mxq(mxq: &MxqFile) -> Result<Self, String> {
        let plan = load_sim_plan(mxq)?;
        if plan.ops.len() != 1 {
            return Err("CachedAriesLinear requires single-op Linear MXQ".into());
        }
        let bundle = mxq.bundles.first().ok_or("MXQ has no bundles")?;
        let op = &plan.ops[0];
        let SimOpKind::Linear {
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
        } = &op.kind
        else {
            return Err("MXQ op is not Linear".into());
        };
        if smooth_scales.is_some() {
            return Err("CachedAriesLinear does not support inline smooth_scales".into());
        }
        let w_blob = bundle
            .blobs
            .get(*weight_blob_idx)
            .filter(|b| b.kind == BlobKind::Weights)
            .map(|b| b.data.as_slice())
            .ok_or("missing weight blob")?;
        if !matches!(*bits, 2 | 4 | 8)
            || w_blob.len() != oc.div_ceil(64) * ic.div_ceil(64) * 512 * usize::from(*bits)
        {
            return Err("invalid weight blob length".into());
        }
        let w_q = match *bits {
            2 => {
                unpack_weights_aries_int2_with_interleave(w_blob, *oc, *ic, 1, 1, *bank_interleaved)
            }
            4 => {
                unpack_weights_aries_int4_with_interleave(w_blob, *oc, *ic, 1, 1, *bank_interleaved)
            }
            _ => unpack_weights_aries_int8(w_blob, *oc, *ic, 1, 1, *bank_interleaved),
        };
        let params_bytes = plan
            .params_blob_idx
            .and_then(|i| bundle.blobs.get(i))
            .filter(|b| b.kind == BlobKind::Params)
            .map(|b| b.data.as_slice())
            .ok_or("missing params blob")?;
        let p_slice = params_bytes
            .get(*param_byte_offset..)
            .and_then(|s| s.get(..oc.div_ceil(64) * 512))
            .ok_or("truncated post-MAC stripes")?;
        let mut ch_params = decode_post_mac_params(p_slice, *oc);
        if !plan.paired_shifts {
            for (i, p) in ch_params.iter_mut().enumerate() {
                let v = p_slice[i / 64 * 512 + 448 + i % 64];
                p.shift_lo = v & 15;
                p.shift_hi = v >> 4;
            }
        }
        let lut = if let Some(off) = lut_byte_offset {
            let lut_bytes = plan
                .lut_blob_idx
                .and_then(|i| bundle.blobs.get(i))
                .filter(|b| b.kind == BlobKind::Lut)
                .map(|b| b.data.as_slice())
                .ok_or("missing lut blob")?;
            let tbl = lut_bytes
                .get(*off..)
                .and_then(|s| s.get(..256))
                .ok_or("truncated lut")?;
            Some(tbl.to_vec())
        } else {
            None
        };
        let in_scale = bundle
            .inputs
            .first()
            .and_then(|t| t.scales.first().copied())
            .unwrap_or(plan.input_scale);
        let out_scales = bundle
            .outputs
            .first()
            .map(|t| t.scales.clone())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![op.out_scale]);
        Ok(Self {
            oc: *oc,
            ic: *ic,
            in_scale,
            out_scales,
            w_q,
            ch_params,
            base_shift: *base_shift,
            paired_shifts: plan.paired_shifts,
            act: *act,
            lut,
        })
    }

    /// Execute a batch of `T` activation vectors with per-token homogeneous dynamic INT8 scaling,
    /// matching `simulate_mxq` bit-for-bit.
    pub(crate) fn run_batch_dynamic(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n_tok = xs.len();
        if n_tok == 0 {
            return Vec::new();
        }
        let ic = self.ic;
        let oc = self.oc;
        let in_scale = self.in_scale;

        let mut x_q_all = vec![0i8; n_tok * ic];
        let mut inv_ratios = vec![1.0f32; n_tok];
        for (t, x) in xs.iter().enumerate() {
            let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let dyn_in = (amax / 127.0).max(1e-7);
            let ratio = in_scale / dyn_in;
            inv_ratios[t] = dyn_in / in_scale.max(1e-12);
            let dst = &mut x_q_all[t * ic..(t + 1) * ic];
            for (d, &v) in dst.iter_mut().zip(x.iter()) {
                *d = quantize_f32_to_i8(v * ratio, in_scale);
            }
        }

        let per_ch = self.out_scales.len() == oc;
        let scalar_out = self.out_scales.first().copied().unwrap_or(1.0);
        let base_shift = self.base_shift;
        let paired_shifts = self.paired_shifts;
        let act = self.act;
        let lut = self.lut.as_deref();

        // Compute [oc][n_tok] reading each weight row once across all tokens in the batch
        let mut by_oc = vec![0.0f32; oc * n_tok];
        by_oc
            .par_chunks_mut(n_tok)
            .enumerate()
            .for_each(|(o, row_out)| {
                let w_row = &self.w_q[o * ic..(o + 1) * ic];
                let p = self.ch_params[o];
                let os = if per_ch {
                    self.out_scales[o]
                } else {
                    scalar_out
                };
                for t in 0..n_tok {
                    let x_row = &x_q_all[t * ic..(t + 1) * ic];
                    let acc = if ic <= 65_536 {
                        let mut sum_i32 = 0i32;
                        for (&xi, &wi) in x_row.iter().zip(w_row.iter()) {
                            sum_i32 += i32::from(xi) * i32::from(wi);
                        }
                        i64::from(p.bias_i24) + i64::from(sum_i32)
                    } else {
                        let mut sum_i64 = i64::from(p.bias_i24);
                        for (&xi, &wi) in x_row.iter().zip(w_row.iter()) {
                            sum_i64 += i64::from(xi) * i64::from(wi);
                        }
                        sum_i64
                    };
                    let mut qv = requant_fixed(acc, p, base_shift, paired_shifts);
                    if let Some(l) = lut {
                        qv = l[qv as u8 as usize] as i8;
                    } else if act == FusedAct::Relu {
                        qv = qv.max(0);
                    }
                    row_out[t] = (f32::from(qv) * os) * inv_ratios[t];
                }
            });

        let mut out = vec![vec![0.0f32; oc]; n_tok];
        for o in 0..oc {
            let src = &by_oc[o * n_tok..(o + 1) * n_tok];
            for t in 0..n_tok {
                out[t][o] = src[t];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        assert_eq!(requant_fixed(1, p, 0, false), 1);
        assert_eq!(requant_fixed(-1, p, 0, false), 0);
        assert_eq!(requant_fixed(-4, p, 0, false), -2);
        assert_eq!(requant_fixed(-1000, p, 0, false), -128);
        assert_eq!(requant_fixed(1000, p, 0, false), 127);
        assert_eq!(requant_fixed(1, p, 0, true), 1);
        assert_eq!(requant_fixed(-4, p, 0, true), -2);
    }
}
