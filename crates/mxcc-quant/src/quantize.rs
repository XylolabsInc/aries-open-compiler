// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-channel INT8 and INT4 weight quantization (MinMax, MSE clip, SmoothQuant, GPTQ).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum WeightQuantMethod {
    MinMax,
    MseClip,
    SmoothQuant { alpha: f32 },
    Gptq {
        damp_percent: f32,
        actorder: bool,
        block_size: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ActQuantMethod {
    MinMax,
    Percentile(f32),
    Mse,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuantConfig {
    pub weight_method: WeightQuantMethod,
    /// `8` for INT8 or `4` for INT4.
    pub bits: u8,
    pub act_method: ActQuantMethod,
    pub bias_correction: bool,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            weight_method: WeightQuantMethod::MseClip,
            bits: 8,
            act_method: ActQuantMethod::Percentile(99.99),
            bias_correction: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QuantizedWeight {
    pub qdata: Vec<i8>,
    pub scales: Vec<f32>,
    pub bits: u8,
}

#[inline]
pub fn qmax_for_bits(bits: u8) -> f32 {
    match bits {
        4 => 7.0,
        _ => 127.0,
    }
}

#[inline]
fn quantize_scalar(val: f32, inv_scale: f32, qmax: f32) -> i8 {
    (val * inv_scale).round().clamp(-qmax, qmax) as i8
}

/// Per-channel symmetric min-max quantization over `[OC, K]`.
pub fn quantize_per_channel_minmax(weights: &[f32], oc: usize, k: usize, bits: u8) -> QuantizedWeight {
    let qmax = qmax_for_bits(bits);
    let results: Vec<(f32, Vec<i8>)> = (0..oc)
        .into_par_iter()
        .map(|c| {
            let row = &weights[c * k..(c + 1) * k];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = (amax / qmax).max(1e-8);
            let inv = 1.0 / scale;
            let qrow: Vec<i8> = row.iter().map(|&v| quantize_scalar(v, inv, qmax)).collect();
            (scale, qrow)
        })
        .collect();

    let mut scales = Vec::with_capacity(oc);
    let mut qdata = Vec::with_capacity(oc * k);
    for (s, qrow) in results {
        scales.push(s);
        qdata.extend_from_slice(&qrow);
    }
    QuantizedWeight {
        qdata,
        scales,
        bits,
    }
}

/// Per-channel symmetric MSE clip search (`clip_ratio in [0.55..=1.00]`).
pub fn quantize_per_channel_mse(weights: &[f32], oc: usize, k: usize, bits: u8) -> QuantizedWeight {
    let qmax = qmax_for_bits(bits);
    let results: Vec<(f32, Vec<i8>)> = (0..oc)
        .into_par_iter()
        .map(|c| {
            let row = &weights[c * k..(c + 1) * k];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if amax <= 1e-8 {
                return (1e-8, vec![0i8; k]);
            }
            let mut best_scale = amax / qmax;
            let mut best_err = f64::INFINITY;
            // Coarse-to-fine 18-step grid search over clip ratio
            for step in 0..=18 {
                let ratio = 0.55 + 0.45 * (step as f32 / 18.0);
                let scale = (amax * ratio / qmax).max(1e-8);
                let inv = 1.0 / scale;
                let mut err = 0.0f64;
                for &v in row {
                    let q = (v * inv).round().clamp(-qmax, qmax);
                    let diff = f64::from(v - q * scale);
                    err += diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_scale = scale;
                }
            }
            let inv = 1.0 / best_scale;
            let qrow: Vec<i8> = row
                .iter()
                .map(|&v| quantize_scalar(v, inv, qmax))
                .collect();
            (best_scale, qrow)
        })
        .collect();

    let mut scales = Vec::with_capacity(oc);
    let mut qdata = Vec::with_capacity(oc * k);
    for (s, qrow) in results {
        scales.push(s);
        qdata.extend_from_slice(&qrow);
    }
    QuantizedWeight {
        qdata,
        scales,
        bits,
    }
}

/// Compute SmoothQuant per-input-channel migration scales `s_j = act_max[j]^alpha / w_max[j]^(1-alpha)`.
pub fn compute_smoothquant_scales(
    act_absmax: &[f32],
    weights: &[f32],
    oc: usize,
    ic: usize,
    alpha: f32,
) -> Vec<f32> {
    let mut s = vec![1.0f32; ic];
    for j in 0..ic {
        let mut wmax = 1e-6f32;
        for c in 0..oc {
            wmax = wmax.max(weights[c * ic + j].abs());
        }
        let amax = act_absmax.get(j).copied().unwrap_or(1.0).max(1e-6);
        let val = amax.powf(alpha) / wmax.powf(1.0 - alpha);
        s[j] = val.clamp(1e-3, 1e3);
    }
    s
}

/// Apply SmoothQuant scales to weight matrix `W[OC, IC]` (`W'[:, j] = W[:, j] * s[j]`).
pub fn apply_smoothquant_to_weights(weights: &[f32], oc: usize, ic: usize, s: &[f32]) -> Vec<f32> {
    let mut out = weights.to_vec();
    for c in 0..oc {
        for j in 0..ic {
            out[c * ic + j] *= s[j];
        }
    }
    out
}

/// Compute Cholesky factor `L` (lower triangular, `H = L L^T`) in-place; returns `false` if not SPD.
fn cholesky_lower(n: usize, a: &mut [f64]) -> bool {
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if sum <= 1e-12 || !sum.is_finite() {
                    return false;
                }
                a[i * n + j] = sum.sqrt();
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
        for j in (i + 1)..n {
            a[i * n + j] = 0.0;
        }
    }
    true
}

/// Invert lower-triangular matrix `L` into `L_inv`, then compute upper-triangular Cholesky of `H^-1`.
fn cholesky_inv_upper(n: usize, h: &[f64], damp_percent: f32) -> Option<Vec<f64>> {
    let diag_mean = (0..n).map(|i| h[i * n + i].abs()).sum::<f64>() / (n.max(1) as f64);
    let base_damp = (f64::from(damp_percent) * diag_mean).max(1e-6);

    let mut l = vec![0.0f64; n * n];
    let mut ok = false;
    for retry in 0..5 {
        let damp = base_damp * 10f64.powi(retry);
        l.copy_from_slice(h);
        for i in 0..n {
            l[i * n + i] += damp;
        }
        if cholesky_lower(n, &mut l) {
            ok = true;
            break;
        }
    }
    if !ok {
        return None;
    }

    // Invert lower-triangular L -> Linv
    let mut linv = vec![0.0f64; n * n];
    for i in 0..n {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut s = 0.0f64;
            for k in j..i {
                s += l[i * n + k] * linv[k * n + j];
            }
            linv[i * n + j] = -s / l[i * n + i];
        }
    }

    // H_inv = Linv^T * Linv
    let mut hinv = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0f64;
            for k in i..n {
                s += linv[k * n + i] * linv[k * n + j];
            }
            hinv[i * n + j] = s;
            hinv[j * n + i] = s;
        }
    }

    // Cholesky of H_inv -> U = chol(H_inv)^T (upper triangular)
    let mut u_lower = hinv;
    if !cholesky_lower(n, &mut u_lower) {
        return None;
    }
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            u[i * n + j] = u_lower[j * n + i];
        }
    }
    Some(u)
}

/// GPTQ post-training quantization of weight matrix `W[OC, K]` given Hessian `H[K, K] = X^T X`.
///
/// Implements Frantar et al. (2022) with Cholesky inverse Hessian, damping, optional activation
/// ordering (`actorder`), and blockwise lazy error propagation.
#[allow(clippy::too_many_arguments)]
pub fn quantize_gptq(
    weights: &[f32],
    oc: usize,
    k: usize,
    hessian: &[f64],
    bits: u8,
    damp_percent: f32,
    actorder: bool,
    block_size: usize,
) -> QuantizedWeight {
    if k == 0 || hessian.len() != k * k || k > 1536 {
        return quantize_per_channel_mse(weights, oc, k, bits);
    }

    let qmax = f64::from(qmax_for_bits(bits));
    // Initial per-channel scales from MSE clip
    let init = quantize_per_channel_mse(weights, oc, k, bits);
    let scales: Vec<f64> = init.scales.iter().map(|&s| f64::from(s)).collect();

    // Optional activation ordering by descending diag(H)
    let mut perm: Vec<usize> = (0..k).collect();
    if actorder {
        perm.sort_by(|&a, &b| {
            hessian[b * k + b]
                .partial_cmp(&hessian[a * k + a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let mut h_perm = vec![0.0f64; k * k];
    for i in 0..k {
        let pi = perm[i];
        for j in 0..k {
            let pj = perm[j];
            h_perm[i * k + j] = hessian[pi * k + pj];
        }
    }

    let Some(hinv_u) = cholesky_inv_upper(k, &h_perm, damp_percent) else {
        return init;
    };

    // Permute W into f64 working copy
    let mut w_work = vec![0.0f64; oc * k];
    for c in 0..oc {
        for j in 0..k {
            w_work[c * k + j] = f64::from(weights[c * k + perm[j]]);
        }
    }
    let mut q_perm = vec![0i8; oc * k];

    let blk = block_size.clamp(16, 128);
    let mut i1 = 0usize;
    while i1 < k {
        let i2 = (i1 + blk).min(k);
        let count = i2 - i1;
        let mut err = vec![0.0f64; oc * count];

        for i in i1..i2 {
            let local = i - i1;
            let d = hinv_u[i * k + i].max(1e-12);
            for c in 0..oc {
                let s = scales[c].max(1e-12);
                let w = w_work[c * k + i];
                let q = (w / s).round().clamp(-qmax, qmax);
                q_perm[c * k + i] = q as i8;
                let e = (w - q * s) / d;
                err[c * count + local] = e;
                // Intra-block update
                for j in (i + 1)..i2 {
                    w_work[c * k + j] -= e * hinv_u[i * k + j];
                }
            }
        }

        // Lazy inter-block rank-B update
        if i2 < k {
            w_work
                .par_chunks_mut(k)
                .enumerate()
                .for_each(|(c, w_row)| {
                    let e_row = &err[c * count..(c + 1) * count];
                    for j in i2..k {
                        let mut delta = 0.0f64;
                        for local in 0..count {
                            delta += e_row[local] * hinv_u[(i1 + local) * k + j];
                        }
                        w_row[j] -= delta;
                    }
                });
        }
        i1 = i2;
    }

    // Un-permute columns back to original order
    let mut qdata = vec![0i8; oc * k];
    for c in 0..oc {
        for j in 0..k {
            qdata[c * k + perm[j]] = q_perm[c * k + j];
        }
    }

    QuantizedWeight {
        qdata,
        scales: init.scales,
        bits,
    }
}

/// Determine symmetric INT8 activation scale from observed calibration values.
pub fn compute_activation_scale(values: &[f32], method: ActQuantMethod) -> f32 {
    if values.is_empty() {
        return 1.0 / 127.0;
    }
    let amax = match method {
        ActQuantMethod::MinMax => values.iter().fold(0.0f32, |m, &v| m.max(v.abs())),
        ActQuantMethod::Percentile(p) => {
            let mut abs_vals: Vec<f32> = values.iter().map(|v| v.abs()).collect();
            abs_vals.sort_by(|a, b| a.total_cmp(b));
            let idx = (((p / 100.0).clamp(0.5, 1.0) * (abs_vals.len() - 1) as f32).round()
                as usize)
                .min(abs_vals.len() - 1);
            abs_vals[idx]
        }
        ActQuantMethod::Mse => {
            let raw_max = values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if raw_max <= 1e-8 {
                return 1e-6;
            }
            let mut best = raw_max;
            let mut best_err = f64::INFINITY;
            for step in 0..=16 {
                let cand = raw_max * (0.60 + 0.40 * (step as f32 / 16.0));
                let s = (cand / 127.0).max(1e-8);
                let inv = 1.0 / s;
                let mut err = 0.0f64;
                for &v in values.iter().step_by((values.len() / 4096).max(1)) {
                    let q = (v * inv).round().clamp(-127.0, 127.0);
                    let d = f64::from(v - q * s);
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best = cand;
                }
            }
            best
        }
    };
    (amax / 127.0).max(1e-6)
}
