// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Per-channel INT8, INT4, and INT2 weight quantization (MinMax, MSE clip, SmoothQuant, GPTQ).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum WeightQuantMethod {
    MinMax,
    MseClip,
    SmoothQuant {
        alpha: f32,
    },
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
    /// `8` for INT8, `4` for INT4, or `2` for INT2 (`W2xA8`).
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
        2 => 1.0,
        4 => 7.0,
        _ => 127.0,
    }
}

/// Hardware signed integer quantization bounds `(qmin, qmax)` for ARIES `bits` (`2`, `4`, or `8`).
///
/// Native `W2xA8` (`regs[6] = 0x8000`) unpacks 2-bit two's complement values `{-2, -1, 0, +1}`,
/// so `bits == 2` uses asymmetric bounds `(-2.0, 1.0)` for 4 distinct levels instead of 3.
#[inline]
pub fn qbounds_for_bits(bits: u8) -> (f32, f32) {
    match bits {
        2 => (-2.0, 1.0),
        4 => (-7.0, 7.0),
        _ => (-127.0, 127.0),
    }
}

#[inline]
fn quantize_scalar_bounds(val: f32, inv_scale: f32, qmin: f32, qmax: f32) -> i8 {
    (val * inv_scale).round().clamp(qmin, qmax) as i8
}

#[inline]
fn base_scale_for_row(row: &[f32], qmin: f32, qmax: f32) -> f32 {
    let mut pos_max = 0.0f32;
    let mut neg_max = 0.0f32;
    for &v in row {
        if v > pos_max {
            pos_max = v;
        } else if -v > neg_max {
            neg_max = -v;
        }
    }
    let s_pos = pos_max / qmax.max(1.0);
    let s_neg = neg_max / (-qmin).max(1.0);
    s_pos.max(s_neg)
}

/// Per-channel min-max quantization over `[OC, K]` (supports 2, 4, and 8 bits).
pub fn quantize_per_channel_minmax(
    weights: &[f32],
    oc: usize,
    k: usize,
    bits: u8,
) -> QuantizedWeight {
    let (qmin, qmax) = qbounds_for_bits(bits);
    let results: Vec<(f32, Vec<i8>)> = (0..oc)
        .into_par_iter()
        .map(|c| {
            let row = &weights[c * k..(c + 1) * k];
            let scale = if bits <= 2 {
                base_scale_for_row(row, qmin, qmax).max(1e-8)
            } else {
                let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                (amax / qmax).max(1e-8)
            };
            let inv = 1.0 / scale;
            let qrow: Vec<i8> = row
                .iter()
                .map(|&v| quantize_scalar_bounds(v, inv, qmin, qmax))
                .collect();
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

/// Per-channel MSE clip search (`clip_ratio in [0.55..=1.00]` for W4/W8, `[0.30..=1.00]` for W2,
/// optional per-column activation energy weights `col_weights[k]`).
pub fn quantize_per_channel_weighted_mse(
    weights: &[f32],
    oc: usize,
    k: usize,
    col_weights: Option<&[f64]>,
    bits: u8,
) -> QuantizedWeight {
    let (qmin, qmax) = qbounds_for_bits(bits);
    let cw = col_weights.filter(|w| w.len() == k);
    let (r_lo, r_span, steps) = if bits <= 2 {
        (0.30f32, 0.70f32, 28usize)
    } else {
        (0.55f32, 0.45f32, 18usize)
    };
    let results: Vec<(f32, Vec<i8>)> = (0..oc)
        .into_par_iter()
        .map(|c| {
            let row = &weights[c * k..(c + 1) * k];
            let (base_num, base_s) = if bits <= 2 {
                let s = base_scale_for_row(row, qmin, qmax);
                if s <= 1e-8 {
                    return (1e-8, vec![0i8; k]);
                }
                (s, s)
            } else {
                // Keep exact `(amax * ratio / qmax)` f32 rounding order for symmetric INT4/INT8.
                let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                if amax <= 1e-8 {
                    return (1e-8, vec![0i8; k]);
                }
                (amax, amax / qmax)
            };
            let mut best_scale = base_s;
            let mut best_err = f64::INFINITY;
            for step in 0..=steps {
                let ratio = r_lo + r_span * (step as f32 / steps as f32);
                let scale = if bits <= 2 {
                    (base_num * ratio).max(1e-8)
                } else {
                    (base_num * ratio / qmax).max(1e-8)
                };
                let inv = 1.0 / scale;
                let mut err = 0.0f64;
                if let Some(wcol) = cw {
                    for (&v, &w) in row.iter().zip(wcol.iter()) {
                        let q = (v * inv).round().clamp(qmin, qmax);
                        let diff = f64::from(v - q * scale);
                        err += w * diff * diff;
                    }
                } else {
                    for &v in row {
                        let q = (v * inv).round().clamp(qmin, qmax);
                        let diff = f64::from(v - q * scale);
                        err += diff * diff;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_scale = scale;
                }
            }
            let inv = 1.0 / best_scale;
            let qrow: Vec<i8> = row
                .iter()
                .map(|&v| quantize_scalar_bounds(v, inv, qmin, qmax))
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

/// Per-channel MSE clip search (`clip_ratio in [0.55..=1.00]` for W4/W8, `[0.30..=1.00]` for W2).
pub fn quantize_per_channel_mse(weights: &[f32], oc: usize, k: usize, bits: u8) -> QuantizedWeight {
    quantize_per_channel_weighted_mse(weights, oc, k, None, bits)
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

    let (qmin_f, qmax_f) = qbounds_for_bits(bits);
    let (qmin, qmax) = (f64::from(qmin_f), f64::from(qmax_f));
    let diag: Vec<f64> = (0..k).map(|i| hessian[i * k + i].max(1e-12)).collect();
    // Initial per-channel scales from activation-weighted MSE clip
    let init = quantize_per_channel_weighted_mse(weights, oc, k, Some(&diag), bits);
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
                let q = (w / s).round().clamp(qmin, qmax);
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
            w_work.par_chunks_mut(k).enumerate().for_each(|(c, w_row)| {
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

/// Scalable activation-aware block-diagonal Hessian GPTQ over arbitrary input dimension `K`
/// (handles `K = 4096` / `10880` / `16384+` in `O(K * chunk^2)` RAM and time without falling back).
///
/// When `actorder` is enabled, input columns are globally ordered by descending activation energy
/// `diag_j = sum_t x_{t,j}^2` BEFORE partitioning into `<= chunk_cols` Cholesky blocks so high-energy
/// correlated channels compensate each other's quantization error inside the same OBS block.
#[allow(clippy::too_many_arguments)]
pub fn quantize_gptq_from_activations(
    weights: &[f32],
    oc: usize,
    k: usize,
    activations: &[Vec<f32>],
    bits: u8,
    damp_percent: f32,
    actorder: bool,
    block_size: usize,
) -> QuantizedWeight {
    if k == 0 || oc == 0 || activations.is_empty() || activations.iter().any(|x| x.len() != k) {
        return quantize_per_channel_mse(weights, oc, k, bits);
    }

    let (qmin_f, qmax_f) = qbounds_for_bits(bits);
    let (qmin, qmax) = (f64::from(qmin_f), f64::from(qmax_f));
    let inv_n = 1.0 / (activations.len() as f64);

    // 1. Compute per-column activation energy diag(H) = (1/N) * sum_t x_{t,j}^2
    let mut diag = vec![0.0f64; k];
    for x in activations {
        for (d, &xv) in diag.iter_mut().zip(x.iter()) {
            let v = f64::from(xv);
            *d += v * v * inv_n;
        }
    }
    let diag_mean = (diag.iter().sum::<f64>() / (k as f64)).max(1e-12);
    let floor = diag_mean * 1e-4;
    let col_w: Vec<f64> = diag.iter().map(|&d| d.max(floor)).collect();

    // 2. Activation-weighted per-channel MSE scale search (cuts outlier KL before OBS updates)
    let init = quantize_per_channel_weighted_mse(weights, oc, k, Some(&col_w), bits);
    let scales: Vec<f64> = init.scales.iter().map(|&s| f64::from(s)).collect();

    // 3. Global activation ordering so top-energy channels share OBS Cholesky blocks
    let mut perm: Vec<usize> = (0..k).collect();
    if actorder {
        perm.sort_by(|&a, &b| {
            diag[b]
                .partial_cmp(&diag[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    // Chunk width balances cross-column OBS compensation against O(chunk^3) Cholesky cost
    let chunk_cols = block_size.clamp(64, 256);
    let n_chunks = k.div_ceil(chunk_cols);

    // 4. Compute Cholesky upper factor of H_b^-1 for each block in parallel
    let chunk_hinv: Vec<(usize, usize, Option<Vec<f64>>)> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let c0 = ci * chunk_cols;
            let c1 = (c0 + chunk_cols).min(k);
            let m = c1 - c0;
            let cols = &perm[c0..c1];
            let mut h_blk = vec![0.0f64; m * m];
            for x in activations {
                let mut xb = vec![0.0f64; m];
                for (li, &col) in cols.iter().enumerate() {
                    xb[li] = f64::from(x[col]);
                }
                for i in 0..m {
                    let xi = xb[i] * inv_n;
                    let row = &mut h_blk[i * m..(i + 1) * m];
                    for j in i..m {
                        row[j] += xi * xb[j];
                    }
                }
            }
            for i in 0..m {
                for j in 0..i {
                    h_blk[i * m + j] = h_blk[j * m + i];
                }
            }
            let u = cholesky_inv_upper(m, &h_blk, damp_percent);
            (c0, c1, u)
        })
        .collect();

    // 5. Run exact intra-chunk OBS error propagation in parallel across all output channels
    let mut qdata = vec![0i8; oc * k];
    qdata.par_chunks_mut(k).enumerate().for_each(|(c, q_row)| {
        let w_row = &weights[c * k..(c + 1) * k];
        let s = scales[c].max(1e-12);
        let inv_s = 1.0 / s;
        let mut w_blk = Vec::with_capacity(chunk_cols);

        for (c0, c1, hinv_opt) in &chunk_hinv {
            let m = c1 - c0;
            let cols = &perm[*c0..*c1];
            if let Some(hinv_u) = hinv_opt {
                w_blk.clear();
                for &col in cols {
                    w_blk.push(f64::from(w_row[col]));
                }
                for i in 0..m {
                    let w = w_blk[i];
                    let q = (w * inv_s).round().clamp(qmin, qmax);
                    q_row[cols[i]] = q as i8;
                    let d = hinv_u[i * m + i].max(1e-12);
                    let e = (w - q * s) / d;
                    let u_row = &hinv_u[i * m..(i + 1) * m];
                    for j in (i + 1)..m {
                        w_blk[j] -= e * u_row[j];
                    }
                }
            } else {
                for &col in cols {
                    let q = (f64::from(w_row[col]) * inv_s).round().clamp(qmin, qmax);
                    q_row[col] = q as i8;
                }
            }
        }
    });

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
