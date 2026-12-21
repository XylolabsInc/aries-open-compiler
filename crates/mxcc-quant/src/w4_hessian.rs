// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use faer::linalg::{matmul::matmul, solvers::Llt, triangular_inverse::invert_lower_triangular};
use faer::{Accum, Mat, MatRef, Par, Side};
use rayon::prelude::*;

/// Compute the upper Cholesky factor of the damped inverse Hessian. The input
/// stores the activation columns contiguously in GPTQ's column order.
pub(super) fn inverse_cholesky(
    x_transposed: &[f64],
    k: usize,
    n_tokens: usize,
    damp_percent: f32,
) -> Option<Vec<f64>> {
    let x = MatRef::from_column_major_slice(x_transposed, n_tokens, k);
    let par = Par::rayon(rayon::current_num_threads());
    let mut h = Mat::zeros(k, k);
    matmul(
        h.as_mut(),
        Accum::Replace,
        x.transpose(),
        x,
        1.0 / n_tokens as f64,
        par,
    );

    let mean_diag = (0..k).map(|i| h[(i, i)].abs()).sum::<f64>() / k as f64;
    let base_damp = (f64::from(damp_percent) * mean_diag).max(1e-6);
    let mut applied_damp = 0.0;
    let mut factor = None;
    for retry in 0..5 {
        let damp = base_damp * 10f64.powi(retry);
        for i in 0..k {
            h[(i, i)] += damp - applied_damp;
        }
        applied_damp = damp;

        // If J reverses the columns and J H J = L Lᵀ, then
        // H = (J L J)(J L J)ᵀ. The upper factor U of H⁻¹ = Uᵀ U
        // is therefore J L⁻¹ J.
        let reversed = h.as_ref().reverse_rows_and_cols().as_dyn_stride();
        if let Ok(llt) = Llt::new(reversed, Side::Lower) {
            factor = Some(llt);
            break;
        }
    }
    let factor = factor?;
    drop(h);
    let mut inverse = Mat::zeros(k, k);
    invert_lower_triangular(inverse.as_mut(), factor.L(), par);
    drop(factor);

    let mut upper = vec![0.0; k * k];
    upper.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
        for (j, dst) in row.iter_mut().enumerate().skip(i) {
            *dst = inverse[(k - 1 - i, k - 1 - j)];
        }
    });
    Some(upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_cholesky_matches_damped_gram_matrix() {
        let x = [[2.0, 3.0, 7.0], [5.0, -2.0, 1.0], [3.0, 4.0, 3.0]];
        let k = x.len();
        let xt = x.as_flattened();
        let u = inverse_cholesky(xt, k, k, 0.01).unwrap();
        let mut h = Mat::from_fn(k, k, |i, j| {
            x[i].iter().zip(x[j]).map(|(a, b)| a * b).sum::<f64>() / k as f64
        });
        let damp = (0..k).map(|i| h[(i, i)]).sum::<f64>() / k as f64 * f64::from(0.01f32);
        for i in 0..k {
            h[(i, i)] += damp;
        }
        let u = MatRef::from_row_major_slice(&u, k, k);
        let u_t_u = u.transpose() * u;
        let product = h.as_ref() * u_t_u.as_ref();
        for i in 0..k {
            for j in 0..k {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((product[(i, j)] - expected).abs() < 1e-9);
            }
        }
    }
}
