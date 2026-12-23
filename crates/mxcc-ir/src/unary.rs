// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Elementwise functions of one input, computed in FP64 with `libm` and rounded once to FP32.
//!
//! `aries-open-runtime` runs the same functions from `onnx_unary.rs`, so both give the same bits.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Unary {
    /// `x * Phi(x)`: ONNX `Gelu` with `approximate = "none"`, the default.
    GeluErf,
    /// Round toward zero, as a cast to an integer type and integer division do.
    Trunc,
    /// 1 for every value but 0, as a cast to BOOL does.
    NonZero,
    /// Keep the low `bits` of an integer, as a cast to a narrower integer type does.
    Wrap { bits: u8, signed: bool },
}

impl Unary {
    pub fn apply(self, x: f32) -> f32 {
        let v = f64::from(x);
        (match self {
            // `erfc` keeps the digits that `1 + erf` loses for negative inputs.
            Self::GeluErf => 0.5 * v * libm::erfc(-v * std::f64::consts::FRAC_1_SQRT_2),
            // Integers have no negative zero.
            Self::Trunc => v.trunc() + 0.0,
            Self::Wrap { bits, signed } => {
                let range = 2f64.powi(i32::from(bits));
                let low = if signed { -range / 2.0 } else { 0.0 };
                v - range * ((v - low) / range).floor()
            }
            Self::NonZero => f64::from(u8::from(v != 0.0)),
        }) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_gelu_keeps_small_negative_tails() {
        // Reference values of x * Phi(x) in double precision.
        for (x, want) in [
            (-6.0f32, -5.919_528e-9f32),
            (-3.0, -0.004_049_694),
            (-0.5, -0.154_268_77),
            (0.0, 0.0),
            (1.0, 0.841_344_8),
            (100.0, 100.0),
            (-1e38, 0.0),
        ] {
            let got = Unary::GeluErf.apply(x);
            assert!((got - want).abs() <= 2e-6 * want.abs(), "{x}: {got} {want}");
        }
        assert_eq!(Unary::Trunc.apply(-2.7), -2.0);
        assert_eq!(Unary::Trunc.apply(-0.5).to_bits(), 0);
        let wrap = |bits, signed, x| Unary::Wrap { bits, signed }.apply(x);
        assert_eq!(wrap(8, false, 300.0), 44.0);
        assert_eq!(wrap(8, false, -1.0), 255.0);
        assert_eq!(wrap(8, true, 200.0), -56.0);
        assert_eq!(wrap(16, true, -32768.0), -32768.0);
    }
}
