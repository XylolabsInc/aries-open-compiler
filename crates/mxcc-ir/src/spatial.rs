// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};

/// Static batch-one reindexing, expressed in ONNX NCHW order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Spatial {
    ChannelSlice {
        start: usize,
        end: usize,
        total: usize,
    },
    ConcatChannels,
    Nearest {
        y: usize,
        x: usize,
    },
}

impl Spatial {
    pub fn shape(&self, inputs: &[&[usize]]) -> Option<Vec<usize>> {
        let &[1, c, h, w] = *inputs.first()? else {
            return None;
        };
        match *self {
            Self::ChannelSlice { start, end, total }
                if total == c && start < end && end <= total =>
            {
                Some(vec![1, end - start, h, w])
            }
            Self::ConcatChannels => {
                let channels = inputs.iter().try_fold(0usize, |sum, &shape| {
                    let &[1, k, y, x] = shape else { return None };
                    if (y, x) != (h, w) {
                        return None;
                    }
                    sum.checked_add(k)
                })?;
                Some(vec![1, channels, h, w])
            }
            Self::Nearest { y, x } if y > 0 && x > 0 => {
                Some(vec![1, c, h.checked_mul(y)?, w.checked_mul(x)?])
            }
            _ => None,
        }
    }

    /// Reorder elements without changing their representation. The caller
    /// supplies the conversion between input and output quantization scales.
    pub fn apply<T: Copy>(
        &self,
        inputs: &[(&[usize], &[T])],
        mut convert: impl FnMut(usize, T) -> T,
    ) -> Result<Vec<T>, String> {
        let shapes: Vec<_> = inputs.iter().map(|v| v.0).collect();
        let out = self.shape(&shapes).ok_or("invalid NCHW reindexing")?;
        if inputs
            .iter()
            .any(|(s, d)| s.iter().product::<usize>() != d.len())
        {
            return Err("invalid reindexing input length".into());
        }
        let (shape, src) = inputs[0];
        let hw = shape[2] * shape[3];
        let mut data = Vec::with_capacity(out.iter().product());
        match *self {
            Self::ChannelSlice { start, end, .. } => {
                data.extend(src[start * hw..end * hw].iter().map(|&v| convert(0, v)))
            }
            Self::ConcatChannels => {
                for (i, (_, values)) in inputs.iter().enumerate() {
                    data.extend(values.iter().map(|&v| convert(i, v)));
                }
            }
            Self::Nearest { y, x } => {
                for row in src.chunks_exact(shape[3]) {
                    for _ in 0..y {
                        for &v in row {
                            data.extend(std::iter::repeat_n(convert(0, v), x));
                        }
                    }
                }
            }
        }
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn channels_and_nearest_use_nchw_order() {
        let both = Spatial::ConcatChannels
            .apply(
                &[(&[1, 1, 1, 2], &[1, 2]), (&[1, 1, 1, 2], &[3, 4])],
                |i, v| v + i as u8,
            )
            .unwrap();
        assert_eq!(both, [1, 2, 4, 5]);
        let half = Spatial::ChannelSlice {
            start: 1,
            end: 2,
            total: 2,
        }
        .apply(&[(&[1, 2, 1, 2], &both)], |_, v| v)
        .unwrap();
        assert_eq!(half, [4, 5]);
        let up = Spatial::Nearest { x: 2, y: 2 }
            .apply(&[(&[1, 1, 1, 2], &half)], |_, v| v)
            .unwrap();
        assert_eq!(up, [4, 4, 5, 5, 4, 4, 5, 5]);
    }
}
