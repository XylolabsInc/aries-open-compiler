// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Tensor I/O helpers supporting `.npy` (`f32`, `i8`, `u8`), raw `.bin`/`.i8`/`.f32`, and stdin,
//! using shape and quantization metadata from `.mxq` `@IPT` / `@OPT` descriptors.

use std::io::Read;
use std::path::Path;

use mxcc_container::TensorDesc;

use crate::SimError;

/// Decoded input tensor read from disk or stdin.
#[derive(Debug, Clone)]
pub enum LoadedTensor {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I8 { shape: Vec<usize>, data: Vec<i8> },
}

impl LoadedTensor {
    /// Convert to signed INT8 bytes quantized with `scale` (no-op if already `I8`).
    pub fn to_i8(&self, scale: f32) -> Vec<i8> {
        match self {
            Self::I8 { data, .. } => data.clone(),
            Self::F32 { data, .. } => {
                let s = scale.max(1e-8);
                data.iter()
                    .map(|&v| (v / s).round().clamp(-128.0, 127.0) as i8)
                    .collect()
            }
        }
    }

    /// Convert to float32 values dequantizing with `scale` if `I8`.
    pub fn to_f32(&self, scale: f32) -> Vec<f32> {
        match self {
            Self::F32 { data, .. } => data.clone(),
            Self::I8 { data, .. } => data.iter().map(|&v| f32::from(v) * scale).collect(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32 { shape, .. } | Self::I8 { shape, .. } => shape,
        }
    }
}

/// Read an input tensor from a `.npy` file, raw `.bin`/`.i8`/`.f32` file, or stdin (`"-"`),
/// inferring shape and dtype from the container's `@IPT` descriptor when reading raw bytes.
pub fn load_input_for_desc(
    spec: &str,
    desc: &TensorDesc,
    force_raw_i8: bool,
) -> Result<LoadedTensor, SimError> {
    let bytes = if spec == "-" {
        let mut buf = Vec::new();
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| SimError::Io(format!("reading stdin: {e}")))?;
        buf
    } else {
        std::fs::read(spec).map_err(|e| SimError::Io(format!("reading {spec}: {e}")))?
    };

    // Detect NumPy magic regardless of extension (works over stdin too)
    if bytes.len() >= 10 && &bytes[0..6] == b"\x93NUMPY" {
        return parse_npy_bytes(&bytes);
    }

    let logical_shape = [
        desc.logical_shape[0] as usize,
        desc.logical_shape[1] as usize,
        desc.logical_shape[2] as usize,
    ];
    let logical_elems: usize = logical_shape.iter().product();
    let padded_elems: usize = (desc.padded_shape[0] as usize)
        * (desc.padded_shape[1] as usize)
        * (desc.padded_shape[2] as usize);

    let ext = Path::new(spec)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    let treat_as_i8 = force_raw_i8
        || matches!(ext.as_deref(), Some("i8"))
        || (ext.as_deref() != Some("f32")
            && (bytes.len() == logical_elems || bytes.len() == padded_elems));

    if treat_as_i8 {
        if bytes.len() != logical_elems && bytes.len() != padded_elems {
            return Err(SimError::Io(format!(
                "raw INT8 input {spec} has {} bytes, expected {logical_elems} (logical {:?}) or {padded_elems} (padded {:?})",
                bytes.len(),
                desc.logical_shape,
                desc.padded_shape
            )));
        }
        let shape = if bytes.len() == logical_elems {
            logical_shape.to_vec()
        } else {
            vec![
                desc.padded_shape[0] as usize,
                desc.padded_shape[1] as usize,
                desc.padded_shape[2] as usize,
            ]
        };
        return Ok(LoadedTensor::I8 {
            shape,
            data: bytes.into_iter().map(|b| b as i8).collect(),
        });
    }

    if bytes.len() == logical_elems * 4 {
        let data: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        return Ok(LoadedTensor::F32 {
            shape: logical_shape.to_vec(),
            data,
        });
    }

    Err(SimError::Io(format!(
        "input {spec} has {} bytes; expected {logical_elems} raw i8 bytes or {} raw f32 bytes for {:?}",
        bytes.len(),
        logical_elems * 4,
        desc.logical_shape
    )))
}

/// Parse a NumPy `.npy` v1/v2/v3 buffer supporting `<f4`/`|f4` (float32) and `|i1`/`|u1` (int8).
pub fn parse_npy_bytes(bytes: &[u8]) -> Result<LoadedTensor, SimError> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(SimError::Io("missing \\x93NUMPY magic".into()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(SimError::Io("truncated .npy v2 header".into()));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(SimError::Io(format!("unsupported .npy version {other}")));
        }
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err(SimError::Io(".npy header exceeds file size".into()));
    }
    let header = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| SimError::Io(format!("invalid .npy header UTF-8: {e}")))?;
    if header.contains("True") {
        return Err(SimError::Io(
            "Fortran-order .npy arrays are unsupported".into(),
        ));
    }
    let shape = parse_npy_shape(header)?;
    let elems: usize = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| SimError::Io(".npy shape overflow".into()))?;
    let raw = &bytes[data_start..];

    if header.contains("<f4") || header.contains("|f4") || header.contains("float32") {
        if raw.len() != elems * 4 {
            return Err(SimError::Io(format!(
                ".npy f32 payload length {} != expected {}",
                raw.len(),
                elems * 4
            )));
        }
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(LoadedTensor::F32 { shape, data })
    } else if header.contains("|i1")
        || header.contains("<i1")
        || header.contains("|u1")
        || header.contains("<u1")
    {
        if raw.len() != elems {
            return Err(SimError::Io(format!(
                ".npy i8/u8 payload length {} != expected {elems}",
                raw.len()
            )));
        }
        let data = raw.iter().map(|&b| b as i8).collect();
        Ok(LoadedTensor::I8 { shape, data })
    } else {
        Err(SimError::Io(format!(
            "unsupported .npy dtype (expected <f4 or |i1): {header}"
        )))
    }
}

/// Write a signed INT8 NumPy `.npy` v1 file (`|i1`).
pub fn write_npy_i8(path: impl AsRef<Path>, shape: &[usize], data: &[i8]) -> Result<(), SimError> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let inner: Vec<String> = shape.iter().map(ToString::to_string).collect();
        format!("({})", inner.join(", "))
    };
    let mut dict = format!("{{'descr': '|i1', 'fortran_order': False, 'shape': {shape_str}, }}");
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');

    let mut out = Vec::with_capacity(10 + dict.len() + data.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.extend(data.iter().map(|&v| v as u8));
    std::fs::write(path, out).map_err(|e| SimError::Io(e.to_string()))
}

fn parse_npy_shape(header: &str) -> Result<Vec<usize>, SimError> {
    let idx = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| SimError::Io("missing shape key in .npy header".into()))?;
    let rest = &header[idx..];
    let lp = rest
        .find('(')
        .ok_or_else(|| SimError::Io("missing '(' in .npy shape".into()))?;
    let rp = rest[lp..]
        .find(')')
        .ok_or_else(|| SimError::Io("missing ')' in .npy shape".into()))?;
    let inner = &rest[lp + 1..lp + rp];
    let mut dims = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let d = t
            .parse::<usize>()
            .map_err(|_| SimError::Io(format!("bad .npy shape dim {t:?}")))?;
        dims.push(d);
    }
    Ok(dims)
}
