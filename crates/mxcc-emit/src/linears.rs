// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Bundles of independent linear projections (`mxcc compile-linears`) for models whose host
//! loop is not one of the built-in LLM families, such as vision-language-action policies.
//!
//! A JSON manifest lists every projection with raw little-endian FP32 files: the weight
//! `[n, k]`, the calibrated peak gain per output channel (`max |y_c| / max |x|` over the
//! calibration rows, the statistic `compile-llm` collects), an optional bias `[n]` and optional
//! calibration input rows `[r, k]` for GPTQ. Each projection becomes one GEMM subgraph (or OC
//! shards) with the same quantizers, output-scale rules and dynamic input scaling as
//! `compile-llm`. A bias is stored as the host tensor `<name>.bias` and added by the host after
//! the projection, because the host rescales every input row.

use std::path::{Path, PathBuf};

use mxcc_container::MxqFile;
use mxcc_ext::{
    ArchComponentRef, ArchFamily, HostTensorDtype, LayerQuantMeta, MxqPackBuilder, QuantMethodTag,
    QuantScheme, TensorLayout, XyloArch, XyloDynParams, XyloExt, XyloHybridGraph, XyloIoHints,
    XyloQuant,
};
use mxcc_quant::{W4GptqOptions, WeightQuantMethod};
use mxcc_sim::validate_container;
use mxcc_target::{AriesGemmIsaKnobs, AriesGemmSpec, CoreMode, compile_aries_gemm};
use serde::{Deserialize, Serialize};

use crate::llm::{
    O16Headroom, cosine_f32, f32_slice_to_le_bytes, matmul_batch_f32, o16_out_step,
    partition_oc_shards, quantize_projection,
};
use crate::sim::CachedAriesLinear;
use crate::{EmitError, Result};

/// One projection of a [`LinearsManifest`]. Paths are relative to the manifest's directory.
/// An unknown key is an error: a misspelled `bias` must not build a pack without one.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearEntry {
    /// Subgraph base name (`<name>.mxq`, or `<name>_s<i>.mxq` when sharded).
    pub name: String,
    /// Role recorded in the architecture components (for example `vision_qkv`).
    pub role: String,
    /// Output channels.
    pub n: usize,
    /// Input channels.
    pub k: usize,
    /// Raw FP32 weight `[n, k]`, row-major.
    pub weight: PathBuf,
    /// Raw FP32 calibrated peak gain `[n]`: `max_t |y_tc| / max_j |x_tj|`.
    pub gain: PathBuf,
    /// Optional raw FP32 bias `[n]`, stored as host tensor `<name>.bias`.
    #[serde(default)]
    pub bias: Option<PathBuf>,
    /// Optional raw FP32 calibration inputs `[r, k]` (GPTQ Hessian and the build cosine check).
    #[serde(default)]
    pub calib: Option<PathBuf>,
    /// Rows of the batched variant (`0` emits only the one-row variant).
    #[serde(default)]
    pub prefill_rows: usize,
    /// Input width of the compiled subgraph, set by the compiler (see [`padded_k`]); the host
    /// sends `k` values per row and the runtime appends zeros.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_pad: Option<usize>,
}

/// Input width a projection is compiled at: `k` rounded up to whole 64-channel tiles, plus one
/// more tile when that count is odd and above one. A GEMM over an odd number of K tiles replays
/// its MAC over all but the last tile (for example `r56 = 896` at `K = 960`), a rule 5b
/// geometry outside the canonical set; zero columns change no output value, because the dynamic
/// input scale, the accumulator guard and every dot product ignore them.
pub fn padded_k(k: usize) -> usize {
    let tiles = k.div_ceil(64);
    if tiles > 1 && tiles % 2 == 1 {
        (tiles + 1) * 64
    } else {
        tiles * 64
    }
}

/// `compile-linears` manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearsManifest {
    pub model_name: String,
    pub projections: Vec<LinearEntry>,
}

/// Calibration rows run through the simulator for the cosine.
const COSINE_ROWS: usize = 64;
/// The gain file must cover the gains the calibration rows show, up to rounding.
const GAIN_SLACK: f32 = 1.05;
/// Lowest cosine of the simulator against FP32 a pack may have. SmolVLA's layers are over 0.999.
const MIN_COSINE: f64 = 0.95;

/// Options of [`compile_linears_to_mxqpack`].
#[derive(Debug, Clone)]
pub struct CompileLinearsOptions {
    /// Weight width (`8` or `4`).
    pub bits: u8,
    /// Input activation width (`8` or `16`).
    pub act_bits: u8,
    /// Output activation width (`8` or `16`).
    pub out_bits: u8,
    pub o16_out_headroom: O16Headroom,
    pub core_mode: CoreMode,
    pub weight_method: WeightQuantMethod,
    /// Requested OC shards per projection (raised when a shard would exceed the bank budget).
    pub oc_shards: usize,
}

impl Default for CompileLinearsOptions {
    fn default() -> Self {
        Self {
            bits: 8,
            act_bits: 16,
            out_bits: 16,
            o16_out_headroom: O16Headroom::X4,
            core_mode: CoreMode::Global8,
            weight_method: WeightQuantMethod::MseClip,
            oc_shards: 1,
        }
    }
}

/// Build report of [`compile_linears_to_mxqpack`].
#[derive(Debug, Clone, Default)]
pub struct CompileLinearsSummary {
    pub projections: usize,
    pub subgraphs: usize,
    pub host_tensors: usize,
    pub npu_weight_bytes: u64,
    /// `(name, cosine)` of the cached simulator against FP32 on each projection's calibration
    /// rows (projections without calibration rows are not listed).
    pub calib_cosines: Vec<(String, f64)>,
    /// `(name, count)` of outputs with a zero gain that are zero on every calibration row.
    pub zero_outputs: Vec<(String, usize)>,
}

fn read_f32_file(path: &Path, expect: Option<usize>) -> Result<Vec<f32>> {
    let raw = std::fs::read(path)
        .map_err(|e| EmitError::Other(format!("reading {}: {e}", path.display())))?;
    if !raw.len().is_multiple_of(4) {
        return Err(EmitError::Other(format!(
            "{}: {} bytes is not a whole number of f32 values",
            path.display(),
            raw.len()
        )));
    }
    let v: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    if let Some(n) = expect
        && v.len() != n
    {
        return Err(EmitError::Other(format!(
            "{}: {} values, expected {n}",
            path.display(),
            v.len()
        )));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(EmitError::Other(format!(
            "{}: non-finite value",
            path.display()
        )));
    }
    Ok(v)
}

/// Read a layer's gains. Single zeros pass here; [`check_gains`] wants proof that such an output is
/// always zero.
fn read_gain(base: &Path, e: &LinearEntry) -> Result<Vec<f32>> {
    let gain = read_f32_file(&base.join(&e.gain), Some(e.n))
        .map_err(|error| EmitError::Other(format!("{}: {error}", e.name)))?;
    if gain.iter().any(|&g| g < 0.0) || gain.iter().all(|&g| g == 0.0) {
        return Err(EmitError::Other(format!(
            "{}: the gains must not be negative or all zero",
            e.name
        )));
    }
    Ok(gain)
}

/// Refuse gains that cannot belong to these weights. `fp` holds the FP32 outputs of `rows`. Gains
/// from another layer, in other units or for transposed weights are smaller than what the rows
/// show in at least one channel, and their outputs would be cut off.
///
/// A zero gain says that the output is always zero, so every row must show exactly that. Returns the
/// number of such outputs.
fn check_gains(name: &str, gain: &[f32], rows: &[Vec<f32>], fp: &[Vec<f32>]) -> Result<usize> {
    let zeros = gain.iter().filter(|&&g| g == 0.0).count();
    // Rows that are all zero give zero outputs for any weights.
    if zeros > 0 && rows.iter().flatten().all(|&x| x == 0.0) {
        return Err(EmitError::Other(format!(
            "{name}: {zeros} gains are zero; that needs calibration rows (calib) with other values than zero, to show that these outputs are always zero"
        )));
    }
    for (x, y) in rows.iter().zip(fp) {
        let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let over = |(y, &g): (&f32, &f32)| {
            let most = if g == 0.0 { 0.0 } else { GAIN_SLACK * g * peak };
            y.abs() > most
        };
        if let Some(c) = y.iter().zip(gain).position(over) {
            return Err(EmitError::Other(format!(
                "{name}: output {c} reaches a gain of {} on the calibration rows, the gain file says {}; \
                 check that weight, gain and calib belong together and that the weight is [n, k]",
                y[c].abs() / peak,
                gain[c]
            )));
        }
    }
    Ok(zeros)
}

/// The per-channel output scales `compile-llm` derives from peak gains: every channel of a
/// 64-channel tile at least 1/256 of the tile's largest gain, times `1.85 / 127`.
pub fn out_scales_from_gains(gain: &[f32]) -> Vec<f32> {
    let oc = gain.len();
    let gmax: Vec<f32> = gain.iter().map(|&g| g.max(1e-6)).collect();
    let mut out = vec![0.0f32; oc];
    for blk in 0..oc.div_ceil(64) {
        let s0 = blk * 64;
        let s1 = (s0 + 64).min(oc);
        let tmax = gmax[s0..s1].iter().copied().fold(1e-6f32, f32::max);
        let floor = tmax / 256.0;
        for o in s0..s1 {
            out[o] = (gmax[o].max(floor) * 1.85 / 127.0).max(1e-7);
        }
    }
    out
}

/// Compile every projection of the manifest at `manifest_path` into one `.mxqpack`.
pub fn compile_linears_to_mxqpack(
    manifest_path: &Path,
    opts: &CompileLinearsOptions,
) -> Result<(Vec<u8>, CompileLinearsSummary)> {
    let text = std::fs::read_to_string(manifest_path)
        .map_err(|e| EmitError::Other(format!("reading {}: {e}", manifest_path.display())))?;
    let manifest: LinearsManifest = serde_json::from_str(&text)
        .map_err(|e| EmitError::Other(format!("{}: {e}", manifest_path.display())))?;
    let base = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    compile_linears_manifest(&manifest, base, opts)
}

/// [`compile_linears_to_mxqpack`] on a parsed manifest whose paths are relative to `base`.
pub fn compile_linears_manifest(
    manifest: &LinearsManifest,
    base: &Path,
    opts: &CompileLinearsOptions,
) -> Result<(Vec<u8>, CompileLinearsSummary)> {
    if !matches!(opts.bits, 4 | 8) {
        return Err(EmitError::Other(format!(
            "compile-linears supports 4- and 8-bit weights, not {}",
            opts.bits
        )));
    }
    if !matches!(opts.act_bits, 8 | 16) || !matches!(opts.out_bits, 8 | 16) {
        return Err(EmitError::Other(
            "activation and output widths must be 8 or 16".into(),
        ));
    }
    if manifest.projections.is_empty() {
        return Err(EmitError::Other("the manifest has no projections".into()));
    }
    let mut seen = std::collections::BTreeSet::new();
    for e in &manifest.projections {
        let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
        if e.name.is_empty() || e.name.starts_with('.') || !e.name.chars().all(plain) {
            return Err(EmitError::Other(format!(
                "{:?} is not a projection name: use letters, digits, '_', '-' and '.'",
                e.name
            )));
        }
        if matches!(opts.weight_method, WeightQuantMethod::Gptq { .. }) && e.calib.is_none() {
            return Err(EmitError::Other(format!(
                "{}: gptq needs calibration rows (calib)",
                e.name
            )));
        }
        if !seen.insert(e.name.as_str()) {
            return Err(EmitError::Other(format!("duplicate projection {}", e.name)));
        }
        if e.n == 0 || e.k == 0 {
            return Err(EmitError::Other(format!("{}: empty shape", e.name)));
        }
        // For every projection before the first one is compiled, which takes much longer.
        read_gain(base, e)?;
    }

    let mut builder = MxqPackBuilder::new(manifest.model_name.clone());
    let mut stored = manifest.clone();
    if opts.act_bits == 16 || opts.out_bits == 16 {
        builder.require_a16_activations();
    }

    let in_scale = if opts.act_bits == 16 {
        1.0f32 / 32_639.0
    } else {
        1.0f32 / 127.0
    };
    let mut summary = CompileLinearsSummary::default();
    let mut components = Vec::new();
    let mut quant_layers = Vec::new();
    let mut any_batched = false;

    for (ei, e) in manifest.projections.iter().enumerate() {
        let (oc, k) = (e.n, e.k);
        let ic = padded_k(k);
        let mut w = read_f32_file(&base.join(&e.weight), Some(oc * k))?;
        if ic != k {
            w = w
                .chunks_exact(k)
                .flat_map(|row| row.iter().copied().chain(std::iter::repeat_n(0.0, ic - k)))
                .collect();
        }
        stored.projections[ei].k_pad = Some(ic);
        let gain = read_gain(base, e)?;
        let calib_rows: Option<Vec<Vec<f32>>> = match &e.calib {
            Some(p) => {
                let flat = read_f32_file(&base.join(p), None)?;
                if !flat.len().is_multiple_of(k) || flat.is_empty() {
                    return Err(EmitError::Other(format!(
                        "{}: calibration rows are not a multiple of k = {k}",
                        e.name
                    )));
                }
                Some(
                    flat.chunks_exact(k)
                        .map(|row| {
                            let mut r = row.to_vec();
                            r.resize(ic, 0.0);
                            r
                        })
                        .collect(),
                )
            }
            None => None,
        };
        let rows: &[Vec<f32>] = calib_rows.as_deref().unwrap_or_default();
        let mut fp = matmul_batch_f32(rows, &w, oc, ic);
        // Every row counts here: a transposed layer can pass on the first few.
        let zeros = check_gains(&e.name, &gain, rows, &fp)?;
        if zeros > 0 {
            summary.zero_outputs.push((e.name.clone(), zeros));
        }
        fp.truncate(COSINE_ROWS);
        if let Some(bp) = &e.bias {
            let b = read_f32_file(&base.join(bp), Some(oc))?;
            builder
                .add_host_tensor(
                    format!("{}.bias", e.name),
                    HostTensorDtype::Fp32,
                    vec![oc as u64],
                    &f32_slice_to_le_bytes(&b),
                )
                .map_err(|e| EmitError::Other(e.to_string()))?;
            summary.host_tensors += 1;
        }

        let int8_scales = out_scales_from_gains(&gain);
        let out_scales: Vec<f32> = if opts.out_bits == 16 {
            int8_scales
                .iter()
                .map(|&s| o16_out_step(s, opts.o16_out_headroom))
                .collect()
        } else {
            int8_scales
        };

        let qw = quantize_projection(
            opts.weight_method,
            W4GptqOptions::default(),
            &w,
            oc,
            ic,
            opts.bits,
            None,
            calib_rows.as_deref(),
            None,
        );

        let prefill: Vec<usize> = if e.prefill_rows > 1 {
            vec![e.prefill_rows]
        } else {
            Vec::new()
        };
        let knobs = AriesGemmIsaKnobs::default()
            .with_act_bits(opts.act_bits, opts.out_bits)
            .with_o16_headroom_log2(if opts.out_bits == 16 {
                opts.o16_out_headroom.log2()
            } else {
                0
            });
        let n_shards = if crate::gemma4::shards_fit_resident_budget(
            oc,
            ic,
            opts.bits,
            opts.oc_shards.max(1),
            opts.core_mode,
            &prefill,
            knobs,
        ) {
            opts.oc_shards.max(1)
        } else {
            crate::gemma4::compute_shard_count_for_mode_resident_checked(
                oc,
                ic,
                opts.bits,
                opts.oc_shards.max(1),
                false,
                opts.core_mode,
                &prefill,
                knobs,
            )?
        };
        let ranges = partition_oc_shards(oc, n_shards);
        let mut sims = Vec::with_capacity(ranges.len());
        for (si, &(oc0, n_sh)) in ranges.iter().enumerate() {
            let shard_name = if ranges.len() == 1 {
                e.name.clone()
            } else {
                format!("{}_s{si}", e.name)
            };
            let os = &out_scales[oc0..oc0 + n_sh];
            let spec = AriesGemmSpec {
                name: &shard_name,
                m: 1,
                k: ic,
                n: n_sh,
                bits: opts.bits,
                w_q: &qw.qdata[oc0 * ic..(oc0 + n_sh) * ic],
                w_scales: &qw.scales[oc0..oc0 + n_sh],
                bias: None,
                in_scale,
                out_scale: os[0],
                out_scales: Some(os),
                mxq_version: 8,
                core_mode: opts.core_mode,
                knobs,
            };
            let mxq = if prefill.is_empty() {
                compile_aries_gemm(&spec)?
            } else {
                any_batched = true;
                mxcc_target::compile_aries_gemm_variants(
                    &spec,
                    &prefill,
                    mxcc_target::BatchedGemmKnobs::default(),
                )?
            };
            let rep = validate_container(&mxq);
            if !rep.is_ok() {
                return Err(EmitError::Other(format!(
                    "subgraph '{shard_name}' failed static validation: {:?}",
                    rep.errors().collect::<Vec<_>>()
                )));
            }
            let bytes = mxq.to_bytes();
            if calib_rows.is_some() {
                let parsed = MxqFile::parse(&bytes)
                    .map_err(|err| EmitError::Other(format!("re-parse {shard_name}: {err}")))?;
                sims.push(
                    CachedAriesLinear::from_mxq(&parsed)
                        .map_err(|err| EmitError::Other(format!("{shard_name}: {err}")))?,
                );
            }
            let entry = format!("{shard_name}.mxq");
            builder
                .add_mxq_subgraph(&entry, &bytes)
                .map_err(|e| EmitError::Other(e.to_string()))?;
            summary.subgraphs += 1;
            summary.npu_weight_bytes += (n_sh as u64 * ic as u64 * u64::from(opts.bits)) / 8;
            components.push(ArchComponentRef {
                name: entry,
                role: e.role.clone(),
                input_shape: vec![e.prefill_rows.max(1) as i64, ic as i64],
                output_shape: vec![e.prefill_rows.max(1) as i64, n_sh as i64],
            });
        }

        if calib_rows.is_some() {
            let mut sim = vec![Vec::with_capacity(oc); fp.len()];
            for s in &sims {
                for (dst, y) in sim.iter_mut().zip(s.run_batch_dynamic(&rows[..fp.len()])) {
                    dst.extend_from_slice(&y);
                }
            }
            let a: Vec<f32> = fp.into_iter().flatten().collect();
            let b: Vec<f32> = sim.into_iter().flatten().collect();
            let cosine = cosine_f32(&a, &b);
            if cosine.is_nan() || cosine < MIN_COSINE {
                return Err(EmitError::Other(format!(
                    "{}: the simulator's outputs have a cosine of only {cosine:.4} to FP32 on the \
                     calibration rows, expected at least {MIN_COSINE}",
                    e.name
                )));
            }
            summary.calib_cosines.push((e.name.clone(), cosine));
        }

        quant_layers.push(LayerQuantMeta {
            name: e.name.clone(),
            weight_bits: opts.bits,
            act_bits: opts.act_bits,
            group_size: 0,
            method: match opts.weight_method {
                WeightQuantMethod::MinMax => QuantMethodTag::MinMax,
                WeightQuantMethod::Gptq { .. } if calib_rows.is_some() => QuantMethodTag::Gptq,
                _ => QuantMethodTag::Mse,
            },
            scales: vec![in_scale, out_scales[0]],
            zero_points: Vec::new(),
            smooth_scales: Vec::new(),
            outlier_channels: Vec::new(),
            w6_planes: None,
        });
        summary.projections += 1;
    }

    let manifest_bytes =
        serde_json::to_vec_pretty(&stored).map_err(|e| EmitError::Other(e.to_string()))?;
    builder
        .add_config("linears_manifest.json", &manifest_bytes)
        .map_err(|e| EmitError::Other(e.to_string()))?;
    if any_batched {
        builder.require_batched_gemm();
    }
    let mut arch = XyloArch::new(ArchFamily::Vlm);
    arch.model_name = Some(manifest.model_name.clone());
    arch.components = components;
    let xylo_ext = XyloExt {
        xylo_dyn_params: Some(XyloDynParams::aries_mla100_default()),
        xylo_arch: Some(arch),
        xylo_io_hints: Some(XyloIoHints {
            input_layout: TensorLayout::SeqHidden,
            output_layout: TensorLayout::SeqHidden,
            tile_alignment: Some([1, 1, 64]),
            ..XyloIoHints::default()
        }),
        xylo_quant: Some(XyloQuant {
            scheme: match (opts.bits, opts.act_bits) {
                (8, 8) => QuantScheme::W8A8,
                (4, 8) => QuantScheme::W4A8,
                (4, 16) => QuantScheme::W4A16,
                _ => QuantScheme::MixedBit,
            },
            default_weight_bits: opts.bits,
            default_act_bits: opts.act_bits,
            default_group_size: 0,
            layers: quant_layers,
            imatrix: None,
            bits_map: None,
            gptq_prior: None,
        }),
        xylo_mesh: None,
        xylo_hybrid: Some(XyloHybridGraph {
            inputs: vec!["rows".to_string()],
            outputs: vec!["rows".to_string()],
            nodes: Vec::new(),
        }),
        ..XyloExt::default()
    };
    let bytes = builder
        .with_xylo_ext(xylo_ext)
        .build_bytes()
        .map_err(|e| EmitError::Other(e.to_string()))?;
    Ok((bytes, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write_f32(path: &Path, v: &[f32]) {
        std::fs::write(path, f32_slice_to_le_bytes(v)).unwrap();
    }

    #[test]
    fn tile_floor_matches_compile_llm() {
        let mut g = vec![1.0f32; 64];
        g[3] = 0.0;
        g[7] = 512.0;
        let s = out_scales_from_gains(&g);
        assert!((s[7] - 512.0 * 1.85 / 127.0).abs() < 1e-4);
        assert!((s[3] - 2.0 * 1.85 / 127.0).abs() < 1e-6);
    }

    #[test]
    fn pads_odd_tile_counts_to_even() {
        assert_eq!(padded_k(32), 64);
        assert_eq!(padded_k(64), 64);
        assert_eq!(padded_k(320), 384);
        assert_eq!(padded_k(720), 768);
        assert_eq!(padded_k(768), 768);
        assert_eq!(padded_k(960), 1024);
        assert_eq!(padded_k(1440), 1536);
        assert_eq!(padded_k(12_288), 12_288);
    }

    struct Dir(PathBuf);

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// One square projection with calibration rows and matching gains.
    fn fixture(name: &str) -> (Dir, LinearsManifest, Vec<f32>, Vec<f32>) {
        let dir =
            Dir(std::env::temp_dir().join(format!("mxcc-linears-{name}-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let (n, k, r) = (256usize, 256usize, 80usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7919 % 263) as f32 / 263.0 - 0.5) * 0.2 * (1.0 + (i / k) as f32 / 32.0))
            .collect();
        let xs: Vec<f32> = (0..r * k)
            .map(|i| ((i * 104_729 % 211) as f32 / 211.0 - 0.5) * 3.0)
            .collect();
        let rows: Vec<Vec<f32>> = xs.chunks_exact(k).map(<[f32]>::to_vec).collect();
        let mut gain = vec![0.0f32; n];
        for (x, y) in rows.iter().zip(matmul_batch_f32(&rows, &w, n, k)) {
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (g, v) in gain.iter_mut().zip(y) {
                *g = g.max(v.abs() / peak);
            }
        }
        write_f32(&dir.0.join("w.f32"), &w);
        write_f32(&dir.0.join("g.f32"), &gain);
        write_f32(&dir.0.join("c.f32"), &xs);
        let entry = json!({"name": "p0", "role": "t", "n": n, "k": k, "weight": "w.f32", "gain": "g.f32", "calib": "c.f32", "prefill_rows": 64});
        let manifest = json!({"model_name": "test", "projections": [entry]});
        (dir, serde_json::from_value(manifest).unwrap(), w, gain)
    }

    #[test]
    fn a_misspelled_key_is_an_error() {
        let entry = json!({"name": "p", "role": "t", "n": 1, "k": 1, "weight": "w", "gain": "g"});
        let read = |entry: serde_json::Value, top: &str| {
            let mut m = json!({"model_name": "test", "projections": [entry]});
            m[top] = m["model_name"].clone();
            serde_json::from_value::<LinearsManifest>(m).map_err(|e| e.to_string())
        };
        read(entry.clone(), "model_name").unwrap();
        assert!(
            read(entry.clone(), "modelname")
                .unwrap_err()
                .contains("`modelname`")
        );
        let mut wrong = entry;
        wrong["biass"] = json!("b.f32");
        assert!(read(wrong, "model_name").unwrap_err().contains("`biass`"));
    }

    #[test]
    fn inputs_that_do_not_belong_together_are_refused() {
        let (dir, manifest, w, gain) = fixture("wrong");
        let options = CompileLinearsOptions::default;
        let build = |m: &LinearsManifest, o: CompileLinearsOptions| {
            compile_linears_manifest(m, &dir.0, &o)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        build(&manifest, options()).unwrap();

        let scaled = |f: f32| gain.iter().map(|g| g * f).collect::<Vec<_>>();
        let mut one_low = gain.clone();
        one_low[200] *= 0.9;
        let mut one_negative = gain.clone();
        one_negative[3] = -1e-3;
        for (bad, want) in [
            (scaled(0.0), "negative or all zero"),
            (scaled(-1.0), "negative or all zero"),
            (one_negative, "negative or all zero"),
            (scaled(f32::NAN), "non-finite"),
            (scaled(0.01), "belong together"),
            (one_low, "output 200 reaches"),
            (scaled(1e6), "cosine of only"),
        ] {
            write_f32(&dir.0.join("g.f32"), &bad);
            let error = build(&manifest, options()).unwrap_err();
            assert!(
                error.contains("p0") && error.contains(want),
                "{want}: {error}"
            );
        }
        write_f32(&dir.0.join("g.f32"), &gain);

        let turned: Vec<f32> = (0..256 * 256).map(|i| w[i % 256 * 256 + i / 256]).collect();
        write_f32(&dir.0.join("w.f32"), &turned);
        assert!(
            build(&manifest, options())
                .unwrap_err()
                .contains("belong together")
        );
        write_f32(&dir.0.join("w.f32"), &w);

        let mut none = manifest.clone();
        none.projections.clear();
        assert!(
            build(&none, options())
                .unwrap_err()
                .contains("no projections")
        );
        for name in ["", "../x", "a/b", ".hidden", "a b"] {
            let mut m = manifest.clone();
            m.projections[0].name = name.into();
            assert!(
                build(&m, options())
                    .unwrap_err()
                    .contains("projection name"),
                "{name}"
            );
        }
        // An output that is always zero may have a zero gain, if the rows show it.
        let zero = |w: &[f32], g: &[f32]| {
            write_f32(&dir.0.join("w.f32"), w);
            write_f32(&dir.0.join("g.f32"), g);
        };
        let (mut dead_w, mut dead_g) = (w.clone(), gain.clone());
        dead_w[7 * 256..8 * 256].fill(0.0);
        dead_g[7] = 0.0;
        zero(&dead_w, &dead_g);
        let (_, summary) = compile_linears_manifest(&manifest, &dir.0, &options()).unwrap();
        assert_eq!(summary.zero_outputs, [("p0".to_owned(), 1)]);
        let mut unproven = manifest.clone();
        unproven.projections[0].calib = None;
        assert!(
            build(&unproven, options())
                .unwrap_err()
                .contains("1 gains are zero")
        );
        let xs = std::fs::read(dir.0.join("c.f32")).unwrap();
        std::fs::write(dir.0.join("c.f32"), vec![0; xs.len()]).unwrap();
        assert!(
            build(&manifest, options())
                .unwrap_err()
                .contains("1 gains are zero")
        );
        std::fs::write(dir.0.join("c.f32"), xs).unwrap();
        // Far below any rounding limit, but not zero.
        dead_w[7 * 256] = 1e-12;
        zero(&dead_w, &dead_g);
        assert!(
            build(&manifest, options())
                .unwrap_err()
                .contains("output 7 reaches")
        );
        zero(&w, &gain);

        let mut no_rows = manifest.clone();
        no_rows.projections[0].calib = None;
        build(&no_rows, options()).unwrap();
        let gptq = CompileLinearsOptions {
            weight_method: WeightQuantMethod::Gptq {
                damp_percent: 0.01,
                actorder: true,
                block_size: 256,
            },
            ..options()
        };
        assert!(build(&no_rows, gptq).unwrap_err().contains("gptq needs"));
        build(&manifest, options()).unwrap();
    }

    #[test]
    fn compiles_a_biased_w8a16_projection_with_a_batched_variant() {
        let dir = std::env::temp_dir().join(format!("mxcc-linears-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // K = 256 with 64-row prefill has rule 5b silicon precedent at A16 (rule5_clean.txt).
        let (n, k, r) = (96usize, 256usize, 16usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7919 % 263) as f32 / 263.0 - 0.5) * 0.2)
            .collect();
        let xs: Vec<f32> = (0..r * k)
            .map(|i| ((i * 104_729 % 211) as f32 / 211.0 - 0.5) * 3.0)
            .collect();
        let rows: Vec<Vec<f32>> = xs.chunks_exact(k).map(<[f32]>::to_vec).collect();
        let ys = matmul_batch_f32(&rows, &w, n, k);
        let mut gain = vec![0.0f32; n];
        for (x, y) in rows.iter().zip(&ys) {
            let amax = x.iter().fold(1e-7f32, |m, v| m.max(v.abs()));
            for (g, v) in gain.iter_mut().zip(y) {
                *g = g.max(v.abs() / amax);
            }
        }
        write_f32(&dir.join("w.f32"), &w);
        write_f32(&dir.join("g.f32"), &gain);
        write_f32(&dir.join("b.f32"), &vec![0.25f32; n]);
        write_f32(&dir.join("c.f32"), &xs);
        let manifest = LinearsManifest {
            model_name: "test".into(),
            projections: vec![LinearEntry {
                name: "p0".into(),
                role: "test".into(),
                n,
                k,
                weight: "w.f32".into(),
                gain: "g.f32".into(),
                bias: Some("b.f32".into()),
                calib: Some("c.f32".into()),
                prefill_rows: 64,
                k_pad: None,
            }],
        };
        let (bytes, summary) =
            compile_linears_manifest(&manifest, &dir, &CompileLinearsOptions::default()).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert!(!bytes.is_empty());
        assert_eq!(summary.subgraphs, 1);
        assert_eq!(summary.host_tensors, 1);
        let (_, cos) = &summary.calib_cosines[0];
        assert!(*cos > 0.9999, "cosine {cos}");
    }
}
