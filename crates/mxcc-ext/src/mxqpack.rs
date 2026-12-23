// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Unified `.mxqpack` (`MXQP` v1) single-file bundle builder, reader, streaming chunker,
//! MoE expert offload table builder, and deep integrity validator.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ExtError, Result};
use crate::schema::XyloExt;

pub const MXQP_MAGIC: [u8; 4] = *b"MXQP";
pub const MXQP_VERSION: u16 = 1;
/// `.mxqpack` version emitted when a bundle requires runtime feature extensions
/// (e.g. `hadamard_block_v1` online activation rotation) so MXQP v1-only runtimes reject it loudly.
pub const MXQP_VERSION_EXTENDED: u16 = 2;
pub const MXQP_HEADER_SIZE: usize = 64;
pub const TOC_ENTRY_SIZE: usize = 72;
pub const PAYLOAD_ALIGN: u64 = 4096;

/// Hard maximum chunk boundary matching `aries_open`'s `max_dma_bytes` (64 MiB).
pub const MAX_STREAM_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

/// Default MLA100 hot-expert DDR cache budget inside 16 GiB on-card DDR (12 GiB).
pub const DEFAULT_HOT_EXPERT_DDR_BUDGET: u64 = 12 * 1024 * 1024 * 1024;

pub const FLAG_HAS_STREAM_CHUNKS: u16 = 1 << 0;
pub const FLAG_HAS_EXPERT_TABLE: u16 = 1 << 1;
pub const FLAG_HAS_XYLO_EXT: u16 = 1 << 2;
pub const FLAG_COMPRESSED_CHUNKS: u16 = 1 << 3;
/// Header flag set on MXQP v2 bundles requiring online block Walsh-Hadamard activation rotation.
pub const FLAG_HAS_HADAMARD_ROTATION: u16 = 1 << 4;
/// Header flag set on MXQP v2 bundles containing ARIES 16-bit (`PL_HL_S8S8`) activation subgraphs.
pub const FLAG_HAS_A16_ACTIVATIONS: u16 = 1 << 5;
/// Header flag set on MXQP v2 bundles containing multi-variant (`decode_m1` + `prefill_m{M}`) MXQv8 GEMM subgraphs.
pub const FLAG_HAS_BATCHED_PREFILL: u16 = 1 << 6;

/// Manifest `required_features` tag for orthogonal block Walsh-Hadamard rotation.
pub const FEATURE_HADAMARD_BLOCK_V1: &str = "hadamard_block_v1";
/// Manifest `required_features` tag for ARIES 16-bit (`PL_HL_S8S8`) activations/outputs.
pub const FEATURE_A16_S8S8_V1: &str = "a16_s8s8_v1";
/// Manifest `required_features` tag for multi-variant batched prefill MXQv8 GEMM carriers.
pub const FEATURE_BATCHED_GEMM_V1: &str = "batched_gemm_v1";
/// Manifest `required_features` tag for W6-plane projections: a W4 and a W2 weight plane
/// concatenated along `K` (the MAC sees `2K`) against host-written A16 input `[4q ; q]`,
/// `|q| <= 8159`. Each such subgraph marks itself in `@MMA.mxcc_sim.w6_planes_v1` and its
/// projection in `xylo_quant.layers[].w6_planes`.
pub const FEATURE_W6_PLANES_V1: &str = "w6_planes_v1";
/// `required_features` token for ONNX packs whose graph plan has version 2.
pub const FEATURE_ONNX_PLAN_V2: &str = "onnx_plan_v2";
/// `required_features` token for ONNX packs whose graph plan has version 3.
pub const FEATURE_ONNX_PLAN_V3: &str = "onnx_plan_v3";

/// The token that a pack with an ONNX graph plan of `version` requires. Version 1 needs none.
pub fn onnx_plan_feature(version: u32) -> Option<&'static str> {
    match version {
        2 => Some(FEATURE_ONNX_PLAN_V2),
        3 => Some(FEATURE_ONNX_PLAN_V3),
        _ => None,
    }
}

/// Per-chunk or per-entry compression algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompressionKind {
    #[default]
    None,
    Lz4,
    Zstd,
}

impl CompressionKind {
    pub fn to_code(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Lz4 => 1,
            Self::Zstd => 2,
        }
    }

    pub fn from_code(code: u16) -> Result<Self> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Zstd),
            other => Err(ExtError::UnknownCompression(other)),
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "raw" => Ok(Self::None),
            "lz4" => Ok(Self::Lz4),
            "zstd" => Ok(Self::Zstd),
            other => Err(ExtError::Validation(format!(
                "unknown compression '{other}' (expected none|lz4|zstd)"
            ))),
        }
    }
}

/// Semantic category of an entry stored in `.mxqpack`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntryKind {
    MxqSubgraph,
    HostTensor,
    Tokenizer,
    ChatTemplate,
    Config,
    MoEExpert,
    StreamChunk,
    Custom,
}

impl EntryKind {
    pub fn to_code(self) -> u16 {
        match self {
            Self::MxqSubgraph => 0,
            Self::HostTensor => 1,
            Self::Tokenizer => 2,
            Self::ChatTemplate => 3,
            Self::Config => 4,
            Self::MoEExpert => 5,
            Self::StreamChunk => 6,
            Self::Custom => 7,
        }
    }

    pub fn from_code(code: u16) -> Result<Self> {
        match code {
            0 => Ok(Self::MxqSubgraph),
            1 => Ok(Self::HostTensor),
            2 => Ok(Self::Tokenizer),
            3 => Ok(Self::ChatTemplate),
            4 => Ok(Self::Config),
            5 => Ok(Self::MoEExpert),
            6 => Ok(Self::StreamChunk),
            7 => Ok(Self::Custom),
            other => Err(ExtError::UnknownEntryKind(other)),
        }
    }
}

/// Numeric element format for host-resident tensors (embeddings, LM head, norms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HostTensorDtype {
    Fp32,
    Fp16,
    Bf16,
    Q8,
    Q4,
    RawBytes,
}

/// Fixed 64-byte `.mxqpack` file header (`0x00..0x40`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MxqPackHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub manifest_offset: u64,
    pub manifest_size: u64,
    pub manifest_crc32: u32,
    pub toc_count: u32,
    pub toc_offset: u64,
    pub payload_offset: u64,
    pub total_size: u64,
    pub reserved: u32,
    pub header_crc32: u32,
}

impl MxqPackHeader {
    pub fn to_bytes(&self) -> [u8; MXQP_HEADER_SIZE] {
        let mut buf = [0u8; MXQP_HEADER_SIZE];
        buf[0x00..0x04].copy_from_slice(&self.magic);
        buf[0x04..0x06].copy_from_slice(&self.version.to_le_bytes());
        buf[0x06..0x08].copy_from_slice(&self.flags.to_le_bytes());
        buf[0x08..0x10].copy_from_slice(&self.manifest_offset.to_le_bytes());
        buf[0x10..0x18].copy_from_slice(&self.manifest_size.to_le_bytes());
        buf[0x18..0x1C].copy_from_slice(&self.manifest_crc32.to_le_bytes());
        buf[0x1C..0x20].copy_from_slice(&self.toc_count.to_le_bytes());
        buf[0x20..0x28].copy_from_slice(&self.toc_offset.to_le_bytes());
        buf[0x28..0x30].copy_from_slice(&self.payload_offset.to_le_bytes());
        buf[0x30..0x38].copy_from_slice(&self.total_size.to_le_bytes());
        buf[0x38..0x3C].copy_from_slice(&self.reserved.to_le_bytes());
        let crc = crc32fast::hash(&buf[0x00..0x3C]);
        buf[0x3C..0x40].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn parse(buf: &[u8]) -> Result<Self> {
        Self::parse_with_max_version(buf, MXQP_VERSION_EXTENDED)
    }

    /// Strict MXQP v1 header parser matching non-extended runtimes (rejects v2+ with
    /// `ExtError::UnsupportedVersion`).
    pub fn parse_v1_strict(buf: &[u8]) -> Result<Self> {
        Self::parse_with_max_version(buf, MXQP_VERSION)
    }

    fn parse_with_max_version(buf: &[u8], max_version: u16) -> Result<Self> {
        if buf.len() < MXQP_HEADER_SIZE {
            return Err(ExtError::Truncated {
                offset: 0,
                needed: MXQP_HEADER_SIZE as u64,
                total: buf.len() as u64,
            });
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != MXQP_MAGIC {
            return Err(ExtError::InvalidMagic(magic));
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version < MXQP_VERSION || version > max_version {
            return Err(ExtError::UnsupportedVersion(version));
        }
        let header_crc32 = u32::from_le_bytes([buf[0x3C], buf[0x3D], buf[0x3E], buf[0x3F]]);
        let computed = crc32fast::hash(&buf[0x00..0x3C]);
        if header_crc32 != computed {
            return Err(ExtError::Crc32Mismatch {
                context: "MXQP header".into(),
                expected: header_crc32,
                computed,
            });
        }
        Ok(Self {
            magic,
            version,
            flags: u16::from_le_bytes([buf[6], buf[7]]),
            manifest_offset: u64::from_le_bytes(buf[0x08..0x10].try_into().expect("8B")),
            manifest_size: u64::from_le_bytes(buf[0x10..0x18].try_into().expect("8B")),
            manifest_crc32: u32::from_le_bytes(buf[0x18..0x1C].try_into().expect("4B")),
            toc_count: u32::from_le_bytes(buf[0x1C..0x20].try_into().expect("4B")),
            toc_offset: u64::from_le_bytes(buf[0x20..0x28].try_into().expect("8B")),
            payload_offset: u64::from_le_bytes(buf[0x28..0x30].try_into().expect("8B")),
            total_size: u64::from_le_bytes(buf[0x30..0x38].try_into().expect("8B")),
            reserved: u32::from_le_bytes(buf[0x38..0x3C].try_into().expect("4B")),
            header_crc32,
        })
    }
}

/// Fixed 72-byte binary Table-of-Contents entry pointing to a 4 KiB-aligned payload span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TocEntry {
    pub entry_id: u32,
    pub kind: EntryKind,
    pub compression: CompressionKind,
    pub file_offset: u64,
    pub stored_len: u64,
    pub raw_len: u64,
    pub stored_crc32: u32,
    pub raw_crc32: u32,
    pub raw_sha256: [u8; 32],
}

impl TocEntry {
    pub fn to_bytes(&self) -> [u8; TOC_ENTRY_SIZE] {
        let mut buf = [0u8; TOC_ENTRY_SIZE];
        buf[0x00..0x04].copy_from_slice(&self.entry_id.to_le_bytes());
        buf[0x04..0x06].copy_from_slice(&self.kind.to_code().to_le_bytes());
        buf[0x06..0x08].copy_from_slice(&self.compression.to_code().to_le_bytes());
        buf[0x08..0x10].copy_from_slice(&self.file_offset.to_le_bytes());
        buf[0x10..0x18].copy_from_slice(&self.stored_len.to_le_bytes());
        buf[0x18..0x20].copy_from_slice(&self.raw_len.to_le_bytes());
        buf[0x20..0x24].copy_from_slice(&self.stored_crc32.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&self.raw_crc32.to_le_bytes());
        buf[0x28..0x48].copy_from_slice(&self.raw_sha256);
        buf
    }

    pub fn parse(buf: &[u8]) -> Result<Self> {
        if buf.len() < TOC_ENTRY_SIZE {
            return Err(ExtError::Truncated {
                offset: 0,
                needed: TOC_ENTRY_SIZE as u64,
                total: buf.len() as u64,
            });
        }
        let mut raw_sha256 = [0u8; 32];
        raw_sha256.copy_from_slice(&buf[0x28..0x48]);
        Ok(Self {
            entry_id: u32::from_le_bytes(buf[0x00..0x04].try_into().expect("4B")),
            kind: EntryKind::from_code(u16::from_le_bytes([buf[0x04], buf[0x05]]))?,
            compression: CompressionKind::from_code(u16::from_le_bytes([buf[0x06], buf[0x07]]))?,
            file_offset: u64::from_le_bytes(buf[0x08..0x10].try_into().expect("8B")),
            stored_len: u64::from_le_bytes(buf[0x10..0x18].try_into().expect("8B")),
            raw_len: u64::from_le_bytes(buf[0x18..0x20].try_into().expect("8B")),
            stored_crc32: u32::from_le_bytes(buf[0x20..0x24].try_into().expect("4B")),
            raw_crc32: u32::from_le_bytes(buf[0x24..0x28].try_into().expect("4B")),
            raw_sha256,
        })
    }
}

/// Per-entry metadata recorded in the JSON manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleEntryMeta {
    pub toc_index: u32,
    pub name: String,
    pub kind: EntryKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<HostTensorDtype>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shape: Vec<u64>,
    pub compression: CompressionKind,
    pub raw_len: u64,
    pub stored_len: u64,
    pub crc32: u32,
    pub sha256: String,
    /// `[first_chunk_index, chunk_count]` into `stream_chunks.chunks`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_range: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub npu_ddr_addr: Option<u64>,
}

/// One `<= 64 MiB` streaming chunk descriptor inside `StreamChunkTable`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamChunkDesc {
    pub chunk_index: u32,
    pub toc_index: u32,
    pub entry_name: String,
    pub logical_offset: u64,
    pub file_offset: u64,
    pub comp_len: u64,
    pub raw_len: u64,
    pub compression: CompressionKind,
    pub crc32: u32,
    pub sha256: String,
}

/// Streaming chunk index guaranteeing every chunk obeys `raw_len <= max_chunk_bytes <= 64 MiB`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamChunkTable {
    pub max_chunk_bytes: u64,
    pub chunks: Vec<StreamChunkDesc>,
}

/// MoE expert offload record mapping `(layer_idx, expert_idx)` to a 4 KiB-aligned payload blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertEntry {
    pub layer_idx: u32,
    pub expert_idx: u32,
    pub toc_index: u32,
    pub file_offset: u64,
    pub comp_len: u64,
    pub raw_len: u64,
    pub npu_ddr_size: u64,
    pub compression: CompressionKind,
    pub crc32: u32,
    pub sha256: String,
}

/// MoE expert offload and hot-expert LRU DDR budget table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertTable {
    pub num_layers: u32,
    pub num_experts_per_layer: u32,
    pub hot_ddr_budget_bytes: u64,
    pub slot_stride_bytes: u64,
    pub experts: Vec<ExpertEntry>,
}

/// Top-level JSON manifest embedded inside `.mxqpack`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MxqPackManifest {
    pub format_version: u16,
    pub bundle_name: String,
    pub default_chunk_bytes: u64,
    pub xylo_ext: XyloExt,
    pub entries: Vec<BundleEntryMeta>,
    pub stream_chunks: StreamChunkTable,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_table: Option<ExpertTable>,
    /// Mandatory runtime capabilities required to execute this bundle (non-empty only on MXQP v2+).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_features: Vec<String>,
}

impl MxqPackManifest {
    pub fn find_entry(&self, name: &str) -> Option<&BundleEntryMeta> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn chunks_for_entry(&self, name: &str) -> Vec<&StreamChunkDesc> {
        let Some(meta) = self.find_entry(name) else {
            return Vec::new();
        };
        if let Some([start, count]) = meta.chunk_range {
            let s = start as usize;
            let e = (s + count as usize).min(self.stream_chunks.chunks.len());
            self.stream_chunks.chunks[s..e].iter().collect()
        } else {
            self.stream_chunks
                .chunks
                .iter()
                .filter(|c| c.entry_name == name)
                .collect()
        }
    }
}

/// Compute SHA-256 digest as raw 32 bytes.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Format a 32-byte digest as lowercase hexadecimal.
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Compress a raw payload buffer with the requested codec.
pub fn compress_bytes(raw: &[u8], kind: CompressionKind) -> Result<Vec<u8>> {
    match kind {
        CompressionKind::None => Ok(raw.to_vec()),
        CompressionKind::Lz4 => Ok(lz4_flex::block::compress(raw)),
        CompressionKind::Zstd => zstd::bulk::compress(raw, 3).map_err(|e| ExtError::Compression {
            codec: "zstd",
            message: e.to_string(),
        }),
    }
}

/// Decompress a stored payload buffer to its exact uncompressed length.
pub fn decompress_bytes(stored: &[u8], raw_len: usize, kind: CompressionKind) -> Result<Vec<u8>> {
    decode_payload(Cow::Borrowed(stored), raw_len, kind)
}

fn decode_payload(stored: Cow<'_, [u8]>, raw_len: usize, kind: CompressionKind) -> Result<Vec<u8>> {
    match kind {
        CompressionKind::None => {
            if stored.len() != raw_len {
                return Err(ExtError::Validation(format!(
                    "uncompressed payload length mismatch: stored {}, expected {raw_len}",
                    stored.len()
                )));
            }
            Ok(stored.into_owned())
        }
        CompressionKind::Lz4 => {
            if raw_len == 0 && stored.is_empty() {
                return Ok(Vec::new());
            }
            lz4_flex::block::decompress(&stored, raw_len).map_err(|e| ExtError::Compression {
                codec: "lz4",
                message: e.to_string(),
            })
        }
        CompressionKind::Zstd => {
            let out = zstd::bulk::decompress(&stored, raw_len.max(1)).map_err(|e| {
                ExtError::Compression {
                    codec: "zstd",
                    message: e.to_string(),
                }
            })?;
            if out.len() != raw_len {
                return Err(ExtError::Compression {
                    codec: "zstd",
                    message: format!("expected {raw_len} decoded bytes, got {}", out.len()),
                });
            }
            Ok(out)
        }
    }
}

#[inline]
pub fn align_up(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    (v + (align - 1)) & !(align - 1)
}

/// One encoded chunk produced by `StreamChunkSplitter`.
#[derive(Debug, Clone)]
pub struct EncodedStreamChunk {
    pub logical_offset: u64,
    pub raw_len: u64,
    pub stored_bytes: Vec<u8>,
    pub compression: CompressionKind,
    pub stored_crc32: u32,
    pub raw_crc32: u32,
    pub raw_sha256: [u8; 32],
}

/// Splits arbitrarily large blobs on `<= max_chunk_bytes` (`<= 64 MiB`) boundaries with
/// per-chunk compression and CRC-32 + SHA-256 digests.
#[derive(Debug, Clone, Copy)]
pub struct StreamChunkSplitter {
    max_chunk_bytes: u64,
    compression: CompressionKind,
}

impl StreamChunkSplitter {
    pub fn new(max_chunk_bytes: u64, compression: CompressionKind) -> Result<Self> {
        if max_chunk_bytes == 0 || max_chunk_bytes > MAX_STREAM_CHUNK_BYTES {
            return Err(ExtError::InvalidChunkSize {
                bytes: max_chunk_bytes,
                max: MAX_STREAM_CHUNK_BYTES,
            });
        }
        Ok(Self {
            max_chunk_bytes,
            compression,
        })
    }

    pub fn max_chunk_bytes(&self) -> u64 {
        self.max_chunk_bytes
    }

    pub fn compression(&self) -> CompressionKind {
        self.compression
    }

    pub fn split(&self, raw: &[u8]) -> Result<Vec<EncodedStreamChunk>> {
        if raw.is_empty() {
            let stored = compress_bytes(&[], self.compression)?;
            return Ok(vec![EncodedStreamChunk {
                logical_offset: 0,
                raw_len: 0,
                stored_crc32: crc32fast::hash(&stored),
                raw_crc32: crc32fast::hash(&[]),
                raw_sha256: sha256_bytes(&[]),
                stored_bytes: stored,
                compression: self.compression,
            }]);
        }

        let chunk_sz = self.max_chunk_bytes as usize;
        let mut out = Vec::with_capacity(raw.len().div_ceil(chunk_sz));
        let mut offset = 0usize;
        while offset < raw.len() {
            let end = (offset + chunk_sz).min(raw.len());
            let slice = &raw[offset..end];
            let stored = compress_bytes(slice, self.compression)?;
            out.push(EncodedStreamChunk {
                logical_offset: offset as u64,
                raw_len: slice.len() as u64,
                stored_crc32: crc32fast::hash(&stored),
                raw_crc32: crc32fast::hash(slice),
                raw_sha256: sha256_bytes(slice),
                stored_bytes: stored,
                compression: self.compression,
            });
            offset = end;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct PendingExpert {
    layer_idx: u32,
    expert_idx: u32,
    npu_ddr_size: u64,
    compression: CompressionKind,
    raw_len: u64,
    stored_bytes: Vec<u8>,
    stored_crc32: u32,
    raw_crc32: u32,
    raw_sha256: [u8; 32],
}

/// Builder for MoE `ExpertTable` offload entries and hot-expert DDR LRU budget.
#[derive(Debug, Clone)]
pub struct ExpertTableBuilder {
    num_layers: u32,
    num_experts_per_layer: u32,
    hot_ddr_budget_bytes: u64,
    slot_stride_bytes: u64,
    seen: BTreeSet<(u32, u32)>,
    pending: Vec<PendingExpert>,
}

impl ExpertTableBuilder {
    pub fn new(num_layers: u32, num_experts_per_layer: u32) -> Self {
        Self {
            num_layers,
            num_experts_per_layer,
            hot_ddr_budget_bytes: DEFAULT_HOT_EXPERT_DDR_BUDGET,
            slot_stride_bytes: 0,
            seen: BTreeSet::new(),
            pending: Vec::new(),
        }
    }

    pub fn with_hot_ddr_budget(mut self, bytes: u64) -> Self {
        self.hot_ddr_budget_bytes = bytes;
        self
    }

    pub fn with_slot_stride(mut self, bytes: u64) -> Self {
        self.slot_stride_bytes = align_up(bytes, PAYLOAD_ALIGN);
        self
    }

    pub fn add_expert(
        &mut self,
        layer_idx: u32,
        expert_idx: u32,
        npu_ddr_size: u64,
        raw_bytes: &[u8],
        compression: CompressionKind,
    ) -> Result<&mut Self> {
        if !self.seen.insert((layer_idx, expert_idx)) {
            return Err(ExtError::DuplicateExpert {
                layer: layer_idx,
                expert: expert_idx,
            });
        }
        let stored_bytes = compress_bytes(raw_bytes, compression)?;
        let aligned_ddr = align_up(npu_ddr_size.max(raw_bytes.len() as u64), PAYLOAD_ALIGN);
        self.slot_stride_bytes = self.slot_stride_bytes.max(aligned_ddr);
        self.pending.push(PendingExpert {
            layer_idx,
            expert_idx,
            npu_ddr_size,
            compression,
            raw_len: raw_bytes.len() as u64,
            stored_crc32: crc32fast::hash(&stored_bytes),
            raw_crc32: crc32fast::hash(raw_bytes),
            raw_sha256: sha256_bytes(raw_bytes),
            stored_bytes,
        });
        Ok(self)
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

struct PendingEntry {
    name: String,
    kind: EntryKind,
    dtype: Option<HostTensorDtype>,
    shape: Vec<u64>,
    compression: CompressionKind,
    raw_len: u64,
    raw_crc32: u32,
    raw_sha256: [u8; 32],
    npu_ddr_addr: Option<u64>,
    chunks: Vec<EncodedStreamChunk>,
}

/// Fluent builder producing a 4 KiB-aligned `.mxqpack` (`MXQP` v1) single-file bundle.
pub struct MxqPackBuilder {
    bundle_name: String,
    chunk_bytes: u64,
    default_compression: CompressionKind,
    xylo_ext: XyloExt,
    entry_names: BTreeSet<String>,
    entries: Vec<PendingEntry>,
    experts: Option<ExpertTableBuilder>,
    required_features: BTreeSet<String>,
}

impl MxqPackBuilder {
    pub fn new(bundle_name: impl Into<String>) -> Self {
        Self {
            bundle_name: bundle_name.into(),
            chunk_bytes: MAX_STREAM_CHUNK_BYTES,
            default_compression: CompressionKind::None,
            xylo_ext: XyloExt::default(),
            entry_names: BTreeSet::new(),
            entries: Vec::new(),
            experts: None,
            required_features: BTreeSet::new(),
        }
    }

    /// Declare a mandatory runtime capability, upgrading the bundle to MXQP v2 so older v1-only
    /// runtimes reject it loudly instead of executing rotated weights incorrectly.
    pub fn require_feature(&mut self, feature: impl Into<String>) -> &mut Self {
        self.required_features.insert(feature.into());
        self
    }

    /// Require `hadamard_block_v1` online activation rotation (upgrades header to MXQP v2 and sets
    /// `FLAG_HAS_HADAMARD_ROTATION`).
    pub fn require_hadamard_rotation(&mut self) -> &mut Self {
        self.require_feature(FEATURE_HADAMARD_BLOCK_V1)
    }

    /// Require `a16_s8s8_v1` 16-bit `PL_HL_S8S8` activation/output support (upgrades header to
    /// MXQP v2 and sets `FLAG_HAS_A16_ACTIVATIONS`).
    pub fn require_a16_activations(&mut self) -> &mut Self {
        self.require_feature(FEATURE_A16_S8S8_V1)
    }

    /// Require `batched_gemm_v1` multi-variant MXQv8 batched prefill support (upgrades header to
    /// MXQP v2 and sets `FLAG_HAS_BATCHED_PREFILL`).
    pub fn require_batched_gemm(&mut self) -> &mut Self {
        self.require_feature(FEATURE_BATCHED_GEMM_V1)
    }

    /// Require `w6_planes_v1` W6-plane projection support (upgrades header to MXQP v2).
    pub fn require_w6_planes(&mut self) -> &mut Self {
        self.require_feature(FEATURE_W6_PLANES_V1)
    }

    pub fn with_chunk_bytes(mut self, chunk_bytes: u64) -> Result<Self> {
        if chunk_bytes == 0 || chunk_bytes > MAX_STREAM_CHUNK_BYTES {
            return Err(ExtError::InvalidChunkSize {
                bytes: chunk_bytes,
                max: MAX_STREAM_CHUNK_BYTES,
            });
        }
        self.chunk_bytes = chunk_bytes;
        Ok(self)
    }

    pub fn with_compression(mut self, compression: CompressionKind) -> Self {
        self.default_compression = compression;
        self
    }

    pub fn with_xylo_ext(mut self, ext: XyloExt) -> Self {
        self.xylo_ext = ext;
        self
    }

    pub fn with_expert_table(mut self, builder: ExpertTableBuilder) -> Self {
        self.experts = Some(builder);
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_entry(
        &mut self,
        name: impl Into<String>,
        kind: EntryKind,
        raw: &[u8],
        dtype: Option<HostTensorDtype>,
        shape: Vec<u64>,
        compression_override: Option<CompressionKind>,
        npu_ddr_addr: Option<u64>,
    ) -> Result<&mut Self> {
        let name = name.into();
        if !self.entry_names.insert(name.clone()) {
            return Err(ExtError::DuplicateEntry(name));
        }
        let compression = compression_override.unwrap_or(self.default_compression);
        let splitter = StreamChunkSplitter::new(self.chunk_bytes, compression)?;
        let chunks = splitter.split(raw)?;
        self.entries.push(PendingEntry {
            name,
            kind,
            dtype,
            shape,
            compression,
            raw_len: raw.len() as u64,
            raw_crc32: crc32fast::hash(raw),
            raw_sha256: sha256_bytes(raw),
            npu_ddr_addr,
            chunks,
        });
        Ok(self)
    }

    /// Add a compiled subgraph. A pack runs on the card, so a file for the simulator is refused.
    pub fn add_mxq_subgraph(&mut self, name: impl Into<String>, raw: &[u8]) -> Result<&mut Self> {
        if raw.starts_with(&mxcc_container::MXQ_SIM_MAGIC) {
            return Err(ExtError::SimulatorFile);
        }
        self.add_entry(
            name,
            EntryKind::MxqSubgraph,
            raw,
            None,
            Vec::new(),
            None,
            None,
        )
    }

    pub fn add_host_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: HostTensorDtype,
        shape: Vec<u64>,
        raw: &[u8],
    ) -> Result<&mut Self> {
        self.add_entry(
            name,
            EntryKind::HostTensor,
            raw,
            Some(dtype),
            shape,
            None,
            None,
        )
    }

    pub fn add_tokenizer(&mut self, name: impl Into<String>, raw: &[u8]) -> Result<&mut Self> {
        self.add_entry(
            name,
            EntryKind::Tokenizer,
            raw,
            None,
            Vec::new(),
            None,
            None,
        )
    }

    pub fn add_chat_template(&mut self, name: impl Into<String>, text: &str) -> Result<&mut Self> {
        self.add_entry(
            name,
            EntryKind::ChatTemplate,
            text.as_bytes(),
            None,
            Vec::new(),
            None,
            None,
        )
    }

    pub fn add_config(&mut self, name: impl Into<String>, raw: &[u8]) -> Result<&mut Self> {
        self.add_entry(name, EntryKind::Config, raw, None, Vec::new(), None, None)
    }

    /// Build the complete `.mxqpack` (`MXQP` v1) byte buffer.
    pub fn build_bytes(self) -> Result<Vec<u8>> {
        // Assign relative 4 KiB-aligned payload offsets for every chunk and expert.
        struct PayloadSpan {
            toc: TocEntry,
            rel_offset: u64,
            bytes: Vec<u8>,
        }

        let mut spans: Vec<PayloadSpan> = Vec::new();
        let mut entry_metas: Vec<BundleEntryMeta> = Vec::with_capacity(self.entries.len());
        let mut stream_chunk_descs: Vec<StreamChunkDesc> = Vec::new();
        let mut rel_cursor: u64 = 0;
        let mut any_compressed = false;

        for ent in self.entries {
            let first_toc_idx = spans.len() as u32;
            let first_chunk_idx = stream_chunk_descs.len() as u32;
            let multi_chunk = ent.chunks.len() > 1;
            let mut stored_total = 0u64;

            for chunk in ent.chunks {
                if chunk.compression != CompressionKind::None {
                    any_compressed = true;
                }
                let rel_offset = align_up(rel_cursor, PAYLOAD_ALIGN);
                let toc_idx = spans.len() as u32;
                let chunk_idx = stream_chunk_descs.len() as u32;
                let comp_len = chunk.stored_bytes.len() as u64;
                stored_total += comp_len;

                let toc_kind = if multi_chunk {
                    EntryKind::StreamChunk
                } else {
                    ent.kind
                };

                spans.push(PayloadSpan {
                    toc: TocEntry {
                        entry_id: toc_idx,
                        kind: toc_kind,
                        compression: chunk.compression,
                        file_offset: 0, // patched once payload_offset converges
                        stored_len: comp_len,
                        raw_len: chunk.raw_len,
                        stored_crc32: chunk.stored_crc32,
                        raw_crc32: chunk.raw_crc32,
                        raw_sha256: chunk.raw_sha256,
                    },
                    rel_offset,
                    bytes: chunk.stored_bytes,
                });

                stream_chunk_descs.push(StreamChunkDesc {
                    chunk_index: chunk_idx,
                    toc_index: toc_idx,
                    entry_name: ent.name.clone(),
                    logical_offset: chunk.logical_offset,
                    file_offset: 0, // patched once payload_offset converges
                    comp_len,
                    raw_len: chunk.raw_len,
                    compression: chunk.compression,
                    crc32: chunk.raw_crc32,
                    sha256: hex_encode(&chunk.raw_sha256),
                });

                rel_cursor = rel_offset + comp_len;
            }

            let chunk_count = (stream_chunk_descs.len() as u32) - first_chunk_idx;
            entry_metas.push(BundleEntryMeta {
                toc_index: first_toc_idx,
                name: ent.name,
                kind: ent.kind,
                dtype: ent.dtype,
                shape: ent.shape,
                compression: ent.compression,
                raw_len: ent.raw_len,
                stored_len: stored_total,
                crc32: ent.raw_crc32,
                sha256: hex_encode(&ent.raw_sha256),
                chunk_range: Some([first_chunk_idx, chunk_count]),
                npu_ddr_addr: ent.npu_ddr_addr,
            });
        }

        let expert_table = if let Some(eb) = self.experts {
            let mut expert_entries = Vec::with_capacity(eb.pending.len());
            for ex in eb.pending {
                if ex.compression != CompressionKind::None {
                    any_compressed = true;
                }
                let rel_offset = align_up(rel_cursor, PAYLOAD_ALIGN);
                let toc_idx = spans.len() as u32;
                let comp_len = ex.stored_bytes.len() as u64;

                spans.push(PayloadSpan {
                    toc: TocEntry {
                        entry_id: toc_idx,
                        kind: EntryKind::MoEExpert,
                        compression: ex.compression,
                        file_offset: 0,
                        stored_len: comp_len,
                        raw_len: ex.raw_len,
                        stored_crc32: ex.stored_crc32,
                        raw_crc32: ex.raw_crc32,
                        raw_sha256: ex.raw_sha256,
                    },
                    rel_offset,
                    bytes: ex.stored_bytes,
                });

                expert_entries.push(ExpertEntry {
                    layer_idx: ex.layer_idx,
                    expert_idx: ex.expert_idx,
                    toc_index: toc_idx,
                    file_offset: 0,
                    comp_len,
                    raw_len: ex.raw_len,
                    npu_ddr_size: ex.npu_ddr_size,
                    compression: ex.compression,
                    crc32: ex.raw_crc32,
                    sha256: hex_encode(&ex.raw_sha256),
                });

                rel_cursor = rel_offset + comp_len;
            }
            Some(ExpertTable {
                num_layers: eb.num_layers,
                num_experts_per_layer: eb.num_experts_per_layer,
                hot_ddr_budget_bytes: eb.hot_ddr_budget_bytes,
                slot_stride_bytes: eb.slot_stride_bytes,
                experts: expert_entries,
            })
        } else {
            None
        };

        let mut flags = 0u16;
        if !stream_chunk_descs.is_empty() {
            flags |= FLAG_HAS_STREAM_CHUNKS;
        }
        if expert_table.is_some() {
            flags |= FLAG_HAS_EXPERT_TABLE;
        }
        if !self.xylo_ext.is_empty() {
            flags |= FLAG_HAS_XYLO_EXT;
        }
        if any_compressed {
            flags |= FLAG_COMPRESSED_CHUNKS;
        }
        let has_hadamard = self.required_features.contains(FEATURE_HADAMARD_BLOCK_V1);
        if has_hadamard {
            flags |= FLAG_HAS_HADAMARD_ROTATION;
        }
        let has_a16 = self.required_features.contains(FEATURE_A16_S8S8_V1);
        if has_a16 {
            flags |= FLAG_HAS_A16_ACTIVATIONS;
        }
        let has_batched = self.required_features.contains(FEATURE_BATCHED_GEMM_V1);
        if has_batched {
            flags |= FLAG_HAS_BATCHED_PREFILL;
        }
        let format_version = if self.required_features.is_empty() {
            MXQP_VERSION
        } else {
            MXQP_VERSION_EXTENDED
        };

        let mut manifest = MxqPackManifest {
            format_version,
            bundle_name: self.bundle_name,
            default_chunk_bytes: self.chunk_bytes,
            xylo_ext: self.xylo_ext,
            entries: entry_metas,
            stream_chunks: StreamChunkTable {
                max_chunk_bytes: self.chunk_bytes,
                chunks: stream_chunk_descs,
            },
            expert_table,
            required_features: self.required_features.into_iter().collect(),
        };

        let manifest_offset = MXQP_HEADER_SIZE as u64;
        let toc_bytes_len = (spans.len() as u64) * (TOC_ENTRY_SIZE as u64);

        // Fixed-point solve for 4 KiB-aligned payload_offset so manifest JSON holds exact offsets.
        let mut payload_offset = align_up(manifest_offset + 512 + toc_bytes_len, PAYLOAD_ALIGN);
        let (manifest_bytes, toc_offset) = loop {
            for ch in &mut manifest.stream_chunks.chunks {
                ch.file_offset = payload_offset + spans[ch.toc_index as usize].rel_offset;
            }
            if let Some(et) = &mut manifest.expert_table {
                for ex in &mut et.experts {
                    ex.file_offset = payload_offset + spans[ex.toc_index as usize].rel_offset;
                }
            }
            let mb = serde_json::to_vec(&manifest)?;
            let candidate_toc_offset = align_up(manifest_offset + mb.len() as u64, 8);
            let candidate_payload_offset =
                align_up(candidate_toc_offset + toc_bytes_len, PAYLOAD_ALIGN);
            if candidate_payload_offset == payload_offset {
                break (mb, candidate_toc_offset);
            }
            payload_offset = candidate_payload_offset;
        };

        for span in &mut spans {
            span.toc.file_offset = payload_offset + span.rel_offset;
        }

        let total_payload_end = spans
            .last()
            .map(|s| s.toc.file_offset + s.toc.stored_len)
            .unwrap_or(payload_offset);
        let total_size = total_payload_end;

        let mut out = Vec::with_capacity(total_size as usize);
        let header = MxqPackHeader {
            magic: MXQP_MAGIC,
            version: format_version,
            flags,
            manifest_offset,
            manifest_size: manifest_bytes.len() as u64,
            manifest_crc32: crc32fast::hash(&manifest_bytes),
            toc_count: spans.len() as u32,
            toc_offset,
            payload_offset,
            total_size,
            reserved: 0,
            header_crc32: 0,
        };
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(&manifest_bytes);
        out.resize(toc_offset as usize, 0);
        for span in &spans {
            out.extend_from_slice(&span.toc.to_bytes());
        }
        out.resize(payload_offset as usize, 0);
        for span in &spans {
            let target_off = span.toc.file_offset as usize;
            if out.len() < target_off {
                out.resize(target_off, 0);
            }
            out.extend_from_slice(&span.bytes);
        }
        debug_assert_eq!(out.len() as u64, total_size);
        Ok(out)
    }

    pub fn write_to_file(self, path: &Path) -> Result<usize> {
        let bytes = self.build_bytes()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &bytes)?;
        Ok(bytes.len())
    }
}

enum PackSource<'a> {
    Slice(&'a [u8]),
    File { file: Mutex<File>, len: u64 },
}

impl<'a> PackSource<'a> {
    fn len(&self) -> u64 {
        match self {
            Self::Slice(raw) => raw.len() as u64,
            Self::File { len, .. } => *len,
        }
    }

    fn read(&self, offset: u64, len: u64) -> Result<Cow<'a, [u8]>> {
        let total = self.len();
        if offset > total || len > total - offset {
            return Err(ExtError::Truncated {
                offset,
                needed: len,
                total,
            });
        }
        match self {
            Self::Slice(raw) => Ok(Cow::Borrowed(
                &raw[offset as usize..(offset + len) as usize],
            )),
            Self::File { file, .. } => {
                let len = usize::try_from(len)
                    .map_err(|_| ExtError::Validation("MXQP span exceeds address space".into()))?;
                let mut file = file
                    .lock()
                    .map_err(|err| io::Error::other(err.to_string()))?;
                file.seek(SeekFrom::Start(offset))?;
                let mut bytes = vec![0; len];
                file.read_exact(&mut bytes)?;
                Ok(Cow::Owned(bytes))
            }
        }
    }
}

/// Reader for `.mxqpack` bundles backed by a zero-copy slice or an on-demand file.
pub struct MxqPackReader<'a> {
    source: PackSource<'a>,
    pub header: MxqPackHeader,
    pub toc: Vec<TocEntry>,
    pub manifest: MxqPackManifest,
}

impl MxqPackReader<'static> {
    /// Read a file's metadata now and fetch payload spans on demand.
    pub fn from_file(file: File) -> Result<Self> {
        let len = file.metadata()?.len();
        let source = PackSource::File {
            file: Mutex::new(file),
            len,
        };
        let header = MxqPackHeader::parse(&source.read(0, MXQP_HEADER_SIZE as u64)?)?;
        Self::parse_with_header(source, header)
    }
}

impl<'a> MxqPackReader<'a> {
    pub fn parse(raw: &'a [u8]) -> Result<Self> {
        let header = MxqPackHeader::parse(raw)?;
        Self::parse_with_header(PackSource::Slice(raw), header)
    }

    /// Parse only MXQP v1 bundles (mirrors MXQP v1-only runtimes that reject extended v2 features
    /// such as `hadamard_block_v1` with `ExtError::UnsupportedVersion(2)`).
    pub fn parse_v1_only(raw: &'a [u8]) -> Result<Self> {
        let header = MxqPackHeader::parse_v1_strict(raw)?;
        Self::parse_with_header(PackSource::Slice(raw), header)
    }

    fn parse_with_header(source: PackSource<'a>, header: MxqPackHeader) -> Result<Self> {
        if header.total_size != source.len() {
            return Err(ExtError::TotalSizeMismatch {
                header: header.total_size,
                actual: source.len(),
            });
        }
        if !header.payload_offset.is_multiple_of(PAYLOAD_ALIGN) {
            return Err(ExtError::UnalignedOffset {
                context: "payload_offset".into(),
                offset: header.payload_offset,
            });
        }

        let manifest_bytes = source.read(header.manifest_offset, header.manifest_size)?;
        let m_crc = crc32fast::hash(&manifest_bytes);
        if m_crc != header.manifest_crc32 {
            return Err(ExtError::Crc32Mismatch {
                context: "MXQP manifest".into(),
                expected: header.manifest_crc32,
                computed: m_crc,
            });
        }
        let manifest: MxqPackManifest = serde_json::from_slice(&manifest_bytes)?;
        if manifest.format_version != header.version {
            return Err(ExtError::Validation(format!(
                "MXQP manifest format_version {} does not match header version {}",
                manifest.format_version, header.version
            )));
        }
        if header.version == MXQP_VERSION {
            if (header.flags
                & (FLAG_HAS_HADAMARD_ROTATION
                    | FLAG_HAS_A16_ACTIVATIONS
                    | FLAG_HAS_BATCHED_PREFILL))
                != 0
                || !manifest.required_features.is_empty()
            {
                return Err(ExtError::Validation(
                    "MXQP v1 bundle must not declare extended required_features or v2 flags".into(),
                ));
            }
        } else {
            if manifest.required_features.is_empty() {
                return Err(ExtError::Validation(format!(
                    "MXQP v{} bundle must declare non-empty required_features",
                    header.version
                )));
            }
            for feat in &manifest.required_features {
                if feat != FEATURE_HADAMARD_BLOCK_V1
                    && feat != FEATURE_A16_S8S8_V1
                    && feat != FEATURE_BATCHED_GEMM_V1
                    && feat != FEATURE_W6_PLANES_V1
                    && feat != FEATURE_ONNX_PLAN_V2
                    && feat != FEATURE_ONNX_PLAN_V3
                {
                    return Err(ExtError::Validation(format!(
                        "unsupported MXQP required_feature '{feat}'"
                    )));
                }
            }
            let has_had = manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_HADAMARD_BLOCK_V1);
            let flag_had = (header.flags & FLAG_HAS_HADAMARD_ROTATION) != 0;
            if has_had != flag_had {
                return Err(ExtError::Validation(
                    "MXQP bundle hadamard_block_v1 required_feature and FLAG_HAS_HADAMARD_ROTATION mismatch"
                        .into(),
                ));
            }
            let has_a16 = manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_A16_S8S8_V1);
            let flag_a16 = (header.flags & FLAG_HAS_A16_ACTIVATIONS) != 0;
            if has_a16 != flag_a16 {
                return Err(ExtError::Validation(
                    "MXQP bundle a16_s8s8_v1 required_feature and FLAG_HAS_A16_ACTIVATIONS mismatch"
                        .into(),
                ));
            }
            let has_batched = manifest
                .required_features
                .iter()
                .any(|f| f == FEATURE_BATCHED_GEMM_V1);
            let flag_batched = (header.flags & FLAG_HAS_BATCHED_PREFILL) != 0;
            if has_batched != flag_batched {
                return Err(ExtError::Validation(
                    "MXQP bundle batched_gemm_v1 required_feature and FLAG_HAS_BATCHED_PREFILL mismatch"
                        .into(),
                ));
            }
        }

        let toc_total = (header.toc_count as u64) * (TOC_ENTRY_SIZE as u64);
        let toc_bytes = source.read(header.toc_offset, toc_total)?;
        let toc = toc_bytes
            .as_chunks::<TOC_ENTRY_SIZE>()
            .0
            .iter()
            .map(|bytes| TocEntry::parse(bytes))
            .collect::<Result<_>>()?;

        Ok(Self {
            source,
            header,
            toc,
            manifest,
        })
    }

    fn toc_stored(&self, toc_index: usize) -> Result<Cow<'a, [u8]>> {
        let entry = self
            .toc
            .get(toc_index)
            .ok_or_else(|| ExtError::Validation(format!("TOC index {toc_index} out of bounds")))?;
        self.source.read(entry.file_offset, entry.stored_len)
    }

    /// Borrow the raw on-disk slice for a TOC entry from a slice-backed reader.
    pub fn toc_stored_slice(&self, toc_index: usize) -> Result<&'a [u8]> {
        if let PackSource::Slice(_) = self.source
            && let Cow::Borrowed(bytes) = self.toc_stored(toc_index)?
        {
            return Ok(bytes);
        }
        Err(ExtError::Validation("MXQP reader is file-backed".into()))
    }

    /// Borrow a zero-copy slice for an entry if it is stored as a single uncompressed span.
    pub fn entry_zero_copy_slice(&self, name: &str) -> Result<Option<&'a [u8]>> {
        let meta = self
            .manifest
            .find_entry(name)
            .ok_or_else(|| ExtError::EntryNotFound(name.to_owned()))?;
        let single_span = meta
            .chunk_range
            .map(|[_, count]| count == 1)
            .unwrap_or(true);
        if matches!(self.source, PackSource::Slice(_))
            && single_span
            && meta.compression == CompressionKind::None
        {
            Ok(Some(self.toc_stored_slice(meta.toc_index as usize)?))
        } else {
            Ok(None)
        }
    }

    /// Read and decompress one streaming chunk by index, verifying CRC-32.
    pub fn read_chunk(&self, chunk: &StreamChunkDesc) -> Result<Vec<u8>> {
        let stored = self.toc_stored(chunk.toc_index as usize)?;
        let decoded = decode_payload(stored, chunk.raw_len as usize, chunk.compression)?;
        let crc = crc32fast::hash(&decoded);
        if crc != chunk.crc32 {
            return Err(ExtError::Crc32Mismatch {
                context: format!("chunk[{}] ({})", chunk.chunk_index, chunk.entry_name),
                expected: chunk.crc32,
                computed: crc,
            });
        }
        Ok(decoded)
    }

    /// Reassemble and decompress an entire named entry across all its chunks.
    pub fn read_entry(&self, name: &str) -> Result<Vec<u8>> {
        let meta = self
            .manifest
            .find_entry(name)
            .ok_or_else(|| ExtError::EntryNotFound(name.to_owned()))?;
        let chunks = self.manifest.chunks_for_entry(name);
        if chunks.is_empty() {
            let toc_entry = self
                .toc
                .get(meta.toc_index as usize)
                .ok_or_else(|| ExtError::Validation("invalid entry toc_index".into()))?;
            let stored = self.toc_stored(meta.toc_index as usize)?;
            return decode_payload(stored, toc_entry.raw_len as usize, toc_entry.compression);
        }
        let out = if let [ch] = chunks.as_slice() {
            self.read_chunk(ch)?
        } else {
            let mut out = Vec::with_capacity(meta.raw_len as usize);
            for ch in chunks {
                out.extend_from_slice(&self.read_chunk(ch)?);
            }
            out
        };
        let crc = crc32fast::hash(&out);
        if crc != meta.crc32 {
            return Err(ExtError::Crc32Mismatch {
                context: format!("entry '{name}'"),
                expected: meta.crc32,
                computed: crc,
            });
        }
        Ok(out)
    }

    /// Read and decompress a specific MoE expert `(layer_idx, expert_idx)`.
    pub fn read_expert(&self, layer_idx: u32, expert_idx: u32) -> Result<Vec<u8>> {
        let et = self
            .manifest
            .expert_table
            .as_ref()
            .ok_or_else(|| ExtError::EntryNotFound("ExpertTable absent".into()))?;
        let ex = et
            .experts
            .iter()
            .find(|e| e.layer_idx == layer_idx && e.expert_idx == expert_idx)
            .ok_or_else(|| ExtError::EntryNotFound(format!("expert L{layer_idx}_E{expert_idx}")))?;
        let stored = self.toc_stored(ex.toc_index as usize)?;
        let raw = decode_payload(stored, ex.raw_len as usize, ex.compression)?;
        let crc = crc32fast::hash(&raw);
        if crc != ex.crc32 {
            return Err(ExtError::Crc32Mismatch {
                context: format!("expert L{layer_idx}_E{expert_idx}"),
                expected: ex.crc32,
                computed: crc,
            });
        }
        Ok(raw)
    }
}

/// Summary report produced by `MxqPackValidator::verify_all`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub toc_entries_verified: usize,
    pub chunks_verified: usize,
    pub experts_verified: usize,
    pub entries_verified: usize,
    pub total_raw_bytes: u64,
    pub total_stored_bytes: u64,
}

/// Deep integrity validator checking headers, alignment, chunk ceilings, CRC-32, and SHA-256.
pub struct MxqPackValidator;

impl MxqPackValidator {
    pub fn verify_all(reader: &MxqPackReader<'_>) -> Result<ValidationReport> {
        if reader.manifest.stream_chunks.max_chunk_bytes == 0
            || reader.manifest.stream_chunks.max_chunk_bytes > MAX_STREAM_CHUNK_BYTES
        {
            return Err(ExtError::InvalidChunkSize {
                bytes: reader.manifest.stream_chunks.max_chunk_bytes,
                max: MAX_STREAM_CHUNK_BYTES,
            });
        }

        let mut total_raw_bytes = 0u64;
        let mut total_stored_bytes = 0u64;

        // 1. Verify every binary TOC entry: alignment, stored CRC-32, decompressed CRC-32 & SHA-256.
        for (idx, toc) in reader.toc.iter().enumerate() {
            if !toc.file_offset.is_multiple_of(PAYLOAD_ALIGN) {
                return Err(ExtError::UnalignedOffset {
                    context: format!("TOC[{idx}]"),
                    offset: toc.file_offset,
                });
            }
            if toc.file_offset < reader.header.payload_offset {
                return Err(ExtError::Validation(format!(
                    "TOC[{idx}] file_offset 0x{:x} precedes payload_offset 0x{:x}",
                    toc.file_offset, reader.header.payload_offset
                )));
            }
            let stored = reader.toc_stored(idx)?;
            let stored_crc = crc32fast::hash(&stored);
            if stored_crc != toc.stored_crc32 {
                return Err(ExtError::Crc32Mismatch {
                    context: format!("TOC[{idx}] stored payload"),
                    expected: toc.stored_crc32,
                    computed: stored_crc,
                });
            }
            let decoded = decode_payload(stored, toc.raw_len as usize, toc.compression)?;
            let raw_crc = crc32fast::hash(&decoded);
            if raw_crc != toc.raw_crc32 {
                return Err(ExtError::Crc32Mismatch {
                    context: format!("TOC[{idx}] raw payload"),
                    expected: toc.raw_crc32,
                    computed: raw_crc,
                });
            }
            let raw_sha = sha256_bytes(&decoded);
            if raw_sha != toc.raw_sha256 {
                return Err(ExtError::Sha256Mismatch {
                    context: format!("TOC[{idx}] raw payload"),
                    expected: hex_encode(&toc.raw_sha256),
                    computed: hex_encode(&raw_sha),
                });
            }
            total_raw_bytes = total_raw_bytes.saturating_add(toc.raw_len);
            total_stored_bytes = total_stored_bytes.saturating_add(toc.stored_len);
        }

        // 2. Verify every StreamChunkDesc against <= 64 MiB ceiling and TOC entry consistency.
        for ch in &reader.manifest.stream_chunks.chunks {
            if ch.raw_len > MAX_STREAM_CHUNK_BYTES {
                return Err(ExtError::InvalidChunkSize {
                    bytes: ch.raw_len,
                    max: MAX_STREAM_CHUNK_BYTES,
                });
            }
            let toc = reader
                .toc
                .get(ch.toc_index as usize)
                .ok_or_else(|| ExtError::Validation("chunk toc_index out of bounds".into()))?;
            if toc.file_offset != ch.file_offset
                || toc.stored_len != ch.comp_len
                || toc.raw_len != ch.raw_len
                || toc.raw_crc32 != ch.crc32
            {
                return Err(ExtError::Validation(format!(
                    "chunk[{}] manifest/TOC mismatch",
                    ch.chunk_index
                )));
            }
            let expected_sha = hex_encode(&toc.raw_sha256);
            if !expected_sha.eq_ignore_ascii_case(&ch.sha256) {
                return Err(ExtError::Sha256Mismatch {
                    context: format!("chunk[{}]", ch.chunk_index),
                    expected: ch.sha256.clone(),
                    computed: expected_sha,
                });
            }
        }

        // 3. Verify every full logical entry CRC-32 + SHA-256.
        for ent in &reader.manifest.entries {
            let data = reader.read_entry(&ent.name)?;
            if data.len() as u64 != ent.raw_len {
                return Err(ExtError::Validation(format!(
                    "entry '{}' raw_len mismatch: expected {}, got {}",
                    ent.name,
                    ent.raw_len,
                    data.len()
                )));
            }
            let sha = hex_encode(&sha256_bytes(&data));
            if !sha.eq_ignore_ascii_case(&ent.sha256) {
                return Err(ExtError::Sha256Mismatch {
                    context: format!("entry '{}'", ent.name),
                    expected: ent.sha256.clone(),
                    computed: sha,
                });
            }
        }

        // 4. Verify ExpertTable entries if present.
        let mut experts_verified = 0usize;
        if let Some(et) = &reader.manifest.expert_table {
            for ex in &et.experts {
                let toc = reader
                    .toc
                    .get(ex.toc_index as usize)
                    .ok_or_else(|| ExtError::Validation("expert toc_index out of bounds".into()))?;
                if toc.file_offset != ex.file_offset
                    || toc.stored_len != ex.comp_len
                    || toc.raw_len != ex.raw_len
                    || toc.raw_crc32 != ex.crc32
                {
                    return Err(ExtError::Validation(format!(
                        "expert L{}_E{} manifest/TOC mismatch",
                        ex.layer_idx, ex.expert_idx
                    )));
                }
                let expected_sha = hex_encode(&toc.raw_sha256);
                if !expected_sha.eq_ignore_ascii_case(&ex.sha256) {
                    return Err(ExtError::Sha256Mismatch {
                        context: format!("expert L{}_E{}", ex.layer_idx, ex.expert_idx),
                        expected: ex.sha256.clone(),
                        computed: expected_sha,
                    });
                }
                experts_verified += 1;
            }
        }

        Ok(ValidationReport {
            toc_entries_verified: reader.toc.len(),
            chunks_verified: reader.manifest.stream_chunks.chunks.len(),
            experts_verified,
            entries_verified: reader.manifest.entries.len(),
            total_raw_bytes,
            total_stored_bytes,
        })
    }
}
