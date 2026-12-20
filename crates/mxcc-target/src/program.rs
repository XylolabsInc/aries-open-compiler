// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Relocatable bring-up streams. DMA/MAC templates retain the provisional
//! fields of the original emitter. Vector arithmetic and synchronization
//! stay in the typed plan until their instruction operands are established.

use super::*;
use std::collections::BTreeMap;

#[derive(Default)]
struct Program {
    words: Vec<Instruction>,
    patches: BTreeMap<u64, RlcPatch>,
}

impl Program {
    fn address(&mut self, reg: u8, base: u64, offset: usize) {
        let site = self.words.len() as u32;
        self.words.push(Instruction::movi(
            reg,
            (base - ARIES_DRAM_BASE_ADDR + offset as u64) as u32,
        ));
        self.patches
            .entry(base)
            .or_insert_with(|| RlcPatch {
                base_addr: base,
                movi_sites: Vec::new(),
                dma_load_sites: Vec::new(),
                dma_store_sites: Vec::new(),
            })
            .movi_sites
            .push(site);
    }
    fn transfer(&mut self, base: u64, word: Instruction, store: bool) {
        let patch = self
            .patches
            .get_mut(&base)
            .expect("address precedes transfer");
        let sites = if store {
            &mut patch.dma_store_sites
        } else {
            &mut patch.dma_load_sites
        };
        sites.push(self.words.len() as u32);
        self.words.extend([word, Instruction::fence()]);
    }

    fn table(&mut self, blob: &BinBlob) {
        let base = blob.locs[0].npu_addr;
        let (reg, word) = if blob.kind == BlobKind::Params {
            (26, Instruction::dma_xfer(0x2d_0c30, 0xeb0c_0800))
        } else {
            // Public MobileNet_V2 and ResNet50 single streams, words 15..18.
            (27, Instruction::dma_xfer(0x2d_8c30, 0xeb8c_0800))
        };
        self.address(reg, base, 0);
        self.words.extend([
            Instruction::movi_pair(7, 6, blob.data.len().div_ceil(4096) as u16, 4096),
            Instruction::dma_cfg(0, 0x0040_0040),
        ]);
        self.transfer(base, word, false);
    }

    fn mac(
        &mut self,
        blob: &BinBlob,
        oc: usize,
        strides: [usize; 2],
        dilations: [usize; 2],
        core: CoreConfig,
    ) {
        let base = blob.locs[0].npu_addr;
        // Never split an OC tile. Single and Multi have full, independent streams.
        let count = match core.mode_mask & 15 {
            3 => 4,
            4 => 8,
            _ => 1,
        };
        let shard = if count > 1 {
            4 * (core.cluster_id as usize - 1) + core.core_id as usize - 1
        } else {
            0
        };
        let tiles = oc.div_ceil(64);
        let first = tiles * shard / count;
        let end = tiles * (shard + 1) / count;
        if first == end {
            return;
        }
        let stride = blob.data.len() / tiles;
        self.address(40, base, first * stride);
        let chunks = ((end - first) * stride).div_ceil(4096);
        self.words.extend([
            Instruction::movi_pair(47, 46, chunks as u16, 4096),
            Instruction::dma_cfg(0, 0x0042_0042),
        ]);
        self.transfer(base, Instruction::dma_xfer(0x34_5d75, 0xf5dc_0800), false);
        let sd = u32::from_be_bytes([
            strides[0] as u8,
            strides[1] as u8,
            dilations[0] as u8,
            dilations[1] as u8,
        ]);
        self.words.extend([
            Instruction::movi(30, sd),
            Instruction::conv_cfg(0x30_0000, 0x0204_0004),
            Instruction::mac_exec(0x1a_e03f, 0xfe83_c001),
            Instruction::fence(),
        ]);
    }
}

pub(super) fn emit(
    plan: &SimPlan,
    blobs: &[BinBlob],
    core: CoreConfig,
) -> (Vec<u8>, Vec<RlcPatch>) {
    let mut p = Program::default();
    p.words.extend([Instruction::nop_stall(); 6]);
    p.words
        .extend([Instruction::branch(0, 0x40), Instruction::fence()]);
    if core.core_id > 0 {
        p.words.extend([
            Instruction::movi(54, 0x0060_0040),
            Instruction::movi(22, 0x0090_0000),
            Instruction::movi(23, 0x00a0_0000),
            Instruction::movi(43, 0x00b2_0000),
        ]);
        for idx in [plan.params_blob_idx, plan.lut_blob_idx]
            .into_iter()
            .flatten()
        {
            p.table(&blobs[idx]);
        }
        for op in &plan.ops {
            for &vid in &op.inputs {
                let addr = plan.addresses[vid];
                p.address(47, addr, 0);
                p.words.push(Instruction::dma_cfg(0, 0x0028_c020));
                p.transfer(addr, Instruction::dma_xfer(0x17_dcba, 0xd32e_0800), false);
            }
            match &op.kind {
                SimOpKind::Conv2d {
                    weight_blob_idx: Some(weight_blob_idx),
                    oc,
                    strides,
                    dilations,
                    ..
                } => p.mac(&blobs[*weight_blob_idx], *oc, *strides, *dilations, core),
                SimOpKind::Linear {
                    weight_blob_idx,
                    oc,
                    ..
                } => p.mac(&blobs[*weight_blob_idx], *oc, [1; 2], [1; 2], core),
                SimOpKind::SwiGlu {
                    gate_blob_idx,
                    up_blob_idx,
                    down_blob_idx,
                    ff,
                    d,
                    ..
                } => {
                    for (&idx, &oc) in [(gate_blob_idx, ff), (up_blob_idx, ff), (down_blob_idx, d)]
                    {
                        p.mac(&blobs[idx], oc, [1; 2], [1; 2], core);
                    }
                }
                // No verified VEC_EXEC subfields for these operations. A fence
                // delimits the missing kernel without inventing an encoding.
                _ => p.words.push(Instruction::fence()),
            }
            let dest = plan.addresses[op.output];
            let (reg, word) = if plan.output_vids.contains(&op.output) {
                (47, Instruction::dma_xfer(0xb4_0128, 0x3700_0008))
            } else {
                (41, Instruction::dma_xfer(0xad_4f7b, 0x7756_0008))
            };
            p.address(reg, dest, 0);
            p.transfer(dest, word, true);
        }
    }
    p.words.push(Instruction::fence());
    p.words.extend([Instruction::halt(); 7]);
    p.words
        .resize(align_up(p.words.len(), 8), Instruction::zero_pad());
    (encode_stream(&p.words), p.patches.into_values().collect())
}
