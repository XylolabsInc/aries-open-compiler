// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use anyhow::{Context, Result, anyhow, ensure};
use mxcc_container::{BinBlob, BlobKind, MmaEntry, MxqFile, ScatterGatherMap, TailSection};
use mxcc_isa::{DecodedOp, Instruction, decode_stream, encode_stream};
use mxcc_sim::sram::LOCAL_ACT_SLOT_BYTES;
use mxcc_target::{Phase2Probe, generate_phase2_wave1_probes};
use serde_json::json;

use super::{F3, LINE_BYTES, PIPELINE};

pub(super) const MAC_A: &str = "p2_03a_mac_r6_bit13_2000";
pub(super) const MAC_B: &str = "p2_03b_mac_r6_bit15_8000";
pub(super) const MAC_C: &str = "p2_03c_mac_r6_w4_bit13_6000";
pub(super) const MAC_E: &str = "p2_03e_mac_r6_c000";
pub(super) const MAC_F: &str = "p2_03f_mac_w2a8_full_64x64";

pub(super) struct Carriers(BTreeMap<String, Phase2Probe>);

impl Carriers {
    pub(super) fn new() -> Self {
        let probes = generate_phase2_wave1_probes()
            .into_iter()
            .filter(|p| {
                super::RECORD_SPECS
                    .iter()
                    .any(|spec| spec.carrier == p.probe.name)
                    || [MAC_A, MAC_B, MAC_C, MAC_E, MAC_F].contains(&p.probe.name.as_str())
            })
            .map(|p| (p.probe.name.clone(), p))
            .collect();
        Self(probes)
    }

    pub(super) fn get(&self, name: &str) -> Result<&Phase2Probe> {
        self.0
            .get(name)
            .with_context(|| format!("missing P2 carrier {name}"))
    }

    pub(super) fn words(&self, name: &str) -> Result<Vec<Instruction>> {
        words(&self.get(name)?.probe.mxq)
    }

    pub(super) fn weight_mode(
        &self,
        carrier: &Phase2Probe,
        mode: u32,
        bits: usize,
    ) -> Result<MxqFile> {
        let mut mxq = carrier.probe.mxq.clone();
        let mut words = words(&mxq)?;
        let (index, mode_reg) = words
            .iter()
            .enumerate()
            .find_map(|(i, w)| match w.decode() {
                DecodedOp::MacExec { flags: 0, regs, .. } => Some((i, regs[6])),
                _ => None,
            })
            .context("missing measured MAC_EXEC")?;
        let mode_word = words[..index].iter_mut().rev().find(|w| {
            matches!(w.decode(), DecodedOp::Movi { reg, extra_flags: 0, .. } if reg == mode_reg)
        }).context("missing MAC weight-mode MOVI")?;
        mode_word.lo = (mode_word.lo & !0xe000) | mode;
        replace_data(&mut mxq, BlobKind::Instructions, &encode_stream(&words))?;

        let weight_bytes = one_hot_weights(bits, blob(&mxq, BlobKind::Weights)?.data.len())?;
        replace_data(&mut mxq, BlobKind::Weights, &weight_bytes)?;
        // Use the same zero-bias 1/4 scale for each layout, including the compact p2_03f tile.
        let params = blob(&self.get(MAC_A)?.probe.mxq, BlobKind::Params)?;
        replace_data(&mut mxq, BlobKind::Params, &params.data)?;
        Ok(mxq)
    }
}

fn blob_index(mxq: &MxqFile, kind: BlobKind) -> Result<usize> {
    let mut indices = mxq.bundles[0]
        .blobs
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == kind);
    let (index, _) = indices
        .next()
        .with_context(|| format!("missing {} blob", kind.label()))?;
    ensure!(
        indices.next().is_none(),
        "expected one {} blob",
        kind.label()
    );
    Ok(index)
}

pub(super) fn blob(mxq: &MxqFile, kind: BlobKind) -> Result<&BinBlob> {
    Ok(&mxq.bundles[0].blobs[blob_index(mxq, kind)?])
}

pub(super) fn replace_data(mxq: &mut MxqFile, kind: BlobKind, data: &[u8]) -> Result<()> {
    let index = blob_index(mxq, kind)?;
    let blob = &mut mxq.bundles[0].blobs[index];
    ensure!(
        data.len() == blob.data.len(),
        "replacement changes {} length",
        kind.label()
    );
    blob.data.copy_from_slice(data);
    blob.recompute_checksum();
    Ok(())
}

fn words(mxq: &MxqFile) -> Result<Vec<Instruction>> {
    decode_stream(&blob(mxq, BlobKind::Instructions)?.data).map_err(|e| anyhow!("{e}"))
}

pub(super) fn verify_data_only(base: &MxqFile, candidate: &MxqFile) -> Result<()> {
    ensure!(
        base.bundles.len() == candidate.bundles.len(),
        "Tier A bundle count changed"
    );
    for (original, new) in base.bundles.iter().zip(&candidate.bundles) {
        // The carrier keeps its DDR allocation and relocations, so even the address
        // words can be compared exactly before relocation.
        ensure!(
            original.tail == new.tail && matches!(new.tail, TailSection::V7Rlc(_)),
            "Tier A relocations changed"
        );
        let is_program =
            |b: &&BinBlob| matches!(b.kind, BlobKind::Instructions | BlobKind::Bootstrap);
        ensure!(
            original
                .blobs
                .iter()
                .filter(is_program)
                .eq(new.blobs.iter().filter(is_program)),
            "Tier A ISA or IMEM bytes changed"
        );
    }
    Ok(())
}

pub(super) fn wide_row(carrier: &Phase2Probe, width: usize) -> Result<Option<(MxqFile, u32)>> {
    if width > LOCAL_ACT_SLOT_BYTES as usize || width == 0 || !width.is_multiple_of(LINE_BYTES) {
        return Ok(None);
    }
    let Ok(tiles_minus_one) = u16::try_from(width / LINE_BYTES - 1) else {
        return Ok(None);
    };
    let r63 = (u32::from(tiles_minus_one) << 16) | u32::from(tiles_minus_one);
    let width = width as u32;
    let mut mxq = carrier.probe.mxq.clone();
    let mut words = words(&mxq)?;
    let (lengths, old_width, old_r63, new_r63): (&[(u8, usize)], u32, Instruction, Instruction) =
        match carrier.probe.name.as_str() {
            F3 => (
                &[(31, 1), (56, 3), (57, 1)],
                128,
                Instruction::movi(63, 0x0001_0001),
                Instruction::movi(63, r63),
            ),
            PIPELINE => {
                // The carrier's only r63 writer is a MOVI_PAIR with a 16-bit
                // immediate. Wider symmetric rows need the output half of r63.
                let Ok(immediate) = u16::try_from(r63) else {
                    return Ok(None);
                };
                (
                    &[(36, 1), (56, 3), (57, 1)],
                    64,
                    Instruction::movi_pair(62, 63, 0, 0),
                    Instruction::movi_pair(62, 63, 0, immediate),
                )
            }
            name => return Err(anyhow!("unsupported row sweep carrier {name}")),
        };

    let body_start = words
        .iter()
        .position(|w| *w == Instruction::ctrl_77(44, 1))
        .context("missing engine initialization")?
        + 1;
    let patch =
        |words: &mut [Instruction], from: Instruction, to: Instruction, expected| -> Result<()> {
            let mut count = 0;
            for word in words {
                if *word == from {
                    *word = to;
                    count += 1;
                }
            }
            ensure!(
                count == expected,
                "carrier immediate sites changed for {from:?}"
            );
            Ok(())
        };
    for &(reg, count) in lengths {
        patch(
            &mut words[body_start..],
            Instruction::movi(reg, old_width),
            Instruction::movi(reg, width),
            count,
        )?;
    }
    patch(&mut words[body_start..], old_r63, new_r63, 1)?;
    replace_data(&mut mxq, BlobKind::Instructions, &encode_stream(&words))?;

    let bundle = &mut mxq.bundles[0];
    let cols = width / LINE_BYTES as u32;
    let shape = [1, cols, LINE_BYTES as u32];
    for tensor in bundle.inputs.iter_mut().chain(&mut bundle.outputs) {
        tensor.orig_shape = shape;
        tensor.logical_shape = shape;
        tensor.padded_shape = shape;
        tensor.copy_map = Some(ScatterGatherMap::build_nhwc_row_map(
            1,
            cols,
            cols,
            LINE_BYTES as u32,
        ));
        tensor.recompute_checksums();
    }
    let TailSection::V7Rlc(groups) = &mut bundle.tail else {
        return Err(anyhow!("expected P2 relocations"));
    };
    for group in groups {
        // All altered rows use the original DDR slot bases.
        for address in [
            bundle.inputs[0].locs[0].npu_addr,
            bundle.outputs[0].locs[0].npu_addr,
        ] {
            if group
                .regions
                .iter()
                .any(|r| r.npu_addr > address && r.npu_addr < address + u64::from(width))
            {
                return Ok(None);
            }
            let region = group
                .regions
                .iter_mut()
                .find(|r| r.npu_addr == address)
                .context("missing row allocation")?;
            region.size = u64::from(width);
        }
    }
    let mut metadata = mxq.mma[0].decode_json()?;
    let host_shape = json!([1, 1, cols, LINE_BYTES]);
    metadata["info"]["srcShapeMap"]["input"] = host_shape.clone();
    metadata["info"]["srcShapeMap"]["output"] = host_shape;
    let sim_shape = json!([1, width]);
    metadata["mxcc_sim"]["input_shape"] = sim_shape.clone();
    metadata["mxcc_sim"]["output_shape"] = sim_shape.clone();
    metadata["mxcc_sim"]["ops"][0]["out_shape"] = sim_shape;
    mxq.mma[0] = MmaEntry::from_json(mxq.mma[0].schema_flags, &metadata);
    Ok(Some((mxq, r63)))
}

fn one_hot_weights(bits: usize, size: usize) -> Result<Vec<u8>> {
    let per_byte = 8 / bits;
    let row_bytes = LINE_BYTES / per_byte;
    ensure!(
        size >= LINE_BYTES * row_bytes,
        "{size} byte carrier cannot hold {bits}-bit tile"
    );
    let mut weights = vec![0; size];
    for oc in 0..LINE_BYTES {
        let bit = oc / per_byte % bits;
        let field = oc % per_byte;
        let byte = oc * row_bytes + oc / per_byte;
        weights[byte] = 1 << (field * bits + bit);
    }
    Ok(weights)
}
