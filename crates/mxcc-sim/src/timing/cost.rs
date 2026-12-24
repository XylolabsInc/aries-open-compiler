// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;

use crate::{
    MacWeightFormat,
    dma::{DmaDecoded, DmaGeometry},
};

use super::calibration::{ctl_name, invalid};
use super::fabric::{Service, space_name};
use super::trace::dma_endpoint;
use super::{Access, Calibration, Op, Space, Step, Tick, TimingError, Unit, Work};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Body,
    Token,
    Mac,
    MacPeer,
    Out,
}

pub(crate) struct Demand {
    pub ii: Tick,
    pub latency: Tick,
    pub tail: Tick,
    /// Shortest time from start to retirement, whatever the transfer does.
    pub floor: Tick,
    pub transfer: VecDeque<Service>,
    pub ports: Vec<Service>,
}

impl Demand {
    pub fn simple(ii: Tick, latency: Tick) -> Self {
        Self {
            ii,
            latency,
            tail: 0,
            floor: 0,
            transfer: VecDeque::new(),
            ports: Vec::new(),
        }
    }
}

pub(crate) fn plus(t: Tick, d: Tick) -> Result<Tick, TimingError> {
    t.checked_add(d)
        .ok_or(TimingError::Overflow("cycle counter"))
}

fn cycles(n: f64) -> Result<Tick, TimingError> {
    let n = n.ceil();
    if !n.is_finite() || n < 0.0 || n >= u64::MAX as f64 {
        return Err(TimingError::Overflow("cycle cost"));
    }
    Ok(n as Tick)
}

fn ii(n: f64, class: &str) -> Result<Tick, TimingError> {
    let n = cycles(n)?;
    if n == 0 {
        return Err(invalid(format!(
            "{class} initiation interval must be at least one cycle"
        )));
    }
    Ok(n)
}

fn scalar_class(op: Op) -> Option<String> {
    match op {
        Op::Scalar { opcode, sub } if matches!(opcode, 0x48 | 0x49 | 0x4c | 0x4d) => {
            Some(format!("{opcode:02x}.{sub:x}"))
        }
        Op::Scalar { opcode, .. } => Some(format!("{opcode:02x}")),
        Op::Dependency(d) => Some(
            if d.dynamic {
                "dep.dynamic"
            } else {
                "dep.immediate"
            }
            .into(),
        ),
        Op::Region(_) => Some("08".into()),
        _ => None,
    }
}

pub(crate) fn front(
    step: &Step,
    unit: Unit,
    cal: &Calibration,
) -> Result<(Tick, Tick), TimingError> {
    if cal.unit_cost {
        return Ok((1, 1));
    }
    if let Some(class) = scalar_class(step.op) {
        let spacing = cal
            .get(&format!("front.{class}"))?
            .max(cal.get(&format!("scalar.II.{class}"))?);
        return Ok((
            ii(spacing, &class)?,
            cycles(cal.get(&format!("scalar.L.{class}"))?)?,
        ));
    }
    let (class, latency) = match step.op {
        Op::Branch { taken, .. } => (
            "branch".into(),
            cal.get("br_base")? + if taken { cal.get("br_taken")? } else { 0.0 },
        ),
        Op::Stall => ("stall".into(), cal.get("stall")?),
        Op::Fence => ("fence".into(), cal.get("fence")?),
        Op::Halt => ("halt".into(), cal.get("halt")?),
        _ => (unit.to_string(), 0.0),
    };
    Ok((
        ii(cal.get(&format!("front.{class}"))?, &class)?,
        cycles(latency)?,
    ))
}

fn single(cal: &Calibration, name: &str) -> Result<Demand, TimingError> {
    Ok(Demand::simple(1, cycles(cal.get(name)?)?))
}

fn sum(
    cal: &Calibration,
    terms: impl IntoIterator<Item = (String, u64)>,
) -> Result<f64, TimingError> {
    terms.into_iter().try_fold(0.0, |acc, (p, count)| {
        if count == 0 {
            Ok(acc)
        } else {
            Ok(acc + cal.get(&p)? * count as f64)
        }
    })
}

fn nvalue(
    cal: &Calibration,
    prefix: &str,
    suffix: &str,
    terms: &[(&str, u64)],
) -> Result<f64, TimingError> {
    sum(
        cal,
        terms
            .iter()
            .map(|(p, n)| (format!("{prefix}.{p}{suffix}"), *n)),
    )
}

fn product(a: u64, b: u64) -> Result<u64, TimingError> {
    a.checked_mul(b)
        .ok_or(TimingError::Overflow("workload features"))
}

pub(crate) fn cost(
    step: &Step,
    unit: Unit,
    part: Part,
    cal: &Calibration,
) -> Result<Demand, TimingError> {
    if cal.unit_cost {
        return Ok(Demand::simple(1, 1));
    }
    if part == Part::Token {
        return single(cal, "token_step");
    }
    if part == Part::MacPeer {
        return Ok(Demand::simple(1, 0));
    }

    let mut demand = match (step.op, step.work, part) {
        (
            Op::Dma(DmaDecoded::Transfer2d { unit, .. }),
            Work::Dma {
                geometry,
                src_bank,
                dst_bank,
            },
            _,
        ) => return dma(step, unit, geometry, src_bank, dst_bank, cal),
        (Op::Dma(DmaDecoded::Sync { unit }), _, _) => single(cal, &format!("sync.u{unit}"))?,
        (Op::Dma(DmaDecoded::GlobalDoorbell), _, _) => single(cal, "doorbell.global")?,
        (Op::Dma(DmaDecoded::LocalDoorbell { .. }), _, _) => single(cal, "doorbell.local")?,
        (Op::Dma(DmaDecoded::GlobalSyncHelper), _, _) => single(cal, "helper")?,
        (Op::Dma(DmaDecoded::LocalCoreKickMmio { .. }), _, _) => Demand::simple(
            ii(cal.get("kick_ii")?, "kick")?,
            cycles(cal.get("kick_write")?)?,
        ),
        (Op::Control(c), _, _) => single(
            cal,
            &ctl_name(step.id.core.controller(), c.sub, c.signal, c.wait),
        )?,
        (Op::Mac(0x20), _, Part::Mac) => single(cal, "init_mac")?,
        (Op::Mac(0x20), _, Part::Out) => Demand::simple(1, 0),
        (
            Op::Mac(_),
            Work::Mac {
                final_pass: false, ..
            },
            Part::Out,
        ) => single(cal, "partial")?,
        (Op::Mac(flags), Work::Mac { o16, rows, .. }, Part::Out) => {
            let o = if o16 { 16 } else { 8 };
            affine("MAC_OUT", |x| {
                let base = sum(
                    cal,
                    [
                        (format!("out.{x}.out0.O{o}"), 1),
                        (format!("out.{x}.out_row.O{o}"), rows),
                        (format!("out.{x}.post.{flags:02x}"), rows),
                    ],
                )?;
                let over = if x == "L" {
                    many_rows(cal, o, rows)?
                } else {
                    0.0
                };
                Ok(base + over)
            })?
        }
        (
            Op::Mac(_),
            Work::Mac {
                format,
                a16,
                o16,
                first,
                tiles,
                rows,
                visits,
                ..
            },
            Part::Mac,
        ) => {
            let w = match format {
                MacWeightFormat::W8 => 8,
                MacWeightFormat::W4 => 4,
                MacWeightFormat::W2 => 2,
            };
            let a = if a16 { 16 } else { 8 };
            let o = if o16 { 16 } else { 8 };
            let padded = product(rows, tiles)?
                .checked_sub(visits)
                .ok_or(TimingError::Overflow("MAC visits"))?;
            let terms = [
                ("m0", 1),
                ("kt", tiles),
                ("row", rows),
                ("rk", visits),
                ("pad", padded),
            ];
            affine("MAC", |x| {
                let base = nvalue(
                    cal,
                    &format!("mac.{x}"),
                    &format!(".W{w}.A{a}.O{o}"),
                    &terms,
                )?;
                let floor = if x == "L" {
                    tile_floor(cal, &format!(".W{w}.A{a}.O{o}"), a, rows, tiles)?
                } else {
                    0.0
                };
                Ok(base
                    + floor
                    + if first {
                        cal.get(&format!("mac.{x}.reset"))?
                    } else {
                        0.0
                    })
            })?
        }
        (
            Op::Vec(flags),
            Work::Vec {
                pixels,
                taps,
                visits,
                scattered_rows,
                pwl,
            },
            _,
        ) => {
            let skipped = product(pixels, taps)?
                .checked_sub(visits)
                .ok_or(TimingError::Overflow("VEC visits"))?;
            affine("VEC", |x| {
                let base = nvalue(
                    cal,
                    &format!("vec.{x}"),
                    &format!(".{flags:02x}"),
                    &[
                        ("v0", 1),
                        ("pixel", pixels),
                        ("tap", visits),
                        ("skip", skipped),
                    ],
                )?;
                Ok(base
                    + nvalue(
                        cal,
                        &format!("vec.{x}"),
                        "",
                        &[
                            ("scatter", scattered_rows),
                            ("pwl", if pwl { pixels } else { 0 }),
                        ],
                    )?)
            })?
        }
        (Op::Sfu(0x10), _, _) => single(cal, "prime_sfu")?,
        (Op::Sfu(0x12), Work::Sfu { rows, row_bytes }, _) => {
            let rows = u64::from(rows);
            let tiles = product(rows, u64::from(row_bytes.div_ceil(64)))?;
            affine("SFU", |x| {
                nvalue(
                    cal,
                    &format!("sfu.{x}"),
                    "",
                    &[("f0", 1), ("line", rows), ("tile", tiles)],
                )
            })?
        }
        _ => {
            return Err(TimingError::Unsupported(format!(
                "{:?} on {unit} at {:?}/0x{:x} word {:016x}",
                step.op, step.id, step.pc, step.word
            )));
        }
    };

    for (&(access, space, owner), &bytes) in &step.traffic {
        if (part == Part::Mac && access == Access::Read)
            || (part == Part::Out && matches!(access, Access::OutputRead | Access::Write))
            || (part == Part::Body && matches!(unit, Unit::Vec | Unit::Sfu))
        {
            let mut request = Service::new(bytes, None)?;
            request.endpoint(step.id.core, space, owner, access);
            demand.ports.push(request);
        }
    }
    Ok(demand)
}

/// Extra latency when the activation side limits a MAC pass. Each K tile after the first costs
/// at least `mac.L.floor.A{a}` + `mac.L.floor_row.A{a}` x rows cycles, whatever the weight width;
/// the affine `kt` term already charges the weight side. The floor was measured on W8 A8 O8 GEMM
/// passes of 64 to 512 rows and on the other widths at 4 to 64 rows; the same line fits both.
/// Larger row counts use the 512-row value, and so do larger convolution pixel counts.
/// Calibrations without both terms keep the plain affine cost.
/// Largest row count the activation-side floor was measured at.
const FLOOR_MAX_ROWS: u64 = 512;

fn tile_floor(
    cal: &Calibration,
    group: &str,
    a: u32,
    rows: u64,
    tiles: u64,
) -> Result<f64, TimingError> {
    let (fixed, per_row) = (format!("mac.L.floor.A{a}"), format!("mac.L.floor_row.A{a}"));
    if tiles < 2 || !cal.contains(&fixed) || !cal.contains(&per_row) {
        return Ok(0.0);
    }
    let floor = cal.get(&fixed)? + cal.get(&per_row)? * rows.min(FLOOR_MAX_ROWS) as f64;
    let weight = cal.get(&format!("mac.L.kt{group}"))?;
    Ok((floor - weight).max(0.0) * (tiles - 1) as f64)
}

/// Extra latency of an output pass with many rows: `out.L.over_row.O{o}` cycles for every row beyond
/// `out.L.over_from.O{o}`. Up to there the rest of the pass hides it. Calibrations without both
/// terms have none.
fn many_rows(cal: &Calibration, o: u32, rows: u64) -> Result<f64, TimingError> {
    let (per_row, from) = (
        format!("out.L.over_row.O{o}"),
        format!("out.L.over_from.O{o}"),
    );
    if !cal.contains(&per_row) || !cal.contains(&from) {
        return Ok(0.0);
    }
    Ok(cal.get(&per_row)? * (rows as f64 - cal.get(&from)?).max(0.0))
}

fn affine(
    class: &str,
    metric: impl Fn(&str) -> Result<f64, TimingError>,
) -> Result<Demand, TimingError> {
    Ok(Demand::simple(
        ii(metric("II")?, class)?,
        cycles(metric("L")?)?,
    ))
}

/// Time an unshared transfer takes when its lines overlap in flight, for routes with
/// `{route}.window` in the calibration. A line occupies one of `window` slots for its flight time
/// and needs the bus for `len / rate`, or `gap` cycles if that is longer. The result is a floor:
/// lines wait for the bus while others fly, so on a shared bus the flight time is hidden and the
/// transfer takes as long as its share of the bus.
fn line_window(
    cal: &Calibration,
    route: &str,
    lines: u64,
    len: u32,
) -> Result<Option<Tick>, TimingError> {
    if lines == 0 || !cal.contains(&format!("{route}.window")) {
        return Ok(None);
    }
    let term = |name: &str| cal.get(&format!("{route}.{name}"));
    let window = term("window")? as usize;
    let bytes = f64::from(len);
    let head = bytes.min(FLIGHT_HEAD_BYTES);
    let flight =
        term("flight")? + head / term("flight_head")? + (bytes - head) / term("flight_body")?;
    let gap = term("gap")?;
    let service = bytes / term("rate")?;
    let mut done = VecDeque::with_capacity(window);
    let (mut issue, mut last) = (0.0f64, 0.0f64);
    for i in 0..lines {
        if i > 0 {
            issue += gap;
            last += service.max(gap);
        }
        if done.len() == window {
            issue = issue.max(done.pop_front().expect("full window"));
        }
        last = last.max(issue + flight);
        done.push_back(last);
    }
    Ok(Some(cycles(term("setup")? + last)?))
}

/// Line bytes up to which the flight time grows at `flight_head` instead of `flight_body`.
const FLIGHT_HEAD_BYTES: f64 = 256.0;

fn dma(
    step: &Step,
    unit: u8,
    geometry: DmaGeometry,
    src_bank: u8,
    dst_bank: u8,
    cal: &Calibration,
) -> Result<Demand, TimingError> {
    let core = step.id.core;
    let len = geometry.len;
    let n = u64::from(geometry.lines);
    let names = |a: u32, b: u32| {
        let mut src = dma_endpoint(core, src_bank, a, len, false);
        let mut dst = dma_endpoint(core, dst_bank, b, len, true);
        let ((ss, _), ..) = src.next().expect("source endpoint");
        let ((ds, _), ..) = dst.next().expect("destination endpoint");
        let destination = if ds == Space::Param && dst.count() == 3 {
            "broadcast_param"
        } else {
            space_name(ds)
        };
        let role = if core.controller() { "global." } else { "" };
        let base = format!("dma.{role}u{unit}.{}.{destination}", space_name(ss));
        let specific = format!("{base}.b{src_bank:x}.b{dst_bank:x}");
        if cal.contains(&format!("{specific}.rate")) {
            specific
        } else {
            base
        }
    };
    let route = names(geometry.src, geometry.dst);
    let mut segments = VecDeque::<Service>::new();
    let mut unaligned = 0;
    let mut pages = 0;
    let mut overlap = (geometry.src_stride < len || geometry.dst_stride < len) && n > 1;
    overlap |= step
        .spans
        .iter()
        .any(|s| s.access == Access::Read && s.version == Some(step.id));
    for i in 0..geometry.lines {
        let (s, d) = geometry.addresses(i);
        if len > 0 {
            for offset in [s, d] {
                unaligned += u64::from(offset % 64 != 0);
                pages += (u64::from(offset % 4096) + u64::from(len) - 1) / 4096;
            }
            let route = names(s, d);
            let rate = cal.get(&format!("{route}.rate"))?;
            let src: Vec<_> = dma_endpoint(core, src_bank, s, len, false).collect();
            let dst: Vec<_> = dma_endpoint(core, dst_bank, d, len, true).collect();
            // Split at bank/port boundaries relative to the two endpoints. Broadcast destinations
            // cover the same payload interval, with separate writes to each local core.
            let broadcast = dst.len() == 4;
            let mut breaks = vec![0, len];
            for endpoints in [&src, &dst] {
                if endpoints.len() == 2 {
                    breaks.push(endpoints[0].2);
                }
            }
            breaks.sort_unstable();
            breaks.dedup();
            let aliases = src.iter().any(|(sp, s, sl)| {
                dst.iter().any(|(dp, d, dl)| {
                    sp == dp
                        && u64::from(*s) < u64::from(*d) + u64::from(*dl)
                        && u64::from(*d) < u64::from(*s) + u64::from(*sl)
                })
            });
            for pair in breaks.windows(2) {
                let mut flow = Service::new(u64::from(pair[1] - pair[0]), Some(rate))?;
                for (ends, access) in [(&src, Access::Read), (&dst, Access::Write)] {
                    let skip = usize::from(ends.len() == 2 && pair[0] >= ends[0].2);
                    let count = if broadcast && access == Access::Write {
                        4
                    } else {
                        1
                    };
                    for &((space, owner), ..) in &ends[skip..skip + count] {
                        flow.endpoint(core, space, owner, access);
                    }
                }
                if broadcast {
                    flow.broadcast(core);
                }
                if !overlap
                    && !aliases
                    && let Some(prev) = segments.back_mut()
                    && prev.same_resources(&flow)
                {
                    prev.bytes = prev
                        .bytes
                        .checked_add(flow.bytes)
                        .ok_or(TimingError::Overflow("DMA bytes"))?;
                } else {
                    segments.push_back(flow);
                }
            }
        }
    }
    let gaps = n.saturating_sub(1);
    let ii = ii(
        nvalue(cal, &route, "", &[("cmd_ii", 1), ("desc_ii", n)])?,
        &route,
    )?;
    let latency = cycles(nvalue(
        cal,
        &route,
        "",
        &[
            ("setup", 1),
            ("line", n),
            ("src_gap", if geometry.src_stride != len { gaps } else { 0 }),
            ("dst_gap", if geometry.dst_stride != len { gaps } else { 0 }),
            ("align", unaligned),
            ("page", pages),
        ],
    )?)?;
    let (latency, floor) = match line_window(cal, &route, n, len)? {
        Some(floor) => (0, floor),
        None => (latency, 0),
    };
    let tail = cycles(cal.get(&format!("{route}.tail"))?)?;
    Ok(Demand {
        ii,
        latency,
        tail,
        floor,
        transfer: segments,
        ports: Vec::new(),
    })
}
