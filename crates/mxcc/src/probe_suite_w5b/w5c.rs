// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Observe VEC through the original P2-15 E8 stage. Only the LUT load
//! destination of P2-10 changes. No activation region is relocated.

use super::*;
use mxcc_isa::SRAM_LUT_BASE;

fn lut(line: usize, bytes: Line) -> Edit {
    Edit::Line(BlobKind::Lut, line, bytes)
}

fn header(line: usize, nibble: u8) -> Edit {
    let mut data = [0; 64];
    data[..32].fill(nibble * 17);
    data[48] = 31;
    lut(line, data)
}

// P2-10's twelve lines begin 0,0,0,1,0,1,0. Its body still uses
// lines 0..11. Run the original first to define those lines even on
// a cold card. The shifted load uses a contiguous system DMA, no SRAM_08.
// The five shifted carriers are unverified diagnostics. The archived C and A
// runs omit all 5 and 13 references to those carriers, respectively.
struct Preloads {
    base: Program,
    unit: Program,
    zero_x: Program,
    zero_y: Program,
    high: Program,
    bias: Program,
}

impl Preloads {
    fn build(s: &mut Suite, bases: &[Phase2Probe]) -> Result<Self> {
        let base = s.program(bases, "10", Edit::Base)?;
        let mut load = |line: u32| {
            s.program(
                bases,
                "10",
                Edit::Movi(23, SRAM_LUT_BASE, SRAM_LUT_BASE + 64 * line),
            )
        };
        Ok(Self {
            base,
            zero_y: load(35)?,
            high: load(32)?,
            bias: load(29)?,
            zero_x: load(33)?,
            // Leave both gains live for the following P2-15 canaries.
            unit: load(31)?,
        })
    }

    fn arm(&self, s: &mut Suite, overlay: Option<&Program>) {
        s.record(&self.base, "control", None);
        s.record(&self.unit, "preload", None);
        if let Some(load) = overlay {
            s.record(load, "preload", None);
        }
    }
}

// With ACT0=-127, ACT1 toggles 0 <-> 127, so 31 calls leave the
// cold E0 row observable through P2-08a. Test both mask polarities.
fn flip_rows(s: &mut Suite, seed: &Program, p: &Program, read: &Program, role: &str) {
    for initial in [0u8, 127] {
        for lane in std::iter::once(None).chain((0..64).map(Some)) {
            let mut row = [initial; 64];
            if let Some(j) = lane {
                row[j] ^= 127;
            }
            s.record_input(
                seed,
                "seed",
                lane,
                format!("mask{initial}_{}.in.bin", lane.unwrap_or(64)),
                row.to_vec(),
            );
            s.sample(p, role, "y-127", &[(-127i8) as u8; 64]);
            s.record(read, "read_e0", None);
        }
    }
}

pub(super) fn build() -> Result<Suite> {
    let bases = generate_phase2_wave1_probes();
    let mut s = Suite::new("W5c");
    let loads = Preloads::build(&mut s, &bases)?;
    let seed = s.program(&bases, "08a", Edit::Base)?;
    let read = s.program(&bases, "08a", READ_E0)?;
    let base = s.program(&bases, "15", Edit::Base)?;
    let xlo = s.program(
        &bases,
        "15",
        lut(29, std::array::from_fn(|j| (j as i8 - 32) as u8)),
    )?;
    let xhi = s.program(&bases, "15", lut_line(28, None))?;
    let observe = s.program(&bases, "15", header(27, 8))?;

    // Independent effective X (signed offset) and Y (fresh ACT0).
    // Include matched zero-product controls and several unsaturated products.
    for load in [
        Some(&loads.zero_x),
        Some(&loads.zero_y),
        Some(&loads.high),
        Some(&loads.bias),
        None,
    ] {
        loads.arm(&mut s, load);
        for p in [&base, &xlo, &xhi] {
            for y in [-3i8, -1, 0, 1, 3] {
                s.sample(&seed, "seed", "zero64", &[0; 64]);
                s.sample(p, "e8", &format!("y{y}"), &[y as u8; 64]);
            }
        }
    }

    // Unit gains, Y=-127 and shift 23 give -VEC mod 256.
    flip_rows(&mut s, &seed, &observe, &read, "observe");

    // With the +29 load, B=1, Mx=1 and My>=256. Nonzero VEC
    // saturates to a low byte of 0 or 127. Zero returns 1. Sweep
    // the VEC lines singly, including the otherwise unobserved tail.
    loads.arm(&mut s, Some(&loads.bias));
    let mut tables = vec![base];
    for line in 4..=26 {
        tables.push(s.program(&bases, "15", lut_line(line, (line == 11).then_some(16)))?);
    }
    for table in &tables {
        if matches!(table.change["line"].as_u64(), Some(12 | 14)) {
            // These two relative lines produce nonzero P2-11 results.
            flip_rows(&mut s, &seed, table, &read, "sign_flip");
        }
        for count in [0, 1, 16, 32, 63, 64] {
            let mut row = [127; 64];
            row[..count].fill(0);
            s.sample(&seed, "seed", &format!("prefix{count}"), &row);
            s.sample(table, "sign", "y-127", &[(-127i8) as u8; 64]);
            s.record(&read, "read_e0", None);
        }
    }

    // P2-11 loads only lines 0..3. Control for any dependence on
    // resident lines by replaying it immediately after each table.
    loads.arm(&mut s, Some(&loads.zero_x));
    let split = s.program(&bases, "11", Edit::Base)?;
    let neg = s.variant(&bases, "11", lut(1, [255; 64]), "_neg")?;
    for table in &tables {
        s.record(table, "tail", None);
        s.record(&split, "tail_base", None);
        s.record(&neg, "tail_tag", None);
    }
    s.record(&tables[0], "restore_tail", None);
    vec_inputs(&mut s, &bases, &split)?;
    sfu_inputs(&mut s, &bases, &seed, &neg)?;
    Ok(s)
}

fn vec_inputs(s: &mut Suite, bases: &[Phase2Probe], split: &Program) -> Result<()> {
    let aux = s.program(bases, "11", Edit::Movi(30, 0x0a00_0001, 0x0a60_0001))?;
    let mut variants = vec![s.program(bases, "11", header(0, 0))?];
    for line in 1..=3 {
        for block in 0..4 {
            let values = std::array::from_fn(|j| (block * 64 + j) as u8);
            variants.push(s.variant(bases, "11", lut(line, values), &format!("_b{block}"))?);
        }
    }
    for p in [split, &aux].into_iter().chain(&variants) {
        s.record(p, "vec", None);
        let inverted: Vec<_> = p.input.iter().map(|v| v.wrapping_neg()).collect();
        s.sample(p, "vec", "inverted", &inverted);
        for (hi, lo) in [
            (0, 0),
            (1, 0),
            (0, 1),
            (255, 0),
            (0, 255),
            (127, 127),
            (128, 0),
        ] {
            s.sample(
                p,
                "vec",
                &format!("split{hi}_{lo}"),
                &[[hi; 64], [lo; 64]].concat(),
            );
        }
    }
    // Flip a single input byte while holding the table and other 127
    // bytes fixed. Any other output lane changing rules out a lane map.
    let a = s.program(bases, "11", lut_line(1, None))?;
    let b = s.program(bases, "11", lut_line(3, None))?;
    for p in [split, &aux, &a, &b] {
        s.record(p, "reference", None);
        for byte in 0..128 {
            let mut x = p.input.clone();
            x[byte] ^= 128;
            s.record_input(p, "flip", Some(byte % 64), format!("flip{byte}.in.bin"), x);
        }
    }
    Ok(())
}

fn sfu_inputs(s: &mut Suite, bases: &[Phase2Probe], seed: &Program, neg: &Program) -> Result<()> {
    // Preserve the line-16 tag while creating a small nonzero Y low
    // contribution. P2-11 supplies 127, P2-08a writes only the high byte.
    let plain = s.program(bases, "14", Edit::Base)?;
    let tagged = s.program(bases, "14", lut_line(16, None))?;
    let shifted = s.program(bases, "16c", header(7, 2))?;
    let moved = s.program(bases, "16c", Edit::Movi(31, 7, 5))?;
    for product in [&shifted, &moved] {
        for load in [&plain, &tagged] {
            for lo in [1, 255] {
                s.record(load, "preload", None);
                s.record(neg, "low_seed", None);
                s.sample(seed, "seed", "zero64", &[0; 64]);
                s.sample(
                    product,
                    "multiply",
                    &format!("split0_{lo}"),
                    &[[0; 64], [lo; 64]].concat(),
                );
            }
        }
    }

    // Exercise F3's nonzero table tail with low gain 1. Sweep the
    // signed high input and low-byte fractions independently.
    let f3 = s.program(bases, "14", lut(7, [1; 64]))?;
    for block in 0..2 {
        for lo in [0, 1, 127, 128, 255] {
            let hi: Line = std::array::from_fn(|j| (block * 64 + j) as u8);
            s.sample(
                &f3,
                "pwl",
                &format!("pwl{block}_{lo}"),
                &[hi, [lo; 64]].concat(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxcc_sim::{AriesVm, VmConfig};

    #[test]
    fn preloads_survive_and_observation_rows_are_controlled() -> Result<()> {
        let s = build()?;
        let shifted =
            |entries: &[Entry]| entries.iter().filter(|e| e.id.contains("_10_r23_")).count();
        assert_eq!((shifted(&s.canaries), shifted(&s.measurements)), (5, 13));
        let mut vm = AriesVm::new(VmConfig {
            allow_experimental_e8: true,
            ..VmConfig::default()
        })?;
        let mut control = Vec::new();
        let mut mask = Vec::new();
        let mut gains = [0; 6];
        let mut observations = 0;
        let mut products = 0;
        for e in &s.measurements {
            let role = e.params["role"].as_str().unwrap();
            if role == "sign" {
                break; // subsequent VEC table mutations are open experiments
            }
            let mxq = MxqFile::parse(&s.files[&e.mxq])?;
            let mut program = vm.load_mxq(&mxq)?;
            let input: Vec<_> = s.files[&e.input].iter().map(|&v| v as i8).collect();
            let mut out = Vec::new();
            for _ in 0..=e.warm_iters {
                let result = vm.execute_loaded(&mut program, &[&input])?;
                out = result.outputs[0].data_i8.clone();
            }
            let mem = vm.local_sram_mut(0, 0).unwrap();
            match role {
                "control" => control = out,
                "preload" => {
                    assert_eq!(out, control);
                    let addr = e.params["change"]["to"].as_u64().unwrap() as u32;
                    gains = match (addr - SRAM_LUT_BASE) / 64 {
                        31 => [0, 0, 1, 0, 1, 0],
                        33 => [0, 0, 0, 0, 1, 0],
                        35 => [0, 0, 1, 0, 0, 0],
                        32 => [0, 0, 0, 1, 0, 1],
                        29 => [1, 0, 1, 0, 0, 1],
                        _ => panic!("{}", e.id),
                    };
                }
                "seed" => {
                    assert_eq!(out, input);
                    mask = input;
                }
                "e8" | "observe" => {
                    let mut tail = [[0; 64]; 6];
                    mem.read("test", SRAM_LUT_BASE + 32 * 64, tail.as_flattened_mut())?;
                    let mut expected = gains.map(|byte| [byte; 64]);
                    if gains[0] == 1 {
                        expected[4][48] = 9;
                    }
                    assert_eq!(tail, expected, "{}", e.id);
                    if role == "observe" {
                        assert_eq!(gains, [0, 0, 1, 0, 1, 0]);
                        assert_eq!(input, [-127; 64]);
                        let mut h = [0; 64];
                        mem.read("test", SRAM_LUT_BASE + 27 * 64, &mut h)?;
                        assert_eq!(h[48], 31);
                        assert_eq!(h[..32], [0x88; 32]);
                    } else if e.params["change"]["line"] == 29 {
                        if gains[2] == 0 && gains[3] == 0 || gains[4] == 0 && gains[5] == 0 {
                            assert_eq!(out, [0; 64]);
                        } else if gains == [0, 0, 1, 0, 1, 0] {
                            for (j, &v) in out.iter().enumerate() {
                                let xy = (j as i32 - 32) * 257 * i32::from(input[j]);
                                assert_eq!(v, ((xy + 32) >> 6) as i8);
                            }
                            products += 1;
                        }
                    }
                }
                "read_e0" => {
                    assert!(mask.iter().all(|&v| matches!(v, 0 | 127)));
                    assert!(out.iter().zip(&mask).all(|(&x, &y)| x == 127 - y));
                    observations += 1;
                }
                _ => panic!("{}", e.id),
            }
        }
        assert_eq!((products, observations), (5, 130));
        Ok(())
    }
}
