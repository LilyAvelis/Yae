use super::{MAX_PACKED_OBJECTS, MAX_PACKED_RULES};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

pub(super) type Object = [u32; 4];
pub(super) type Rule = [u32; 4];

const SLOT_MASK: u32 = MAX_PACKED_OBJECTS as u32 - 1;

pub(super) struct Program {
    pub(super) name: &'static str,
    pub(super) objects: Vec<Object>,
    pub(super) rules: Vec<Rule>,
    pub(super) seeds: Vec<u32>,
    pub(super) ticks: u32,
    pub(super) closed_tiles: bool,
}

pub(super) fn fixture(stars: u32, count: usize) -> Program {
    assert!((1..=4).contains(&stars));
    assert!(count >= 256 && count.is_power_of_two() && count <= u32::MAX as usize);
    let id = |slot: usize| -> u32 {
        ((slot.wrapping_mul(0x9e3779b1).wrapping_add(0x85ebca6b)) & (count - 1)) as u32 + 1
    };
    let rules: Vec<Rule> = match stars {
        1 => vec![[0, 3, 0, 0]],
        2 => vec![[1, 3, 7, 0]],
        3 => vec![
            [0, 11, 0, 0],
            [1, 5, 9, 0],
            [2, 0x8000_0000, 0x93a4, 0],
            [3, 4, 0x7519, 0],
        ],
        _ => vec![
            [1, 7, 5, 0],
            [2, 0x8000_0000, 0x9b13, 0],
            [3, 0x10, 0x1234, 0],
            [0, 0x131, 0, 0],
        ],
    };
    let objects = (0..count)
        .map(|i| {
            let base = i & !255;
            let local = i & 255;
            let (left, right, rule) = match stars {
                1 => (i ^ 1, i ^ 1, 0),
                2 => (base + (local + 255) % 256, base + (local + 1) % 256, 0),
                3 => {
                    // Every four objects form a split: lanes 0 and 1 read the
                    // previous stage, lane 2 joins them, lane 3 mixes the join
                    // and a branch. Edges remain inside the aligned component.
                    let group = local / 4;
                    let lane = local % 4;
                    let previous = ((group + 63) % 64) * 4;
                    let (a, b) = match lane {
                        0 => (previous + 2, previous + 3),
                        1 => (previous + 3, previous + 2),
                        2 => (group * 4, group * 4 + 1),
                        _ => (group * 4 + 2, group * 4 + 1),
                    };
                    (base + a, base + b, lane)
                }
                _ => {
                    let tiles = count / 256;
                    let tile = i / 256;
                    // Each tile has local fan-in and multiple cross-tile hubs;
                    // one-tile inputs remain well-defined but have no cross edge.
                    let hub = ((tile + 1) % tiles) * 256;
                    let remote = ((tile + tiles - 1) % tiles) * 256 + ((local * 17 + 3) & 255);
                    if local % 16 == 0 {
                        (base + (local + 255) % 256, remote, 2)
                    } else if local % 8 == 0 {
                        (hub, base + (local + 1) % 256, 3)
                    } else {
                        (
                            base + (local + 255) % 256,
                            base + (local + 1) % 256,
                            local % 4,
                        )
                    }
                }
            };
            [id(i), id(left), id(right), rule as u32 + 1]
        })
        .collect();
    let seeds = (0..count)
        .map(|i| {
            let mut x = (i as u32).wrapping_add(0x6a09e667);
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846ca68b);
            x ^ (x >> 16)
        })
        .collect();
    let (name, ticks, closed_tiles) = match stars {
        1 => ("independent pairs", 1, true),
        2 => ("local rings", 8, true),
        3 => ("branch and join", 12, true),
        _ => ("cross-region dispatch", 16, count == 256),
    };
    Program {
        name,
        objects,
        rules,
        seeds,
        ticks,
        closed_tiles,
    }
}

#[inline]
fn evaluate(rule: Rule, v: u32, a: u32, b: u32) -> u32 {
    let [kind, x, y, _] = rule;
    match kind {
        0 => a.wrapping_add(b).wrapping_add(x),
        1 => v
            .wrapping_add(a.wrapping_mul(x))
            .wrapping_sub(b)
            .rotate_left(y & 31),
        2 => {
            if a >= x {
                b.wrapping_add(y)
            } else {
                v ^ y
            }
        }
        3 => {
            if a & x != 0 {
                v.wrapping_add(b)
            } else {
                a ^ b ^ y
            }
        }
        _ => unreachable!("validated rule kind"),
    }
}

pub(super) struct Cpu {
    map: Vec<AtomicU32>,
    links: Vec<[u32; 2]>,
    current: Vec<u32>,
    next: Vec<u32>,
}
impl Cpu {
    pub(super) fn new(program: &Program) -> Self {
        let n = program.objects.len();
        Self {
            map: (0..n).map(|_| AtomicU32::new(0)).collect(),
            links: vec![[0; 2]; n],
            current: vec![0; n],
            next: vec![0; n],
        }
    }
    pub(super) fn link(
        &mut self,
        program: &Program,
        parallel: bool,
        parallel_index: bool,
    ) -> Result<(), String> {
        let n = program.objects.len();
        if self.map.len() != n
            || program.seeds.len() != n
            || n == 0
            || n > MAX_PACKED_OBJECTS
            || !(1..=MAX_PACKED_RULES).contains(&program.rules.len())
            || program.ticks == 0
        {
            return Err("invalid object program dimensions".into());
        }
        if program.rules.iter().any(|rule| rule[0] > 3 || rule[3] != 0) {
            return Err("invalid rule encoding".into());
        }
        if parallel_index {
            self.map.par_iter_mut().for_each(|slot| *slot.get_mut() = 0);
            program
                .objects
                .par_iter()
                .enumerate()
                .try_for_each(|(slot, obj)| {
                    let id = obj[0] as usize;
                    if id == 0
                        || id > n
                        || self.map[id - 1]
                            .compare_exchange(0, slot as u32 + 1, Relaxed, Relaxed)
                            .is_err()
                    {
                        return Err("duplicate or out-of-range object ID".to_owned());
                    }
                    Ok(())
                })?;
        } else {
            self.map.iter_mut().for_each(|slot| *slot.get_mut() = 0);
            for (slot, object) in program.objects.iter().enumerate() {
                let id = object[0] as usize;
                if id == 0 || id > n || *self.map[id - 1].get_mut() != 0 {
                    return Err("duplicate or out-of-range object ID".into());
                }
                *self.map[id - 1].get_mut() = slot as u32 + 1;
            }
        }
        let map = &self.map;
        let resolve = |i: usize, object: &Object| -> Result<[u32; 2], String> {
            let [_, a, b, r] = *object;
            if a == 0
                || b == 0
                || a as usize > n
                || b as usize > n
                || r == 0
                || r as usize > program.rules.len()
            {
                return Err("invalid reference or rule ID".into());
            }
            // Unique IDs filling 1..=n establish that both in-range slots exist.
            let left = map[a as usize - 1].load(Relaxed) - 1;
            let right = map[b as usize - 1].load(Relaxed) - 1;
            if program.closed_tiles
                && (i / 256 != left as usize / 256 || i / 256 != right as usize / 256)
            {
                return Err("closed tile contains an external edge".into());
            }
            // The CPU path also consumes a compact resolved execution plan.
            Ok([left | ((r - 1) << 24), right])
        };
        if parallel {
            self.links
                .par_iter_mut()
                .zip(program.objects.par_iter())
                .enumerate()
                .try_for_each(|(i, (dst, obj))| {
                    *dst = resolve(i, obj)?;
                    Ok::<(), String>(())
                })?;
        } else {
            for (i, (dst, obj)) in self.links.iter_mut().zip(&program.objects).enumerate() {
                *dst = resolve(i, obj)?;
            }
        }
        Ok(())
    }
    pub(super) fn execute(&mut self, program: &Program, parallel: bool, tiled: bool) -> &[u32] {
        if tiled && program.closed_tiles {
            let rules = &program.rules;
            let links = &self.links;
            let ticks = program.ticks;
            let compute = |(tile, (mut a, mut b)): (usize, (&mut [u32], &mut [u32]))| {
                let base = tile * 256;
                let step = |prev: &[u32], next: &mut [u32]| {
                    for (i, out) in next.iter_mut().enumerate() {
                        let j = base + i;
                        let [l, r] = links[j];
                        *out = evaluate(
                            rules[(l >> 24) as usize],
                            prev[i],
                            prev[(l & SLOT_MASK) as usize - base],
                            prev[r as usize - base],
                        );
                    }
                };
                step(&program.seeds[base..base + a.len()], a);
                for _ in 1..ticks {
                    step(a, b);
                    std::mem::swap(&mut a, &mut b);
                }
            };
            if parallel {
                self.current
                    .par_chunks_mut(256)
                    .zip(self.next.par_chunks_mut(256))
                    .enumerate()
                    .for_each(compute);
            } else {
                self.current
                    .chunks_mut(256)
                    .zip(self.next.chunks_mut(256))
                    .enumerate()
                    .for_each(compute);
            }
        } else {
            for tick in 0..program.ticks {
                let (current, next) = match tick {
                    0 => (program.seeds.as_slice(), &mut self.current),
                    n if n.is_multiple_of(2) => (self.next.as_slice(), &mut self.current),
                    _ => (self.current.as_slice(), &mut self.next),
                };
                let rules = &program.rules;
                let links = &self.links;
                let update = |(i, out): (usize, &mut u32)| {
                    let [a, b] = links[i];
                    *out = evaluate(
                        rules[(a >> 24) as usize],
                        current[i],
                        current[(a & SLOT_MASK) as usize],
                        current[b as usize],
                    );
                };
                if parallel {
                    next.par_iter_mut().enumerate().for_each(update);
                } else {
                    next.iter_mut().enumerate().for_each(update);
                }
            }
        }
        if program.ticks % 2 == 1 {
            &self.current
        } else {
            &self.next
        }
    }
    pub(super) fn links(&self) -> impl Iterator<Item = [u32; 2]> + '_ {
        self.links
            .iter()
            .map(|&[left, right]| [left & SLOT_MASK, right])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixtures_link_and_execution_matches() {
        for stars in 1..=4 {
            for n in [256, 512, 1024] {
                let p = fixture(stars, n);
                let mut cpu = Cpu::new(&p);
                cpu.link(&p, false, false).unwrap();
                let sequential = cpu.execute(&p, false, false).to_vec();
                // Independent slow oracle resolves IDs directly at each tick.
                let mut oracle = p.seeds.clone();
                for _ in 0..p.ticks {
                    let mut next = vec![0u32; n];
                    for (i, obj) in p.objects.iter().enumerate() {
                        let a = oracle[p.objects.iter().position(|x| x[0] == obj[1]).unwrap()];
                        let b = oracle[p.objects.iter().position(|x| x[0] == obj[2]).unwrap()];
                        let v = oracle[i];
                        let [kind, x, y, _] = p.rules[obj[3] as usize - 1];
                        next[i] = match kind {
                            0 => a.wrapping_add(b).wrapping_add(x),
                            1 => v
                                .wrapping_add(a.wrapping_mul(x))
                                .wrapping_sub(b)
                                .rotate_left(y & 31),
                            2 => {
                                if a >= x {
                                    b.wrapping_add(y)
                                } else {
                                    v ^ y
                                }
                            }
                            3 => {
                                if a & x != 0 {
                                    v.wrapping_add(b)
                                } else {
                                    a ^ b ^ y
                                }
                            }
                            _ => panic!("invalid rule"),
                        };
                    }
                    oracle = next;
                }
                assert_eq!(sequential, oracle);
                cpu.link(&p, true, true).unwrap();
                assert_eq!(sequential, cpu.execute(&p, true, false));
                if p.closed_tiles {
                    assert_eq!(sequential, cpu.execute(&p, false, true));
                    assert_eq!(sequential, cpu.execute(&p, true, true));
                }
                if stars == 4 && n > 256 {
                    assert!(
                        cpu.links()
                            .enumerate()
                            .any(|(i, l)| l.iter().any(|&j| i / 256 != j as usize / 256))
                    );
                }
                assert!(
                    p.objects
                        .iter()
                        .enumerate()
                        .any(|(i, o)| o[0] as usize != i + 1)
                );
            }
        }
    }
}
