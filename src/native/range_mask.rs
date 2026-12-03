use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use rayon::prelude::*;
use std::{ffi::c_void, time::Instant};

pub(super) mod fused;

const TILE: usize = 256;
const TRIALS: usize = 5;
const THREADS: usize = 16;
const SIGN: u32 = 1 << 31;
type Bounds = [i32; 8];

fn ptr<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

fn ms(time: Instant) -> f64 {
    time.elapsed().as_secs_f64() * 1000.
}

fn median(mut samples: [f64; TRIALS]) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    samples[TRIALS / 2]
}

fn check<T: PartialEq>(expected: &T, actual: &T, label: &str) -> Result<(), String> {
    if expected == actual {
        Ok(())
    } else {
        Err(format!("{label} differs from the CPU reference"))
    }
}

fn wall<T: PartialEq>(
    expected: &T,
    label: &str,
    work: impl Fn() -> Result<T, String>,
) -> Result<f64, String> {
    check(expected, &work()?, label)?;
    let mut times = [0.; TRIALS];
    for time in &mut times {
        let start = Instant::now();
        let output = work()?;
        *time = ms(start);
        check(expected, &output, label)?;
    }
    Ok(median(times))
}

fn mix(mut index: u32) -> i32 {
    index = (index ^ (index >> 16)).wrapping_mul(0x7feb_352d);
    index = (index ^ (index >> 15)).wrapping_mul(0x846c_a68b);
    (index ^ (index >> 16)) as i32
}

#[inline]
fn in_range(value: i32, bounds: &[i32]) -> bool {
    (value >= bounds[0]) & (value <= bounds[1])
}

#[inline]
fn predicate(a: i32, b: i32, bounds: &Bounds) -> bool {
    ((in_range(a, &bounds[..2]) & in_range(b, &bounds[4..6])) | in_range(a, &bounds[2..4]))
        & !in_range(b, &bounds[6..])
}

struct Field {
    a: Vec<i32>,
    b: Vec<i32>,
    region: Vec<u32>,
}

impl Field {
    fn fixture(n: usize) -> Self {
        let mut a: Vec<_> = (0..n).map(|i| mix(i as u32)).collect();
        let mut b: Vec<_> = (0..n).map(|i| mix(i as u32 ^ 0xa5a5_1923)).collect();
        for (i, x, y) in [
            (0, i32::MIN, i32::MAX),
            (31, -1, 0),
            (32, 0, -1),
            (n - 1, i32::MAX, i32::MIN),
        ] {
            if i < n {
                a[i] = x;
                b[i] = y;
            }
        }
        let mut region = vec![0; n.div_ceil(32)];
        for i in 0..n {
            if i % 7 != 3 {
                region[i / 32] |= 1 << (i % 32);
            }
        }
        Self { a, b, region }
    }

    fn raw_word(&self, w: usize, bounds: &Bounds) -> u32 {
        let lo = w * 32;
        let hi = (lo + 32).min(self.a.len());
        self.a[lo..hi]
            .iter()
            .zip(&self.b[lo..hi])
            .enumerate()
            .fold(0, |word, (bit, (&a, &b))| {
                word | (u32::from(predicate(a, b, bounds)) << bit)
            })
            & self.region[w]
    }

    fn raw_count(&self, bounds: &Bounds) -> u32 {
        self.a.par_chunks(TILE * 32).zip(self.b.par_chunks(TILE * 32)).enumerate()
            .map(|(tile, (a, b))| {
                a.iter().zip(b).enumerate().map(|(i, (&a, &b))| {
                    u32::from(predicate(a, b, bounds)) & (self.region[tile * TILE + i / 32] >> (i % 32))
                } & 1).sum::<u32>()
            }).sum()
    }

    fn raw_positions(&self, bounds: &Bounds) -> Vec<u32> {
        let parts: Vec<Vec<u32>> = self
            .a
            .par_chunks(TILE * 128)
            .zip(self.b.par_chunks(TILE * 128))
            .enumerate()
            .map(|(tile, (a, b))| {
                let start = tile * TILE * 128;
                a.iter()
                    .zip(b)
                    .enumerate()
                    .filter_map(|(i, (&a, &b))| {
                        let pos = start + i;
                        (((self.region[pos / 32] >> (pos % 32)) & 1) != 0
                            && predicate(a, b, bounds))
                        .then_some(pos as u32)
                    })
                    .collect()
            })
            .collect();
        parts.into_iter().flatten().collect()
    }
}

fn cpu_pack(values: &[i32]) -> Vec<u32> {
    let mut index = vec![0; values.len().div_ceil(TILE * 32) * TILE * 32];
    index
        .par_chunks_exact_mut(TILE * 32)
        .zip(values.par_chunks(TILE * 32))
        .for_each(|(out, values)| {
            for (word, group) in values.chunks(32).enumerate() {
                for bit in 0..32 {
                    out[bit * TILE + word] = group
                        .iter()
                        .enumerate()
                        .fold(0, |p, (i, &x)| p | ((((x as u32 ^ SIGN) >> bit) & 1) << i));
                }
            }
        });
    index
}

#[inline]
fn compare_bit(previous: u32, plane: u32, limit: u32, bit: usize) -> u32 {
    if limit & (1 << bit) != 0 {
        !plane | previous
    } else {
        !plane & previous
    }
}

fn indexed_pair(index: &[u32], word: usize, bounds: &[i32]) -> [u32; 2] {
    let start = word / TILE * TILE * 32 + word % TILE;
    let [lo0, hi0, lo1, hi1] =
        [bounds[0], bounds[1], bounds[2], bounds[3]].map(|x| x as u32 ^ SIGN);
    let (mut lt0, mut le0, mut lt1, mut le1) = (0, u32::MAX, 0, u32::MAX);
    for bit in 0..32 {
        let plane = index[start + bit * TILE];
        lt0 = compare_bit(lt0, plane, lo0, bit);
        le0 = compare_bit(le0, plane, hi0, bit);
        lt1 = compare_bit(lt1, plane, lo1, bit);
        le1 = compare_bit(le1, plane, hi1, bit);
    }
    [!lt0 & le0, !lt1 & le1]
}

fn indexed_positions(words: usize, query: impl Fn(usize) -> u32 + Sync) -> Vec<u32> {
    let parts: Vec<Vec<u32>> = (0..words.div_ceil(TILE * 4))
        .into_par_iter()
        .map(|tile| {
            let start = tile * TILE * 4;
            let mut positions = Vec::new();
            for word in start..(start + TILE * 4).min(words) {
                let mut mask = query(word);
                while mask != 0 {
                    positions.push(word as u32 * 32 + mask.trailing_zeros());
                    mask &= mask - 1;
                }
            }
            positions
        })
        .collect();
    parts.into_iter().flatten().collect()
}

fn compact_cpu(mask: &[u32]) -> Vec<u32> {
    let batch = TILE * 4;
    let counts: Vec<usize> = mask
        .par_chunks(batch)
        .map(|row| row.iter().map(|word| word.count_ones() as usize).sum())
        .collect();
    let mut positions = vec![0; counts.iter().sum()];
    let mut rest = positions.as_mut_slice();
    let slices: Vec<_> = counts
        .into_iter()
        .map(|count| {
            let (current, tail) = std::mem::take(&mut rest).split_at_mut(count);
            rest = tail;
            current
        })
        .collect();
    mask.par_chunks(batch)
        .zip(slices)
        .enumerate()
        .for_each(|(tile, (mask, output))| {
            let mut next = 0;
            for (word, &bits) in mask.iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    output[next] = ((tile * batch + word) * 32) as u32 + bits.trailing_zeros();
                    next += 1;
                    bits &= bits - 1;
                }
            }
        });
    positions
}

#[derive(Clone, Copy)]
enum Output {
    Mask,
    Count,
    Positions,
}

struct Device<'a> {
    a: Buffer<'a, i32>,
    b: Buffer<'a, i32>,
    region: Buffer<'a, u32>,
    index_a: Buffer<'a, u32>,
    index_b: Buffer<'a, u32>,
    bounds: Buffer<'a, i32>,
    ranges: Buffer<'a, u32>,
    mask: Buffer<'a, u32>,
    counts: Buffer<'a, u32>,
    offsets: Buffer<'a, u32>,
    total: Buffer<'a, u32>,
    coordinates: Buffer<'a, u32>,
    pack: Kernel<'a>,
    make: Kernel<'a>,
    combine: Kernel<'a>,
    scan: Kernel<'a>,
    reduce: Kernel<'a>,
    finish: Kernel<'a>,
    scatter: Kernel<'a>,
    n: u32,
    words: u32,
    tiles: u32,
}

impl<'a> Device<'a> {
    fn new(g: &'a Session<'_>, field: &Field) -> Result<(Self, f64), String> {
        let n = field.a.len();
        let words = field.region.len();
        let tiles = words.div_ceil(TILE);
        let start = Instant::now();
        let a = g.upload(&field.a)?;
        let b = g.upload(&field.b)?;
        let region = g.upload(&field.region)?;
        let upload = ms(start);
        Ok((
            Self {
                a,
                b,
                region,
                index_a: g.allocate(tiles * TILE * 32)?,
                index_b: g.allocate(tiles * TILE * 32)?,
                bounds: g.allocate(8)?,
                ranges: g.allocate(words * 4)?,
                mask: g.allocate(words)?,
                counts: g.allocate(tiles)?,
                offsets: g.allocate(tiles)?,
                total: g.allocate(1)?,
                coordinates: g.allocate(n)?,
                pack: g.kernel(c"pack_index")?,
                make: g.kernel(c"make_ranges")?,
                combine: g.kernel(c"combine_ranges")?,
                scan: g.kernel(c"scan_ranges")?,
                reduce: g.kernel(c"count_tiles")?,
                finish: g.kernel(c"finish_tiles")?,
                scatter: g.kernel(c"scatter_positions")?,
                n: n as u32,
                words: words as u32,
                tiles: tiles as u32,
            },
            upload,
        ))
    }

    fn pack(&self, g: &Session<'_>) -> Result<(), String> {
        for (raw, index) in [(&self.a, &self.index_a), (&self.b, &self.index_b)] {
            let (mut raw, mut n, mut words, mut index) =
                (raw.address(), self.n, self.words, index.address());
            unsafe {
                g.launch(
                    &self.pack,
                    [n.div_ceil(TILE as u32), 1, 1],
                    [TILE as u32, 1, 1],
                    &mut [ptr(&mut raw), ptr(&mut n), ptr(&mut words), ptr(&mut index)],
                )?;
            }
        }
        Ok(())
    }

    fn dispatch(&self, g: &Session<'_>, indexed: bool, output: Output) -> Result<(), String> {
        let (mut words, mut n) = (self.words, self.n);
        let (mut bounds, mut region, mut mask) = (
            self.bounds.address(),
            self.region.address(),
            self.mask.address(),
        );
        let block = [TILE as u32, 1, 1];
        let grid = [self.tiles, 1, 1];
        unsafe {
            if indexed {
                let (mut a, mut b, mut ranges) = (
                    self.index_a.address(),
                    self.index_b.address(),
                    self.ranges.address(),
                );
                g.launch(
                    &self.make,
                    [self.tiles, 2, 1],
                    block,
                    &mut [
                        ptr(&mut a),
                        ptr(&mut b),
                        ptr(&mut words),
                        ptr(&mut n),
                        ptr(&mut bounds),
                        ptr(&mut ranges),
                    ],
                )?;
                g.launch(
                    &self.combine,
                    grid,
                    block,
                    &mut [
                        ptr(&mut ranges),
                        ptr(&mut region),
                        ptr(&mut words),
                        ptr(&mut mask),
                    ],
                )?;
            } else {
                let (mut a, mut b) = (self.a.address(), self.b.address());
                g.launch(
                    &self.scan,
                    [n.div_ceil(TILE as u32), 1, 1],
                    block,
                    &mut [
                        ptr(&mut a),
                        ptr(&mut b),
                        ptr(&mut region),
                        ptr(&mut bounds),
                        ptr(&mut n),
                        ptr(&mut mask),
                    ],
                )?;
            }
            if matches!(output, Output::Mask) {
                return Ok(());
            }
            let mut counts = self.counts.address();
            let compact = matches!(output, Output::Positions);
            g.launch(
                &self.reduce,
                grid,
                block,
                &mut [ptr(&mut mask), ptr(&mut words), ptr(&mut counts)],
            )?;
            self.finish_counts(g, compact)?;
            if compact {
                let mut offsets = self.offsets.address();
                let mut positions = self.coordinates.address();
                g.launch(
                    &self.scatter,
                    grid,
                    block,
                    &mut [
                        ptr(&mut mask),
                        ptr(&mut words),
                        ptr(&mut offsets),
                        ptr(&mut positions),
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn finish_counts(&self, g: &Session<'_>, compact: bool) -> Result<(), String> {
        let mut counts = self.counts.address();
        let mut tiles = self.tiles;
        let mut compact = u32::from(compact);
        let mut offsets = self.offsets.address();
        let mut total = self.total.address();
        // One block reduces all initialized tile counts. The offsets buffer
        // has one element per tile and is written only for coordinate output.
        unsafe {
            g.launch(
                &self.finish,
                [1, 1, 1],
                [TILE as u32, 1, 1],
                &mut [
                    ptr(&mut counts),
                    ptr(&mut tiles),
                    ptr(&mut compact),
                    ptr(&mut offsets),
                    ptr(&mut total),
                ],
            )
        }
    }

    fn read(&self, g: &Session<'_>, output: Output) -> Result<Vec<u32>, String> {
        match output {
            Output::Mask => g.download(&self.mask),
            Output::Count => g.download(&self.total),
            Output::Positions => {
                let mut count = [0];
                g.download_into(&self.total, &mut count)?;
                if count[0] > self.n {
                    return Err("GPU returned an invalid coordinate count".into());
                }
                let mut positions = vec![0; count[0] as usize];
                g.download_prefix_into(&self.coordinates, &mut positions)?;
                Ok(positions)
            }
        }
    }

    fn timed(
        &self,
        g: &Session<'_>,
        indexed: bool,
        output: Output,
        expected: &[u32],
    ) -> Result<[f64; 2], String> {
        self.dispatch(g, indexed, output)?;
        if self.read(g, output)? != expected {
            return Err(format!(
                "GPU indexed={indexed} result differs from reference"
            ));
        }
        let mut kernel = [0.; TRIALS];
        let mut returned = [0.; TRIALS];
        for (a, b) in kernel.iter_mut().zip(&mut returned) {
            *a = g.timed(|| self.dispatch(g, indexed, output))?.1;
            let start = Instant::now();
            self.dispatch(g, indexed, output)?;
            let got = self.read(g, output)?;
            *b = ms(start);
            if got != expected {
                return Err(format!(
                    "GPU indexed={indexed} timed result differs from reference"
                ));
            }
        }
        Ok([median(kernel), median(returned)])
    }
}

fn profile(
    g: &Session<'_>,
    device: &Device<'_>,
    field: &Field,
    [a, b]: [&[u32]; 2],
    pool: &rayon::ThreadPool,
    profile: &str,
    bounds: &Bounds,
) -> Result<(), String> {
    let words = field.region.len();
    let bit = |i: usize| {
        let [a0, a1] = indexed_pair(a, i, &bounds[..4]);
        let [b0, b1] = indexed_pair(b, i, &bounds[4..]);
        ((a0 & b0) | a1) & !b1 & field.region[i]
    };
    let expected_mask: Vec<_> = (0..words).map(|w| field.raw_word(w, bounds)).collect();
    let expected_positions: Vec<_> = field
        .a
        .iter()
        .zip(&field.b)
        .enumerate()
        .filter(|&(i, (&x, &y))| {
            ((field.region[i / 32] >> (i % 32)) & 1) != 0 && predicate(x, y, bounds)
        })
        .map(|(i, _)| i as u32)
        .collect();
    let count = expected_positions.len() as u32;
    let expected_count = vec![count];
    let (cpu_raw, cpu_bit) = pool.install(|| -> Result<_, String> {
        let raw_prefix = wall(&expected_positions, "CPU direct prefix", || {
            let mask: Vec<_> = (0..words)
                .into_par_iter()
                .map(|i| field.raw_word(i, bounds))
                .collect();
            Ok(compact_cpu(&mask))
        })?;
        let bit_prefix = wall(&expected_positions, "CPU index prefix", || {
            let mask: Vec<_> = (0..words).into_par_iter().map(bit).collect();
            Ok(compact_cpu(&mask))
        })?;
        let cpu_raw = [
            wall(&expected_mask, "CPU direct mask", || {
                Ok((0..words)
                    .into_par_iter()
                    .map(|i| field.raw_word(i, bounds))
                    .collect())
            })?,
            wall(&expected_count, "CPU direct count", || {
                Ok(vec![field.raw_count(bounds)])
            })?,
            wall(&expected_positions, "CPU direct coordinates", || {
                Ok(field.raw_positions(bounds))
            })?
            .min(raw_prefix),
        ];
        let cpu_bit = [
            wall(&expected_mask, "CPU index mask", || {
                Ok((0..words).into_par_iter().map(bit).collect())
            })?,
            wall(&expected_count, "CPU index count", || {
                Ok(vec![
                    (0..words)
                        .into_par_iter()
                        .map(|i| bit(i).count_ones())
                        .sum(),
                ])
            })?,
            wall(&expected_positions, "CPU index coordinates", || {
                Ok(indexed_positions(words, bit))
            })?
            .min(bit_prefix),
        ];
        Ok((cpu_raw, cpu_bit))
    })?;
    g.write(&device.bounds, bounds)?;
    for (i, (name, mode, expected)) in [
        ("mask", Output::Mask, &expected_mask),
        ("count", Output::Count, &expected_count),
        ("coords", Output::Positions, &expected_positions),
    ]
    .into_iter()
    .enumerate()
    {
        let [gpu_scan, scan_return] = device.timed(g, false, mode, expected)?;
        let [gpu_index, index_return] = device.timed(g, true, mode, expected)?;
        println!(
            "range n={} profile={profile} output={name} hits={count} bytes={} cpu_scan={:.4} cpu_index={:.4} gpu_scan={gpu_scan:.4} scan_return={scan_return:.4} gpu_index={gpu_index:.4} index_return={index_return:.4} parity=OK",
            device.n,
            expected.len() * 4,
            cpu_raw[i],
            cpu_bit[i]
        );
    }
    Ok(())
}

pub fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .map_err(|e| e.to_string())?;
    println!(
        "Signed i32 inclusive ranges. ((A0 AND B0) OR A1) AND NOT B1 AND region. CPU Rayon 16, medians of {TRIALS}, ms. GPU events resident and wall incl return; coordinates are sorted u32 linear indices."
    );
    with_gpu(include_str!("../../range-mask.cu"), |g| {
        for n in [65_539, 1_048_589, 16_777_216, 67_108_864] {
            let field = Field::fixture(n);
            let start = Instant::now();
            let (a, b) = pool.install(|| rayon::join(|| cpu_pack(&field.a), || cpu_pack(&field.b)));
            let cpu_build = ms(start);
            let (device, upload) = Device::new(g, &field)?;
            device.pack(g)?;
            g.sync()?;
            let mut pack = [0.; TRIALS];
            for sample in &mut pack {
                *sample = g.timed(|| device.pack(g))?.1;
            }
            println!(
                "range n={n} cpu_build={cpu_build:.4} raw_upload={upload:.4} gpu_build={:.4} index_bytes={}",
                median(pack),
                (a.len() + b.len()) * 4
            );
            for (name, bounds) in &PROFILES {
                if *name != "empty" || n == 65_539 {
                    profile(g, &device, &field, [&a, &b], &pool, name, bounds)?;
                }
            }
        }
        Ok(())
    })
}

const PROFILES: [(&str, Bounds); 4] = [
    ("empty", [3, 2, 6, 5, i32::MIN, i32::MAX, 0, 0]),
    (
        "rare",
        [
            -1_037_923,
            1_612_399,
            2_145_712_137,
            2_147_241_123,
            -920_012_997,
            1_220_010_319,
            -140_032_019,
            -102_525_013,
        ],
    ),
    (
        "medium",
        [
            -580_123_477,
            590_256_091,
            2_001_253_137,
            2_147_111_167,
            -880_092_009,
            1_400_124_999,
            -136_112_373,
            299_328_019,
        ],
    ),
    (
        "dense",
        [
            i32::MIN,
            1_200_129_171,
            1_281_355_917,
            i32::MAX,
            -1_310_913_447,
            i32::MAX,
            -288_761_177,
            -97_331_929,
        ],
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_index_matches_inclusive_endpoints_across_tiles() {
        let field = Field::fixture(TILE * 32 + 35);
        let bounds = [i32::MIN, -1, 0, 0, -1, i32::MAX, 4, 3];
        let a = cpu_pack(&field.a);
        let b = cpu_pack(&field.b);
        for w in 0..field.region.len() {
            let [a0, a1] = indexed_pair(&a, w, &bounds[..4]);
            let [b0, b1] = indexed_pair(&b, w, &bounds[4..]);
            assert_eq!(
                ((a0 & b0) | a1) & !b1 & field.region[w],
                field.raw_word(w, &bounds)
            );
        }
    }
}
