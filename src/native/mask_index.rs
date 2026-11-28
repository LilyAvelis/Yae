use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use rayon::prelude::*;
use std::{ffi::c_void, ops::Range, time::Instant};

const BLOCK: u32 = 256;
const GROUPS: u32 = 256;
const COLORS: [u32; 6] = [0, 17, 42, u32::MAX, 3, 99];
const NO_REGION: u32 = u32::MAX;
type Query = [u32; 4];

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

fn ptr<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

struct CountPlan<'a> {
    stage: Kernel<'a>,
    reduce: Kernel<'a>,
    queries: Buffer<'a, u32>,
    partial: Buffer<'a, u64>,
    result: Buffer<'a, u64>,
    words: u32,
    cells: u32,
    jobs: u32,
}

impl<'a> CountPlan<'a> {
    fn new(g: &'a Session<'_>, raw: bool, cells: usize, queries: &[Query]) -> Result<Self, String> {
        let jobs = queries.len() as u32;
        Ok(Self {
            stage: if raw {
                g.kernel(c"field_count")?
            } else {
                g.kernel(c"mask_count")?
            },
            reduce: g.kernel(c"finish_counts")?,
            queries: g.upload(queries.as_flattened())?,
            partial: g.allocate(jobs as usize * GROUPS as usize)?,
            result: g.allocate(jobs as usize)?,
            words: cells.div_ceil(64) as u32,
            cells: cells as u32,
            jobs,
        })
    }

    fn launch(&self, g: &Session<'_>, input: u64, areas: u64) -> Result<(), String> {
        let (mut input, mut areas, mut q) = (input, areas, self.queries.address());
        let (mut words, mut cells, mut partial) = (self.words, self.cells, self.partial.address());
        let mut args = [
            ptr(&mut input),
            ptr(&mut areas),
            ptr(&mut q),
            ptr(&mut words),
            ptr(&mut cells),
            ptr(&mut partial),
        ];
        let mut groups = GROUPS.min(self.words.div_ceil(BLOCK).max(1) * 8);
        let mut result = self.result.address();
        unsafe {
            g.launch(
                &self.stage,
                [groups, self.jobs, 1],
                [BLOCK, 1, 1],
                &mut args,
            )?;
            g.launch(
                &self.reduce,
                [self.jobs, 1, 1],
                [BLOCK, 1, 1],
                &mut [ptr(&mut partial), ptr(&mut groups), ptr(&mut result)],
            )
        }
    }
}

fn median(mut samples: [f64; 3]) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    samples[1]
}

fn same(name: &str, expected: &[u64], actual: Vec<u64>) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        let i = actual.iter().zip(expected).position(|(a, b)| a != b);
        Err(format!("{name} counts differ at {i:?}"))
    }
}

fn cpu_time(expected: &[u64], task: impl Fn() -> Vec<u64>) -> Result<f64, String> {
    same("CPU warmup", expected, task())?;
    let mut times = [0.; 3];
    for time in &mut times {
        let start = Instant::now();
        let actual = task();
        *time = ms(start);
        same("CPU", expected, actual)?;
    }
    Ok(median(times))
}

fn gpu_time(
    g: &Session<'_>,
    plan: &CountPlan<'_>,
    input: u64,
    areas: u64,
    expected: &[u64],
) -> Result<[f64; 2], String> {
    plan.launch(g, input, areas)?;
    same("GPU warmup", expected, g.download(&plan.result)?)?;
    let mut events = [0.; 3];
    let mut returning = [0.; 3];
    for (device, wall) in events.iter_mut().zip(&mut returning) {
        let ((), event, _) = g.timed(|| plan.launch(g, input, areas))?;
        *device = event;
        let start = Instant::now();
        plan.launch(g, input, areas)?;
        let actual = g.download(&plan.result)?;
        *wall = ms(start);
        same("GPU", expected, actual)?;
    }
    Ok([median(events), median(returning)])
}

fn cpu_batch(
    pool: Option<&rayon::ThreadPool>,
    queries: &[Query],
    words: usize,
    count: impl Fn(Query, Range<usize>) -> u64 + Sync,
) -> Vec<u64> {
    match pool {
        None => queries.iter().map(|&q| count(q, 0..words)).collect(),
        Some(pool) => pool.install(|| {
            if queries.len() >= 16 {
                queries.par_iter().map(|&q| count(q, 0..words)).collect()
            } else {
                let tile = words.div_ceil(16).max(1);
                queries
                    .iter()
                    .map(|&q| {
                        (0..words.div_ceil(tile))
                            .into_par_iter()
                            .map(|i| count(q, i * tile..((i + 1) * tile).min(words)))
                            .sum()
                    })
                    .collect()
            }
        }),
    }
}

fn set(row: &mut [u64], i: usize) {
    row[i / 64] |= 1u64 << (i % 64);
}

fn regions(n: usize) -> Vec<u64> {
    let w = n.div_ceil(64);
    let mut areas = vec![0; 3 * w];
    for i in 0..n {
        set(&mut areas[..w], i);
        if (i.wrapping_mul(0x9e3779b1) >> 20) % 4 != 0 {
            set(&mut areas[w..2 * w], i);
        }
        if (n / 5..n * 3 / 5).contains(&i) {
            set(&mut areas[2 * w..], i);
        }
    }
    areas
}

fn mask_cpu(masks: &[u64], areas: &[u64], words: usize, q: Query, range: Range<usize>) -> u64 {
    let [a, b, region, shift] = q;
    let left = a as usize * words;
    let right = b as usize * words;
    let area = region as usize * words;
    range
        .map(|i| {
            let mut bits = masks[right + i];
            if shift != 0 {
                let next = if i + 1 < words {
                    masks[right + i + 1]
                } else {
                    0
                };
                bits = (bits >> 1) | (next << 63);
            }
            let permitted = if region != NO_REGION {
                areas[area + i]
            } else {
                u64::MAX
            };
            (masks[left + i] & bits & permitted).count_ones() as u64
        })
        .sum()
}

fn numeric(
    g: &Session<'_>,
    pool: &rayon::ThreadPool,
    n: usize,
    batches: &[usize],
    constant: bool,
) -> Result<(), String> {
    let words = n.div_ceil(64);
    let field: Vec<u32> = (0..n)
        .map(|i| {
            if constant {
                return COLORS[0];
            }
            match (i * 117) % 1000 {
                0 => COLORS[0],
                1..=10 => COLORS[1],
                11..=110 => COLORS[2],
                111..=610 => COLORS[3],
                _ => COLORS[4],
            }
        })
        .collect();
    let start = Instant::now();
    let mut masks = vec![0; COLORS.len() * words];
    for (i, &color) in field.iter().enumerate() {
        let j = COLORS.iter().position(|&v| v == color).unwrap();
        set(&mut masks[j * words..], i);
    }
    let build = ms(start);
    let areas = regions(n);
    let start = Instant::now();
    let mask_device = g.upload(&masks)?;
    let mask_upload = ms(start);
    let start = Instant::now();
    let field_device = g.upload(&field)?;
    let raw_upload = ms(start);
    let area_device = g.upload(&areas)?;
    let colors = g.upload(&COLORS)?;
    let build_kernel = g.kernel(c"build_numeric_masks")?;
    let generate = || {
        let (mut source, mut destination, mut palette) = (
            field_device.address(),
            mask_device.address(),
            colors.address(),
        );
        let (mut cells, mut words) = (n as u32, words as u32);
        unsafe {
            g.launch(
                &build_kernel,
                [cells.div_ceil(BLOCK), 1, 1],
                [BLOCK, 1, 1],
                &mut [
                    ptr(&mut source),
                    ptr(&mut cells),
                    ptr(&mut words),
                    ptr(&mut palette),
                    ptr(&mut destination),
                ],
            )
        }
    };
    generate()?;
    same("GPU-built color masks", &masks, g.download(&mask_device)?)?;
    let mut build_samples = [0.; 3];
    for sample in &mut build_samples {
        *sample = g.timed(generate)?.1;
    }
    println!(
        "numeric n={n} constant={constant} masks_bytes={} raw_bytes={} mask_build={build:.4} mask_upload={mask_upload:.4} raw_upload={raw_upload:.4} gpu_build={:.4} ms",
        masks.len() * 8,
        field.len() * 4,
        median(build_samples)
    );

    for &jobs in batches {
        let queries: Vec<Query> = (0..jobs)
            .map(|i| {
                let color = (i % COLORS.len()) as u32;
                [color, color, (i / COLORS.len() % 3) as u32, 0]
            })
            .collect();
        let raw_queries: Vec<_> = queries
            .iter()
            .map(|&[a, b, r, s]| [COLORS[a as usize], b, r, s])
            .collect();
        let scan = |[color, _, area, _]: Query, range: Range<usize>| {
            if area == 0 {
                return field[range.start * 64..(range.end * 64).min(n)]
                    .iter()
                    .map(|&value| u64::from(value == color))
                    .sum();
            }
            let start = range.start;
            field[start * 64..(range.end * 64).min(n)]
                .chunks(64)
                .enumerate()
                .map(|(j, group)| {
                    let mask = areas[area as usize * words + start + j];
                    group
                        .iter()
                        .enumerate()
                        .map(|(bit, &value)| ((mask >> bit) & 1) * u64::from(value == color))
                        .sum::<u64>()
                })
                .sum()
        };
        let bit = |q, range| mask_cpu(&masks, &areas, words, q, range);
        let expected = cpu_batch(None, &raw_queries, words, scan);
        let raw1 = cpu_time(&expected, || cpu_batch(None, &raw_queries, words, scan))?;
        let raw16 = cpu_time(&expected, || {
            cpu_batch(Some(pool), &raw_queries, words, scan)
        })?;
        let bit1 = cpu_time(&expected, || cpu_batch(None, &queries, words, bit))?;
        let bit16 = cpu_time(&expected, || cpu_batch(Some(pool), &queries, words, bit))?;
        let raw = CountPlan::new(g, true, n, &raw_queries)?;
        let index = CountPlan::new(g, false, n, &queries)?;
        let [gpu_raw, gpu_raw_return] = gpu_time(
            g,
            &raw,
            field_device.address(),
            area_device.address(),
            &expected,
        )?;
        let [gpu_mask, gpu_mask_return] = gpu_time(
            g,
            &index,
            mask_device.address(),
            area_device.address(),
            &expected,
        )?;
        println!(
            "numeric n={n} constant={constant} jobs={jobs} hits0={} raw1={raw1:.4} raw16={raw16:.4} bit1={bit1:.4} bit16={bit16:.4} gpu_raw={gpu_raw:.4} gpu_mask={gpu_mask:.4} raw_return={gpu_raw_return:.4} mask_return={gpu_mask_return:.4} ms parity=OK",
            expected[0]
        );
    }
    Ok(())
}

pub fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|e| e.to_string())?;
    println!(
        "COUNT on prepared data. CPU and GPU return identical u64 counts. Times in ms, median of 3 after warmup; GPU event and wall with return of counts (inputs resident)."
    );
    with_gpu(include_str!("../../mask-index.cu"), |g| {
        for (n, jobs) in [
            (65_539, &[1, 16, 256, 4096][..]),
            (1 << 20, &[1, 16, 256][..]),
            (1 << 24, &[1, 16][..]),
            (1 << 26, &[1, 16][..]),
        ] {
            numeric(g, &pool, n, jobs, false)?;
        }
        numeric(g, &pool, 65_539, &[16], true)?;
        for n in [65_539, 1 << 20] {
            phrases(g, &pool, n)?;
        }
        for n in [1024, 4096, 8192] {
            neighbors(g, &pool, n)?;
        }
        Ok(())
    })
}

fn check_mask_index(
    g: &Session<'_>,
    pool: &rayon::ThreadPool,
    cells: usize,
    masks: &[u64],
    areas: &[u64],
    batches: &[(Vec<Query>, Vec<u64>)],
    label: &str,
) -> Result<(), String> {
    let begin = Instant::now();
    let input = g.upload(masks)?;
    let region = g.upload(areas)?;
    println!(
        "{label} cells={cells} upload={:.4} ms bytes={}",
        ms(begin),
        (masks.len() + areas.len()) * 8
    );
    let words = cells.div_ceil(64);
    for (queries, expected) in batches {
        let bit = |q, range| mask_cpu(masks, areas, words, q, range);
        let cpu1 = cpu_time(expected, || cpu_batch(None, queries, words, bit))?;
        let cpu16 = cpu_time(expected, || cpu_batch(Some(pool), queries, words, bit))?;
        let plan = CountPlan::new(g, false, cells, queries)?;
        let [device, returning] = gpu_time(g, &plan, input.address(), region.address(), expected)?;
        println!(
            "{label} cells={cells} jobs={} hits0={} cpu1={cpu1:.4} cpu16={cpu16:.4} gpu={device:.4} return={returning:.4} ms parity=OK",
            queries.len(),
            expected[0]
        );
    }
    Ok(())
}

fn phrases(g: &Session<'_>, pool: &rayon::ThreadPool, n: usize) -> Result<(), String> {
    const VOCAB: [&str; 4] = ["green", "синий", "orange", "жёлтый"];
    const DOC: usize = 257;
    let text = super::word::index_fixture(n);
    let start = Instant::now();
    let tokens: Vec<_> = super::word::words(&text)
        .map(|(_, word)| VOCAB.iter().position(|&v| v == word).unwrap_or(VOCAB.len()))
        .collect();
    if tokens.len() != n {
        return Err("Unexpected fixture token count".into());
    }
    let words = n.div_ceil(64);
    let mut masks = vec![0; words * VOCAB.len()];
    let mut doc_starts = vec![0; words];
    for (i, &token) in tokens.iter().enumerate() {
        if token < VOCAB.len() {
            set(&mut masks[token * words..], i);
        }
        if i + 1 < n && (i + 1) % DOC != 0 {
            set(&mut doc_starts, i);
        }
    }
    println!("phrase cells={n} host_index_build={:.4} ms", ms(start));
    let distinct: Vec<Query> = (0..16).map(|i| [i / 4, i % 4, 0, 1]).collect();
    let expected: Vec<_> = distinct
        .iter()
        .map(|&[a, b, _, _]| {
            tokens
                .windows(2)
                .enumerate()
                .filter(|&(i, t)| (i + 1) % DOC != 0 && t == [a as usize, b as usize])
                .count() as u64
        })
        .collect();
    if expected.iter().sum::<u64>() == 0 {
        return Err("Phrase fixture has no matches".into());
    }
    println!("phrase cells={n} distinct_pairs=16 exact_counts={expected:?}");
    let cases: Vec<_> = [1, 16, 256]
        .into_iter()
        .map(|k| {
            (
                distinct.iter().copied().cycle().take(k).collect(),
                expected.iter().copied().cycle().take(k).collect(),
            )
        })
        .collect();
    check_mask_index(g, pool, n, &masks, &doc_starts, &cases, "phrase")
}

fn neighbors(g: &Session<'_>, pool: &rayon::ThreadPool, n: usize) -> Result<(), String> {
    let graph = super::graph::index_fixture(n, true);
    let words = n.div_ceil(64);
    let start = Instant::now();
    let mut masks = vec![0; n * words];
    for (u, row) in graph.iter().enumerate() {
        for &v in row {
            set(&mut masks[u * words..], v);
        }
    }
    println!("neighbors cells={n} host_index_build={:.4} ms", ms(start));
    let pairs: Vec<Query> = (0..1_000)
        .map(|i| {
            let u = i * 73 % n;
            let v = (u + 1 + (i * 19) % (n / 8)) % n;
            [u as u32, v as u32, NO_REGION, 0]
        })
        .collect();
    let expected: Vec<u64> = pairs
        .iter()
        .map(|&[a, b, _, _]| {
            graph[a as usize]
                .iter()
                .filter(|v| graph[b as usize].binary_search(v).is_ok())
                .count() as u64
        })
        .collect();
    let cases: Vec<_> = [1, 10, 100, 1000]
        .into_iter()
        .map(|k| (pairs[..k].to_vec(), expected[..k].to_vec()))
        .collect();
    check_mask_index(g, pool, n, &masks, &[0], &cases, "neighbors")?;
    drop(masks);
    let k = (n / 16) as u64;
    triangles(g, pool, &graph, n as u64 * k * (k - 1) / 2)
}

fn triangles(
    g: &Session<'_>,
    pool: &rayon::ThreadPool,
    graph: &[Vec<usize>],
    known: u64,
) -> Result<(), String> {
    let n = graph.len();
    let words = n.div_ceil(64);
    let start = Instant::now();
    let mut forward = vec![0; n * words];
    let mut edges = Vec::new();
    for (u, row) in graph.iter().enumerate() {
        for &v in row.iter().filter(|&&v| v > u) {
            set(&mut forward[u * words..], v);
            edges.push([u as u32, v as u32]);
        }
    }
    let build = ms(start);
    if edges.is_empty() {
        return Err("Triangle benchmark expects at least one edge".into());
    }
    let count = |&[a, b]: &[u32; 2]| {
        let u = a as usize * words;
        let v = b as usize * words;
        forward[u..u + words]
            .iter()
            .zip(&forward[v..v + words])
            .map(|(a, b)| (a & b).count_ones() as u64)
            .sum::<u64>()
    };
    let cpu1 = cpu_time(&[known], || vec![edges.iter().map(count).sum()])?;
    let cpu16 = cpu_time(&[known], || {
        vec![pool.install(|| edges.par_iter().map(count).sum())]
    })?;
    let start = Instant::now();
    let forward = g.upload(&forward)?;
    let gpu_edges = g.upload(edges.as_flattened())?;
    let upload = ms(start);
    let partial = g.allocate::<u64>(GROUPS as usize)?;
    let result = g.allocate::<u64>(1)?;
    let main = g.kernel(c"triangle_counts")?;
    let finish = g.kernel(c"finish_counts")?;
    let launch = || {
        let (mut a, mut e, mut p, mut out) = (
            forward.address(),
            gpu_edges.address(),
            partial.address(),
            result.address(),
        );
        let (mut count, mut words, mut groups) = (edges.len() as u32, words as u32, GROUPS);
        unsafe {
            g.launch(
                &main,
                [GROUPS, 1, 1],
                [BLOCK, 1, 1],
                &mut [
                    ptr(&mut a),
                    ptr(&mut e),
                    ptr(&mut count),
                    ptr(&mut words),
                    ptr(&mut p),
                ],
            )?;
            g.launch(
                &finish,
                [1, 1, 1],
                [BLOCK, 1, 1],
                &mut [ptr(&mut p), ptr(&mut groups), ptr(&mut out)],
            )
        }
    };
    launch()?;
    same("Triangle GPU warmup", &[known], g.download(&result)?)?;
    let mut device = [0.; 3];
    let mut returning = [0.; 3];
    for (event, wall) in device.iter_mut().zip(&mut returning) {
        *event = g.timed(launch)?.1;
        let start = Instant::now();
        launch()?;
        let answer = g.download(&result)?;
        *wall = ms(start);
        same("Triangle GPU", &[known], answer)?;
    }
    println!(
        "triangles n={n} edges={} count={known} build={build:.4} upload={upload:.4} cpu1={cpu1:.4} cpu16={cpu16:.4} gpu={:.4} return={:.4} ms parity=OK",
        edges.len(),
        median(device),
        median(returning)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::mask_cpu;

    #[test]
    fn phrase_crosses_word_boundary_only_inside_a_document() {
        let left = [1 << 63, 0];
        let right = [0, 1];
        let masks = [left, right].concat();
        assert_eq!(mask_cpu(&masks, &left, 2, [0, 1, 0, 1], 0..2), 1);
        assert_eq!(mask_cpu(&masks, &[0, 0], 2, [0, 1, 0, 1], 0..2), 0);
    }
}
