use super::*;
use rayon::prelude::*;

const REPEATS: usize = 3;

pub(in crate::native) fn subset_experiment() -> Result<(), String> {
    with_gpu(include_str!("../../native-discrete.cu"), scale_subset)
}

pub(in crate::native) fn polynomial_experiment() -> Result<(), String> {
    with_gpu(include_str!("../../native-discrete.cu"), scale_polynomial)
}

pub fn scale() -> Result<(), String> {
    let start = Instant::now();
    println!(
        "P1 discrete scale | warmups=1 repeats={REPEATS} | Rayon threads={}",
        rayon::current_num_threads()
    );
    println!(
        "CPU and Yae receive host inputs and return the same host outputs. GPU medians include output allocation, preparation, upload, launches, synchronization, download and decoding. NVRTC, CUDA context, synthetic data generation and verification are outside the per-run medians."
    );
    println!(
        "Flat and Yae use the same CUDA method with row pitch {FLAT} and {ATLAS}. Crossover means first observed tested size against the fastest measured CPU implementation for the same result."
    );
    with_gpu(include_str!("../../native-discrete.cu"), |gpu| {
        scale_masks(gpu)?;
        scale_subset(gpu)?;
        scale_additive(gpu)?;
        scale_polynomial(gpu)?;
        scale_primes(gpu)
    })?;
    println!(
        "P1 discrete scale verified complete wall_ms={:.3}",
        ms(start.elapsed())
    );
    Ok(())
}

fn median<T: PartialEq>(
    expected: &T,
    mut run: impl FnMut() -> Result<T, String>,
) -> Result<f64, String> {
    equal("scale warmup", expected, &run()?)?;
    let mut times = [Duration::ZERO; REPEATS];
    for time in &mut times {
        let start = Instant::now();
        let actual = run()?;
        *time = start.elapsed();
        equal("scale timed result", expected, &actual)?;
    }
    times.sort_unstable();
    Ok(ms(times[REPEATS / 2]))
}

struct Curve {
    name: &'static str,
    first_yae_win: Option<usize>,
    first_flat_win: Option<usize>,
}

impl Curve {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            first_yae_win: None,
            first_flat_win: None,
        }
    }

    fn record(&mut self, size: usize, detail: &str, cpu: (&str, f64), flat: f64, yae: f64) {
        let (cpu_method, cpu_ms) = cpu;
        if yae < cpu_ms {
            self.first_yae_win.get_or_insert(size);
        }
        if flat < cpu_ms {
            self.first_flat_win.get_or_insert(size);
        }
        println!(
            "scale {} size={size} {detail} cpu={cpu_method} cpu_ms={cpu_ms:.4} flat_ms={flat:.4} yae_ms={yae:.4} ratio={:.3}x",
            self.name,
            cpu_ms / yae
        );
    }

    fn finish(self) {
        let at = |size: Option<usize>| size.map_or_else(|| "none".to_owned(), |n| n.to_string());
        println!(
            "scale {} first_yae_win={} first_flat_win={}",
            self.name,
            at(self.first_yae_win),
            at(self.first_flat_win)
        );
    }
}

type MaskResult = ([Vec<u32>; 3], [u32; 3]);

fn mask_popcounts(masks: &[Vec<u32>; 3]) -> [u32; 3] {
    masks
        .each_ref()
        .map(|plane| plane.iter().map(|word| word.count_ones()).sum())
}

fn packed_masks(a: &[u8], b: &[u8], parallel: bool) -> MaskResult {
    let word = |(a, b): (&[u8], &[u8])| {
        let (x, y) = (pack_word(a), pack_word(b));
        (x & y, x | y, x ^ y)
    };
    let (and, (or, xor)) = if parallel {
        a.par_chunks(32)
            .zip(b.par_chunks(32))
            .map(word)
            .map(|(x, y, z)| (x, (y, z)))
            .unzip()
    } else {
        let mut output = [
            Vec::with_capacity(a.len().div_ceil(32)),
            Vec::with_capacity(a.len().div_ceil(32)),
            Vec::with_capacity(a.len().div_ceil(32)),
        ];
        for part in a.chunks(32).zip(b.chunks(32)) {
            let (x, y, z) = word(part);
            output[0].push(x);
            output[1].push(y);
            output[2].push(z);
        }
        let counts = mask_popcounts(&output);
        return (output, counts);
    };
    let output = [and, or, xor];
    let counts = mask_popcounts(&output);
    (output, counts)
}

fn gpu_masks(gpu: &Session<'_>, a: &[u8], b: &[u8], pitch: usize) -> Result<MaskResult, String> {
    let kernel = gpu.kernel(c"mask_words")?;
    let count = gpu.kernel(c"count_words")?;
    let words = a.len().div_ceil(32);
    let plane = span(words, pitch);
    let a = gpu.upload(&stage_for_gpu(&pack_bits(a), words, pitch))?;
    let b = gpu.upload(&stage_for_gpu(&pack_bits(b), words, pitch))?;
    let output = gpu.allocate::<u32>(3 * plane)?;
    let (aa, bb, out, nn, pp, ss, ops) = (
        a.address(),
        b.address(),
        output.address(),
        words as u32,
        pitch as u32,
        plane as u32,
        3u32,
    );
    launch!(
        gpu,
        kernel,
        words.div_ceil(TILE),
        aa,
        bb,
        out,
        nn,
        pp,
        ss,
        ops
    )?;
    let groups = words.div_ceil(TILE);
    let counts = gpu.allocate::<u32>(3 * groups)?;
    for i in 0..3 {
        let source = out + (i * plane * size_of::<u32>()) as u64;
        let target = counts.address() + (i * groups * size_of::<u32>()) as u64;
        launch!(gpu, count, groups, source, target, nn, pp)?;
    }
    let result = gpu.download(&output)?;
    let partials = gpu.download(&counts)?;
    Ok((
        std::array::from_fn(|i| unpack_gpu(&result[i * plane..(i + 1) * plane], words, pitch)),
        std::array::from_fn(|i| partials[i * groups..(i + 1) * groups].iter().sum()),
    ))
}

fn scale_masks(gpu: &Session<'_>) -> Result<(), String> {
    println!(
        "masks workload: two row-major byte masks, returning packed AND, OR, XOR masks and three counts. CPU packs and combines words in one pass (serial or Rayon). CUDA packs the same bytes on host before upload and reduces counts on GPU."
    );
    let mut curve = Curve::new("masks");
    for bits in [4_099, 65_539, 1_048_579, 8_388_611, 33_554_435] {
        let a: Vec<_> = (0..bits)
            .map(|i| u8::from(i % 1024 < 485 || i / 1024 % 17 < 2))
            .collect();
        let b: Vec<_> = (0..bits)
            .map(|i| u8::from(i % 1024 > 61 && i / 1024 % 29 < 15))
            .collect();
        let op = |kind| {
            pack_bits(
                &a.iter()
                    .zip(&b)
                    .map(|(&x, &y)| match kind {
                        0 => x & y,
                        1 => x | y,
                        _ => x ^ y,
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let masks = [op(0), op(1), op(2)];
        let counts = mask_popcounts(&masks);
        let expected = (masks, counts);
        let serial = median(&expected, || Ok(packed_masks(&a, &b, false)))?;
        let parallel = median(&expected, || Ok(packed_masks(&a, &b, true)))?;
        let flat = median(&expected, || gpu_masks(gpu, &a, &b, FLAT))?;
        let yae = median(&expected, || gpu_masks(gpu, &a, &b, ATLAS))?;
        let cpu = if serial <= parallel {
            ("packed-serial", serial)
        } else {
            ("packed-rayon", parallel)
        };
        curve.record(
            bits,
            &format!("serial_ms={serial:.4} parallel_ms={parallel:.4}"),
            cpu,
            flat,
            yae,
        );
    }
    curve.finish();
    Ok(())
}

fn gpu_subsets(
    gpu: &Session<'_>,
    cases: &[Vec<u32>],
    bits: usize,
    pitch: usize,
    active: bool,
) -> Result<Vec<Vec<u32>>, String> {
    let kernel = gpu.kernel(if active {
        c"shift_or_active"
    } else {
        c"shift_or"
    })?;
    let words = bits.div_ceil(32);
    let job_span = span(words, pitch);
    let mut start = vec![0u32; job_span * cases.len()];
    start.chunks_exact_mut(job_span).for_each(|job| job[0] = 1);
    let mut source = gpu.upload(&start)?;
    let mut next = if active {
        gpu.upload(&vec![0u32; start.len()])?
    } else {
        gpu.allocate::<u32>(start.len())?
    };
    let mut weights: Vec<_> = cases.iter().flatten().copied().collect();
    if weights.is_empty() {
        weights.push(0);
    }
    let weight_buffer = gpu.upload(&weights)?;
    let ww = weight_buffer.address();
    let (n, pp, ss, rr, bb, jj) = (
        words as u32,
        pitch as u32,
        job_span as u32,
        cases[0].len() as u32,
        bits as u32,
        cases.len() as u32,
    );
    let mut max_words = if active {
        vec![0usize; rr as usize]
    } else {
        Vec::new()
    };
    let mut bounds = if active {
        vec![0u32; cases.len() * rr as usize * 2]
    } else {
        Vec::new()
    };
    if active {
        for (job, items) in cases.iter().enumerate() {
            let mut upper = 0usize;
            for (round, &weight) in items.iter().enumerate() {
                let previous = upper / 32 + 1;
                if (weight as usize) < bits {
                    upper = upper.saturating_add(weight as usize).min(bits - 1);
                }
                let count = upper / 32 + 1;
                let at = (job * rr as usize + round) * 2;
                bounds[at] = previous as u32;
                bounds[at + 1] = count as u32;
                max_words[round] = max_words[round].max(count);
            }
        }
    }
    if active && bounds.is_empty() {
        bounds.push(0);
    }
    let bounds_buffer = if active {
        Some(gpu.upload(&bounds)?)
    } else {
        None
    };
    for round in 0..rr {
        let (src, dst) = (source.address(), next.address());
        if let Some(ref bounds_buffer) = bounds_buffer {
            let addr = bounds_buffer.address();
            let launch_words = max_words[round as usize] as u32;
            launch!(
                gpu,
                kernel,
                (launch_words as usize * cases.len()).div_ceil(TILE),
                src,
                dst,
                ww,
                addr,
                n,
                pp,
                ss,
                rr,
                round,
                bb,
                jj,
                launch_words
            )?;
        } else {
            launch!(
                gpu,
                kernel,
                (words * cases.len()).div_ceil(TILE),
                src,
                dst,
                ww,
                n,
                pp,
                ss,
                rr,
                round,
                bb,
                jj
            )?;
        }
        std::mem::swap(&mut source, &mut next);
    }
    let result = gpu.download(&source)?;
    Ok(result
        .chunks_exact(job_span)
        .map(|words_padded| unpack_gpu(words_padded, words, pitch))
        .collect())
}

fn scale_subset(gpu: &Session<'_>) -> Result<(), String> {
    println!(
        "Subset Sum workload: lists of 192 nonnegative weights; returns complete reachability bitset through target T for each job. CPU uses in-place bitset bounded by the prefix sum. Batch Rayon distributes independent jobs."
    );
    for bits in [1usize, 31, 32, 33, 63, 64, 65, 257, 8193] {
        for cases in [
            vec![vec![]],
            vec![vec![0, 1, 31, 32, 33, 63, 64, 65, 10000]],
            vec![vec![1, 2, 3, 4], vec![65, 0, 10000, 1]],
        ] {
            let expected: Vec<_> = cases.iter().map(|x| cpu_subset(x, bits)).collect();
            for pitch in [FLAT, ATLAS] {
                let full = gpu_subsets(gpu, &cases, bits, pitch, false)?;
                let bounded = gpu_subsets(gpu, &cases, bits, pitch, true)?;
                equal("subset boundary full", &full, &expected)?;
                equal("subset boundary active", &bounded, &expected)?;
            }
        }
    }
    println!(
        "subset active boundary parity: 1/31/32/33/63/64/65/257/8193 bits, empty/zero/large weights, mixed jobs: OK"
    );
    let rounds = 192;
    for (name, jobs) in [("subset-single", 1usize), ("subset-batch", 24)] {
        let mut curve = Curve::new(name);
        for limit in [
            4_099usize, 16_383, 65_539, 262_143, 524_291, 1_048_579, 4_194_307,
        ] {
            let bins = limit + 1;
            let step = (bins / rounds * 2).max(1);
            let cases: Vec<Vec<_>> = (0..jobs)
                .map(|job| {
                    (0..rounds)
                        .map(|i| (1 + (i * 173 + job * 83 + i / 11 * 29) % step) as u32)
                        .collect()
                })
                .collect();
            let serial_run = || {
                cases
                    .iter()
                    .map(|weights| cpu_subset(weights, bins))
                    .collect::<Vec<_>>()
            };
            let expected = serial_run();
            for (weights, result) in cases.iter().zip(&expected) {
                let mut small = vec![0u8; 256];
                small[0] = 1;
                for &weight in weights {
                    let weight = weight as usize;
                    for sum in (weight..256).rev() {
                        small[sum] |= small[sum - weight];
                    }
                }
                equal(
                    "Subset Sum independent scalar prefix",
                    &result[..8],
                    &pack_bits(&small),
                )?;
                let total = weights.iter().map(|&w| w as usize).sum::<usize>();
                if total <= limit {
                    equal(
                        "Subset Sum reaches sum of all weights",
                        result[total / 32] >> (total % 32) & 1,
                        1,
                    )?;
                }
                equal(
                    "Subset Sum masked tail",
                    result.last().unwrap() & !tail_mask(bins),
                    0,
                )?;
            }
            let serial = median(&expected, || Ok(serial_run()))?;
            let parallel = if jobs > 1 {
                median(&expected, || {
                    Ok(cases
                        .par_iter()
                        .map(|weights| cpu_subset(weights, bins))
                        .collect())
                })?
            } else {
                serial
            };
            let flat = median(&expected, || gpu_subsets(gpu, &cases, bins, FLAT, false))?;
            let yae = median(&expected, || gpu_subsets(gpu, &cases, bins, ATLAS, false))?;
            let active_flat = median(&expected, || gpu_subsets(gpu, &cases, bins, FLAT, true))?;
            let active_atlas = median(&expected, || gpu_subsets(gpu, &cases, bins, ATLAS, true))?;
            println!(
                "subset active A/B limit={limit} jobs={jobs} full_flat={flat:.4}ms active_flat={active_flat:.4}ms full_atlas={yae:.4}ms active_atlas={active_atlas:.4}ms (includes prefix preparation, allocation, transfers and result)"
            );
            let cpu = if serial <= parallel {
                ("bitset-serial", serial)
            } else {
                ("bitset-rayon", parallel)
            };
            curve.record(
                limit,
                &format!(
                    "jobs={jobs} weights={rounds} serial_ms={serial:.4} parallel_ms={parallel:.4}"
                ),
                cpu,
                flat,
                yae,
            );
        }
        curve.finish();
    }
    Ok(())
}

fn cpu_pairs(a: &[u32], b: &[u32], bins: usize) -> Vec<u32> {
    let mut result = vec![0; bins];
    for &a in a {
        for &b in b {
            result[(a + b) as usize] += 1;
        }
    }
    result
}

fn gpu_pairs(
    gpu: &Session<'_>,
    a: &[u32],
    b: &[u32],
    bins: usize,
    pitch: usize,
) -> Result<Vec<u32>, String> {
    let kernel = gpu.kernel(c"pair_histogram")?;
    let (a_len, b_len) = (a.len() as u32, b.len() as u32);
    let pairs = a.len() * b.len();
    let gpu_a = gpu.upload(a)?;
    let gpu_b = gpu.upload(b)?;
    let zeroes = vec![0; span(bins, pitch)];
    let output = gpu.upload(&zeroes)?;
    let (aa, bb, out) = (gpu_a.address(), gpu_b.address(), output.address());
    let pp = pitch as u32;
    launch!(
        gpu,
        kernel,
        pairs.div_ceil(TILE),
        aa,
        bb,
        out,
        a_len,
        b_len,
        pp
    )?;
    Ok(unpack_gpu(&gpu.download(&output)?, bins, pitch))
}

fn indicators(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let indicator = |set: &[u32]| {
        let mut bytes = vec![0; *set.last().unwrap() as usize + 1];
        for &item in set {
            bytes[item as usize] = 1;
        }
        bytes
    };
    (indicator(a), indicator(b))
}

fn interval_pairs(n: usize, m: usize, holes_a: &[usize], holes_b: &[usize]) -> Vec<u32> {
    (0..n + m - 1)
        .map(|s| {
            let a_low = s.saturating_sub(m - 1);
            let a_high = s.min(n - 1);
            let count = a_high + 1 - a_low;
            let miss_a = holes_a.iter().filter(|&&a| a <= s && s - a < m).count();
            let miss_b = holes_b.iter().filter(|&&b| b <= s && s - b < n).count();
            let double = holes_a
                .iter()
                .flat_map(|&a| holes_b.iter().map(move |&b| a + b))
                .filter(|&sum| sum == s)
                .count();
            (count + double - miss_a - miss_b) as u32
        })
        .collect()
}

fn interval_holes(set: &[u32]) -> Option<(usize, Vec<usize>)> {
    let len = *set.last()? as usize + 1;
    let missing = len.checked_sub(set.len())?;
    if missing > 16 {
        return None;
    }
    let mut holes = Vec::with_capacity(missing);
    let mut start = 0;
    for &point in set {
        holes.extend(start..point as usize);
        start = point as usize + 1;
    }
    Some((len, holes))
}

fn interval_histogram(a: &[u32], b: &[u32]) -> Option<Vec<u32>> {
    let (n, holes_a) = interval_holes(a)?;
    let (m, holes_b) = interval_holes(b)?;
    let bins = n + m - 1;
    let mut events = Vec::with_capacity(2 * (holes_a.len() + holes_b.len()) + 1);
    for (&hole, width) in holes_a
        .iter()
        .map(|hole| (hole, m))
        .chain(holes_b.iter().map(|hole| (hole, n)))
    {
        events.push((hole, -1i32));
        events.push((hole + width, 1));
    }
    events.push((bins, 0));
    events.sort_unstable();
    let mut start = 0;
    let mut correction = 0;
    let mut result = Vec::with_capacity(bins);
    for (end, delta) in events {
        result.extend((start..end).map(|s| {
            let triangle = (s + 1).min(n).min(m).min(bins - s);
            (triangle as i32 + correction) as u32
        }));
        start = end;
        correction += delta;
    }
    // A pair of holes was subtracted twice when both coordinates were missing.
    for i in holes_a {
        for j in &holes_b {
            result[i + j] = result[i + j].wrapping_add(1);
        }
    }
    Some(result)
}

fn irregular_sets(n: usize, m: usize) -> (Vec<u32>, Vec<u32>) {
    let a = (0..n).filter(|&i| (i.count_ones() % 3 != 0 && i % 53 != 0) || i == n - 1);
    let b = (0..m)
        .filter(|&i| ((i ^ (i >> 3)).count_ones() % 5 < 3 && (i / 17 % 47) > 1) || i == m - 1);
    (a.map(|x| x as u32).collect(), b.map(|x| x as u32).collect())
}

fn scale_additive(gpu: &Session<'_>) -> Result<(), String> {
    println!(
        "Additive workload: sorted coordinate sets, returning the full histogram of ordered pairs by sum. CPU and GPU try direct pairs (up to 4M pairs) and exact NTT. For near-interval inputs the CPU also checks a linear interval-and-holes method, including detecting holes from the inputs. NTT includes indicator construction. Flat and Yae in each result row use the same GPU algorithm, selected by fastest Yae median; both layouts are shown for both algorithms."
    );
    for name in ["additive-dense", "additive-irregular", "additive-sparse"] {
        let mut curve = Curve::new(name);
        for n in [256, 1024, 16_384, 65_536, 262_144] {
            let m = 3 * n / 4;
            let holes_a = [n / 6, n / 3, n - 2];
            let holes_b = [m / 5, m / 2];
            let (a, b) = if name == "additive-dense" {
                (
                    (0..n)
                        .filter(|i| !holes_a.contains(i))
                        .map(|i| i as u32)
                        .collect::<Vec<_>>(),
                    (0..m)
                        .filter(|i| !holes_b.contains(i))
                        .map(|i| i as u32)
                        .collect::<Vec<_>>(),
                )
            } else if name == "additive-irregular" {
                irregular_sets(n, m)
            } else {
                (
                    (0..n)
                        .filter(|&i| (i % 97 == 3 && i % 19 != 0) || i == n - 1)
                        .map(|i| i as u32)
                        .collect(),
                    (0..m)
                        .filter(|&i| (i % 137 == 7 && i % 23 != 0) || i == m - 1)
                        .map(|i| i as u32)
                        .collect(),
                )
            };
            let bins = n + m - 1;
            let pair_count = a.len() * b.len();
            let expected = if name == "additive-dense" {
                interval_pairs(n, m, &holes_a, &holes_b)
            } else if name == "additive-irregular" {
                let (x, y) = indicators(&a, &b);
                let result = cpu_convolution(&x, &y, bins);
                for sum in [0, m / 3, m - 1, n - 1, n + m / 3, bins - 1] {
                    let count = a
                        .iter()
                        .filter(|&&point| {
                            let point = point as usize;
                            sum >= point && sum - point < m && y[sum - point] != 0
                        })
                        .count();
                    equal(
                        "sampled irregular sum vs direct count",
                        result[sum] as usize,
                        count,
                    )?;
                }
                result
            } else {
                cpu_pairs(&a, &b, bins)
            };
            equal(
                "additive number of pairs",
                expected.iter().map(|&c| c as u64).sum::<u64>(),
                pair_count as u64,
            )?;
            let total_a = a.iter().map(|&v| u64::from(v)).sum::<u64>();
            let total_b = b.iter().map(|&v| u64::from(v)).sum::<u64>();
            equal(
                "additive first moment",
                expected
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| i as u64 * u64::from(c))
                    .sum::<u64>(),
                total_a * b.len() as u64 + total_b * a.len() as u64,
            )?;
            let cpu_ntt = median(&expected, || {
                let (x, y) = indicators(&a, &b);
                Ok(cpu_convolution(&x, &y, bins))
            })?;
            let mut cpu = ("ntt-serial", cpu_ntt);
            let cpu_interval = if interval_histogram(&a, &b).is_some() {
                let elapsed = median(&expected, || {
                    interval_histogram(&a, &b)
                        .ok_or_else(|| "interval structure disappeared".to_owned())
                })?;
                if elapsed < cpu.1 {
                    cpu = ("interval-corrections", elapsed);
                }
                format!("{elapsed:.4}")
            } else {
                "na".to_owned()
            };
            let direct = if pair_count <= 4_000_000 {
                let cpu_pair = median(&expected, || Ok(cpu_pairs(&a, &b, bins)))?;
                if cpu_pair < cpu.1 {
                    cpu = ("pair-serial", cpu_pair);
                }
                let flat_pair = median(&expected, || gpu_pairs(gpu, &a, &b, bins, FLAT))?;
                let yae_pair = median(&expected, || gpu_pairs(gpu, &a, &b, bins, ATLAS))?;
                Some((cpu_pair, flat_pair, yae_pair))
            } else {
                None
            };
            let ntt = |pitch| {
                let (x, y) = indicators(&a, &b);
                ntt_product(gpu, &x, &y, pitch, bins).map(|(result, _)| result)
            };
            let flat_ntt = median(&expected, || ntt(FLAT))?;
            let yae_ntt = median(&expected, || ntt(ATLAS))?;
            let (gpu_method, flat, yae) = match direct {
                Some((_, flat_pair, yae_pair)) if yae_pair < yae_ntt => {
                    ("pair", flat_pair, yae_pair)
                }
                _ => ("ntt", flat_ntt, yae_ntt),
            };
            let comparison = direct.map_or_else(
                || String::from("cpu_pair_ms=na flat_pair_ms=na yae_pair_ms=na"),
                |(cpu_pair, flat_pair, yae_pair)| format!("cpu_pair_ms={cpu_pair:.4} flat_pair_ms={flat_pair:.4} yae_pair_ms={yae_pair:.4}"),
            );
            curve.record(
                n,
                &format!(
                    "b_span={m} pairs={pair_count} bins={bins} gpu_method={gpu_method} cpu_ntt_ms={cpu_ntt:.4} cpu_interval_ms={cpu_interval} flat_ntt_ms={flat_ntt:.4} yae_ntt_ms={yae_ntt:.4} {comparison}"
                ),
                cpu,
                flat,
                yae,
            );
        }
        curve.finish();
    }
    Ok(())
}

fn polynomial_at(coefficients: &[u32], point: u32) -> u32 {
    coefficients.iter().rev().fold(0, |value, &coefficient| {
        (mod_mul(value, point) + coefficient) % MOD
    })
}

fn scale_polynomial(gpu: &Session<'_>) -> Result<(), String> {
    println!(
        "Polynomial workload: two signed coefficient vectors of unequal length, returning every coefficient modulo {MOD}. CPU takes fastest of exact NTT and schoolbook where feasible. CUDA flat/Yae use exact NTT; both include conversion from signed coefficients."
    );
    let mut curve = Curve::new("polynomial");
    for n in [1usize, 2, 3, 31, 32, 33, 127, 128, 129] {
        let a: Vec<u32> = (0..n)
            .map(|i| ((i * 17 + 5) % MOD as usize) as u32)
            .collect();
        let b: Vec<u32> = (0..(n / 2 + 1))
            .map(|i| ((i * 7 + 3) % MOD as usize) as u32)
            .collect();
        let expected = cpu_polynomial(&a, &b, a.len() + b.len() - 1);
        for pitch in [FLAT, ATLAS] {
            equal(
                "NTT grouped boundary",
                ntt_product_mode(gpu, &a, &b, pitch, expected.len(), true)?.0,
                expected.clone(),
            )?;
            equal(
                "NTT baseline boundary",
                ntt_product(gpu, &a, &b, pitch, expected.len())?.0,
                expected.clone(),
            )?;
        }
    }
    println!("Polynomial grouped NTT boundary parity: n=1/2/3/31/32/33/127/128/129 OK");
    let residues = |a: &[i32], b: &[i32]| {
        let convert = |a: &[i32]| {
            a.iter()
                .map(|&c| c.rem_euclid(MOD as i32) as u32)
                .collect::<Vec<_>>()
        };
        (convert(a), convert(b))
    };
    for n in [64, 1024, 16_384, 65_536, 262_144] {
        let m = n / 2 + 3;
        let a: Vec<_> = (0..n)
            .map(|i| ((i * 37 + i / 11) % 2047) as i32 - 1100)
            .collect();
        let b: Vec<_> = (0..m)
            .map(|i| ((i * 51 + i / 13) % 4093) as i32 - 2000)
            .collect();
        let len = n + m - 1;
        let cpu_run = || {
            let (a, b) = residues(&a, &b);
            cpu_convolution(&a, &b, len)
        };
        let expected = cpu_run();
        let (x, y) = residues(&a, &b);
        for point in [0, 1, 2, 37, MOD - 1] {
            equal(
                "polynomial evaluation identity",
                polynomial_at(&expected, point),
                mod_mul(polynomial_at(&x, point), polynomial_at(&y, point)),
            )?;
        }
        for i in [0, m / 2, n / 2, n - 1, len - 1] {
            let first = i.saturating_sub(m - 1);
            let last = i.min(n - 1);
            let coefficient =
                (first..=last).fold(0, |sum, j| (sum + mod_mul(x[j], y[i - j])) % MOD);
            equal("polynomial direct coefficient", coefficient, expected[i])?;
        }
        let cpu_ntt = median(&expected, || Ok(cpu_run()))?;
        let mut cpu = ("ntt-serial", cpu_ntt);
        let school = if n * m <= 4_000_000 {
            let time = median(&expected, || {
                let (x, y) = residues(&a, &b);
                Ok(cpu_polynomial(&x, &y, len))
            })?;
            if time < cpu.1 {
                cpu = ("schoolbook-serial", time);
            }
            format!("{time:.4}")
        } else {
            "na".to_owned()
        };
        let ntt = |pitch| {
            let (x, y) = residues(&a, &b);
            ntt_product(gpu, &x, &y, pitch, len).map(|(result, _)| result)
        };
        let flat = median(&expected, || ntt(FLAT))?;
        let yae = median(&expected, || ntt(ATLAS))?;
        let grouped = |pitch| {
            let (x, y) = residues(&a, &b);
            ntt_product_mode(gpu, &x, &y, pitch, len, true).map(|(result, _)| result)
        };
        let grouped_flat = median(&expected, || grouped(FLAT))?;
        let grouped_atlas = median(&expected, || grouped(ATLAS))?;
        println!(
            "polynomial grouped A/B n={n} full_flat={flat:.4}ms grouped_flat={grouped_flat:.4}ms full_atlas={yae:.4}ms grouped_atlas={grouped_atlas:.4}ms (end-to-end includes root generation, uploads and result)"
        );
        curve.record(
            n,
            &format!("b_len={m} out_len={len} cpu_ntt_ms={cpu_ntt:.4} cpu_schoolbook_ms={school}"),
            cpu,
            flat,
            yae,
        );
    }
    curve.finish();
    Ok(())
}

fn gpu_prime_list(gpu: &Session<'_>, high: u64, pitch: usize) -> Result<Vec<u64>, String> {
    let kernel = gpu.kernel(c"mark_composite")?;
    let first_odd = 1u64;
    let bits = high.div_ceil(2) as usize;
    let words = bits.div_ceil(32);
    let primes = base_primes(high);
    let input = gpu.upload(&primes)?;
    let output = gpu.allocate::<u32>(span(words, pitch))?;
    let (ps, mask, bb, nn, n_primes, pp) = (
        input.address(),
        output.address(),
        bits as u32,
        words as u32,
        primes.len() as u32,
        pitch as u32,
    );
    launch!(
        gpu,
        kernel,
        words.div_ceil(TILE),
        ps,
        mask,
        first_odd,
        bb,
        nn,
        n_primes,
        pp
    )?;
    let result = gpu.download(&output)?;
    Ok(prime_list(
        &unpack_gpu(&result, words, pitch),
        first_odd,
        true,
    ))
}

fn scale_primes(gpu: &Session<'_>) -> Result<(), String> {
    println!(
        "Sieve workload: integer upper limit, returning the complete sorted host list of primes through that inclusive limit. All medians include computing base primes and decoding the list. CPU uses segmented bitsets, serial and Rayon."
    );
    let mut curve = Curve::new("sieve");
    for (size, known) in [
        (10_000usize, 1_229),
        (100_000, 9_592),
        (1_000_000, 78_498),
        (10_000_000, 664_579),
        (50_000_000, 3_001_134),
    ] {
        let high = size as u64;
        let bits = size.div_ceil(2);
        let cpu_run = |parallel| {
            let primes = base_primes(high);
            let mask = if parallel {
                let mut mask = vec![u32::MAX; bits.div_ceil(32)];
                mask.par_chunks_mut(TILE)
                    .enumerate()
                    .for_each(|(segment, words)| sieve_segment(words, segment, 1, bits, &primes));
                trim_sieve(&mut mask, 1, bits);
                mask
            } else {
                cpu_sieve(1, bits, &primes)
            };
            prime_list(&mask, 1, true)
        };
        let expected = cpu_run(false);
        equal("known prime counting function", known, expected.len())?;
        equal(
            "small prime prefix vs trial division",
            expected
                .iter()
                .copied()
                .take_while(|&p| p <= 1024)
                .collect::<Vec<_>>(),
            (0..=1024).filter(|&n| trial_division(n)).collect(),
        )?;
        for &p in expected.iter().rev().step_by(expected.len().div_ceil(16)) {
            equal("sampled prime vs trial division", true, trial_division(p))?;
        }
        let serial = median(&expected, || Ok(cpu_run(false)))?;
        let parallel = median(&expected, || Ok(cpu_run(true)))?;
        let flat = median(&expected, || gpu_prime_list(gpu, high, FLAT))?;
        let yae = median(&expected, || gpu_prime_list(gpu, high, ATLAS))?;
        let cpu = if serial <= parallel {
            ("segmented-serial", serial)
        } else {
            ("segmented-rayon", parallel)
        };
        curve.record(
            size,
            &format!("primes={known} serial_ms={serial:.4} parallel_ms={parallel:.4}"),
            cpu,
            flat,
            yae,
        );
    }
    curve.finish();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_corrections_match_every_nonempty_set_in_five_cells() {
        let sets: Vec<Vec<u32>> = (1..32)
            .map(|mask| (0..5).filter(|&i| mask & (1 << i) != 0).collect())
            .collect();
        for a in &sets {
            for b in &sets {
                let bins = (a.last().unwrap() + b.last().unwrap()) as usize + 1;
                assert_eq!(interval_histogram(a, b).unwrap(), cpu_pairs(a, b, bins));
            }
        }
    }
}
