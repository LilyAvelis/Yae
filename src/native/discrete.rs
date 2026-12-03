use crate::cuda::native::{Session, with_gpu};
use std::mem::size_of;
use std::time::{Duration, Instant};

const TILE: usize = 256;
const FLAT: usize = TILE;
const ATLAS: usize = TILE + 8;
const MOD: u32 = 998_244_353;

macro_rules! launch {
    ($gpu:expr, $kernel:expr, $blocks:expr, $($arg:ident),+) => {{
        let mut arguments = [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+];
        // Every parameter is live through the call and matches native-discrete.cu.
        unsafe { $gpu.launch(&$kernel, [$blocks as u32, 1, 1], [TILE as u32, 1, 1], &mut arguments) }
    }};
}

#[path = "discrete_scale.rs"]
mod scale_bench;
pub(super) use scale_bench::polynomial_experiment;
pub use scale_bench::scale;
pub(super) use scale_bench::subset_experiment;

pub fn run() -> Result<(), String> {
    let end_to_end = Instant::now();
    println!(
        "P1 discrete | CPU Rust serial; one measurement per case; GPU CUDA event interval and synchronous caller time"
    );
    println!(
        "Per GPU case setup+submit+read covers allocation, layout padding, upload, execution and readback; excludes CPU oracle and shared NVRTC/context."
    );
    println!(
        "Layout control: same CUDA code and logical 256-element rows, physical pitch 256 or 264 words; transform roots are shared flat tables."
    );
    with_gpu(include_str!("../../native-discrete.cu"), |gpu| {
        let warm = gpu.upload(&[0u32])?;
        let count = gpu.allocate::<u32>(1)?;
        let kernel = gpu.kernel(c"count_words")?;
        let (input, output, words, pitch) = (warm.address(), count.address(), 1u32, FLAT as u32);
        launch!(gpu, kernel, 1, input, output, words, pitch)?;
        gpu.sync()?;
        equal("GPU warmup", gpu.download(&count)?, vec![0])?;
        boolean_masks(gpu)?;
        subset_sum(gpu)?;
        additive(gpu)?;
        polynomials(gpu)?;
        primes(gpu)
    })?;
    println!(
        "P1 discrete complete, incl. NVRTC/context/CPU oracles {:.3} ms",
        ms(end_to_end.elapsed())
    );
    Ok(())
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.
}

fn equal<T: PartialEq>(name: &str, left: T, right: T) -> Result<(), String> {
    if left == right {
        Ok(())
    } else {
        Err(format!("{name}: exact comparison failed"))
    }
}

fn span(len: usize, pitch: usize) -> usize {
    len.div_ceil(TILE) * pitch
}

fn position(i: usize, pitch: usize) -> usize {
    i / TILE * pitch + i % TILE
}

fn stage_for_gpu(values: &[u32], logical_len: usize, pitch: usize) -> Vec<u32> {
    let mut padded = vec![0; span(logical_len, pitch)];
    for (i, &value) in values.iter().enumerate() {
        padded[position(i, pitch)] = value;
    }
    padded
}

fn unpack_gpu(values: &[u32], len: usize, pitch: usize) -> Vec<u32> {
    (0..len).map(|i| values[position(i, pitch)]).collect()
}

fn pack_bits(bits: &[u8]) -> Vec<u32> {
    bits.chunks(32).map(pack_word).collect()
}

fn pack_word(bits: &[u8]) -> u32 {
    let (bytes, tail) = bits.as_chunks::<8>();
    let mut word = 0;
    for (i, chunk) in bytes.iter().enumerate() {
        // Input bytes are 0 or 1. Multiplication gathers their low bits into the high byte.
        let packed = (u64::from_le_bytes(*chunk).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32;
        word |= packed << (i * 8);
    }
    for (i, &bit) in tail.iter().enumerate() {
        word |= u32::from(bit) << (bytes.len() * 8 + i);
    }
    word
}

fn tail_mask(bits: usize) -> u32 {
    u32::MAX >> ((32 - bits % 32) % 32)
}

#[derive(Default)]
struct Measurement {
    device_ms: f64,
    wall_ms: f64,
}

fn measure(
    gpu: &Session<'_>,
    run: impl FnOnce() -> Result<(), String>,
) -> Result<Measurement, String> {
    let ((), device_ms, wall_ms) = gpu.timed(run)?;
    Ok(Measurement { device_ms, wall_ms })
}

fn report_gpu(case: &str, detail: &str, measurement: Measurement, total: Duration) {
    println!(
        "{case} {detail} | device interval {:.3} ms | submit+sync {:.3} ms | setup+submit+read {:.3} ms",
        measurement.device_ms,
        measurement.wall_ms,
        ms(total)
    );
}

fn boolean_masks(gpu: &Session<'_>) -> Result<(), String> {
    let bytes_kernel = gpu.kernel(c"mask_bytes")?;
    let words_kernel = gpu.kernel(c"mask_words")?;
    let count_kernel = gpu.kernel(c"count_words")?;
    let fused_kernel = gpu.kernel(c"count_and")?;
    let bits = 1_000_013usize;
    let width = 1_000usize;
    for (name, a, b) in [
        ("empty", vec![0; bits], vec![0; bits]),
        (
            "dense bands",
            (0..bits)
                .map(|i| u8::from(!(i / width).is_multiple_of(9)))
                .collect(),
            (0..bits)
                .map(|i| u8::from(i % width < width * 3 / 4))
                .collect(),
        ),
        (
            "sparse regions",
            (0..bits)
                .map(|i| u8::from(i % width < 17 && i / width % 29 < 3))
                .collect(),
            (0..bits)
                .map(|i| u8::from(i % width < 19 && i / width % 29 < 4))
                .collect(),
        ),
    ] {
        let started = Instant::now();
        let mut bytes = vec![0; 3 * bits];
        for i in 0..bits {
            bytes[i] = a[i] & b[i];
            bytes[bits + i] = a[i] | b[i];
            bytes[2 * bits + i] = a[i] ^ b[i];
        }
        let byte_cpu = started.elapsed();
        let started = Instant::now();
        let (words_a, words_b) = (pack_bits(&a), pack_bits(&b));
        let packing = started.elapsed();
        let started = Instant::now();
        let mut reference = [Vec::new(), Vec::new(), Vec::new()];
        for (&x, &y) in words_a.iter().zip(&words_b) {
            reference[0].push(x & y);
            reference[1].push(x | y);
            reference[2].push(x ^ y);
        }
        let counts = reference
            .each_ref()
            .map(|v| v.iter().map(|word| word.count_ones()).sum::<u32>());
        let packed_cpu = started.elapsed();
        for (i, plane) in bytes.chunks_exact(bits).enumerate() {
            equal("CPU bit mask", &reference[i], &pack_bits(plane))?;
        }
        println!(
            "masks {name} bits={bits} CPU byte {:.3} ms CPU input packing {:.3} ms CPU packed+count {:.3} ms counts={counts:?}",
            ms(byte_cpu),
            ms(packing),
            ms(packed_cpu)
        );

        let time = Instant::now();
        let gpu_a = gpu.upload(&a)?;
        let gpu_b = gpu.upload(&b)?;
        let output = gpu.allocate::<u8>(bits * 3)?;
        let (a_address, b_address, out_address, bit_arg) = (
            gpu_a.address(),
            gpu_b.address(),
            output.address(),
            bits as u32,
        );
        let submit = measure(gpu, || {
            launch!(
                gpu,
                bytes_kernel,
                bits.div_ceil(TILE),
                a_address,
                b_address,
                out_address,
                bit_arg
            )?;
            Ok(())
        })?;
        let actual = gpu.download(&output)?;
        report_gpu("masks", "CUDA byte AND/OR/XOR", submit, time.elapsed());
        equal("GPU byte masks", bytes, actual)?;

        for pitch in [FLAT, ATLAS] {
            let time = Instant::now();
            let words = words_a.len();
            let output_span = span(words, pitch);
            let a = gpu.upload(&stage_for_gpu(&words_a, words, pitch))?;
            let b = gpu.upload(&stage_for_gpu(&words_b, words, pitch))?;
            let output = gpu.allocate::<u32>(output_span * 3)?;
            let (aa, bb, out, nn, pp, ss) = (
                a.address(),
                b.address(),
                output.address(),
                words as u32,
                pitch as u32,
                output_span as u32,
            );
            let groups = words.div_ceil(TILE);
            let counts_gpu = gpu.allocate::<u32>(groups)?;
            let cc = counts_gpu.address();
            let ops = 3u32;
            let submit = measure(gpu, || {
                launch!(gpu, words_kernel, groups, aa, bb, out, nn, pp, ss, ops)?;
                Ok(())
            })?;
            let actual = gpu.download(&output)?;
            report_gpu(
                "masks",
                &format!("CUDA packed AND/OR/XOR pitch={pitch} physical_words={output_span}"),
                submit,
                time.elapsed(),
            );
            for (i, plane) in actual.chunks_exact(output_span).enumerate() {
                equal(
                    "GPU packed masks",
                    &reference[i],
                    &unpack_gpu(plane, words, pitch),
                )?;
                let input = out + (i * output_span * size_of::<u32>()) as u64;
                launch!(gpu, count_kernel, groups, input, cc, nn, pp)?;
                let tally = gpu.download(&counts_gpu)?.into_iter().sum::<u32>();
                equal("GPU mask popcount", counts[i], tally)?;
            }

            let separate = measure(gpu, || {
                let ops = 1u32;
                launch!(gpu, words_kernel, groups, aa, bb, out, nn, pp, ss, ops)?;
                launch!(gpu, count_kernel, groups, out, cc, nn, pp)?;
                Ok(())
            })?;
            equal(
                "separate AND+count",
                counts[0],
                gpu.download(&counts_gpu)?.into_iter().sum(),
            )?;
            let fused = measure(gpu, || {
                launch!(gpu, fused_kernel, groups, aa, bb, cc, nn, pp)?;
                Ok(())
            })?;
            equal(
                "fused AND+count",
                counts[0],
                gpu.download(&counts_gpu)?.into_iter().sum(),
            )?;
            println!(
                "masks pitch={pitch} AND+count | separate device {:.3} ms wall {:.3} ms | fused device {:.3} ms wall {:.3} ms",
                separate.device_ms, separate.wall_ms, fused.device_ms, fused.wall_ms,
            );
        }
    }
    Ok(())
}

fn cpu_subset(items: &[u32], bits: usize) -> Vec<u32> {
    let mut reached = vec![0; bits.div_ceil(32)];
    reached[0] = 1;
    let mut upper = 0;
    for &weight in items {
        let weight = weight as usize;
        if weight == 0 || weight >= bits {
            continue;
        }
        upper = (upper + weight).min(bits - 1);
        let offset = weight / 32;
        let rem = weight % 32;
        for i in (offset..=upper / 32).rev() {
            let src = i - offset;
            let mut shifted = reached[src] << rem;
            if src != 0 && rem != 0 {
                shifted |= reached[src - 1] >> (32 - rem);
            }
            reached[i] |= shifted;
        }
    }
    *reached.last_mut().unwrap() &= tail_mask(bits);
    reached
}

fn exhaustive_subset(items: &[u32], bits: usize) -> Vec<u32> {
    let mut reached = vec![0u8; bits];
    for mask in 0..1usize << items.len() {
        let sum = items
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, &weight)| weight as usize)
            .sum::<usize>();
        if sum < bits {
            reached[sum] = 1;
        }
    }
    pack_bits(&reached)
}

fn subset_sum(gpu: &Session<'_>) -> Result<(), String> {
    let kernel = gpu.kernel(c"shift_or")?;
    let boundary = vec![0, 2, 2, 31, 32, 33, 63, 64, 65, 10_000];
    let coins = [1, 2, 5, 10, 20, 50, 200, 500];
    let jobs = (0..16)
        .map(|i| {
            (0..384)
                .map(|j| coins[(i + j * 13 + j / 9) % coins.len()] * (1 << (i % 3)))
                .collect()
        })
        .collect::<Vec<Vec<u32>>>();
    for (bits, cases) in [
        (1usize, vec![vec![0, 1]]),
        (197, vec![Vec::new()]),
        (197, vec![boundary]),
        (65_543, jobs.clone()),
        (262_151, jobs),
    ] {
        let words = bits.div_ceil(32);
        let start = Instant::now();
        let expected: Vec<_> = cases.iter().map(|items| cpu_subset(items, bits)).collect();
        let cpu = start.elapsed();
        for (items, result) in cases.iter().zip(&expected) {
            if items.len() <= 20 {
                equal(
                    "Subset Sum vs exhaustive",
                    result,
                    &exhaustive_subset(items, bits),
                )?;
            }
        }
        let rounds = cases[0].len();
        let mut weights: Vec<_> = cases.iter().flatten().copied().collect();
        if weights.is_empty() {
            // The zero-round case still creates a valid device buffer.
            weights.push(0);
        }
        println!(
            "Subset Sum T={} jobs={} rounds={rounds} CPU bitset {:.3} ms",
            bits - 1,
            cases.len(),
            ms(cpu)
        );
        for pitch in [FLAT, ATLAS] {
            let time = Instant::now();
            let job_span = span(words, pitch);
            let mut start = vec![0u32; job_span * cases.len()];
            start.chunks_exact_mut(job_span).for_each(|job| job[0] = 1);
            let mut source = gpu.upload(&start)?;
            let mut next = gpu.allocate::<u32>(start.len())?;
            let weight_buffer = gpu.upload(&weights)?;
            let ww = weight_buffer.address();
            let (n, pp, ss, rr, bb, jj) = (
                words as u32,
                pitch as u32,
                job_span as u32,
                rounds as u32,
                bits as u32,
                cases.len() as u32,
            );
            let submit = measure(gpu, || {
                for round in 0..rr {
                    let (src, dst) = (source.address(), next.address());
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
                    std::mem::swap(&mut source, &mut next);
                }
                Ok(())
            })?;
            let actual = gpu.download(&source)?;
            report_gpu(
                "Subset Sum",
                &format!(
                    "pitch={pitch} bytes_per_state={}",
                    size_of::<u32>() * start.len()
                ),
                submit,
                time.elapsed(),
            );
            for (gpu_result, cpu_result) in actual.chunks_exact(job_span).zip(&expected) {
                equal(
                    "GPU Subset Sum",
                    &unpack_gpu(gpu_result, words, pitch),
                    cpu_result,
                )?;
            }
        }
    }
    Ok(())
}

fn mod_mul(a: u32, b: u32) -> u32 {
    (u64::from(a) * u64::from(b) % u64::from(MOD)) as u32
}

fn mod_pow(mut a: u32, mut exponent: u32) -> u32 {
    let mut product = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            product = mod_mul(product, a);
        }
        a = mod_mul(a, a);
        exponent >>= 1;
    }
    product
}

fn powers(root: u32, n: usize) -> Vec<u32> {
    let mut values = Vec::with_capacity(n / 2);
    let mut value = 1;
    for _ in 0..n / 2 {
        values.push(value);
        value = mod_mul(value, root);
    }
    values
}

fn cpu_ntt(values: &mut [u32], roots: &[u32]) {
    let n = values.len();
    let log_n = n.ilog2();
    for i in 0..n {
        let reversed = i.reverse_bits() >> (usize::BITS - log_n);
        if i < reversed {
            values.swap(i, reversed);
        }
    }
    for stage in 0..log_n {
        let half = 1 << stage;
        let stride = n / (2 * half);
        for pair in values.chunks_exact_mut(2 * half) {
            let (a, b) = pair.split_at_mut(half);
            for (offset, (x, y)) in a.iter_mut().zip(b).enumerate() {
                let left = *x;
                let right = mod_mul(*y, roots[offset * stride]);
                let sum = left + right;
                *x = if sum >= MOD { sum - MOD } else { sum };
                *y = if left >= right {
                    left - right
                } else {
                    left + MOD - right
                };
            }
        }
    }
}

fn cpu_convolution(a: &[u32], b: &[u32], keep: usize) -> Vec<u32> {
    let len = a.len() + b.len() - 1;
    let n = len.next_power_of_two().max(2);
    let root = mod_pow(3, (MOD - 1) / n as u32);
    let forward = powers(root, n);
    let mut x = a.to_vec();
    let mut y = b.to_vec();
    x.resize(n, 0);
    y.resize(n, 0);
    cpu_ntt(&mut x, &forward);
    cpu_ntt(&mut y, &forward);
    for (x, y) in x.iter_mut().zip(y) {
        *x = mod_mul(*x, y);
    }
    cpu_ntt(&mut x, &powers(mod_pow(root, MOD - 2), n));
    let scale = mod_pow(n as u32, MOD - 2);
    x.truncate(keep.min(len));
    x.iter_mut().for_each(|v| *v = mod_mul(*v, scale));
    x
}

fn ntt_product(
    gpu: &Session<'_>,
    a: &[u32],
    b: &[u32],
    pitch: usize,
    keep: usize,
) -> Result<(Vec<u32>, Measurement), String> {
    ntt_product_mode(gpu, a, b, pitch, keep, false)
}

fn ntt_product_mode(
    gpu: &Session<'_>,
    a: &[u32],
    b: &[u32],
    pitch: usize,
    keep: usize,
    grouped: bool,
) -> Result<(Vec<u32>, Measurement), String> {
    let reorder = gpu.kernel(c"ntt_reorder")?;
    let stage = gpu.kernel(c"ntt_stage")?;
    let reorder_pair = gpu.kernel(c"ntt_reorder_pair")?;
    let stage_pair = gpu.kernel(c"ntt_stage_pair")?;
    let pointwise = gpu.kernel(c"ntt_pointwise")?;
    let scale_kernel = gpu.kernel(c"ntt_scale")?;
    let len = a.len() + b.len() - 1;
    let logical = len.next_power_of_two().max(2);
    let (n, pp) = (logical as u32, pitch as u32);
    if !(MOD - 1).is_multiple_of(n) {
        return Err(format!("unsupported NTT length {n}"));
    }
    let (full, half_grid) = (logical.div_ceil(TILE), (logical / 2).div_ceil(TILE));
    let log_n = n.ilog2();
    let root = mod_pow(3, (MOD - 1) / n);
    let (forward, inverse) = (
        gpu.upload(&powers(root, logical))?,
        gpu.upload(&powers(mod_pow(root, MOD - 2), logical))?,
    );
    let (forward, inverse) = (forward.address(), inverse.address());
    let source_a = gpu.upload(&stage_for_gpu(a, logical, pitch))?;
    let source_b = gpu.upload(&stage_for_gpu(b, logical, pitch))?;
    let transform_a = gpu.allocate::<u32>(span(logical, pitch))?;
    let transform_b = gpu.allocate::<u32>(span(logical, pitch))?;
    let pointwise_buffer = gpu.allocate::<u32>(span(logical, pitch))?;
    let (src_a, src_b, aaa, bbb, tmp) = (
        source_a.address(),
        source_b.address(),
        transform_a.address(),
        transform_b.address(),
        pointwise_buffer.address(),
    );
    let submit = measure(gpu, || {
        if grouped {
            let mut args = [
                std::ptr::from_ref(&src_a).cast_mut().cast(),
                std::ptr::from_ref(&src_b).cast_mut().cast(),
                std::ptr::from_ref(&aaa).cast_mut().cast(),
                std::ptr::from_ref(&bbb).cast_mut().cast(),
                std::ptr::from_ref(&n).cast_mut().cast(),
                std::ptr::from_ref(&log_n).cast_mut().cast(),
                std::ptr::from_ref(&pp).cast_mut().cast(),
            ];
            unsafe {
                gpu.launch(
                    &reorder_pair,
                    [full as u32, 2, 1],
                    [TILE as u32, 1, 1],
                    &mut args,
                )?;
            }
        } else {
            launch!(gpu, reorder, full, src_a, aaa, n, log_n, pp)?;
            launch!(gpu, reorder, full, src_b, bbb, n, log_n, pp)?;
        }
        for s in 0..log_n {
            let half = 1u32 << s;
            if grouped {
                let mut args = [
                    std::ptr::from_ref(&aaa).cast_mut().cast(),
                    std::ptr::from_ref(&bbb).cast_mut().cast(),
                    std::ptr::from_ref(&forward).cast_mut().cast(),
                    std::ptr::from_ref(&n).cast_mut().cast(),
                    std::ptr::from_ref(&half).cast_mut().cast(),
                    std::ptr::from_ref(&pp).cast_mut().cast(),
                ];
                unsafe {
                    gpu.launch(
                        &stage_pair,
                        [half_grid as u32, 2, 1],
                        [TILE as u32, 1, 1],
                        &mut args,
                    )?;
                }
            } else {
                launch!(gpu, stage, half_grid, aaa, forward, n, half, pp)?;
                launch!(gpu, stage, half_grid, bbb, forward, n, half, pp)?;
            }
        }
        launch!(gpu, pointwise, full, aaa, bbb, tmp, n, pp)?;
        launch!(gpu, reorder, full, tmp, aaa, n, log_n, pp)?;
        for s in 0..log_n {
            let half = 1u32 << s;
            launch!(gpu, stage, half_grid, aaa, inverse, n, half, pp)?;
        }
        let scale = mod_pow(n, MOD - 2);
        launch!(gpu, scale_kernel, full, aaa, n, scale, pp)?;
        Ok(())
    })?;
    let result = unpack_gpu(&gpu.download(&transform_a)?, keep.min(len), pitch);
    Ok((result, submit))
}

fn additive(gpu: &Session<'_>) -> Result<(), String> {
    let kernel = gpu.kernel(c"pair_histogram")?;
    for (name, set_a, set_b) in [
        (
            "intervals",
            (0..1024).collect::<Vec<u32>>(),
            (0..1024).collect::<Vec<u32>>(),
        ),
        (
            "progressions",
            (0..341).map(|i| 2 + 3 * i).collect(),
            (0..205).map(|i| 1 + 5 * i).collect(),
        ),
        (
            "gapped",
            (0..4096).filter(|i| i % 127 < 3 && i % 7 != 0).collect(),
            (0..4096).filter(|i| i % 53 == 2 && i % 11 != 0).collect(),
        ),
    ] {
        let a_len = *set_a.last().unwrap() as usize + 1;
        let b_len = *set_b.last().unwrap() as usize + 1;
        let bins = a_len + b_len - 1;
        let time = Instant::now();
        let mut expected = vec![0u32; bins];
        for &a in &set_a {
            for &b in &set_b {
                expected[(a + b) as usize] += 1;
            }
        }
        let cpu = time.elapsed();
        let pairs = set_a.len() * set_b.len();
        equal(
            "sum of additive coefficients",
            pairs,
            expected.iter().map(|&v| v as usize).sum(),
        )?;
        if name == "intervals" {
            equal(
                "interval triangle",
                &expected,
                &(0..bins)
                    .map(|i| ((i + 1).min(bins - i)) as u32)
                    .collect::<Vec<_>>(),
            )?;
        }
        let support = expected.iter().filter(|&&v| v != 0).count();
        let energy = expected.iter().map(|&c| u64::from(c).pow(2)).sum::<u64>();
        println!(
            "additive {name} pairs={pairs} bins={bins} sumset={support} energy={energy} CPU histogram {:.3} ms",
            ms(cpu)
        );

        let time = Instant::now();
        let input_a = gpu.upload(&set_a)?;
        let input_b = gpu.upload(&set_b)?;
        let result = gpu.upload(&vec![0u32; bins])?;
        let (a, b, out, a_count, b_count) = (
            input_a.address(),
            input_b.address(),
            result.address(),
            set_a.len() as u32,
            set_b.len() as u32,
        );
        let pitch = FLAT as u32;
        let submit = measure(gpu, || {
            launch!(
                gpu,
                kernel,
                pairs.div_ceil(TILE),
                a,
                b,
                out,
                a_count,
                b_count,
                pitch
            )?;
            Ok(())
        })?;
        let actual = gpu.download(&result)?;
        report_gpu("additive", "CUDA pair histogram", submit, time.elapsed());
        equal("GPU pair histogram", &expected, &actual)?;

        let time = Instant::now();
        let mut a = vec![0u32; a_len];
        let mut b = vec![0u32; b_len];
        for i in set_a {
            a[i as usize] = 1;
        }
        for i in set_b {
            b[i as usize] = 1;
        }
        println!(
            "additive {name} CPU indicator construction {:.3} ms",
            ms(time.elapsed())
        );
        let time = Instant::now();
        let cpu_ntt = cpu_convolution(&a, &b, bins);
        println!("additive {name} CPU exact NTT {:.3} ms", ms(time.elapsed()));
        equal("CPU additive NTT", &expected, &cpu_ntt)?;
        for pitch in [FLAT, ATLAS] {
            let time = Instant::now();
            let (actual, submit) = ntt_product(gpu, &a, &b, pitch, bins)?;
            report_gpu(
                "additive",
                &format!(
                    "CUDA exact NTT pitch={pitch} padded={}",
                    bins.next_power_of_two()
                ),
                submit,
                time.elapsed(),
            );
            equal("GPU additive NTT", &expected, &actual)?;
        }
    }
    Ok(())
}

fn cpu_polynomial(a: &[u32], b: &[u32], keep: usize) -> Vec<u32> {
    let mut coefficients = vec![0; keep.min(a.len() + b.len() - 1)];
    for (i, &a) in a.iter().enumerate().take(coefficients.len()) {
        for (c, &b) in coefficients[i..].iter_mut().zip(b) {
            let sum = *c + mod_mul(a, b);
            *c = if sum >= MOD { sum - MOD } else { sum };
        }
    }
    coefficients
}

fn product_tree<F>(mut level: Vec<Vec<u32>>, multiply: &mut F) -> Result<Vec<u32>, String>
where
    F: FnMut(&[u32], &[u32]) -> Result<Vec<u32>, String>,
{
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut factors = level.into_iter();
        while let Some(a) = factors.next() {
            next.push(match factors.next() {
                Some(b) => multiply(&a, &b)?,
                None => a,
            });
        }
        level = next;
    }
    Ok(level.pop().unwrap_or_else(|| vec![1]))
}

fn polynomials(gpu: &Session<'_>) -> Result<(), String> {
    let kernel = gpu.kernel(c"school_product")?;
    let coefficients = |n: i32, factor: i32| {
        (0..n)
            .map(|i| ((i * factor + i / 13) % 257 - 128i32).rem_euclid(MOD as i32) as u32)
            .collect::<Vec<_>>()
    };
    let a = coefficients(1543, 11);
    let b = coefficients(1031, 17);
    let len = a.len() + b.len() - 1;
    let time = Instant::now();
    let expected = cpu_polynomial(&a, &b, len);
    println!(
        "polynomial exact mod {MOD} {}×{} CPU schoolbook {:.3} ms",
        a.len(),
        b.len(),
        ms(time.elapsed())
    );
    let time = Instant::now();
    let cpu_ntt = cpu_convolution(&a, &b, len);
    println!("polynomial CPU exact NTT {:.3} ms", ms(time.elapsed()));
    equal("CPU polynomial NTT", &expected, &cpu_ntt)?;

    let time = Instant::now();
    let input_a = gpu.upload(&a)?;
    let input_b = gpu.upload(&b)?;
    let result = gpu.allocate::<u32>(len)?;
    let (a_arg, b_arg, output, a_len, b_len) = (
        input_a.address(),
        input_b.address(),
        result.address(),
        a.len() as u32,
        b.len() as u32,
    );
    let submit = measure(gpu, || {
        launch!(
            gpu,
            kernel,
            len.div_ceil(TILE),
            a_arg,
            b_arg,
            output,
            a_len,
            b_len
        )?;
        Ok(())
    })?;
    let actual = gpu.download(&result)?;
    report_gpu("polynomial", "CUDA schoolbook", submit, time.elapsed());
    equal("GPU schoolbook product", &expected, &actual)?;

    for pitch in [FLAT, ATLAS] {
        let time = Instant::now();
        let (actual, submit) = ntt_product(gpu, &a, &b, pitch, len)?;
        report_gpu(
            "polynomial",
            &format!(
                "CUDA exact NTT pitch={pitch} padded={}",
                len.next_power_of_two()
            ),
            submit,
            time.elapsed(),
        );
        equal("GPU polynomial NTT", &expected, &actual)?;
        equal(
            "GPU zero polynomial",
            vec![0, 0],
            ntt_product(gpu, &[0], &[1, 2], pitch, 2)?.0,
        )?;
        equal(
            "GPU identity polynomial",
            vec![1],
            ntt_product(gpu, &[1], &[1], pitch, 1)?.0,
        )?;
    }

    let factors = vec![vec![1, 1]; 33];
    let keep = 23;
    let time = Instant::now();
    let expected = product_tree(factors.clone(), &mut |a, b| Ok(cpu_polynomial(a, b, keep)))?;
    let cpu = time.elapsed();
    let mut binomial = vec![1u32];
    for k in 1..keep as u32 {
        binomial.push(mod_mul(
            mod_mul(*binomial.last().unwrap(), 34 - k),
            mod_pow(k, MOD - 2),
        ));
    }
    equal("binomial coefficients", &expected, &binomial)?;
    println!(
        "polynomial tree (1+x)^33 keep={keep} CPU schoolbook {:.3} ms",
        ms(cpu)
    );
    for pitch in [FLAT, ATLAS] {
        let time = Instant::now();
        let mut submit = Measurement::default();
        let actual = product_tree(factors.clone(), &mut |a, b| {
            let (value, elapsed) = ntt_product(gpu, a, b, pitch, keep)?;
            submit.device_ms += elapsed.device_ms;
            submit.wall_ms += elapsed.wall_ms;
            Ok(value)
        })?;
        report_gpu(
            "polynomial tree",
            &format!("CUDA exact NTT pitch={pitch} host round-trip between products"),
            submit,
            time.elapsed(),
        );
        equal("GPU product tree", &expected, &actual)?;
    }
    Ok(())
}

fn base_primes(high: u64) -> Vec<u32> {
    let root = high.isqrt() as usize;
    let mut composite = vec![false; root + 1];
    let mut primes = Vec::new();
    for p in (3..=root).step_by(2) {
        if !composite[p] {
            primes.push(p as u32);
            if p <= root / p {
                for multiple in (p * p..=root).step_by(2 * p) {
                    composite[multiple] = true;
                }
            }
        }
    }
    primes
}

fn cpu_sieve(first_odd: u64, bits: usize, primes: &[u32]) -> Vec<u32> {
    let mut output = vec![u32::MAX; bits.div_ceil(32)];
    for (segment, words) in output.chunks_mut(TILE).enumerate() {
        sieve_segment(words, segment, first_odd, bits, primes);
    }
    trim_sieve(&mut output, first_odd, bits);
    output
}

fn sieve_segment(words: &mut [u32], segment: usize, first_odd: u64, bits: usize, primes: &[u32]) {
    let first_bit = segment * TILE * 32;
    let size = (bits - first_bit).min(TILE * 32);
    let low = first_odd + 2 * first_bit as u64;
    let high = low + 2 * (size as u64 - 1);
    for &prime in primes {
        let p = u64::from(prime);
        if p * p > high {
            break;
        }
        let mut start = (low.div_ceil(p) * p).max(p * p);
        if start % 2 == 0 {
            start += p;
        }
        for n in (start..=high).step_by(2 * prime as usize) {
            let bit = ((n - low) / 2) as usize;
            words[bit / 32] &= !(1 << (bit % 32));
        }
    }
}

fn trim_sieve(output: &mut [u32], first_odd: u64, bits: usize) {
    if first_odd == 1 {
        output[0] &= !1;
    }
    *output.last_mut().unwrap() &= tail_mask(bits);
}

fn trial_division(n: u64) -> bool {
    n >= 2 && (2..=n.isqrt()).all(|factor| !n.is_multiple_of(factor))
}

fn prime_list(mask: &[u32], first_odd: u64, includes_two: bool) -> Vec<u64> {
    let mut list = Vec::new();
    if includes_two {
        list.push(2);
    }
    for (index, mut word) in mask.iter().copied().enumerate() {
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            list.push(first_odd + 2 * (index * 32 + bit) as u64);
            word &= word - 1;
        }
    }
    list
}

fn primes(gpu: &Session<'_>) -> Result<(), String> {
    let kernel = gpu.kernel(c"mark_composite")?;
    let count = gpu.kernel(c"count_words")?;
    let boundary = 9973u64.pow(2);
    for (name, low, high, known) in [
        ("zero-and-two", 0u64, 2u64, Some(1)),
        ("small", 0, 1_237, None),
        ("square-boundary", boundary, boundary + 6_474, None),
        ("segment-boundary", boundary - 16_384, boundary + 37, None),
        ("million", 0, 1_000_000, Some(78_498)),
        ("large-offset", 1_000_000_003, 1_000_006_281, None),
    ] {
        let first_odd = low | 1;
        let includes_two = low <= 2 && high >= 2;
        let bits = ((high - first_odd) / 2 + 1) as usize;
        let words = bits.div_ceil(32);
        let groups = words.div_ceil(TILE);
        let start = Instant::now();
        let primes = base_primes(high);
        let base = start.elapsed();
        let start = Instant::now();
        let expected = cpu_sieve(first_odd, bits, &primes);
        let cpu = start.elapsed();
        let start = Instant::now();
        let expected_list = prime_list(&expected, first_odd, includes_two);
        let cpu_list = start.elapsed();
        if let Some(exact) = known {
            equal("known prime count", expected_list.len(), exact)?;
        }
        if high - low < 20_000 {
            equal(
                "sieve vs trial division",
                &expected_list,
                &(low..=high)
                    .filter(|&n| trial_division(n))
                    .collect::<Vec<_>>(),
            )?;
        }
        println!(
            "sieve {name} [{low},{high}] primes={} CPU base {:.3} ms marking {:.3} ms decode list {:.3} ms",
            expected_list.len(),
            ms(base),
            ms(cpu),
            ms(cpu_list)
        );
        let primes_arg = primes.len() as u32;
        for pitch in [FLAT, ATLAS] {
            let time = Instant::now();
            let input = gpu.upload(if primes.is_empty() { &[0] } else { &primes })?;
            let output = gpu.allocate::<u32>(span(words, pitch))?;
            let counts = gpu.allocate::<u32>(groups)?;
            let (ps, mask, cs, bb, nn, pp) = (
                input.address(),
                output.address(),
                counts.address(),
                bits as u32,
                words as u32,
                pitch as u32,
            );
            let submit = measure(gpu, || {
                launch!(
                    gpu, kernel, groups, ps, mask, first_odd, bb, nn, primes_arg, pp
                )?;
                launch!(gpu, count, groups, mask, cs, nn, pp)?;
                Ok(())
            })?;
            let total = gpu.download(&counts)?.into_iter().sum::<u32>() as usize
                + usize::from(includes_two);
            report_gpu(
                "sieve",
                &format!(
                    "CUDA mark+count pitch={pitch} physical_words={}",
                    span(words, pitch)
                ),
                submit,
                time.elapsed(),
            );
            equal("GPU sieve prime count", expected_list.len(), total)?;
            let time = Instant::now();
            let actual = unpack_gpu(&gpu.download(&output)?, words, pitch);
            let actual_list = prime_list(&actual, first_odd, includes_two);
            println!(
                "sieve pitch={pitch} additional mask read+list decode {:.3} ms",
                ms(time.elapsed())
            );
            equal("GPU sieve mask", &expected, &actual)?;
            equal("GPU sieve prime list", &expected_list, &actual_list)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_word_matches_scalar_bits_at_every_tail_length() {
        for pattern in 0..=255u32 {
            let bits: Vec<_> = (0..32).map(|i| ((pattern >> (i % 8)) & 1) as u8).collect();
            for len in 0..=bits.len() {
                let expected = bits[..len]
                    .iter()
                    .enumerate()
                    .fold(0, |word, (i, &bit)| word | (u32::from(bit) << i));
                assert_eq!(pack_word(&bits[..len]), expected);
            }
        }
    }

    #[test]
    fn subset_words_match_exhaustive_with_repeated_boundary_weights() {
        let items = [0, 2, 2, 31, 32, 33, 63, 64, 65, 10_000];
        for bits in [1, 32, 33, 65, 197] {
            assert_eq!(cpu_subset(&items, bits), exhaustive_subset(&items, bits));
        }
    }

    #[test]
    fn exact_convolution_matches_signed_and_truncated_schoolbook() {
        let a = [MOD - 3, 19, MOD - 1, 43, 1, 3, 27];
        let b = [0, MOD - 89, 1, 1, 0];
        for keep in [1, 2, 5, 11] {
            assert_eq!(cpu_convolution(&a, &b, keep), cpu_polynomial(&a, &b, keep));
        }
    }

    #[test]
    fn segmented_sieve_matches_trial_division_across_square_boundary() {
        let high = 9973u64.pow(2) + 36;
        let first_odd = high - 16_420;
        let bits = ((high - first_odd) / 2 + 1) as usize;
        let mask = cpu_sieve(first_odd, bits, &base_primes(high));
        let expected: Vec<_> = (first_odd..=high).filter(|&n| trial_division(n)).collect();
        assert_eq!(prime_list(&mask, first_odd, false), expected);
    }

    #[test]
    fn atlas_preserves_logical_tail_across_padded_rows() {
        let values: Vec<_> = (0..789).collect();
        for pitch in [FLAT, ATLAS] {
            let encoded = stage_for_gpu(&values, values.len(), pitch);
            assert_eq!(encoded.len(), 4 * pitch);
            assert_eq!(unpack_gpu(&encoded, values.len(), pitch), values);
            assert!(encoded[3 * pitch + 21..].iter().all(|&v| v == 0));
        }
    }
}
