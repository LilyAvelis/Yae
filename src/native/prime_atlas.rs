use crate::cuda::native::{Session, Word, with_gpu};
use rayon::prelude::*;
use std::time::Instant;

const LIMIT: u32 = i32::MAX as u32;
const ROOT: u32 = 46_340;
const FACTOR_SLOTS: usize = 9;
const BLOCK: u32 = 256;
const REPEATS: usize = 3;

const BOUNDARY: [u32; 16] = [
    1,
    2,
    3,
    4,
    9,
    49,
    341,
    561,
    5_544,
    65_537,
    223_092_870,
    1 << 30,
    1_373_653,
    46_337 * 46_337,
    LIMIT - 1,
    LIMIT,
];

macro_rules! launch {
    ($gpu:expr, $kernel:expr, $grid:expr, $($arg:ident),+) => {{
        let mut args = [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+];
        // Buffers belong to this session; scalar parameter order and widths match the CUDA kernel.
        unsafe { $gpu.launch($kernel, [$grid, 1, 1], [BLOCK, 1, 1], &mut args) }
    }};
}

pub(super) fn run() -> Result<(), String> {
    let start = Instant::now();
    let table = prime_table();
    let table_build_ms = start.elapsed().as_secs_f64() * 1000.;
    if table.len() != 4792 || ROOT * ROOT > LIMIT || (ROOT + 1) * (ROOT + 1) <= LIMIT {
        return Err("Prime Atlas table size or integer-root domain is incorrect".into());
    }
    let encoded: Vec<_> = table.iter().flat_map(|p| p.to_le_bytes()).collect();
    let reciprocals = reciprocal_words(&table);
    let hard: Vec<_> = table
        .iter()
        .copied()
        .map(u32::from)
        .filter(|&p| p > 40_000)
        .collect();
    let boundary = cpu_factors(&BOUNDARY, &table, false, false);
    verify_factors(&BOUNDARY, &boundary)?;
    for (wanted, actual) in BOUNDARY
        .iter()
        .copied()
        .map(trial_integer)
        .zip(BOUNDARY.map(miller_rabin))
    {
        if wanted != actual {
            return Err("Miller–Rabin failed independent boundary trial division".into());
        }
    }
    let example = factor_cpu(5_544, &table, false);
    println!(
        "Prime Atlas positive int32: one input per row, 4792 ascending u16 candidates, 9584 bytes. Factor output is nine packed (u32 prime,u32 exponent) slots per row, zero padding."
    );
    println!(
        "Prime Atlas table build_ms={table_build_ms:.4} | warmups=1 repeats={REPEATS} Rayon_threads={} | factor_5544={}",
        rayon::current_num_threads(),
        describe(&example)
    );
    println!(
        "CPU and warm host-to-host GPU return identical output. GPU host-to-host includes input allocation, upload, dispatch, download, and output allocation. The prime table is generated and uploaded once per run. Resident events time a CUDA launch from ready buffers. NVRTC/context, fixture construction and validation are outside the timings. This suite has no disk cache or whole-domain lookup map."
    );
    println!(
        "CPU factor baselines: serial/Rayon trial division, and trial division with deterministic Miller–Rabin and a bounded Fermat near-square shortcut."
    );
    with_gpu(include_str!("../../prime-atlas.cu"), |gpu| {
        let upload = Instant::now();
        let device_table = gpu.upload(&encoded)?;
        println!(
            "Prime Atlas one-time table_upload_ms={:.4}",
            upload.elapsed().as_secs_f64() * 1000.
        );
        let candidate_address = device_table.address();
        let upload = Instant::now();
        let device_reciprocals = gpu.upload(&reciprocals)?;
        println!(
            "Prime Atlas reciprocal_table_bytes={} one-time reciprocal_upload_ms={:.4}",
            std::mem::size_of_val(reciprocals.as_slice()),
            upload.elapsed().as_secs_f64() * 1000.
        );
        let reciprocal_address = device_reciprocals.address();
        let prime_count = table.len() as u32;
        benchmark(
            gpu,
            "boundary",
            &BOUNDARY,
            &table,
            candidate_address,
            reciprocal_address,
            prime_count,
        )?;
        for count in [1, 256, 4_096, 65_536] {
            let mixed = sample(count, &hard, false);
            benchmark(
                gpu,
                "mixed",
                &mixed,
                &table,
                candidate_address,
                reciprocal_address,
                prime_count,
            )?;
        }
        for count in [256, 4_096, 65_536] {
            let difficult = sample(count, &hard, true);
            benchmark(
                gpu,
                "semiprimes",
                &difficult,
                &table,
                candidate_address,
                reciprocal_address,
                prime_count,
            )?;
        }
        let primes: Vec<_> = (1..=LIMIT)
            .rev()
            .step_by(2)
            .filter(|&n| miller_rabin(n))
            .take(65_536)
            .collect();
        benchmark(
            gpu,
            "prime-only",
            &primes,
            &table,
            candidate_address,
            reciprocal_address,
            prime_count,
        )?;
        Ok(())
    })?;
    println!("Prime Atlas all row results verified.");
    Ok(())
}

pub(super) fn reciprocal_words(table: &[u16]) -> Vec<u32> {
    table
        .iter()
        .flat_map(|&p| [u32::from(p), ((1u64 << 32) / u64::from(p)) as u32])
        .collect()
}

pub(super) fn prime_table() -> Vec<u16> {
    let root = ROOT as usize;
    let mut composite = vec![false; root + 1];
    let mut primes = Vec::new();
    for p in 2..=root {
        if !composite[p] {
            primes.push(p as u16);
            if p <= root / p {
                for value in (p * p..=root).step_by(p) {
                    composite[value] = true;
                }
            }
        }
    }
    primes
}

fn trial_integer(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    if n.is_multiple_of(2) {
        return n == 2;
    }
    (3..=n.isqrt()).step_by(2).all(|p| !n.is_multiple_of(p))
}

fn mod_mul(a: u32, b: u32, n: u32) -> u32 {
    (u64::from(a) * u64::from(b) % u64::from(n)) as u32
}

fn mod_pow(mut a: u32, mut power: u32, n: u32) -> u32 {
    let mut value = 1;
    while power != 0 {
        if power & 1 != 0 {
            value = mod_mul(value, a, n);
        }
        a = mod_mul(a, a, n);
        power >>= 1;
    }
    value
}

fn miller_rabin(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let stages = (n - 1).trailing_zeros();
    let odd = (n - 1) >> stages;
    // Jaeschke proved this set sufficient for n < 4,759,123,141.
    'witness: for a in [2, 7, 61] {
        if a % n == 0 {
            continue;
        }
        let mut value = mod_pow(a % n, odd, n);
        if value == 1 || value == n - 1 {
            continue;
        }
        for _ in 1..stages {
            value = mod_mul(value, value, n);
            if value == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

fn packed_factor(p: u32, exponent: u32) -> u64 {
    (u64::from(p) << 32) | u64::from(exponent)
}

fn near_square_factors(n: u32) -> Option<(u32, u32)> {
    if n < 1_000_000 || n.is_multiple_of(2) {
        return None;
    }
    let n = u64::from(n);
    let root = n.isqrt();
    let start = root + u64::from(root * root < n);
    for a in start..start + 128 {
        let difference = a * a - n;
        let b = difference.isqrt();
        if b * b == difference {
            let (left, right) = ((a - b) as u32, (a + b) as u32);
            return (miller_rabin(left) && miller_rabin(right)).then_some((left, right));
        }
    }
    None
}

fn factor_cpu(n: u32, table: &[u16], shortcuts: bool) -> [u64; FACTOR_SLOTS] {
    let mut factors = [0; FACTOR_SLOTS];
    let mut residual = n;
    let mut used = 0;
    if shortcuts {
        if n > 100_000 && miller_rabin(n) {
            factors[0] = packed_factor(n, 1);
            return factors;
        }
        if let Some((left, right)) = near_square_factors(n) {
            if left == right {
                factors[0] = packed_factor(left, 2);
            } else {
                factors[0] = packed_factor(left, 1);
                factors[1] = packed_factor(right, 1);
            }
            return factors;
        }
    }
    for &p in table {
        let p = u32::from(p);
        if p * p > residual {
            break;
        }
        if !residual.is_multiple_of(p) {
            continue;
        }
        let mut exponent = 0;
        while residual.is_multiple_of(p) {
            residual /= p;
            exponent += 1;
        }
        factors[used] = packed_factor(p, exponent);
        used += 1;
        if shortcuts && residual > 100_000 && miller_rabin(residual) {
            break;
        }
    }
    if residual > 1 {
        factors[used] = packed_factor(residual, 1);
    }
    factors
}

fn cpu_factors_as<T: Copy + Default + Send>(
    inputs: &[u32],
    table: &[u16],
    parallel: bool,
    shortcut: bool,
    encode: impl Fn(u64) -> T + Sync,
) -> Vec<T> {
    let mut output = vec![T::default(); inputs.len() * FACTOR_SLOTS];
    let write = |slot: &mut [T], n| {
        slot.copy_from_slice(&factor_cpu(n, table, shortcut).map(&encode));
    };
    if parallel {
        output
            .par_chunks_mut(FACTOR_SLOTS)
            .zip(inputs)
            .for_each(|(slot, &n)| write(slot, n));
    } else {
        for (slot, &n) in output.chunks_exact_mut(FACTOR_SLOTS).zip(inputs) {
            write(slot, n);
        }
    }
    output
}

fn cpu_factors(inputs: &[u32], table: &[u16], parallel: bool, shortcut: bool) -> Vec<u64> {
    cpu_factors_as(inputs, table, parallel, shortcut, std::convert::identity)
}

fn compact_factor(slot: u64) -> u32 {
    let p = (slot >> 32) as u32;
    let exponent = slot as u32;
    if exponent <= 1 {
        p
    } else {
        (1 << 31) | (exponent << 16) | p
    }
}

fn describe(row: &[u64]) -> String {
    row.iter()
        .copied()
        .take_while(|&value| value != 0)
        .map(|value| format!("{}^{}", value >> 32, value as u32))
        .collect::<Vec<_>>()
        .join("*")
}

fn verify_factors(inputs: &[u32], factors: &[u64]) -> Result<(), String> {
    if factors.len() != inputs.len() * FACTOR_SLOTS {
        return Err("factor output size differs from number of inputs".into());
    }
    for (&n, row) in inputs.iter().zip(factors.chunks_exact(FACTOR_SLOTS)) {
        let mut previous = 0;
        let mut product = 1u64;
        let mut padding = false;
        for &value in row {
            if value == 0 {
                padding = true;
                continue;
            }
            let (p, exponent) = ((value >> 32) as u32, value as u32);
            if padding || p <= previous || !(1..=30).contains(&exponent) || !miller_rabin(p) {
                return Err(format!("invalid factorization of {n}: {}", describe(row)));
            }
            let power = u64::from(p)
                .checked_pow(exponent)
                .ok_or_else(|| format!("factor power overflows for {n}"))?;
            product = product
                .checked_mul(power)
                .ok_or_else(|| format!("factor product overflows for {n}"))?;
            previous = p;
        }
        if product != u64::from(n) {
            return Err(format!(
                "factor product for {n} is {product}, factors {}",
                describe(row)
            ));
        }
    }
    Ok(())
}

fn sample(count: usize, hard: &[u32], semiprimes: bool) -> Vec<u32> {
    (0..count)
        .map(|i| {
            let p = hard[i % hard.len()];
            let q = hard[(i / hard.len() + i * 31) % hard.len()];
            if semiprimes {
                return p * q;
            }
            match i % 8 {
                0 => LIMIT - 2 * i as u32,
                1 => LIMIT - (i as u32 | 1),
                2 => p * q,
                3 => p * 43,
                4 => (1 + i as u32 % ROOT).pow(2),
                5 => 1 << (i % 31),
                6 => 223_092_870,
                _ => (i * 203 + 1) as u32,
            }
        })
        .collect()
}

fn check_result<T: PartialEq>(expected: &[T], actual: &[T], label: &str) -> Result<(), String> {
    if expected.len() != actual.len() {
        return Err(format!("{label}: output length mismatch"));
    }
    if let Some(offset) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        return Err(format!("{label}: mismatch at output slot {offset}"));
    }
    Ok(())
}

fn median(mut times: [f64; REPEATS]) -> f64 {
    times.sort_unstable_by(f64::total_cmp);
    times[REPEATS / 2]
}

fn host_time<T: PartialEq>(
    label: &str,
    expected: &[T],
    mut execute: impl FnMut() -> Result<Vec<T>, String>,
) -> Result<f64, String> {
    check_result(expected, &execute()?, label)?;
    let mut times = [0.; REPEATS];
    for time in &mut times {
        let start = Instant::now();
        let result = execute()?;
        *time = start.elapsed().as_secs_f64() * 1000.;
        check_result(expected, &result, label)?;
    }
    Ok(median(times))
}

fn measure_gpu<T: Word + PartialEq>(
    gpu: &Session<'_>,
    label: &str,
    inputs: &[u32],
    expected: &[T],
    dispatch: impl Fn(u64, u64) -> Result<(), String>,
) -> Result<(f64, f64), String> {
    let input = gpu.upload(inputs)?;
    let output = gpu.allocate::<T>(expected.len())?;
    dispatch(input.address(), output.address())?;
    check_result(expected, &gpu.download(&output)?, label)?;
    let mut device_times = [0.; REPEATS];
    for time in &mut device_times {
        let ((), elapsed, _) = gpu.timed(|| dispatch(input.address(), output.address()))?;
        *time = elapsed;
        check_result(expected, &gpu.download(&output)?, label)?;
    }
    let host_ms = host_time(label, expected, || {
        let input = gpu.upload(inputs)?;
        let output = gpu.allocate::<T>(expected.len())?;
        dispatch(input.address(), output.address())?;
        gpu.download(&output)
    })?;
    Ok((median(device_times), host_ms))
}

fn benchmark(
    gpu: &Session<'_>,
    profile: &str,
    inputs: &[u32],
    table: &[u16],
    candidates: u64,
    reciprocals: u64,
    prime_count: u32,
) -> Result<(), String> {
    if inputs.is_empty() || inputs.iter().any(|&n| !(1..=LIMIT).contains(&n)) {
        return Err("Prime Atlas expects nonempty positive int32 inputs".into());
    }
    let size = inputs.len() as u32;
    let factors = cpu_factors(inputs, table, false, false);
    verify_factors(inputs, &factors)?;
    let primes: Vec<_> = factors
        .chunks_exact(FACTOR_SLOTS)
        .zip(inputs)
        .map(|(row, &n)| u32::from(n > 1 && row[0] == packed_factor(n, 1)))
        .collect();
    let prime_total = primes.iter().sum::<u32>();
    let serial = host_time("CPU serial Miller–Rabin", &primes, || {
        Ok(inputs.iter().map(|&n| u32::from(miller_rabin(n))).collect())
    })?;
    let parallel = host_time("CPU Rayon Miller–Rabin", &primes, || {
        Ok(inputs
            .par_iter()
            .map(|&n| u32::from(miller_rabin(n)))
            .collect())
    })?;
    let cpu_prime = serial.min(parallel);
    let warp = gpu.kernel(c"prime_warp")?;
    let poll = gpu.kernel(c"prime_poll")?;
    let mr = gpu.kernel(c"prime_miller_rabin")?;
    let mr_reciprocal = gpu.kernel(c"prime_miller_reciprocal")?;
    let rows_per_block = BLOCK / 32;
    for (name, stop) in [("warp-early", 1u32), ("warp-full", 0)] {
        let (device, host) = measure_gpu(gpu, name, inputs, &primes, |input, output| {
            launch!(
                gpu,
                &warp,
                size.div_ceil(rows_per_block),
                input,
                output,
                size,
                candidates,
                prime_count,
                stop
            )
        })?;
        println!(
            "prime-atlas profile={profile} size={size} primes={prime_total} operation=prime gpu={name} gpu_resident_ms={device:.5} gpu_host_ms={host:.5} cpu_serial_ms={serial:.5} cpu_rayon_ms={parallel:.5} host_ratio={:.3}x",
            cpu_prime / host
        );
    }
    let (device, host) = measure_gpu(gpu, "block polling", inputs, &primes, |input, output| {
        launch!(gpu, &poll, size, input, output, candidates, prime_count)
    })?;
    println!(
        "prime-atlas profile={profile} size={size} primes={prime_total} operation=prime gpu=block-poll gpu_resident_ms={device:.5} gpu_host_ms={host:.5} cpu_serial_ms={serial:.5} cpu_rayon_ms={parallel:.5} host_ratio={:.3}x",
        cpu_prime / host
    );
    let block_reduce = gpu.kernel(c"prime_block_reduce")?;
    let warp_reciprocal = gpu.kernel(c"prime_warp_reciprocal")?;
    for (name, kernel, blocks) in [
        ("block-reduce", &block_reduce, size),
        (
            "warp-reciprocal",
            &warp_reciprocal,
            size.div_ceil(rows_per_block),
        ),
    ] {
        let (device, host) = measure_gpu(gpu, name, inputs, &primes, |input, output| {
            launch!(
                gpu,
                kernel,
                blocks,
                input,
                output,
                size,
                reciprocals,
                prime_count
            )
        })?;
        println!(
            "prime-atlas profile={profile} size={size} primes={prime_total} operation=prime gpu={name} gpu_resident_ms={device:.5} gpu_host_ms={host:.5} cpu_serial_ms={serial:.5} cpu_rayon_ms={parallel:.5} host_ratio={:.3}x",
            cpu_prime / host
        );
    }
    for (name, kernel) in [("miller-rabin", &mr), ("miller-reciprocal", &mr_reciprocal)] {
        let (device, host) = measure_gpu(gpu, name, inputs, &primes, |input, output| {
            launch!(gpu, kernel, size.div_ceil(BLOCK), input, output, size)
        })?;
        println!(
            "prime-atlas profile={profile} size={size} primes={prime_total} operation=prime gpu={name} gpu_resident_ms={device:.5} gpu_host_ms={host:.5} cpu_serial_ms={serial:.5} cpu_rayon_ms={parallel:.5} host_ratio={:.3}x",
            cpu_prime / host
        );
    }

    let serial_trial = host_time("CPU serial trial factors", &factors, || {
        Ok(cpu_factors(inputs, table, false, false))
    })?;
    let parallel_trial = host_time("CPU Rayon trial factors", &factors, || {
        Ok(cpu_factors(inputs, table, true, false))
    })?;
    let serial_shortcut = host_time("CPU serial factors with shortcuts", &factors, || {
        Ok(cpu_factors(inputs, table, false, true))
    })?;
    let parallel_shortcut = host_time("CPU Rayon factors with shortcuts", &factors, || {
        Ok(cpu_factors(inputs, table, true, true))
    })?;
    let cpu_factor = serial_trial
        .min(parallel_trial)
        .min(serial_shortcut)
        .min(parallel_shortcut);
    let old_factor = gpu.kernel(c"factor_warp")?;
    let reciprocal_factor = gpu.kernel(c"factor_warp_reciprocal")?;
    let bytes = inputs.len() * (size_of::<u32>() + FACTOR_SLOTS * size_of::<u64>());
    for (name, kernel, candidate_table) in [
        ("warp-private-exponents", &old_factor, candidates),
        ("warp-reciprocal-shrink", &reciprocal_factor, reciprocals),
    ] {
        let (device, host) = measure_gpu(gpu, name, inputs, &factors, |input, output| {
            launch!(
                gpu,
                kernel,
                size.div_ceil(rows_per_block),
                input,
                output,
                size,
                candidate_table,
                prime_count
            )
        })?;
        println!(
            "prime-atlas profile={profile} size={size} operation=factor gpu={name} transfer_bytes={bytes} gpu_resident_ms={device:.5} gpu_host_ms={host:.5} cpu_trial_serial_ms={serial_trial:.5} cpu_trial_rayon_ms={parallel_trial:.5} cpu_shortcuts_serial_ms={serial_shortcut:.5} cpu_shortcuts_rayon_ms={parallel_shortcut:.5} host_ratio={:.3}x",
            cpu_factor / host
        );
    }
    let compact: Vec<_> = factors.iter().copied().map(compact_factor).collect();
    let mut compact_cpu = [0.; 4];
    for (i, (parallel, shortcuts)) in [(false, false), (true, false), (false, true), (true, true)]
        .into_iter()
        .enumerate()
    {
        compact_cpu[i] = host_time("CPU compact factors", &compact, || {
            Ok(cpu_factors_as(
                inputs,
                table,
                parallel,
                shortcuts,
                compact_factor,
            ))
        })?;
    }
    let [trial_serial, trial_rayon, shortcuts_serial, shortcuts_rayon] = compact_cpu;
    let kernel = gpu.kernel(c"factor_warp_compact")?;
    let (device, host) = measure_gpu(
        gpu,
        "GPU compact factors",
        inputs,
        &compact,
        |input, output| {
            launch!(
                gpu,
                &kernel,
                size.div_ceil(rows_per_block),
                input,
                output,
                size,
                reciprocals,
                prime_count
            )
        },
    )?;
    let bytes = inputs.len() * (size_of::<u32>() + FACTOR_SLOTS * size_of::<u32>());
    let cpu_factor = trial_serial
        .min(trial_rayon)
        .min(shortcuts_serial)
        .min(shortcuts_rayon);
    println!(
        "prime-atlas profile={profile} size={size} operation=factor gpu=warp-compact transfer_bytes={bytes} gpu_resident_ms={device:.5} gpu_host_ms={host:.5} cpu_trial_serial_ms={trial_serial:.5} cpu_trial_rayon_ms={trial_rayon:.5} cpu_shortcuts_serial_ms={shortcuts_serial:.5} cpu_shortcuts_rayon_ms={shortcuts_rayon:.5} host_ratio={:.3}x",
        cpu_factor / host
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_table_has_expected_bounds_and_no_composites() {
        let table = prime_table();
        assert_eq!((table.len(), table[0], table[4791]), (4792, 2, 46_337));
        assert!(table.iter().copied().map(u32::from).all(trial_integer));
    }

    #[test]
    fn bounded_miller_rabin_matches_integer_trial() {
        for n in (1..=20_000).chain(BOUNDARY).chain((LIMIT - 512)..=LIMIT) {
            assert_eq!(miller_rabin(n), trial_integer(n), "{n}");
        }
    }

    #[test]
    fn exact_factor_pairs_cover_the_int32_boundaries() {
        let table = prime_table();
        let positive = [1, 5_544, 223_092_870, 1 << 30, 46_337 * 46_337, LIMIT];
        let expected = cpu_factors(&positive, &table, false, false);
        assert_eq!(expected, cpu_factors(&positive, &table, false, true));
        verify_factors(&positive, &expected).unwrap();
        assert_eq!(
            describe(&factor_cpu(5_544, &table, true)),
            "2^3*3^2*7^1*11^1"
        );
        assert_eq!(describe(&factor_cpu(1, &table, true)), "");
        assert_eq!(describe(&factor_cpu(1 << 30, &table, false)), "2^30");
        assert_eq!(
            describe(&factor_cpu(46_337 * 46_337, &table, true)),
            "46337^2"
        );
        assert_eq!(
            factor_cpu(223_092_870, &table, true)
                .iter()
                .filter(|&&v| v != 0)
                .count(),
            FACTOR_SLOTS
        );
    }
}
