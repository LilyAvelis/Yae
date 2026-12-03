use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use std::{collections::BTreeMap, ffi::c_void, time::Instant};

const BLOCK: u32 = 128;

macro_rules! launch {
    ($gpu:expr,$kernel:expr,$blocks:expr,$($arg:expr),+ $(,)?) => {{
        // CUDA copies arguments at dispatch. Win64 stores u32 in the low bytes.
        let mut data=[$(u64::from($arg)),+];
        let mut pointers=data.each_mut().map(|value| std::ptr::from_mut(value).cast::<c_void>());
        unsafe { $gpu.launch($kernel,[$blocks,1,1],[BLOCK,1,1],&mut pointers) }
    }};
}

struct Histogram(Vec<(u32, i64)>);

impl Histogram {
    fn new(entries: &[(u32, i64)]) -> Result<Self, String> {
        let mut counts = BTreeMap::<u32, i128>::new();
        for &(k, count) in entries {
            if k > 1 {
                let entry = counts.entry(k).or_default();
                *entry = entry
                    .checked_add(i128::from(count))
                    .ok_or("factorial count overflow")?;
            }
        }
        let mut bound = 0u128;
        let mut reduced = Vec::new();
        for (k, count) in counts {
            if count == 0 {
                continue;
            }
            let count = i64::try_from(count).map_err(|_| "reduced factorial count exceeds i64")?;
            bound = bound
                .checked_add(u128::from(count.unsigned_abs()) * u128::from(k))
                .ok_or("factorial bound overflow")?;
            if bound > i64::MAX as u128 {
                return Err("factorial histogram exceeds exact i64 accumulation bound".into());
            }
            reduced.push((k, count));
        }
        Ok(Self(reduced))
    }

    fn max(&self) -> u32 {
        self.0.last().map_or(1, |&(k, _)| k)
    }

    fn dense(&self) -> Vec<i64> {
        let mut histogram = vec![0; self.max() as usize + 1];
        for &(k, count) in &self.0 {
            histogram[k as usize] = count;
        }
        histogram
    }

    fn sparse_exponents(&self, primes: &[u32]) -> Vec<i64> {
        primes
            .iter()
            .map(|&prime| {
                self.0
                    .iter()
                    .map(|&(k, count)| {
                        let mut quotient = k / prime;
                        let mut valuation = 0i64;
                        while quotient > 0 {
                            valuation += i64::from(quotient);
                            quotient /= prime;
                        }
                        count * valuation
                    })
                    .sum()
            })
            .collect()
    }

    fn dense_exponents(&self, primes: &[u32]) -> Vec<i64> {
        let mut suffix = self.dense();
        let mut tail = 0;
        for count in suffix.iter_mut().rev() {
            tail += *count;
            *count = tail;
        }
        let max = self.max() as usize;
        primes
            .iter()
            .map(|&p| {
                let p = p as usize;
                let mut q = p;
                let mut exponent = 0;
                while q <= max {
                    for value in suffix.iter().skip(q).step_by(q) {
                        exponent += value;
                    }
                    if q > max / p {
                        break;
                    }
                    q *= p;
                }
                exponent
            })
            .collect()
    }
}

fn primes_through(max: u32) -> Vec<u32> {
    let max = max as usize;
    let mut composite = vec![false; max + 1];
    for i in 2..=max.isqrt() {
        if !composite[i] {
            for value in ((i * i)..=max).step_by(i) {
                composite[value] = true;
            }
        }
    }
    composite
        .into_iter()
        .enumerate()
        .skip(2)
        .filter_map(|(x, composite)| (!composite).then_some(x as u32))
        .collect()
}

struct Kernels<'a> {
    sparse: Kernel<'a>,
    local_suffix: Kernel<'a>,
    sums_suffix: Kernel<'a>,
    dense: Kernel<'a>,
}

impl<'a> Kernels<'a> {
    fn new(gpu: &'a Session<'_>) -> Result<Self, String> {
        Ok(Self {
            sparse: gpu.kernel(c"factorial_atlas_sparse")?,
            local_suffix: gpu.kernel(c"factorial_atlas_suffix")?,
            sums_suffix: gpu.kernel(c"factorial_atlas_suffix_blocks")?,
            dense: gpu.kernel(c"factorial_atlas_dense")?,
        })
    }
}

enum Input<'a> {
    Sparse {
        arguments: Buffer<'a, u32>,
        counts: Buffer<'a, i64>,
        terms: u32,
    },
    Dense {
        histogram: Buffer<'a, i64>,
        suffix: Buffer<'a, i64>,
        block_sums: Buffer<'a, i64>,
        len: u32,
        blocks: u32,
    },
}

impl<'a> Input<'a> {
    fn new(gpu: &'a Session<'_>, histogram: &Histogram, dense: bool) -> Result<Self, String> {
        if dense {
            let len = histogram.max() + 1;
            let blocks = len.div_ceil(BLOCK);
            Ok(Self::Dense {
                histogram: gpu.allocate(len as usize)?,
                suffix: gpu.allocate(len as usize)?,
                block_sums: gpu.allocate(blocks as usize)?,
                len,
                blocks,
            })
        } else {
            let terms = histogram.0.len() as u32;
            Ok(Self::Sparse {
                arguments: gpu.allocate(terms as usize)?,
                counts: gpu.allocate(terms as usize)?,
                terms,
            })
        }
    }

    fn upload(&self, gpu: &Session<'_>, histogram: &Histogram) -> Result<(), String> {
        match self {
            Self::Sparse {
                arguments, counts, ..
            } => {
                let (keys, values): (Vec<_>, Vec<_>) = histogram.0.iter().copied().unzip();
                gpu.write(arguments, &keys)?;
                gpu.write(counts, &values)
            }
            Self::Dense {
                histogram: target, ..
            } => gpu.write(target, &histogram.dense()),
        }
    }

    fn compute(
        &self,
        gpu: &Session<'_>,
        kernels: &Kernels<'_>,
        primes: &Buffer<'_, u32>,
        prime_count: u32,
        out: &Buffer<'_, i64>,
    ) -> Result<(), String> {
        let grid = prime_count.div_ceil(BLOCK);
        match self {
            Self::Sparse {
                arguments,
                counts,
                terms,
            } => launch!(
                gpu,
                &kernels.sparse,
                grid,
                arguments.address(),
                counts.address(),
                *terms,
                primes.address(),
                prime_count,
                out.address()
            ),
            Self::Dense {
                histogram,
                suffix,
                block_sums,
                len,
                blocks,
            } => {
                launch!(
                    gpu,
                    &kernels.local_suffix,
                    *blocks,
                    histogram.address(),
                    *len,
                    suffix.address(),
                    block_sums.address()
                )?;
                launch!(gpu, &kernels.sums_suffix, 1, block_sums.address(), *blocks)?;
                launch!(
                    gpu,
                    &kernels.dense,
                    grid,
                    suffix.address(),
                    block_sums.address(),
                    *len - 1,
                    primes.address(),
                    prime_count,
                    out.address()
                )
            }
        }
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn fraction(primes: &[u32], exponents: &[i64]) -> Option<(u128, u128)> {
    let mut numerator = 1u128;
    let mut denominator = 1u128;
    for (&prime, &exponent) in primes.iter().zip(exponents) {
        let power = u128::from(prime).checked_pow(exponent.unsigned_abs().try_into().ok()?)?;
        if exponent < 0 {
            denominator = denominator.checked_mul(power)?;
        } else {
            numerator = numerator.checked_mul(power)?;
        }
    }
    Some((numerator, denominator))
}

fn direct_fraction(histogram: &Histogram) -> Option<(u128, u128)> {
    let mut numerator = 1u128;
    let mut denominator = 1u128;
    for &(n, count) in &histogram.0 {
        let factorial = (2..=n).try_fold(1u128, |product, factor| {
            product.checked_mul(u128::from(factor))
        })?;
        let power = factorial.checked_pow(count.unsigned_abs().try_into().ok()?)?;
        if count < 0 {
            denominator = denominator.checked_mul(power)?;
        } else {
            numerator = numerator.checked_mul(power)?;
        }
    }
    let divisor = gcd(numerator, denominator);
    Some((numerator / divisor, denominator / divisor))
}

fn k2(contexts: &[&[u32]]) -> Result<Vec<(u32, i64)>, String> {
    let arity = contexts.first().map_or(0, |row| row.len());
    if arity < 2 || contexts.iter().any(|row| row.len() != arity) {
        return Err("K2 requires equal context arity >=2".into());
    }
    let offset = u32::try_from(arity - 1).map_err(|_| "context arity overflow")?;
    let mut terms = Vec::new();
    for row in contexts {
        let observed = total(row)?;
        terms.push((offset, 1));
        terms.push((
            observed
                .checked_add(offset)
                .ok_or("K2 context total overflow")?,
            -1,
        ));
        terms.extend(row.iter().map(|&count| (count, 1)));
    }
    Ok(terms)
}

fn total(counts: &[u32]) -> Result<u32, String> {
    counts
        .iter()
        .try_fold(0u32, |total, &count| total.checked_add(count))
        .ok_or_else(|| "observation count overflow".into())
}

fn ccdm(composition: &[u32]) -> Result<Vec<(u32, i64)>, String> {
    let n = total(composition)?;
    let mut terms = vec![(n, 1)];
    terms.extend(composition.iter().map(|&count| (count, -1)));
    Ok(terms)
}

fn young_hooks(shape: &[u32]) -> Result<Vec<(u32, i64)>, String> {
    if shape.contains(&0) || shape.windows(2).any(|rows| rows[0] < rows[1]) {
        return Err("Young shape requires positive, nonincreasing row lengths".into());
    }
    let mut terms = vec![(total(shape)?, 1)];
    for (row, &width) in shape.iter().enumerate() {
        for column in 0..width {
            let below = shape[row + 1..].partition_point(|&other| other > column) as u32;
            let hook = width - column + below;
            terms.extend([(hook, -1), (hook - 1, 1)]);
        }
    }
    Ok(terms)
}

// Independent recurrence for these small fixtures. The largest entry of a
// standard tableau must occupy a removable corner.
fn young_corner_count(shape: &mut [u32]) -> u128 {
    let mut count = 0;
    for row in 0..shape.len() {
        if shape[row] > shape.get(row + 1).copied().unwrap_or(0) {
            shape[row] -= 1;
            count += young_corner_count(shape);
            shape[row] += 1;
        }
    }
    count.max(1)
}

fn check_young_partitions() -> Result<(), String> {
    let shapes: [&[u32]; 11] = [
        &[6],
        &[5, 1],
        &[4, 2],
        &[4, 1, 1],
        &[3, 3],
        &[3, 2, 1],
        &[3, 1, 1, 1],
        &[2, 2, 2],
        &[2, 2, 1, 1],
        &[2, 1, 1, 1, 1],
        &[1, 1, 1, 1, 1, 1],
    ];
    let primes = primes_through(6);
    let mut squares = 0;
    for shape in shapes {
        let exact = young_corner_count(&mut shape.to_vec());
        let histogram = Histogram::new(&young_hooks(shape)?)?;
        if fraction(&primes, &histogram.sparse_exponents(&primes)) != Some((exact, 1)) {
            return Err(format!("Young hook/corner disagreement for {shape:?}"));
        }
        squares += exact * exact;
    }
    if squares != 720 {
        return Err(format!(
            "Young partition sum of squared dimensions was {squares}, expected 6!"
        ));
    }
    println!(
        "factorial atlas Young partitions of 6: 11 corner counts agree; sum of squares={squares}"
    );
    Ok(())
}

fn fisher_table(table: [[u32; 2]; 2]) -> Result<Vec<(u32, i64)>, String> {
    let [[a, b], [c, d]] = table;
    let cells = [a, b, c, d];
    let margins = [
        total(&[a, b])?,
        total(&[c, d])?,
        total(&[a, c])?,
        total(&[b, d])?,
    ];
    let mut terms = vec![(total(&cells)?, -1)];
    terms.extend(margins.into_iter().map(|k| (k, 1)));
    terms.extend(cells.into_iter().map(|k| (k, -1)));
    Ok(terms)
}

fn check(label: &str, actual: &[i64], expected: &[i64]) -> Result<(), String> {
    if actual != expected {
        return Err(format!("{label} signed factorial valuation mismatch"));
    }
    Ok(())
}

fn median(values: &mut [f64; 3]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[1]
}

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn compare(
    gpu: &Session<'_>,
    kernels: &Kernels<'_>,
    label: &str,
    entries: &[(u32, i64)],
    expected_fraction: Option<(u128, u128)>,
) -> Result<(), String> {
    let histogram = Histogram::new(entries)?;
    let primes = primes_through(histogram.max());
    let expected = histogram.sparse_exponents(&primes);
    check(label, &histogram.dense_exponents(&primes), &expected)?;
    if let Some(exact) = expected_fraction {
        if direct_fraction(&histogram) != Some(exact) || fraction(&primes, &expected) != Some(exact)
        {
            return Err(format!("{label} exact reduced fraction mismatch"));
        }
        println!(
            "factorial atlas {label}: reduced fraction {}/{}",
            exact.0, exact.1
        );
    }
    if primes.is_empty() {
        return Ok(());
    }
    let prime_buf = gpu.upload(&primes)?;
    let out = gpu.allocate::<i64>(primes.len())?;
    let mut actual = vec![0i64; primes.len()];
    let mut cpu = [0.0; 2];
    let mut warm = [0.0; 2];
    let mut resident = [0.0; 2];
    for (i, dense) in [false, true].into_iter().enumerate() {
        let input = Input::new(gpu, &histogram, dense)?;
        let compute = || input.compute(gpu, kernels, &prime_buf, primes.len() as u32, &out);
        input.upload(gpu, &histogram)?;
        compute()?;
        gpu.download_into(&out, &mut actual)?;
        check(label, &actual, &expected)?;
        let mut cpu_samples = [0.0; 3];
        let mut warm_samples = [0.0; 3];
        let mut resident_samples = [0.0; 3];
        for trial in 0..3 {
            let start = Instant::now();
            let result = if dense {
                histogram.dense_exponents(&primes)
            } else {
                histogram.sparse_exponents(&primes)
            };
            cpu_samples[trial] = milliseconds(start);
            check(label, &result, &expected)?;
            let start = Instant::now();
            compute()?;
            gpu.sync()?;
            resident_samples[trial] = milliseconds(start);
            let start = Instant::now();
            input.upload(gpu, &histogram)?;
            compute()?;
            gpu.download_into(&out, &mut actual)?;
            warm_samples[trial] = milliseconds(start);
            check(label, &actual, &expected)?;
        }
        cpu[i] = median(&mut cpu_samples);
        warm[i] = median(&mut warm_samples);
        resident[i] = median(&mut resident_samples);
    }
    let negative = actual.iter().filter(|&&exponent| exponent < 0).count();
    println!(
        "factorial atlas {label} max_k={} terms={} prime_slots={} negative={negative}: CPU sparse/dense {:.4}/{:.4} ms; GPU warm {:.4}/{:.4} ms; GPU resident {:.4}/{:.4} ms; parity OK",
        histogram.max(),
        histogram.0.len(),
        primes.len(),
        cpu[0],
        cpu[1],
        warm[0],
        warm[1],
        resident[0],
        resident[1]
    );
    Ok(())
}

fn synthetic(limit: u32, terms: u32) -> Vec<(u32, i64)> {
    let mut histogram: Vec<_> = (0..terms)
        .map(|i| {
            let k = 2 + (((u64::from(i) * u64::from(limit - 1)) / u64::from(terms)) as u32);
            let count = (i64::from(i) * 17 % 23) - 11;
            (k, count)
        })
        .collect();
    histogram.push((limit, 1));
    histogram
}

pub(super) fn run() -> Result<(), String> {
    if Histogram::new(&[(4, i64::MAX)]).is_ok() {
        return Err("factorial overflow guard did not reject input".into());
    }
    check_young_partitions()?;
    with_gpu(include_str!("../../factorial-atlas.cu"), |gpu| {
        let kernels = Kernels::new(gpu)?;
        println!(
            "Signed factorial histogram. CPU and GPU return one i64 valuation per prime. GPU resident includes submissions/sync; GPU warm adds input packing, upload, and full valuation download. Primes and allocated storage reused. Three-trial medians."
        );
        compare(
            gpu,
            &kernels,
            "identity and cancellations",
            &[(0, i64::MIN), (1, -5), (4, 3), (4, -3)],
            Some((1, 1)),
        )?;
        compare(
            gpu,
            &kernels,
            "mixed rational",
            &[(5, 1), (5, 1), (4, -2), (3, -1)],
            Some((25, 6)),
        )?;
        compare(
            gpu,
            &kernels,
            "K2 binary node two contexts",
            &k2(&[&[2, 1], &[0, 3]])?,
            Some((1, 48)),
        )?;
        let mut ratio = k2(&[&[2, 1], &[0, 3]])?;
        ratio.extend(k2(&[&[2, 4]])?.into_iter().map(|(k, c)| (k, -c)));
        compare(
            gpu,
            &kernels,
            "K2 split / pooled score",
            &ratio,
            Some((35, 16)),
        )?;
        compare(
            gpu,
            &kernels,
            "CCDM composition [3,2,1]",
            &ccdm(&[3, 2, 1])?,
            Some((60, 1)),
        )?;
        compare(
            gpu,
            &kernels,
            "CCDM composition [16,8,4,4]",
            &ccdm(&[16, 8, 4, 4])?,
            Some((541_513_323_351_000, 1)),
        )?;
        compare(
            gpu,
            &kernels,
            "Young hook count [3,2,1]",
            &young_hooks(&[3, 2, 1])?,
            Some((16, 1)),
        )?;
        compare(
            gpu,
            &kernels,
            "Fisher fixed margins: single-table weight [[1,9],[11,3]]",
            &fisher_table([[1, 9], [11, 3]])?,
            Some((10, 7429)),
        )?;
        for limit in [512, 2048, 8192, 32768] {
            for (name, terms) in [("sparse", 8), ("dense", limit / 4)] {
                compare(
                    gpu,
                    &kernels,
                    &format!("synthetic {name}"),
                    &synthetic(limit, terms),
                    None,
                )?;
            }
        }
        Ok(())
    })
}
