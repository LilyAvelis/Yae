use super::number_atlas::{Gmp, WordArithmetic, cpu_bench};
use super::prime_atlas::{prime_table, reciprocal_words};
use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use rayon::prelude::*;
use std::{hint::black_box, time::Instant};

const BASIS: usize = 64;
const SLOTS: usize = 9;
const BLOCK: u32 = 256;
const DIVIDE: u32 = 1 << 31;
const SOURCE: &str = concat!(
    include_str!("../../prime-atlas.cu"),
    "\n",
    include_str!("../../prime-chain.cu")
);

macro_rules! launch {
    ($gpu:expr, $kernel:expr, $grid:expr, $block:expr, $($arg:ident),+) => {{
        let mut args = [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+];
        // All pointer arguments belong to this session and match the CUDA signature.
        unsafe { $gpu.launch($kernel, [$grid, 1, 1], [$block, 1, 1], &mut args) }
    }};
}

#[path = "prime_chain/compressed.rs"]
mod compressed;
pub(super) use compressed::run as compressed_experiment;

struct Chain {
    catalog: Vec<u32>,
    ops: Vec<u32>,
    expected: u64,
}

fn fixture(primes: &[u32], groups: usize, pool: usize, grouped: bool) -> Chain {
    let seed = primes[groups % (BASIS - 3)];
    let expected = u64::from(seed * seed * 6);
    let mut catalog = vec![expected as u32];
    for group in 0..groups.min(pool) {
        let a = group % 16;
        let b = group / 16;
        let x = primes[a];
        let y = primes[16 + b];
        let z = primes[32 + (a + b) % 16];
        let w = primes[48 + (a + 2 * b) % 16];
        // Each group has four different operands. x,y,z,w each occur once on
        // each side of the quotient, so both operation orders divide exactly.
        catalog.extend([x * y, z * w, x * z, y * w]);
    }
    let id = |g: usize| 1 + 4 * (g % pool) as u32;
    let mut ops = Vec::with_capacity(4 * groups + 1);
    if grouped {
        for g in 0..groups {
            let i = id(g);
            ops.extend([i, i + 1, (i + 2) | DIVIDE, (i + 3) | DIVIDE]);
        }
    } else {
        for g in 0..groups {
            let i = id(g);
            ops.extend([i, i + 1]);
        }
        for g in (0..groups).rev() {
            let i = id(g);
            ops.extend([(i + 2) | DIVIDE, (i + 3) | DIVIDE]);
        }
    }
    ops.push(0);
    Chain {
        catalog,
        ops,
        expected,
    }
}

fn direct_word(chain: &Chain) -> u64 {
    let mut value = 1u64;
    for &op in &chain.ops {
        let operand = u64::from(chain.catalog[(op & !DIVIDE) as usize]);
        if op & DIVIDE == 0 {
            value *= operand;
        } else {
            value /= operand;
        }
    }
    value
}

fn grouped_words(chain: &Chain, parallel: bool) -> u64 {
    let (&last, ops) = chain.ops.split_last().unwrap();
    let group_product = |group: &[u32]| {
        let value = |index: usize| u64::from(chain.catalog[(group[index] & !DIVIDE) as usize]);
        (value(0) * value(1)) / (value(2) * value(3))
    };
    let value: u64 = if parallel {
        ops.par_chunks_exact(4).map(group_product).product()
    } else {
        ops.chunks_exact(4).map(group_product).product()
    };
    value * u64::from(chain.catalog[last as usize])
}

fn direct_gmp(chain: &Chain, gmp: &WordArithmetic<'_>, words: &mut Vec<u64>) -> (u64, usize) {
    words.clear();
    words.push(1);
    let mut peak = 1;
    for &op in &chain.ops {
        let operand = u64::from(chain.catalog[(op & !DIVIDE) as usize]);
        if op & DIVIDE == 0 {
            gmp.multiply(words, operand);
            peak = peak.max(words.len());
        } else {
            gmp.divide_exact(words, operand);
        }
    }
    assert_eq!(words.len(), 1);
    (words[0], peak * 64)
}

fn product_tree(values: &[u32], gmp: &WordArithmetic<'_>) -> Vec<u64> {
    if values.len() <= 16 {
        let mut result = vec![1];
        for &value in values {
            gmp.multiply(&mut result, u64::from(value));
        }
        return result;
    }
    let (left, right) = values.split_at(values.len() / 2);
    gmp.product(&product_tree(left, gmp), &product_tree(right, gmp))
}

fn tree_gmp(chain: &Chain, gmp: &WordArithmetic<'_>, parallel: bool) -> u64 {
    let mut numerator = Vec::with_capacity(chain.ops.len().div_ceil(2));
    let mut denominator = Vec::with_capacity(chain.ops.len() / 2);
    for &op in &chain.ops {
        let target = if op & DIVIDE == 0 {
            &mut numerator
        } else {
            &mut denominator
        };
        target.push(chain.catalog[(op & !DIVIDE) as usize]);
    }
    let (num, den) = if parallel {
        rayon::join(
            || product_tree(&numerator, gmp),
            || product_tree(&denominator, gmp),
        )
    } else {
        (
            product_tree(&numerator, gmp),
            product_tree(&denominator, gmp),
        )
    };
    gmp.exact_word_quotient(&num, &den)
}

fn factor_catalog(catalog: &[u32], primes: &[u32]) -> Vec<Vec<(usize, i32)>> {
    catalog
        .iter()
        .map(|&n| {
            let mut rest = n;
            let mut terms = Vec::new();
            for (i, &p) in primes.iter().enumerate() {
                if rest == 1 {
                    break;
                }
                let mut exponent = 0;
                while rest.is_multiple_of(p) {
                    rest /= p;
                    exponent += 1;
                }
                if exponent != 0 {
                    terms.push((i, exponent));
                }
            }
            assert_eq!(rest, 1);
            terms
        })
        .collect()
}

fn sum_slice(ops: &[u32], factors: &[Vec<(usize, i32)>]) -> [i32; BASIS] {
    let mut exponents = [0; BASIS];
    for &op in ops {
        let sign = if op & DIVIDE == 0 { 1 } else { -1 };
        for &(prime, exponent) in &factors[(op & !DIVIDE) as usize] {
            exponents[prime] += sign * exponent;
        }
    }
    exponents
}

fn reconstruct(exponents: &[i32; BASIS], primes: &[u32]) -> u64 {
    exponents
        .iter()
        .zip(primes)
        .fold(1u64, |acc, (&exponent, &prime)| {
            acc.checked_mul(
                u64::from(prime)
                    .checked_pow(exponent.try_into().unwrap())
                    .unwrap(),
            )
            .unwrap()
        })
}

fn check(actual: u64, expected: u64, label: &str) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!("{label}: {actual} differs from {expected}"))
    }
}

struct GpuChain<'a> {
    factor: Kernel<'a>,
    partial: Kernel<'a>,
    finish: Kernel<'a>,
    word_partial: Kernel<'a>,
    word_finish: Kernel<'a>,
    divisors: Buffer<'a, u32>,
    coordinates: Buffer<'a, u32>,
    primes: Buffer<'a, u32>,
}

impl<'a> GpuChain<'a> {
    fn new(gpu: &'a Session<'_>, basis: &[u16], primes: &[u32]) -> Result<Self, String> {
        let mut coordinates = vec![0; *primes.last().unwrap() as usize + 1];
        for (i, &p) in primes.iter().enumerate() {
            coordinates[p as usize] = i as u32;
        }
        Ok(Self {
            factor: gpu.kernel(c"factor_warp_compact")?,
            partial: gpu.kernel(c"chain_partial")?,
            finish: gpu.kernel(c"chain_finish")?,
            word_partial: gpu.kernel(c"chain_word_partial")?,
            word_finish: gpu.kernel(c"chain_word_finish")?,
            divisors: gpu.upload(&reciprocal_words(basis))?,
            coordinates: gpu.upload(&coordinates)?,
            primes: gpu.upload(primes)?,
        })
    }

    fn measure_words(&self, gpu: &Session<'_>, chain: &Chain) -> Result<[f64; 3], String> {
        let groups = (chain.ops.len() / 4) as u32;
        let blocks = groups.div_ceil(BLOCK).min(512);
        let input = gpu.allocate::<u32>(chain.ops.len() + chain.catalog.len())?;
        let partials = gpu.allocate::<u64>(blocks as usize)?;
        let output = gpu.allocate::<u64>(1)?;
        let mut packet = chain.ops.clone();
        packet.extend_from_slice(&chain.catalog);
        let ops = input.address();
        let catalog = ops + size_of_val(chain.ops.as_slice()) as u64;
        let work = partials.address();
        let result = output.address();
        let compute = || {
            launch!(
                gpu,
                &self.word_partial,
                blocks,
                BLOCK,
                ops,
                groups,
                catalog,
                work
            )?;
            launch!(
                gpu,
                &self.word_finish,
                1,
                BLOCK,
                work,
                blocks,
                ops,
                groups,
                catalog,
                result
            )
        };
        let mut actual = [0];
        let mut read = || {
            gpu.download_into(&output, &mut actual)?;
            check(actual[0], chain.expected, "GPU ordinary integer chain")
        };
        gpu.write(&input, &packet)?;
        compute()?;
        read()?;
        let mut measures = [[0.; 3]; 7];
        for [device_ms, return_ms, full_ms] in &mut measures {
            let ((), device, _) = gpu.timed(compute)?;
            *device_ms = device;
            read()?;
            let now = Instant::now();
            compute()?;
            read()?;
            *return_ms = now.elapsed().as_secs_f64() * 1000.;
            let now = Instant::now();
            packet[..chain.ops.len()].copy_from_slice(&chain.ops);
            packet[chain.ops.len()..].copy_from_slice(&chain.catalog);
            gpu.write(&input, &packet)?;
            compute()?;
            read()?;
            *full_ms = now.elapsed().as_secs_f64() * 1000.;
        }
        Ok(std::array::from_fn(|column| {
            let mut row = measures.map(|sample| sample[column]);
            row.sort_unstable_by(f64::total_cmp);
            row[3]
        }))
    }

    fn measure(&self, gpu: &Session<'_>, chain: &Chain) -> Result<[f64; 5], String> {
        let count = chain.ops.len() as u32;
        let items = chain.catalog.len() as u32;
        let blocks = count.div_ceil(BLOCK).min(512);
        let input = gpu.allocate::<u32>(count as usize + items as usize)?;
        let new_ops = gpu.allocate::<u32>(count as usize)?;
        let factors = gpu.allocate::<u32>(items as usize * SLOTS)?;
        let work = gpu.allocate::<i32>(blocks as usize * BASIS)?;
        let output = gpu.allocate::<u64>(1)?;
        let mut full_input = chain.ops.clone();
        full_input.extend_from_slice(&chain.catalog);
        let pos = input.address();
        let schedule = new_ops.address();
        let raw = pos + u64::from(count) * 4;
        let factors = factors.address();
        let divisors = self.divisors.address();
        let table_size = BASIS as u32;
        let coordinates = self.coordinates.address();
        let work = work.address();
        let result = output.address();
        let primes = self.primes.address();
        let prepare = || {
            launch!(
                gpu,
                &self.factor,
                items.div_ceil(BLOCK / 32),
                BLOCK,
                raw,
                factors,
                items,
                divisors,
                table_size
            )
        };
        let compute = || {
            launch!(
                gpu,
                &self.partial,
                blocks,
                BLOCK,
                pos,
                count,
                factors,
                coordinates,
                work
            )?;
            launch!(
                gpu,
                &self.finish,
                1,
                BASIS as u32,
                work,
                blocks,
                primes,
                result
            )
        };
        let mut actual = [0];
        let mut read = || {
            gpu.download_into(&output, &mut actual)?;
            check(actual[0], chain.expected, "GPU integer output")
        };
        gpu.write(&input, &full_input)?;
        prepare()?;
        compute()?;
        read()?;

        let mut measures = [[0.; 5]; 7];
        for [factor_ms, device_ms, return_ms, schedule_ms, full_ms] in &mut measures {
            let ((), device, _) = gpu.timed(prepare)?;
            *factor_ms = device;
            let ((), device, _) = gpu.timed(compute)?;
            *device_ms = device;
            read()?;
            let now = Instant::now();
            compute()?;
            read()?;
            *return_ms = now.elapsed().as_secs_f64() * 1000.;
            let now = Instant::now();
            gpu.write(&new_ops, &chain.ops)?;
            launch!(
                gpu,
                &self.partial,
                blocks,
                BLOCK,
                schedule,
                count,
                factors,
                coordinates,
                work
            )?;
            launch!(
                gpu,
                &self.finish,
                1,
                BASIS as u32,
                work,
                blocks,
                primes,
                result
            )?;
            read()?;
            *schedule_ms = now.elapsed().as_secs_f64() * 1000.;
            let now = Instant::now();
            full_input[..count as usize].copy_from_slice(&chain.ops);
            full_input[count as usize..].copy_from_slice(&chain.catalog);
            gpu.write(&input, &full_input)?;
            prepare()?;
            compute()?;
            read()?;
            *full_ms = now.elapsed().as_secs_f64() * 1000.;
        }
        Ok(std::array::from_fn(|column| {
            let mut row = measures.map(|sample| sample[column]);
            row.sort_unstable_by(f64::total_cmp);
            row[3]
        }))
    }
}

pub(super) fn run() -> Result<(), String> {
    let gmp = Gmp::load()?;
    let gmp = gmp.word_arithmetic()?;
    let table = prime_table();
    let basis = &table[..BASIS];
    let primes: Vec<_> = basis.iter().copied().map(u32::from).collect();
    println!(
        "Prime chain: one exact multiply/divide expression, 64-prime smooth domain, same positive u64 output, Rayon threads={}",
        rayon::current_num_threads()
    );
    println!(
        "All times ms. GPU allocations, CUDA module/context and basis ready. Full = host packing, one upload of operation words and unfactored catalog, GPU factor+reduce+reconstruct, one return. No GPU readback between stages."
    );
    with_gpu(SOURCE, |gpu| {
        let gpu_chain = GpuChain::new(gpu, basis, &primes)?;
        for (profile, grouped, pool) in [
            ("long-reuse", false, 16),
            ("long-wide", false, 256),
            ("short-wide", true, 256),
        ] {
            for groups in [
                1, 4, 16, 64, 128, 160, 192, 224, 256, 1024, 4096, 8192, 16384, 32768,
            ] {
                let chain = fixture(&primes, groups, pool, grouped);
                let factors = factor_catalog(&chain.catalog, &primes);
                let folded = || reconstruct(&sum_slice(&chain.ops, &factors), &primes);
                let parallel = || {
                    let counts = chain
                        .ops
                        .par_chunks(1024)
                        .map(|ops| sum_slice(ops, &factors))
                        .reduce(
                            || [0; BASIS],
                            |mut total, row| {
                                for (sum, exponent) in total.iter_mut().zip(row) {
                                    *sum += exponent;
                                }
                                total
                            },
                        );
                    reconstruct(&counts, &primes)
                };
                check(folded(), chain.expected, "CPU exponent fold")?;
                check(parallel(), chain.expected, "CPU parallel exponent fold")?;
                let cpu_factor = cpu_bench(|| {
                    black_box(factor_catalog(&chain.catalog, &primes));
                });
                let cpu_fold = cpu_bench(|| {
                    black_box(folded());
                });
                let cpu_rayon = cpu_bench(|| {
                    black_box(parallel());
                });
                let [factor_device, resident, returned, new_schedule, cold] =
                    gpu_chain.measure(gpu, &chain)?;
                let mut words = Vec::with_capacity(chain.ops.len());
                let (exact, peak_bits) = direct_gmp(&chain, &gmp, &mut words);
                check(exact, chain.expected, "GMP chain")?;
                let gmp_ms = cpu_bench(|| {
                    black_box(direct_gmp(&chain, &gmp, &mut words));
                });
                check(
                    tree_gmp(&chain, &gmp, false),
                    chain.expected,
                    "GMP ordinary product tree",
                )?;
                check(
                    tree_gmp(&chain, &gmp, true),
                    chain.expected,
                    "GMP parallel ordinary product tree",
                )?;
                let tree = cpu_bench(|| {
                    black_box(tree_gmp(&chain, &gmp, false));
                });
                let tree_parallel = cpu_bench(|| {
                    black_box(tree_gmp(&chain, &gmp, true));
                });
                let fixed_ms = if peak_bits == 64 {
                    check(direct_word(&chain), chain.expected, "CPU word chain")?;
                    cpu_bench(|| {
                        black_box(direct_word(&chain));
                    })
                } else {
                    f64::NAN
                };
                println!(
                    "chain profile={profile} ops={} catalog={} peak_limbs={} result={} gmp={gmp_ms:.6} gmp_tree={tree:.6} gmp_tree_parallel={tree_parallel:.6} cpu_word={fixed_ms:.6} cpu_factor={cpu_factor:.6} cpu_exponents={cpu_fold:.6} cpu_rayon={cpu_rayon:.6} gpu_factor_device={factor_device:.6} gpu_resident={resident:.6} gpu_return={returned:.6} gpu_schedule={new_schedule:.6} gpu_full={cold:.6} parity=OK",
                    chain.ops.len(),
                    chain.catalog.len(),
                    peak_bits / 64,
                    chain.expected
                );
                if grouped {
                    check(
                        grouped_words(&chain, false),
                        chain.expected,
                        "CPU grouped integer chain",
                    )?;
                    check(
                        grouped_words(&chain, true),
                        chain.expected,
                        "CPU parallel integer chain",
                    )?;
                    let serial = cpu_bench(|| {
                        black_box(grouped_words(&chain, false));
                    });
                    let parallel = cpu_bench(|| {
                        black_box(grouped_words(&chain, true));
                    });
                    let [device, returned, full] = gpu_chain.measure_words(gpu, &chain)?;
                    println!(
                        "ordinary profile={profile} ops={} cpu_grouped={serial:.6} cpu_grouped_rayon={parallel:.6} gpu_word_device={device:.6} gpu_word_return={returned:.6} gpu_word_full={full:.6} parity=OK",
                        chain.ops.len()
                    );
                }
            }
        }
        Ok(())
    })
}
