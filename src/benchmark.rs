use crate::cuda::{self, GpuSample};
use std::hint::black_box;
use std::time::{Duration, Instant};

const COUNTS: [usize; 4] = [1, 128, 4096, 65_536];
const SAMPLES: usize = 21;
const FULL_RUNS: usize = 3;

struct Case {
    name: &'static str,
    atlas: &'static [u8],
    one: u32,
    period: u32,
    start: u32,
    native: fn(u32) -> u32,
}

const CASES: [Case; 4] = [
    Case {
        name: "first",
        atlas: include_bytes!("../first.yae"),
        one: 7,
        period: 512,
        start: 0,
        native: |n| n.wrapping_add(1).max(10).wrapping_mul(2),
    },
    Case {
        name: "gcd",
        atlas: include_bytes!("../gcd.yae"),
        one: 462,
        period: 16_384,
        start: 0,
        native: |mut a| {
            let mut b = 1071;
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        },
    },
    Case {
        name: "fibonacci",
        atlas: include_bytes!("../fibonacci.yae"),
        one: 240,
        period: 341,
        start: 0,
        native: |n| {
            let (mut a, mut b) = (0u32, 1u32);
            for _ in 0..n {
                (a, b) = (b, a.wrapping_add(b));
            }
            a
        },
    },
    Case {
        name: "collatz",
        atlas: include_bytes!("../collatz.yae"),
        one: 27,
        period: 2048,
        start: 1,
        native: |mut n| {
            let mut steps = 0;
            while n > 1 {
                n = if n & 1 == 0 {
                    n / 2
                } else {
                    n.wrapping_mul(3).wrapping_add(1)
                };
                steps += 1;
            }
            steps
        },
    },
];

pub fn run() -> Result<(), String> {
    println!(
        "atlas\tinputs\tcpu_native_us\tcpu_yae_us\tgpu_full_us\tgpu_batch_us\tgpu_upload_us\tgpu_kernel_us\tgpu_download_us"
    );
    for case in CASES {
        let cells: Vec<[u32; 2]> = case.atlas[12..]
            .chunks_exact(8)
            .map(|cell| {
                [
                    u32::from_le_bytes(cell[..4].try_into().unwrap()),
                    u32::from_le_bytes(cell[4..].try_into().unwrap()),
                ]
            })
            .collect();
        for count in COUNTS {
            let inputs = if count == 1 {
                vec![case.one]
            } else {
                (0..count as u32)
                    .map(|i| case.start + i % case.period)
                    .collect()
            };
            let mut gpu = [GpuSample::default(); SAMPLES];
            let results = cuda::measure(case.atlas, &inputs, &mut gpu)?;
            for (&input, &result) in inputs.iter().zip(&results) {
                if interpret(&cells, input) != result
                    || result[0] != 0
                    || (case.native)(input) != result[1]
                {
                    return Err(format!("{}: GPU/CPU mismatch for input {input}", case.name));
                }
            }

            let mut full = [Duration::ZERO; FULL_RUNS];
            for sample in &mut full {
                let start = Instant::now();
                let separate_run = cuda::execute(case.atlas, &inputs)?;
                *sample = start.elapsed();
                if separate_run != results {
                    return Err(format!("{}: standalone GPU results changed", case.name));
                }
            }

            let native = cpu_batch::<_, SAMPLES>(&inputs, case.native);
            let interpreted = cpu_batch::<_, SAMPLES>(&inputs, |input| interpret(&cells, input));
            let timings = [
                native,
                interpreted,
                median(full),
                median(gpu.map(|s| s.batch)),
                median(gpu.map(|s| s.upload)),
                median(gpu.map(|s| s.kernel)),
                median(gpu.map(|s| s.download)),
            ];
            print!("{}\t{count}", case.name);
            for duration in timings {
                print!("\t{:.3}", duration.as_secs_f64() * 1_000_000.);
            }
            println!();
        }
    }
    Ok(())
}

pub fn swarm(count: u32) -> Result<(), String> {
    const ATLAS: &[u8] = include_bytes!("../swarm.yae");
    const SWARM_SAMPLES: usize = 5;
    // Odd stride visits distinct u32 candidates, spread across the domain.
    let inputs: Vec<_> = (0..count)
        .map(|index| 0x85eb_ca77_u32.wrapping_add(index.wrapping_mul(0x9e37_79b1)))
        .collect();
    let mut warm = [GpuSample::default(); SWARM_SAMPLES];
    let results = cuda::measure(ATLAS, &inputs, &mut warm)?;
    let mut instructions = 0u64;
    for (&input, &result) in inputs.iter().zip(&results) {
        let expected = small_divisors(input);
        if result != expected {
            return Err(format!(
                "GPU/CPU mismatch for {input}: {result:?} vs {expected:?}"
            ));
        }
        instructions += u64::from(result[2]);
    }
    let mut full = [Duration::ZERO; FULL_RUNS];
    for sample in &mut full {
        let start = Instant::now();
        let standalone = cuda::execute(ATLAS, &inputs)?;
        *sample = start.elapsed();
        if standalone != results {
            return Err("Standalone GPU run differs from resident GPU run".into());
        }
    }

    let cpu = cpu_batch::<_, SWARM_SAMPLES>(&inputs, small_divisors);
    let resident = median(warm.map(|sample| sample.batch));
    let kernel = median(warm.map(|sample| sample.kernel));
    let full = median(full);
    // Trace separately so the extra device writes cannot affect any timing.
    let mut trace = cuda::SmTrace::default();
    let traced_results = cuda::trace_sms(ATLAS, &inputs, &mut trace)?;
    if traced_results != results || trace.block_sms.contains(&u32::MAX) {
        return Err("Incomplete or inconsistent GPU block trace".into());
    }
    trace.block_sms.sort_unstable();
    trace.block_sms.dedup();
    let participating_sms = trace.block_sms.len();
    let ratio = |duration: Duration| cpu.as_secs_f64() / duration.as_secs_f64();
    println!("verified_inputs: {count}");
    println!("grid: {} blocks of 128 threads", count.div_ceil(128));
    println!(
        "streaming_multiprocessors_observed: {participating_sms}/{}",
        trace.total_sms
    );
    println!("trial_divisions: {}", u64::from(count) * 256);
    println!("yae_instructions: {instructions}");
    println!("cpu_single_thread_ms: {:.3}", cpu.as_secs_f64() * 1000.);
    println!(
        "gpu_kernel_ms: {:.3} ({:.2}x)",
        kernel.as_secs_f64() * 1000.,
        ratio(kernel)
    );
    println!(
        "gpu_resident_batch_ms: {:.3} ({:.2}x)",
        resident.as_secs_f64() * 1000.,
        ratio(resident)
    );
    println!(
        "gpu_full_ms: {:.3} ({:.2}x)",
        full.as_secs_f64() * 1000.,
        ratio(full)
    );
    Ok(())
}

fn small_divisors(input: u32) -> [u32; 3] {
    let mut count = 0;
    for divisor in 2..=257 {
        count += u32::from(input.is_multiple_of(divisor));
    }
    // A matched divisor takes two more YAE1 instructions than a miss.
    [0, count, 2564 + 2 * count]
}

fn cpu_batch<T: Copy + Default, const N: usize>(
    inputs: &[u32],
    evaluate: impl Fn(u32) -> T,
) -> Duration {
    let repeats = (4096 / inputs.len()).clamp(1, 256) as u32;
    let mut output = vec![T::default(); inputs.len()];
    let mut work = || {
        for (&input, result) in black_box(inputs).iter().zip(&mut output) {
            *result = evaluate(input);
        }
        black_box(&output);
    };
    work();
    let mut samples = [Duration::ZERO; N];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..repeats {
            work();
        }
        *sample = start.elapsed() / repeats;
    }
    median(samples)
}

fn median<const N: usize>(mut samples: [Duration; N]) -> Duration {
    samples.sort_unstable();
    samples[N / 2]
}

fn interpret(cells: &[[u32; 2]], mut value: u32) -> [u32; 3] {
    let mut registers = [0u32; 4];
    let mut pc = 0;
    for steps in 0..4096 {
        let Some(&[opcode, operand]) = cells.get(pc) else {
            return [3, value, steps];
        };
        pc += 1;
        match opcode {
            0 => return [0, value, steps + 1],
            1 => value = value.wrapping_add(operand),
            2 => value = value.wrapping_mul(operand),
            3 => {
                if value < 10 {
                    pc = operand as usize;
                }
            }
            4 => value = operand,
            5 => {
                if value == 0 {
                    pc = operand as usize;
                }
            }
            6 => pc = operand as usize,
            7 => value = value.wrapping_sub(operand),
            8 => value &= operand,
            9 if operand == 0 => return [6, value, steps + 1],
            9 => value /= operand,
            10..=13 => {
                let Some(register) = registers.get_mut(operand as usize) else {
                    return [5, value, steps + 1];
                };
                match opcode {
                    10 => value = *register,
                    11 => *register = value,
                    12 => value = value.wrapping_add(*register),
                    13 if *register == 0 => return [6, value, steps + 1],
                    13 => value %= *register,
                    _ => unreachable!(),
                }
            }
            _ => return [4, value, steps + 1],
        }
    }
    [1, value, 4096]
}
