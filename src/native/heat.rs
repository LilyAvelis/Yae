use crate::cuda::heat::{self, Options};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

pub fn view(path: &Path) -> Result<(), String> {
    const N: usize = 192;
    const WIDTH: usize = 256;
    const GUTTER: usize = 6;
    let initial: Vec<f32> = (0..WIDTH * WIDTH)
        .map(|i| {
            let x = (i % WIDTH) as f32 - WIDTH as f32 / 2.;
            let y = (i / WIDTH) as f32 - WIDTH as f32 / 2.;
            (-(x * x + y * y) / (2. * 10.0f32.powi(2))).exp()
        })
        .collect();
    let mut frames = vec![initial.clone()];
    for steps in [256, 768, 2048] {
        frames.push(heat::run(&initial, WIDTH, steps, options(true, None, false, 1))?.field);
    }
    let mut bytes = Vec::with_capacity(N * (frames.len() * (N + GUTTER) - GUTTER) * 3);
    let offset = (WIDTH - N) / 2;
    for y in offset..offset + N {
        for (index, frame) in frames.iter().enumerate() {
            if index > 0 {
                for _ in 0..GUTTER {
                    bytes.extend([5, 12, 17]);
                }
            }
            for &value in &frame[y * WIDTH + offset..y * WIDTH + offset + N] {
                bytes.extend(heat_color(value));
            }
        }
    }
    let width = frames.len() * (N + GUTTER) - GUTTER;
    let file = File::create_new(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut w = BufWriter::new(file);
    write!(w, "P6\n{width} {N}\n255\n")
        .and_then(|()| w.write_all(&bytes))
        .and_then(|()| w.flush())
        .map_err(|error| error.to_string())?;
    println!("heat frames 0, 256, 768, 2048: {}", path.display());
    Ok(())
}

fn heat_color(value: f32) -> [u8; 3] {
    const COLORS: [[u8; 3]; 5] = [
        [13, 22, 37],
        [86, 31, 122],
        [183, 49, 84],
        [249, 135, 45],
        [255, 242, 174],
    ];
    // Shared square-root scale makes small temperature changes visible in later frames.
    let index = value.clamp(0., 1.).sqrt() * 4.;
    let lo = (index as usize).min(3);
    let blend = index - lo as f32;
    std::array::from_fn(|channel| {
        (f32::from(COLORS[lo][channel]) * (1. - blend) + f32::from(COLORS[lo + 1][channel]) * blend)
            .round() as u8
    })
}

pub fn run(pair: Option<(usize, usize)>) -> Result<(), String> {
    if let Some((n, steps)) = pair
        && (!(32..=8192).contains(&n) || !n.is_power_of_two() || !(1..=8192).contains(&steps))
    {
        return Err("Expected a power-of-two width 32..8192 and 1..8192 steps".into());
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| error.to_string())?;
    check_accuracy()?;
    let defaults = [
        (1024, 256),
        (1024, 1024),
        (4096, 256),
        (4096, 1024),
        (8192, 256),
        (8192, 1024),
    ];
    let pairs = pair
        .as_ref()
        .map_or(defaults.as_slice(), std::slice::from_ref);
    println!(
        "width\tsteps\tcpu_1_ms\tcpu_{threads}_ms\tcuda_gpu_ms\tyae_gpu_ms\tcuda_resident_ms\tyae_resident_ms\tcuda_transfer_ms\tyae_transfer_ms\tcuda_first_ms\tyae_first_ms\tmax_error"
    );
    for &(n, steps) in pairs {
        let (kx, ky) = ((n / 128).max(1), (n / 256).max(1));
        let initial_fp64 = mode(n, kx, ky);
        let initial: Vec<_> = initial_fp64.iter().map(|&value| value as f32).collect();
        let gain = amplification(n, kx, ky).powi(steps as i32);
        let repeats = if n >= 4096 { 2 } else { 3 };

        let (one, single_ms) = cpu(&initial, n, steps, None);
        let (many, threads_ms) = cpu(&initial, n, steps, Some(&pool));
        if one != many {
            return Err(format!("CPU variants differ at {n}², {steps} steps"));
        }
        drop(many);
        let linear = heat::run(&initial, n, steps, options(false, None, false, repeats))?;
        let tiled = heat::run(&initial, n, steps, options(true, None, false, repeats))?;
        let compare = one
            .iter()
            .zip(&linear.field)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0., f32::max);
        let error = error_to_mode(&tiled.field, &initial_fp64, gain);
        if compare > 1e-5 || error > 1e-5 || linear.field != tiled.field {
            return Err(format!(
                "Heat mismatch at {n}², {steps}: CPU/CUDA {compare}, analytic {error}"
            ));
        }
        println!(
            "{n}\t{steps}\t{single_ms:.3}\t{threads_ms:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{error:.3e}",
            linear.gpu_ms,
            tiled.gpu_ms,
            linear.resident_ms,
            tiled.resident_ms,
            linear.transfer_ms,
            tiled.transfer_ms,
            linear.first_ms,
            tiled.first_ms
        );

        if pair.is_some() || (n == 4096 && steps == 256) {
            let counts = pipeline(&initial, n, steps, &linear.field)?;
            println!(
                "pipeline {n} {steps}: {} above 0.2; GPU ms linear split {:.3}, linear fused {:.3}, tiled split {:.3}, tiled fused {:.3}",
                counts.0, counts.1[0], counts.1[1], counts.1[2], counts.1[3]
            );
        }
    }
    Ok(())
}

fn options(tiled: bool, threshold: Option<f32>, fuse: bool, repeats: usize) -> Options {
    Options {
        tiled,
        threshold,
        fuse,
        repeats,
    }
}

fn pipeline(
    initial: &[f32],
    n: usize,
    steps: usize,
    expected: &[f32],
) -> Result<(u32, [f64; 4]), String> {
    let threshold = 0.2;
    let count = expected.iter().filter(|&&value| value > threshold).count() as u32;
    let stages = [(false, false), (false, true), (true, false), (true, true)];
    let mut times = [0.; 4];
    for ((tiled, fused), time) in stages.into_iter().zip(&mut times) {
        let report = heat::run(initial, n, steps, options(tiled, Some(threshold), fused, 3))?;
        if report.above != Some(count) || report.field != expected {
            return Err("Heat threshold pipeline differs from CPU count or full heat field".into());
        }
        *time = report.gpu_ms;
    }
    Ok((count, times))
}

fn mode(n: usize, kx: usize, ky: usize) -> Vec<f64> {
    let x: Vec<_> = (0..n)
        .map(|i| (TAU * kx as f64 * i as f64 / n as f64).sin())
        .collect();
    let y: Vec<_> = (0..n)
        .map(|i| (TAU * ky as f64 * i as f64 / n as f64).cos())
        .collect();
    y.into_iter()
        .flat_map(|y| x.iter().map(move |&x| x * y))
        .collect()
}

fn amplification(n: usize, kx: usize, ky: usize) -> f64 {
    let sine = |k| (PI * k as f64 / n as f64).sin().powi(2);
    1. - 0.5 * (sine(kx) + sine(ky))
}

fn error_to_mode(data: &[f32], initial: &[f64], gain: f64) -> f64 {
    data.iter()
        .zip(initial)
        .map(|(&a, &b)| (a as f64 - b * gain).abs())
        .fold(0., f64::max)
}

fn check_accuracy() -> Result<(), String> {
    let mut previous = None;
    for n in [64usize, 128, 256] {
        let steps = n * n / 32;
        let expected = mode(n, 1, 2);
        let initial: Vec<_> = expected.iter().map(|&value| value as f32).collect();
        let gain = amplification(n, 1, 2).powi(steps as i32);
        let continuous = (-20. * PI.powi(2) / 256.).exp();
        let cpu_fp64 = cpu64(&expected, n, steps);
        let fp64_error = cpu_fp64
            .iter()
            .zip(&expected)
            .map(|(&actual, &initial)| (actual - initial * gain).abs())
            .fold(0., f64::max);
        let truncation = cpu_fp64
            .iter()
            .zip(&expected)
            .map(|(&actual, &initial)| (actual - initial * continuous).abs())
            .fold(0., f64::max);
        let (cpu_fp32, _) = cpu(&initial, n, steps, None);
        let cpu_error = error_to_mode(&cpu_fp32, &expected, gain);
        let linear = heat::run(&initial, n, steps, options(false, None, false, 1))?;
        let tiled = heat::run(&initial, n, steps, options(true, None, false, 1))?;
        let error = error_to_mode(&tiled.field, &expected, gain);
        if fp64_error > 1e-10
            || cpu_error > 1e-5
            || error > 1e-5
            || linear.field != tiled.field
            || previous.is_some_and(|last: f64| !(3.8..=4.2).contains(&(last / truncation)))
        {
            return Err(format!(
                "Heat analytic check failed at {n}²: FP64 {fp64_error}, CPU32 {cpu_error}, GPU32 {error}, discretization {truncation}"
            ));
        }
        println!(
            "analytic {n}^2 {steps} steps: CPU64/discrete {fp64_error:.3e}, GPU32/discrete {error:.3e}, discretization {truncation:.3e}"
        );
        previous = Some(truncation);
    }

    let n = 32;
    let mut corner = vec![0.; n * n];
    corner[0] = 1.;
    let flat = vec![3.; n * n];
    for tiled in [false, true] {
        let one = heat::run(&corner, n, 1, options(tiled, None, false, 1))?;
        let mut answer = vec![0.; n * n];
        answer[0] = 0.5;
        for index in [1, n - 1, n, n * (n - 1)] {
            answer[index] = 0.125;
        }
        if one.field != answer {
            return Err("Periodic corner impulse did not reach its four neighbors".into());
        }
        let end = heat::run(&corner, n, 128, options(tiled, None, false, 1))?;
        let sum: f64 = end.field.iter().copied().map(f64::from).sum();
        if (sum - 1.).abs() > 1e-5 || end.field.iter().any(|value| !(0.0..=1.0).contains(value)) {
            return Err("Heat conservation or maximum principle failed".into());
        }
        let constant = heat::run(&flat, n, 128, options(tiled, None, false, 1))?;
        if constant.field != flat {
            return Err("Constant heat field changed".into());
        }
    }
    println!("corner, constant field, mass and maximum principle: verified");
    Ok(())
}

fn row(src: &[f32], dst: &mut [f32], y: usize, n: usize) {
    let up = (y.wrapping_sub(1) & (n - 1)) * n;
    let down = ((y + 1) & (n - 1)) * n;
    let same = &src[y * n..(y + 1) * n];
    let above = &src[up..up + n];
    let below = &src[down..down + n];
    let cell = |left, center, right, up, down| 0.5 * center + 0.125 * (left + right + up + down);
    dst[0] = cell(same[n - 1], same[0], same[1], above[0], below[0]);
    for ((out, window), (&up, &down)) in dst[1..n - 1]
        .iter_mut()
        .zip(same.windows(3))
        .zip(above[1..n - 1].iter().zip(&below[1..n - 1]))
    {
        *out = cell(window[0], window[1], window[2], up, down);
    }
    let last = n - 1;
    dst[last] = cell(
        same[last - 1],
        same[last],
        same[0],
        above[last],
        below[last],
    );
}

fn cpu(
    initial: &[f32],
    n: usize,
    steps: usize,
    pool: Option<&rayon::ThreadPool>,
) -> (Vec<f32>, f64) {
    let mut src = initial.to_vec();
    let mut dst = vec![0.; initial.len()];
    let start = Instant::now();
    if let Some(pool) = pool {
        pool.install(|| {
            for _ in 0..steps {
                dst.par_chunks_exact_mut(n)
                    .enumerate()
                    .for_each(|(y, dst)| row(&src, dst, y, n));
                std::mem::swap(&mut src, &mut dst);
            }
        });
    } else {
        for _ in 0..steps {
            for (y, dst) in dst.chunks_exact_mut(n).enumerate() {
                row(&src, dst, y, n);
            }
            std::mem::swap(&mut src, &mut dst);
        }
    }
    (src, start.elapsed().as_secs_f64() * 1000.)
}

fn cpu64(initial: &[f64], n: usize, steps: usize) -> Vec<f64> {
    let mut current = initial.to_vec();
    let mut next = vec![0.; initial.len()];
    let mask = n - 1;
    for _ in 0..steps {
        for (i, output) in next.iter_mut().enumerate() {
            let (x, y) = (i % n, i / n);
            let up = current[(y.wrapping_sub(1) & mask) * n + x];
            let down = current[((y + 1) & mask) * n + x];
            let left = current[y * n + (x.wrapping_sub(1) & mask)];
            let right = current[y * n + ((x + 1) & mask)];
            *output = current[i] + (up + down + left + right - 4. * current[i]) / 8.;
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}
