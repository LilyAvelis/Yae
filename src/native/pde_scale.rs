use super::*;
use rayon::prelude::*;

const TRIALS: usize = 3;
const SIZES: [usize; 6] = [32, 64, 128, 256, 512, 1024];

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[derive(Default)]
struct Timings(Vec<f64>);

impl Timings {
    fn add(&mut self, trial: usize, time: f64) {
        if trial != 0 {
            self.0.push(time);
        }
    }

    fn stats(&mut self) -> String {
        self.0.sort_by(f64::total_cmp);
        format!("{:.4} [{:.4}, {:.4}]", self.0[1], self.0[0], self.0[2])
    }
}

#[derive(Default)]
struct ScaleTimes {
    cpu: Timings,
    parallel: Timings,
    warm: Timings,
    resident: Timings,
}

impl ScaleTimes {
    fn report(&mut self, parallel: bool) -> String {
        let cpu = self.cpu.stats();
        let parallel = if parallel {
            format!(", CPU FP32 Rayon {}", self.parallel.stats())
        } else {
            String::new()
        };
        format!(
            "CPU FP32 serial {cpu}{parallel}, Yae warm {}, Yae resident {}",
            self.warm.stats(),
            self.resident.stats()
        )
    }
}

struct Periodic {
    n: usize,
    before: Vec<usize>,
    after: Vec<usize>,
}

impl Periodic {
    fn new(n: usize) -> Self {
        Self {
            n,
            before: (0..n).map(|x| (x + n - 1) % n).collect(),
            after: (0..n).map(|x| (x + 1) % n).collect(),
        }
    }

    fn row<'a>(&self, input: &'a [f32], y: usize) -> &'a [f32] {
        let start = y * self.n;
        &input[start..start + self.n]
    }

    fn stencil<'a>(&self, input: &'a [f32], y: usize) -> [&'a [f32]; 3] {
        [
            self.row(input, self.before[y]),
            self.row(input, y),
            self.row(input, self.after[y]),
        ]
    }

    fn sum(&self, [above, row, below]: [&[f32]; 3], x: usize) -> f32 {
        row[self.before[x]] + row[self.after[x]] + above[x] + below[x]
    }

    fn rows(
        &self,
        output: &mut [f32],
        parallel: bool,
        apply: impl Fn(usize, &mut [f32]) + Sync + Send,
    ) {
        if parallel {
            output
                .par_chunks_exact_mut(self.n)
                .enumerate()
                .for_each(|(y, row)| apply(y, row));
        } else {
            output
                .chunks_exact_mut(self.n)
                .enumerate()
                .for_each(|(y, row)| apply(y, row));
        }
    }

    fn row_pairs(
        &self,
        [u, v]: &mut [Vec<f32>; 2],
        parallel: bool,
        apply: impl Fn(usize, &mut [f32], &mut [f32]) + Sync + Send,
    ) {
        if parallel {
            u.par_chunks_exact_mut(self.n)
                .zip(v.par_chunks_exact_mut(self.n))
                .enumerate()
                .for_each(|(y, (u, v))| apply(y, u, v));
        } else {
            u.chunks_exact_mut(self.n)
                .zip(v.chunks_exact_mut(self.n))
                .enumerate()
                .for_each(|(y, (u, v))| apply(y, u, v));
        }
    }
}

fn wave_f32(seed: &[f32], first: &[f32], n: usize, steps: usize, parallel: bool) -> [Vec<f32>; 2] {
    let grid = Periodic::new(n);
    let mut previous = seed.to_vec();
    let mut current = first.to_vec();
    for _ in 1..steps {
        grid.rows(&mut previous, parallel, |y, output| {
            let rows = grid.stencil(&current, y);
            for (x, out) in output.iter_mut().enumerate() {
                *out = rows[1][x] + 0.25 * grid.sum(rows, x) - *out;
            }
        });
        std::mem::swap(&mut previous, &mut current);
    }
    [current, previous]
}

fn abs_error(field: &[f32], reference: &[f64]) -> f64 {
    field
        .iter()
        .zip(reference)
        .try_fold(0.0f64, |max, (&x, &y)| {
            let gap = (f64::from(x) - y).abs();
            gap.is_finite().then_some(max.max(gap))
        })
        .unwrap_or(f64::INFINITY)
}

fn paired_abs(field: &[Vec<f32>; 2], reference: &[Vec<f64>; 2]) -> f64 {
    abs_error(&field[0], &reference[0]).max(abs_error(&field[1], &reference[1]))
}

fn wave_scale(gpu: &Session<'_>, pool: &rayon::ThreadPool) -> Result<(), String> {
    let steps = 129;
    for n in SIZES {
        let wave_number = [(n / 64).max(1), n / 32];
        let [kx, ky] = wave_number.map(|k| TAU * k as f64 / n as f64);
        let theta = (1.0 - 0.5 * ((kx * 0.5).sin().powi(2) + (ky * 0.5).sin().powi(2))).acos();
        let exact: Vec<_> = (0..n * n)
            .map(|i| (kx * (i % n) as f64).sin() * (ky * (i / n) as f64).cos())
            .collect();
        let seed = as_f32(&exact);
        let first = as_f32(&exact.iter().map(|p| p * theta.cos()).collect::<Vec<_>>());
        let reference = [steps, steps - 1].map(|level| {
            exact
                .iter()
                .map(|p| p * (theta * level as f64).cos())
                .collect()
        });
        let mut times = ScaleTimes::default();
        let mut worst = 0.0f64;
        for trial in 0..=TRIALS {
            let begin = Instant::now();
            let scalar = wave_f32(&seed, &first, n, steps, false);
            times.cpu.add(trial, milliseconds(begin));
            let begin = Instant::now();
            let multi = pool.install(|| wave_f32(&seed, &first, n, steps, true));
            times.parallel.add(trial, milliseconds(begin));
            let begin = Instant::now();
            let (current, previous, resident) = wave_gpu_f32(gpu, &seed, &first, n, steps, false)?;
            times.warm.add(trial, milliseconds(begin));
            times.resident.add(trial, resident);
            for result in [scalar, multi, [current, previous]] {
                let gap = paired_abs(&result, &reference);
                expect("scaled wave Fourier mode", gap, 8e-5)?;
                worst = worst.max(gap);
            }
        }
        println!(
            "scale wave n={n} grid {n}x{n} cells, 128 updates, two fields out: {}; max Fourier error {worst:.3e}; {} device bytes",
            times.report(true),
            8 * n * n
        );
    }
    Ok(())
}

fn gray_f32(seed: &[Vec<f32>; 2], n: usize, steps: usize, parallel: bool) -> [Vec<f32>; 2] {
    let grid = Periodic::new(n);
    let mut field = seed.clone();
    let mut next = [vec![0.0; n * n], vec![0.0; n * n]];
    for _ in 0..steps {
        grid.row_pairs(&mut next, parallel, |y, u, v| {
            let a = grid.stencil(&field[0], y);
            let b = grid.stencil(&field[1], y);
            for x in 0..n {
                let (cu, cv) = (a[1][x], b[1][x]);
                let uvv = cu * cv * cv;
                u[x] = cu + 0.25 * (0.16 * (grid.sum(a, x) - 4.0 * cu) - uvv + 0.035 * (1.0 - cu));
                v[x] = cv + 0.25 * (0.08 * (grid.sum(b, x) - 4.0 * cv) + uvv - 0.1 * cv);
            }
        });
        std::mem::swap(&mut field, &mut next);
    }
    field
}

fn gray_scale(gpu: &Session<'_>, pool: &rayon::ThreadPool) -> Result<(), String> {
    let steps = 128;
    for n in SIZES {
        let mut initial = [vec![1.0; n * n], vec![0.0; n * n]];
        let [u, v] = &mut initial;
        for y in 0..n {
            for x in 0..n {
                if (12..20).contains(&(x % 32)) && (12..20).contains(&(y % 32)) {
                    u[y * n + x] = 0.5;
                    v[y * n + x] = 0.25;
                }
            }
        }
        let seed = initial.each_ref().map(|x| as_f32(x));
        let reference = gray_cpu(&initial, n, steps, 0.25, 0.035, 0.065);
        let mut times = ScaleTimes::default();
        let mut worst = 0.0f64;
        for trial in 0..=TRIALS {
            let begin = Instant::now();
            let scalar = gray_f32(&seed, n, steps, false);
            times.cpu.add(trial, milliseconds(begin));
            let begin = Instant::now();
            let multi = pool.install(|| gray_f32(&seed, n, steps, true));
            times.parallel.add(trial, milliseconds(begin));
            let begin = Instant::now();
            let (actual, resident) =
                gray_gpu_f32(gpu, &seed, n, steps, [0.25, 0.035, 0.065], false)?;
            times.warm.add(trial, milliseconds(begin));
            times.resident.add(trial, resident);
            for result in [scalar, multi, actual] {
                let gap = paired_abs(&result, &reference);
                expect("scaled Gray–Scott vs FP64", gap, 2e-5)?;
                if result.iter().flatten().any(|&v| !(0.0..=1.01).contains(&v)) {
                    return Err("scaled Gray–Scott outside expected finite range".into());
                }
                worst = worst.max(gap);
            }
        }
        println!(
            "scale Gray–Scott n={n} grid {n}x{n} cells, {steps} steps, U and V out: {}; max FP64 error {worst:.3e}; {} device bytes",
            times.report(true),
            16 * n * n
        );
    }
    Ok(())
}

struct CpuLevel {
    n: usize,
    u: Vec<f32>,
    scratch: Vec<f32>,
    rhs: Vec<f32>,
    residual: Vec<f32>,
}

const PARALLEL_POISSON_MIN: usize = 257;

fn interior_rows(
    field: &mut [f32],
    n: usize,
    parallel: bool,
    update: impl Fn(usize, &mut [f32]) + Sync + Send,
) {
    let interior = &mut field[n..n * (n - 1)];
    if parallel && n >= PARALLEL_POISSON_MIN {
        interior
            .par_chunks_exact_mut(n)
            .with_min_len(8)
            .enumerate()
            .for_each(|(row, values)| update(row + 1, values));
    } else {
        interior
            .chunks_exact_mut(n)
            .enumerate()
            .for_each(|(row, values)| update(row + 1, values));
    }
}

fn cpu_smooth(level: &mut CpuLevel, steps: usize, weight: f32, parallel: bool) {
    let n = level.n;
    for _ in 0..steps {
        let u = &level.u;
        let rhs = &level.rhs;
        interior_rows(&mut level.scratch, n, parallel, |y, row| {
            for (x, out) in row.iter_mut().enumerate().skip(1).take(n - 2) {
                let i = y * n + x;
                *out = (1.0 - weight) * u[i]
                    + 0.25 * weight * (rhs[i] + u[i - 1] + u[i + 1] + u[i - n] + u[i + n]);
            }
        });
        std::mem::swap(&mut level.u, &mut level.scratch);
    }
}

fn cpu_cycle(levels: &mut [CpuLevel], parallel: bool) {
    let (fine, tail) = levels.split_first_mut().expect("has finest level");
    let Some(coarse) = tail.first_mut() else {
        cpu_smooth(fine, 1, 1.0, parallel);
        return;
    };
    cpu_smooth(fine, 2, 2.0 / 3.0, parallel);
    let n = fine.n;
    let u = &fine.u;
    let f = &fine.rhs;
    interior_rows(&mut fine.residual, n, parallel, |y, row| {
        for (x, out) in row.iter_mut().enumerate().skip(1).take(n - 2) {
            let i = y * n + x;
            *out = f[i] - (4.0 * u[i] - (u[i - 1] + u[i + 1] + u[i - n] + u[i + n]));
        }
    });
    let m = coarse.n;
    let r = &fine.residual;
    interior_rows(&mut coarse.rhs, m, parallel, |y, row| {
        for (x, out) in row.iter_mut().enumerate().skip(1).take(m - 2) {
            let i = 2 * (y * n + x);
            *out = r[i]
                + 0.5 * (r[i - 1] + r[i + 1] + r[i - n] + r[i + n])
                + 0.25 * (r[i - n - 1] + r[i - n + 1] + r[i + n - 1] + r[i + n + 1]);
        }
    });
    coarse.u.fill(0.0);
    cpu_cycle(tail, parallel);
    let coarse = &tail[0].u;
    interior_rows(&mut fine.u, n, parallel, |y, row| {
        for (x, out) in row.iter_mut().enumerate().skip(1).take(n - 2) {
            let i = (y / 2) * m + x / 2;
            let (dx, dy) = (x % 2, (y % 2) * m);
            *out += 0.25 * (coarse[i] + coarse[i + dx] + coarse[i + dy] + coarse[i + dy + dx]);
        }
    });
    cpu_smooth(fine, 2, 2.0 / 3.0, parallel);
}
fn sizes(n: usize) -> Vec<usize> {
    std::iter::successors(Some(n), |&n| (n > 3).then_some(n.div_ceil(2))).collect()
}

const POISSON_STOP: f64 = 3e-4;

#[derive(Clone, Copy)]
struct PoissonStats {
    cycles: usize,
    residual: f64,
}

fn cpu_residual(n: usize, values: &[f32], rhs: &[f32], rhs_norm: f64, parallel: bool) -> f64 {
    // Accumulate the residual in FP64, matching the device reduction.
    let row_total = |y| {
        (1..n - 1)
            .map(|x| {
                let i = y * n + x;
                let residual = f64::from(rhs[i])
                    + f64::from(values[i - 1])
                    + f64::from(values[i + 1])
                    + f64::from(values[i - n])
                    + f64::from(values[i + n])
                    - 4.0 * f64::from(values[i]);
                residual * residual
            })
            .sum::<f64>()
    };
    let total = if parallel && n >= PARALLEL_POISSON_MIN {
        (1..n - 1)
            .into_par_iter()
            .with_min_len(8)
            .map(row_total)
            .sum::<f64>()
    } else {
        (1..n - 1).map(row_total).sum::<f64>()
    };
    total.sqrt() / rhs_norm
}
fn poisson_f32(
    n: usize,
    rhs: &[f32],
    rhs_norm: f64,
    parallel: bool,
) -> Result<(Vec<f32>, PoissonStats), String> {
    let mut levels: Vec<_> = sizes(n)
        .into_iter()
        .map(|n| CpuLevel {
            n,
            u: vec![0.0; n * n],
            scratch: vec![0.0; n * n],
            rhs: vec![0.0; n * n],
            residual: vec![0.0; n * n],
        })
        .collect();
    levels[0].rhs.copy_from_slice(rhs);
    for cycles in 1..=32 {
        cpu_cycle(&mut levels, parallel);
        let residual = cpu_residual(n, &levels[0].u, rhs, rhs_norm, parallel);
        if residual <= POISSON_STOP {
            return Ok((
                std::mem::take(&mut levels[0].u),
                PoissonStats { cycles, residual },
            ));
        }
    }
    Err(format!(
        "CPU FP32 multigrid did not converge on {n} after 32 cycles"
    ))
}

type DevicePoisson = (Vec<f32>, PoissonStats, [f64; 2], usize);

fn poisson_device(
    gpu: &Session<'_>,
    n: usize,
    rhs: &[f32],
    rhs_norm: f64,
    device_finish: bool,
) -> Result<DevicePoisson, String> {
    let begin = Instant::now();
    let solver = Multigrid {
        gpu,
        jacobi: gpu.kernel(c"jacobi")?,
        clear: gpu.kernel(c"clear")?,
        residual: gpu.kernel(c"residual")?,
        restrict: gpu.kernel(c"restrict_residual")?,
        prolongate: gpu.kernel(c"prolongate")?,
    };
    let residual_norm = gpu.kernel(c"residual_norm")?;
    let final_norm = gpu.kernel(c"residual_norm_finish")?;
    let blocks = (n * n).div_ceil(128).min(128);
    let partials = gpu.allocate::<f64>(blocks)?;
    let scalar = gpu.allocate::<f64>(1)?;
    let mut host_partials = vec![0.0; if device_finish { 1 } else { blocks }];
    let mut levels = Vec::new();
    let mut bytes = (blocks + 1) * size_of::<f64>();
    for width in sizes(n) {
        let fine = levels.is_empty();
        levels.push(Level {
            n: width,
            u: gpu.allocate(width * width)?,
            next: gpu.allocate(width * width)?,
            rhs: if fine {
                gpu.upload(rhs)?
            } else {
                gpu.allocate(width * width)?
            },
            residual: if width > 3 {
                Some(gpu.allocate(width * width)?)
            } else {
                None
            },
        });
        bytes += 4 * width * width * (3 + usize::from(width > 3));
    }
    let zero = vec![0.0; n * n];
    gpu.write(&levels[0].u, &zero)?;
    for cycles in 1..=32 {
        solver.cycle(&mut levels)?;
        launch!(
            gpu,
            residual_norm,
            128 * blocks,
            levels[0].u.address(),
            levels[0].rhs.address(),
            partials.address(),
            n as i32
        )?;
        if device_finish {
            launch!(
                gpu,
                final_norm,
                128,
                partials.address(),
                blocks as i32,
                scalar.address()
            )?;
            gpu.download_into(&scalar, &mut host_partials)?;
        } else {
            gpu.download_into(&partials, &mut host_partials)?;
        }
        let residual = host_partials.iter().sum::<f64>().sqrt() / rhs_norm;
        if residual <= POISSON_STOP {
            let result = gpu.download(&levels[0].u)?;
            let warm_ms = milliseconds(begin);
            if device_finish {
                return Ok((
                    result,
                    PoissonStats { cycles, residual },
                    [warm_ms, 0.0],
                    bytes,
                ));
            }
            gpu.write(&levels[0].u, &zero)?;
            let begin = Instant::now();
            for _ in 0..cycles {
                solver.cycle(&mut levels)?;
            }
            gpu.sync()?;
            let replay_ms = milliseconds(begin);
            if gpu.download(&levels[0].u)? != result {
                return Err("Poisson resident replay differs from checked solution".into());
            }
            return Ok((
                result,
                PoissonStats { cycles, residual },
                [warm_ms, replay_ms],
                bytes,
            ));
        }
    }
    Err(format!(
        "GPU FP32 multigrid did not converge on {n} after 32 cycles"
    ))
}

fn poisson_scale(gpu: &Session<'_>, pool: &rayon::ThreadPool) -> Result<(), String> {
    // Two fixed modes give a meaningful FP32 residual through the finest mesh.
    for n in [33, 65, 129, 257, 513, 1025] {
        let problem = PoissonProblem::modes(n, [5.0, 7.0], [12.0, 4.0]);
        let rhs = as_f32(&problem.rhs);
        let rhs_norm = rhs
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let mut times = ScaleTimes::default();
        let mut scalar_times = Timings::default();
        let mut final_reduction_difference = 0.0f64;
        let mut statistics = [PoissonStats {
            cycles: 0,
            residual: 0.0,
        }; 2];
        let mut errors = [0.0; 2];
        let mut bytes = 0;
        for trial in 0..=TRIALS {
            let begin = Instant::now();
            let (cpu_result, cpu) = poisson_f32(n, &rhs, rhs_norm, false)?;
            times.cpu.add(trial, milliseconds(begin));
            if n >= PARALLEL_POISSON_MIN {
                let begin = Instant::now();
                let (result, checked) = pool.install(|| poisson_f32(n, &rhs, rhs_norm, true))?;
                times.parallel.add(trial, milliseconds(begin));
                if result != cpu_result || checked.cycles != cpu.cycles {
                    return Err("scaled Poisson serial/Rayon mismatch".into());
                }
            }
            let solve = |device_finish| poisson_device(gpu, n, &rhs, rhs_norm, device_finish);
            let (with_partials, with_scalar) = if trial % 2 == 0 {
                (solve(false)?, solve(true)?)
            } else {
                let scalar_first = solve(true)?;
                (solve(false)?, scalar_first)
            };
            let (gpu_result, device, [warm, resident], memory) = with_partials;
            let (scalar_result, scalar_stats, [scalar_warm, _], _) = with_scalar;
            times.warm.add(trial, warm);
            times.resident.add(trial, resident);
            scalar_times.add(trial, scalar_warm);
            if gpu_result != scalar_result || device.cycles != scalar_stats.cycles {
                return Err("Poisson residual reductions changed the accepted GPU solution".into());
            }
            let reduction_difference = (device.residual - scalar_stats.residual).abs();
            expect(
                "Poisson host/GPU final residual reduction",
                reduction_difference,
                1e-10,
            )?;
            final_reduction_difference = final_reduction_difference.max(reduction_difference);
            let checked = cpu_residual(n, &gpu_result, &rhs, rhs_norm, false);
            expect(
                "scaled Poisson device reduction vs independent CPU residual",
                (checked - device.residual).abs(),
                1e-10,
            )?;
            statistics = [cpu, device];
            for (i, field) in [cpu_result, gpu_result].into_iter().enumerate() {
                let exact_error = norm(&error(&as_f64(field), &problem.exact)) / problem.exact_norm;
                expect(
                    "scaled Poisson manufactured solution",
                    exact_error,
                    SOLUTION_LIMIT,
                )?;
                errors[i] = exact_error;
            }
            bytes = memory;
        }
        let [cpu, device] = statistics;
        println!(
            "scale Poisson n={n} grid {n}x{n} nodes, same V-cycle / stop at rel residual {POISSON_STOP:.0e}: {}; CPU/GPU cycles {}/{}, rel residual {:.3e}/{:.3e}, rel solution error {:.3e}/{:.3e}; {bytes} device bytes",
            times.report(n >= PARALLEL_POISSON_MIN),
            cpu.cycles,
            device.cycles,
            cpu.residual,
            device.residual,
            errors[0],
            errors[1]
        );
        let partial_bytes = (n * n).div_ceil(128).min(128) * size_of::<f64>();
        println!(
            "Poisson residual A/B n={n} cycles={} warm host final sum {} ms ({partial_bytes} B/check) vs GPU final sum {} ms (8 B/check); residual difference {final_reduction_difference:.3e}; full solutions bitwise equal",
            device.cycles,
            times.warm.stats(),
            scalar_times.stats()
        );
    }
    Ok(())
}

fn bilinear_f32(grid: &Periodic, field: &[f32], x: f32, y: f32) -> f32 {
    let a = x.floor();
    let b = y.floor();
    let dx = x - a;
    let dy = y - b;
    // Sizes in this suite are powers of two and sampling stays within one cell of the domain.
    let mask = grid.n - 1;
    let ix = (a as i32 as usize) & mask;
    let iy = (b as i32 as usize) & mask;
    let next = grid.after[ix];
    let row = grid.row(field, iy);
    let below = grid.row(field, grid.after[iy]);
    let p = row[ix] * (1.0 - dx) + row[next] * dx;
    let q = below[ix] * (1.0 - dx) + below[next] * dx;
    p * (1.0 - dy) + q * dy
}

fn mac_f32(
    seed: &[Vec<f32>; 2],
    n: usize,
    steps: usize,
    coefficients: [f32; 2],
    pressure_steps: usize,
    parallel: bool,
) -> [Vec<f32>; 2] {
    let grid = Periodic::new(n);
    let [tau, r] = coefficients;
    let mut field = seed.clone();
    let mut advected = [vec![0.0; n * n], vec![0.0; n * n]];
    let mut rhs = vec![0.0; n * n];
    let mut pressure = rhs.clone();
    let mut next = rhs.clone();
    for _ in 0..steps {
        let [u, v] = &field;
        grid.row_pairs(&mut advected, parallel, |y, a, b| {
            for x in 0..n {
                let i = y * n + x;
                let (x0, y0) = (x as f32, y as f32);
                let vy = bilinear_f32(&grid, v, x0 - 0.5, y0 + 0.5);
                let ux = bilinear_f32(&grid, u, x0 + 0.5, y0 - 0.5);
                a[x] = bilinear_f32(&grid, u, x0 - tau * u[i], y0 - tau * vy);
                b[x] = bilinear_f32(&grid, v, x0 - tau * ux, y0 - tau * v[i]);
            }
        });
        grid.row_pairs(&mut field, parallel, |y, u, v| {
            let a = grid.stencil(&advected[0], y);
            let b = grid.stencil(&advected[1], y);
            for x in 0..n {
                u[x] = (1.0 - 4.0 * r) * a[1][x] + r * grid.sum(a, x);
                v[x] = (1.0 - 4.0 * r) * b[1][x] + r * grid.sum(b, x);
            }
        });
        let [u, v] = &field;
        grid.rows(&mut rhs, parallel, |y, row| {
            let u = grid.row(u, y);
            let bottom = grid.row(v, grid.after[y]);
            let v = grid.row(v, y);
            for (x, out) in row.iter_mut().enumerate() {
                *out = -((u[grid.after[x]] - u[x]) + (bottom[x] - v[x]));
            }
        });
        pressure.fill(0.0);
        const WEIGHT: f32 = 2.0 / 3.0;
        for _ in 0..pressure_steps {
            grid.rows(&mut next, parallel, |y, output| {
                let p = grid.stencil(&pressure, y);
                let rhs = grid.row(&rhs, y);
                for (x, out) in output.iter_mut().enumerate() {
                    *out = (1.0 - WEIGHT) * p[1][x] + 0.25 * WEIGHT * (rhs[x] + grid.sum(p, x));
                }
            });
            std::mem::swap(&mut pressure, &mut next);
        }
        grid.row_pairs(&mut field, parallel, |y, u, v| {
            let p = grid.row(&pressure, y);
            let above = grid.row(&pressure, grid.before[y]);
            for x in 0..n {
                u[x] -= p[x] - p[grid.before[x]];
                v[x] -= p[x] - above[x];
            }
        });
    }
    field
}

fn mac_scale(gpu: &Session<'_>, pool: &rayon::ThreadPool) -> Result<(), String> {
    const PERIOD: usize = 32;
    const STEPS: usize = 4;
    const PRESSURE: usize = 256;
    const DT: f32 = 0.125;
    const VISCOSITY: f32 = 0.01;
    let mode = taylor_green(PERIOD, 1.0);
    let k = TAU / PERIOD as f64;
    let amplitude = (-2.0 * k * k * f64::from(VISCOSITY) * f64::from(DT) * STEPS as f64).exp();
    for n in [32, 64, 128, 256] {
        let exact = mode.each_ref().map(|v| {
            (0..n * n)
                .map(|i| v[((i / n) % PERIOD) * PERIOD + (i % n) % PERIOD])
                .collect::<Vec<_>>()
        });
        let seed = exact.each_ref().map(|v| as_f32(v));
        let reference = exact.map(|v| v.into_iter().map(|u| u * amplitude).collect::<Vec<_>>());
        let coefficients = [DT, VISCOSITY * DT];
        let mut times = ScaleTimes::default();
        let mut worst: f64 = 0.0;
        let mut divergence_ratio: f64 = 0.0;
        let mut parity: f64 = 0.0;
        for trial in 0..=TRIALS {
            let begin = Instant::now();
            let scalar = mac_f32(&seed, n, STEPS, coefficients, PRESSURE, false);
            times.cpu.add(trial, milliseconds(begin));
            let begin = Instant::now();
            let parallel = pool.install(|| mac_f32(&seed, n, STEPS, coefficients, PRESSURE, true));
            times.parallel.add(trial, milliseconds(begin));
            if scalar != parallel {
                return Err("scaled MAC serial/Rayon mismatch".into());
            }
            let begin = Instant::now();
            let (actual, resident) = fluid_gpu_f32(gpu, &seed, n, STEPS, coefficients, PRESSURE)?;
            times.warm.add(trial, milliseconds(begin));
            times.resident.add(trial, resident);
            let scalar = scalar.map(as_f64);
            let actual = actual.map(as_f64);
            let gap = vector_error(&actual, &scalar) / vector_norm(&scalar);
            expect("scaled MAC CPU/GPU parity", gap, 3e-5)?;
            for result in [scalar, actual] {
                let rel = vector_error(&result, &reference) / vector_norm(&reference);
                let div = norm(&divergence(&result, n)) / vector_norm(&result);
                expect("scaled MAC analytic Taylor–Green", rel, 0.02)?;
                expect("scaled MAC divergence", div, 1e-4)?;
                worst = worst.max(rel);
                divergence_ratio = divergence_ratio.max(div);
            }
            parity = parity.max(gap);
        }
        println!(
            "scale MAC n={n} grid {n}x{n} cells, {STEPS} full steps, {PRESSURE} pressure passes/step, 32-cell vortex wavelength: {}; worst rel analytic error {worst:.3e}, CPU/GPU parity {parity:.3e}, scaled divergence {divergence_ratio:.3e}; {} device bytes",
            times.report(true),
            28 * n * n
        );
    }
    Ok(())
}

fn thread_pool() -> Result<rayon::ThreadPool, String> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())
}

pub(super) fn poisson(gpu: &Session<'_>) -> Result<(), String> {
    let pool = thread_pool()?;
    println!(
        "Poisson residual A/B. Same V-cycle, FP64 norm and stopping rule. CPU baselines include a {}-thread Rayon pool for large levels. GPU warm includes allocation, RHS upload, checks and full-field return. Median [min, max] of {} measurements after one warm-up.",
        pool.current_num_threads(),
        TRIALS
    );
    poisson_scale(gpu, &pool)
}

pub(super) fn run(gpu: &Session<'_>) -> Result<(), String> {
    let pool = thread_pool()?;
    let threads = pool.current_num_threads();
    println!(
        "PDE scale timings in ms, median [min, max] of 3 runs after one warm-up. CPU FP32 serial and for wave, Gray–Scott, and MAC an initialized Rayon pool with {threads} threads. Poisson also uses that pool on levels with n≥257. Yae uses the ordinary CUDA representation; flat FP32 packing/unpacking are identity. Warm reuses the CUDA module/context and includes kernel lookup, allocation, H2D, compute, D2H and output. Resident includes kernel execution, host dispatch, and synchronization. Poisson warm uses the same relative residual check each cycle, with FP64 sums and at most 128 FP64 GPU summaries copied per cycle, then returns the full solution once. Its resident column replays the accepted cycles without checks."
    );
    wave_scale(gpu, &pool)?;
    gray_scale(gpu, &pool)?;
    poisson_scale(gpu, &pool)?;
    mac_scale(gpu, &pool)
}
