use crate::cuda::native::{Session, with_gpu};
use std::ffi::c_void;
use std::time::Instant;

const SOURCE: &str = include_str!("../../native-pde.cu");
const TAU: f64 = std::f64::consts::TAU;

trait KernelArg {
    fn storage(self) -> u64;
}

impl KernelArg for u64 {
    fn storage(self) -> u64 {
        self
    }
}

impl KernelArg for i32 {
    fn storage(self) -> u64 {
        (self as u32).into()
    }
}

impl KernelArg for f32 {
    fn storage(self) -> u64 {
        self.to_bits().into()
    }
}

macro_rules! launch {
    ($gpu:expr, $kernel:expr, $cells:expr, $($arg:expr),+ $(,)?) => {{
        let mut storage = [$(($arg).storage()),+];
        let mut arguments = storage.each_mut().map(|value| std::ptr::from_mut(value).cast::<c_void>());
        unsafe { $gpu.launch(&$kernel, [($cells as u32).div_ceil(128), 1, 1], [128, 1, 1], &mut arguments) }
    }};
}

#[path = "pde_texture.rs"]
mod texture;

fn expect(label: &str, error: f64, limit: f64) -> Result<(), String> {
    if error.is_finite() && error <= limit {
        Ok(())
    } else {
        Err(format!("{label}: error {error:.6e} exceeds {limit:.6e}"))
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn error(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn max_abs(values: &[f64]) -> f64 {
    if values.iter().all(|x| x.is_finite()) {
        values.iter().fold(0.0, |m, x| m.max(x.abs()))
    } else {
        f64::INFINITY
    }
}

fn as_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&x| x as f32).collect()
}

fn as_f64(values: Vec<f32>) -> Vec<f64> {
    values.into_iter().map(f64::from).collect()
}

fn neighbors(i: usize, n: usize) -> [usize; 4] {
    let x = i % n;
    let y = i / n;
    [
        y * n + (x + n - 1) % n,
        y * n + (x + 1) % n,
        ((y + n - 1) % n) * n + x,
        ((y + 1) % n) * n + x,
    ]
}

fn boundary(i: usize, n: usize) -> bool {
    let x = i % n;
    let y = i / n;
    x == 0 || x == n - 1 || y == 0 || y == n - 1
}

fn lap(field: &[f64], i: usize, n: usize) -> f64 {
    neighbors(i, n).iter().map(|&j| field[j] - field[i]).sum()
}

fn wave_cpu(seed: &[f64], n: usize, steps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut old = seed.to_vec();
    let mut current: Vec<_> = (0..seed.len())
        .map(|i| seed[i] + 0.125 * lap(seed, i, n))
        .collect();
    for _ in 1..steps {
        for i in 0..seed.len() {
            old[i] = 2.0 * current[i] - old[i] + 0.25 * lap(&current, i, n);
        }
        std::mem::swap(&mut old, &mut current);
    }
    (current, old)
}

fn energy(cur: &[f64], old: &[f64], n: usize) -> f64 {
    (0..cur.len())
        .map(|i| {
            let [_, x, _, y] = neighbors(i, n);
            let kinetic = ((cur[i] - old[i]) * 2.0 * n as f64).powi(2);
            let grad = ((cur[x] - cur[i]) * (old[x] - old[i])
                + (cur[y] - cur[i]) * (old[y] - old[i]))
                * (n * n) as f64;
            0.5 * (kinetic + grad)
        })
        .sum()
}

fn wave_gpu(
    gpu: &Session<'_>,
    seed: &[f64],
    initial: &[f64],
    n: usize,
    steps: usize,
    fixed: bool,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let (current, previous, ms) =
        wave_gpu_f32(gpu, &as_f32(seed), &as_f32(initial), n, steps, fixed)?;
    Ok((as_f64(current), as_f64(previous), ms))
}

fn wave_gpu_f32(
    gpu: &Session<'_>,
    seed: &[f32],
    initial: &[f32],
    n: usize,
    steps: usize,
    fixed: bool,
) -> Result<(Vec<f32>, Vec<f32>, f64), String> {
    let kernel = gpu.kernel(c"wave")?;
    let mut old = gpu.upload(seed)?;
    let mut current = gpu.upload(initial)?;
    let begin = Instant::now();
    for _ in 1..steps {
        launch!(
            gpu,
            kernel,
            n * n,
            current.address(),
            old.address(),
            n as i32,
            i32::from(fixed)
        )?;
        std::mem::swap(&mut old, &mut current);
    }
    gpu.sync()?;
    let ms = begin.elapsed().as_secs_f64() * 1000.0;
    Ok((gpu.download(&current)?, gpu.download(&old)?, ms))
}

fn wave(gpu: &Session<'_>) -> Result<(), String> {
    let n = 64;
    let steps = 500;
    let seed: Vec<_> = (0..n * n)
        .map(|i| {
            (TAU * (i % n) as f64 / n as f64).sin() * (2.0 * TAU * (i / n) as f64 / n as f64).cos()
        })
        .collect();
    let theta = (1.0
        - 0.5 * ((TAU / (2.0 * n as f64)).sin().powi(2) + (TAU / n as f64).sin().powi(2)))
    .acos();
    let analytic: Vec<_> = seed
        .iter()
        .map(|u| u * (steps as f64 * theta).cos())
        .collect();
    let (initial, _) = wave_cpu(&seed, n, 1);
    let start = Instant::now();
    let (reference, _) = wave_cpu(&seed, n, steps);
    let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;
    expect(
        "wave CPU vs Fourier mode",
        max_abs(&error(&reference, &analytic)),
        1e-12,
    )?;
    let (result, old, ms) = wave_gpu(gpu, &seed, &initial, n, steps, false)?;
    let phase_amplitude = max_abs(&error(&result, &analytic));
    let e0 = energy(&initial, &seed, n);
    let drift = (energy(&result, &old, n) / e0 - 1.0).abs();
    expect("wave GPU vs Fourier mode", phase_amplitude, 1e-4)?;
    expect("wave discrete energy", drift, 1e-4)?;

    // Odd extension across the fixed walls gives an independent periodic reference.
    // A positive localized pulse reflects with negative sign at the wall.
    let m = 33;
    let length = 2 * (m - 1);
    let pulse = |x: usize, y: usize| {
        let radius2 = (x as f64 - 7.0).powi(2) + (y as f64 - 16.0).powi(2);
        (1.0 - radius2 / 16.0).max(0.0)
    };
    let direct: Vec<_> = (0..m * m).map(|i| pulse(i % m, i / m)).collect();
    let extended: Vec<_> = (0..length * length)
        .map(|i| {
            let odd = |j| if j < m { (j, 1.0) } else { (length - j, -1.0) };
            let (x, sx) = odd(i % length);
            let (y, sy) = odd(i / length);
            sx * sy * pulse(x, y)
        })
        .collect();
    let reference = wave_cpu(&extended, length, 28).0;
    let first = wave_cpu(&direct, m, 1).0;
    let (reflected, _, _) = wave_gpu(gpu, &direct, &first, m, 28, true)?;
    let expected: Vec<_> = (0..m * m)
        .map(|i| reference[(i / m) * length + i % m])
        .collect();
    let reflection = max_abs(&error(&reflected, &expected));
    expect(
        "wave fixed-wall reflection vs odd extension",
        reflection,
        1e-5,
    )?;
    if reflected[16 * m + 5] >= -0.005 {
        return Err("wave reflected pulse did not invert near the wall".into());
    }
    println!(
        "wave {n}x{n} {steps} time levels: CPU FP64 {cpu_ms:.3} ms, resident CUDA/Yae (same kernel) {ms:.3} ms; Fourier max error {phase_amplitude:.3e}, energy drift {drift:.3e}, reflection max error {reflection:.3e}"
    );
    Ok(())
}

fn gray_cpu(
    seed: &[Vec<f64>; 2],
    n: usize,
    steps: usize,
    dt: f64,
    feed: f64,
    kill: f64,
) -> [Vec<f64>; 2] {
    let [mut u, mut v] = seed.clone();
    let mut a = u.clone();
    let mut b = v.clone();
    for _ in 0..steps {
        for i in 0..n * n {
            let uvv = u[i] * v[i] * v[i];
            a[i] = u[i] + dt * (0.16 * lap(&u, i, n) - uvv + feed * (1.0 - u[i]));
            b[i] = v[i] + dt * (0.08 * lap(&v, i, n) + uvv - (feed + kill) * v[i]);
        }
        std::mem::swap(&mut u, &mut a);
        std::mem::swap(&mut v, &mut b);
    }
    [u, v]
}

fn gray_gpu(
    gpu: &Session<'_>,
    seed: &[Vec<f64>; 2],
    n: usize,
    steps: usize,
    params: [f32; 3],
    split: bool,
) -> Result<([Vec<f64>; 2], f64), String> {
    let (fields, ms) = gray_gpu_f32(
        gpu,
        &seed.each_ref().map(|field| as_f32(field)),
        n,
        steps,
        params,
        split,
    )?;
    Ok((fields.map(as_f64), ms))
}

fn gray_gpu_f32(
    gpu: &Session<'_>,
    seed: &[Vec<f32>; 2],
    n: usize,
    steps: usize,
    params: [f32; 3],
    split: bool,
) -> Result<([Vec<f32>; 2], f64), String> {
    let [dt, feed, kill] = params;
    let fused = gpu.kernel(c"gray")?;
    let reaction = gpu.kernel(c"gray_reaction")?;
    let diffusion = gpu.kernel(c"gray_diffusion")?;
    let mut u = gpu.upload(&seed[0])?;
    let mut v = gpu.upload(&seed[1])?;
    let mut a = gpu.allocate::<f32>(n * n)?;
    let mut b = gpu.allocate::<f32>(n * n)?;
    let scratch = if split {
        Some((gpu.allocate::<f32>(n * n)?, gpu.allocate::<f32>(n * n)?))
    } else {
        None
    };
    let start = Instant::now();
    for _ in 0..steps {
        if let Some((r, s)) = &scratch {
            launch!(
                gpu,
                reaction,
                n * n,
                u.address(),
                v.address(),
                r.address(),
                s.address(),
                n as i32,
                feed,
                kill
            )?;
            launch!(
                gpu,
                diffusion,
                n * n,
                u.address(),
                v.address(),
                a.address(),
                b.address(),
                r.address(),
                s.address(),
                n as i32,
                dt
            )?;
        } else {
            launch!(
                gpu,
                fused,
                n * n,
                u.address(),
                v.address(),
                a.address(),
                b.address(),
                n as i32,
                dt,
                feed,
                kill
            )?;
        }
        std::mem::swap(&mut u, &mut a);
        std::mem::swap(&mut v, &mut b);
    }
    gpu.sync()?;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(([gpu.download(&u)?, gpu.download(&v)?], ms))
}

fn field_error(a: &[Vec<f64>; 2], b: &[Vec<f64>; 2]) -> f64 {
    max_abs(&error(&a[0], &b[0])).max(max_abs(&error(&a[1], &b[1])))
}

fn gray(gpu: &Session<'_>) -> Result<(), String> {
    let n = 64;
    let steps = 256;
    let equilibrium = [vec![1.0; n * n], vec![0.0; n * n]];
    let mut seed = equilibrium.clone();
    for y in 28..36 {
        for x in 28..36 {
            seed[0][y * n + x] = 0.5;
            seed[1][y * n + x] = 0.25;
        }
    }
    let start = Instant::now();
    let reference = gray_cpu(&seed, n, steps, 0.25, 0.035, 0.065);
    let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;
    let (fused, ms) = gray_gpu(gpu, &seed, n, steps, [0.25, 0.035, 0.065], false)?;
    let (split, split_ms) = gray_gpu(gpu, &seed, n, steps, [0.25, 0.035, 0.065], true)?;
    let (half, _) = gray_gpu(gpu, &seed, n, 2 * steps, [0.125, 0.035, 0.065], false)?;
    let half_reference = gray_cpu(&seed, n, 2 * steps, 0.125, 0.035, 0.065);
    let (steady, _) = gray_gpu(gpu, &equilibrium, n, steps, [0.25, 0.035, 0.065], false)?;
    let (closed, _) = gray_gpu(gpu, &seed, n, steps, [0.25, 0.0, 0.0], false)?;
    let mass = |f: &[Vec<f64>; 2]| f.iter().flatten().sum::<f64>();
    let total_drift = (mass(&closed) / mass(&seed) - 1.0).abs();
    let trajectory = field_error(&fused, &reference);
    let refinement = field_error(&half, &fused);
    expect(
        "Gray-Scott steady state",
        field_error(&steady, &equilibrium),
        0.0,
    )?;
    expect("Gray-Scott closed mass", total_drift, 1e-5)?;
    expect("Gray-Scott fused FP64", trajectory, 1e-4)?;
    expect(
        "Gray-Scott split FP64",
        field_error(&split, &reference),
        1e-4,
    )?;
    expect(
        "Gray-Scott half-step FP64",
        field_error(&half, &half_reference),
        1e-4,
    )?;
    expect("Gray-Scott refinement difference", refinement, 0.01)?;
    if [&fused, &split, &half, &closed]
        .iter()
        .any(|field| field.iter().flatten().any(|x| !x.is_finite() || *x < 0.0))
    {
        return Err("Gray-Scott left the finite nonnegative regime".into());
    }
    println!(
        "Gray-Scott {n}x{n} {steps} steps: CPU FP64 {cpu_ms:.3} ms, CUDA split {split_ms:.3} ms, CUDA/Yae fused (same kernel) {ms:.3} ms; FP64 max error {trajectory:.3e}, half-step change {refinement:.3e}, closed mass drift {total_drift:.3e}"
    );
    Ok(())
}

const RESIDUAL_LIMIT: f64 = 1e-4;
const SOLUTION_LIMIT: f64 = 1e-3;

struct PoissonProblem {
    n: usize,
    exact: Vec<f64>,
    rhs: Vec<f64>,
    rhs_norm: f64,
    exact_norm: f64,
}

impl PoissonProblem {
    fn new(n: usize) -> Self {
        Self::modes(n, [1.0, 2.0], [4.0, 1.0])
    }

    fn modes(n: usize, [low_x, low_y]: [f64; 2], [high_x, high_y]: [f64; 2]) -> Self {
        let pi = std::f64::consts::PI;
        let spectrum = |k: f64, l: f64| {
            4.0 * ((0.5 * pi * k / (n - 1) as f64).sin().powi(2)
                + (0.5 * pi * l / (n - 1) as f64).sin().powi(2))
        };
        let (a, b) = (spectrum(low_x, low_y), spectrum(high_x, high_y));
        let mut exact = vec![0.0; n * n];
        let mut rhs = exact.clone();
        for i in 0..n * n {
            if !boundary(i, n) {
                let x = pi * (i % n) as f64 / (n - 1) as f64;
                let y = pi * (i / n) as f64 / (n - 1) as f64;
                let low = (low_x * x).sin() * (low_y * y).sin();
                let high = 0.2 * (high_x * x).sin() * (high_y * y).sin();
                exact[i] = low + high;
                rhs[i] = a * low + b * high;
            }
        }
        Self {
            n,
            exact_norm: norm(&exact),
            rhs_norm: norm(&rhs),
            exact,
            rhs,
        }
    }

    fn metrics(&self, u: &[f64]) -> (f64, f64) {
        let r: Vec<_> = (0..u.len())
            .map(|i| {
                if boundary(i, self.n) {
                    u[i]
                } else {
                    self.rhs[i] + lap(u, i, self.n)
                }
            })
            .collect();
        (
            norm(&r) / self.rhs_norm,
            norm(&error(u, &self.exact)) / self.exact_norm,
        )
    }
}

fn poisson_cpu(problem: &PoissonProblem) -> Result<(usize, f64, f64, f64), String> {
    let n = problem.n;
    let mut u = vec![0.0; n * n];
    let mut next = u.clone();
    let begin = Instant::now();
    for step in 1..=30_000 {
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let i = y * n + x;
                next[i] = 0.25 * (u[i - 1] + u[i + 1] + u[i - n] + u[i + n] + problem.rhs[i]);
            }
        }
        std::mem::swap(&mut u, &mut next);
        if step % 16 == 0 {
            let (residual, exact) = problem.metrics(&u);
            if residual <= RESIDUAL_LIMIT && exact <= SOLUTION_LIMIT {
                return Ok((
                    step,
                    begin.elapsed().as_secs_f64() * 1000.0,
                    residual,
                    exact,
                ));
            }
        }
    }
    Err(format!("CPU Jacobi failed to converge on {n}x{n}"))
}

use crate::cuda::native::{Buffer, Kernel};

struct Level<'a> {
    n: usize,
    u: Buffer<'a, f32>,
    next: Buffer<'a, f32>,
    rhs: Buffer<'a, f32>,
    residual: Option<Buffer<'a, f32>>,
}

struct Multigrid<'a> {
    gpu: &'a Session<'a>,
    jacobi: Kernel<'a>,
    clear: Kernel<'a>,
    residual: Kernel<'a>,
    restrict: Kernel<'a>,
    prolongate: Kernel<'a>,
}

impl Multigrid<'_> {
    fn smooth(&self, level: &mut Level<'_>, steps: usize, weight: f32) -> Result<(), String> {
        for _ in 0..steps {
            launch!(
                self.gpu,
                self.jacobi,
                level.n * level.n,
                level.u.address(),
                level.rhs.address(),
                level.next.address(),
                level.n as i32,
                weight,
                0i32
            )?;
            std::mem::swap(&mut level.u, &mut level.next);
        }
        Ok(())
    }

    fn cycle(&self, levels: &mut [Level<'_>]) -> Result<(), String> {
        let (fine, tail) = levels.split_first_mut().expect("has at least one level");
        let Some(coarse) = tail.first() else {
            // At 3x3 only the central unknown is free. One unit-weight step is exact.
            return self.smooth(fine, 1, 1.0);
        };
        self.smooth(fine, 2, 2.0 / 3.0)?;
        let r = fine.residual.as_ref().expect("fine level has residual");
        launch!(
            self.gpu,
            self.residual,
            fine.n * fine.n,
            fine.u.address(),
            fine.rhs.address(),
            r.address(),
            fine.n as i32
        )?;
        launch!(
            self.gpu,
            self.restrict,
            coarse.n * coarse.n,
            r.address(),
            coarse.rhs.address(),
            coarse.n as i32
        )?;
        launch!(
            self.gpu,
            self.clear,
            coarse.n * coarse.n,
            coarse.u.address(),
            (coarse.n * coarse.n) as i32
        )?;
        self.cycle(tail)?;
        launch!(
            self.gpu,
            self.prolongate,
            fine.n * fine.n,
            tail[0].u.address(),
            fine.u.address(),
            fine.n as i32
        )?;
        self.smooth(fine, 2, 2.0 / 3.0)
    }
}

fn poisson_gpu(gpu: &Session<'_>, problem: &PoissonProblem, multigrid: bool) -> Result<(), String> {
    let solver = Multigrid {
        gpu,
        jacobi: gpu.kernel(c"jacobi")?,
        clear: gpu.kernel(c"clear")?,
        residual: gpu.kernel(c"residual")?,
        restrict: gpu.kernel(c"restrict_residual")?,
        prolongate: gpu.kernel(c"prolongate")?,
    };
    let mut levels = Vec::new();
    let mut n = problem.n;
    let mut bytes = 0;
    loop {
        let has_residual = multigrid && n > 3;
        let rhs = if levels.is_empty() {
            gpu.upload(&as_f32(&problem.rhs))?
        } else {
            gpu.allocate::<f32>(n * n)?
        };
        levels.push(Level {
            n,
            u: gpu.allocate(n * n)?,
            next: gpu.allocate(n * n)?,
            rhs,
            residual: if has_residual {
                Some(gpu.allocate(n * n)?)
            } else {
                None
            },
        });
        bytes += n * n * 4 * (3 + usize::from(has_residual));
        if !has_residual {
            break;
        }
        n = n.div_ceil(2);
    }
    let n = problem.n;
    let zero = vec![0.0f32; n * n];
    let advance = |levels: &mut [Level<'_>], count| {
        if multigrid {
            for _ in 0..count {
                solver.cycle(levels)?;
            }
            Ok(())
        } else {
            solver.smooth(&mut levels[0], count, 1.0)
        }
    };
    let batch = if multigrid { 1 } else { 16 };
    let limit = if multigrid { 32 } else { 30_000 };
    gpu.write(&levels[0].u, &zero)?;
    let start = Instant::now();
    for done in (batch..=limit).step_by(batch) {
        advance(&mut levels, batch)?;
        let result = as_f64(gpu.download(&levels[0].u)?);
        let (residual, exact) = problem.metrics(&result);
        if residual <= RESIDUAL_LIMIT && exact <= SOLUTION_LIMIT {
            let checked_ms = start.elapsed().as_secs_f64() * 1000.0;
            gpu.write(&levels[0].u, &zero)?;
            let start = Instant::now();
            advance(&mut levels, done)?;
            gpu.sync()?;
            let resident_ms = start.elapsed().as_secs_f64() * 1000.0;
            let method = if multigrid {
                "V-cycles"
            } else {
                "Jacobi steps"
            };
            let depth = levels.len();
            let launches = if multigrid {
                (8 * (depth - 1) + 1) * done
            } else {
                done
            };
            println!(
                "Poisson {n}x{n} {done} {method}: CUDA/Yae (same kernels) {checked_ms:.3} ms incl. checkpoints and CPU stop tests, replay resident {resident_ms:.3} ms; {launches} kernel launches, {bytes} resident bytes, rel residual {residual:.3e}, solution error {exact:.3e}"
            );
            return Ok(());
        }
    }
    Err(format!(
        "GPU Poisson solver (multigrid={multigrid}) failed to converge on {n}x{n}"
    ))
}

fn poisson(gpu: &Session<'_>) -> Result<(), String> {
    for n in [33, 65] {
        let problem = PoissonProblem::new(n);
        let (steps, ms, residual, exact) = poisson_cpu(&problem)?;
        println!(
            "Poisson {n}x{n} CPU FP64 {steps} Jacobi steps {ms:.3} ms incl. stop tests; rel residual {residual:.3e}, solution error {exact:.3e}"
        );
        poisson_gpu(gpu, &problem, false)?;
        poisson_gpu(gpu, &problem, true)?;
    }
    Ok(())
}

const PRESSURE_STEPS: usize = 1024;

fn taylor_green(n: usize, scale: f64) -> [Vec<f64>; 2] {
    let mut result = [vec![0.0; n * n], vec![0.0; n * n]];
    let [u, v] = &mut result;
    let half = TAU / (2 * n) as f64;
    for (i, (u, v)) in u.iter_mut().zip(v.iter_mut()).enumerate() {
        let x = TAU * (i % n) as f64 / n as f64;
        let y = TAU * (i / n) as f64 / n as f64;
        *u = scale * x.sin() * (y + half).cos();
        *v = -scale * (x + half).cos() * y.sin();
    }
    result
}

fn divergence(u: &[Vec<f64>; 2], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| {
            let [_, x, _, y] = neighbors(i, n);
            u[0][x] - u[0][i] + u[1][y] - u[1][i]
        })
        .collect()
}

fn bilinear(u: &[f64], n: usize, x: f64, y: f64) -> f64 {
    let (a, b) = (x.floor(), y.floor());
    let sample = |j: isize, k: isize| {
        u[k.rem_euclid(n as isize) as usize * n + j.rem_euclid(n as isize) as usize]
    };
    let (dx, dy) = (x - a, y - b);
    let (a, b) = (a as isize, b as isize);
    (1.0 - dy) * ((1.0 - dx) * sample(a, b) + dx * sample(a + 1, b))
        + dy * ((1.0 - dx) * sample(a, b + 1) + dx * sample(a + 1, b + 1))
}

fn fluid_cpu(
    seed: &[Vec<f64>; 2],
    n: usize,
    steps: usize,
    dt: f64,
    viscosity: f64,
) -> [Vec<f64>; 2] {
    let mut field = seed.clone();
    let mut advected = field.clone();
    let tau = dt * n as f64;
    let r = viscosity * dt * (n * n) as f64;
    let mut pressure = vec![0.0; n * n];
    let mut next = pressure.clone();
    let adjacent: Vec<_> = (0..n * n).map(|i| neighbors(i, n)).collect();
    for _ in 0..steps {
        let [u, v] = &field;
        for i in 0..n * n {
            let (x, y) = ((i % n) as f64, (i / n) as f64);
            let ux = bilinear(u, n, x + 0.5, y - 0.5);
            let vy = bilinear(v, n, x - 0.5, y + 0.5);
            advected[0][i] = bilinear(u, n, x - tau * u[i], y - tau * vy);
            advected[1][i] = bilinear(v, n, x - tau * ux, y - tau * v[i]);
        }
        for k in 0..2 {
            for i in 0..n * n {
                field[k][i] = advected[k][i] + r * lap(&advected[k], i, n);
            }
        }
        let rhs = divergence(&field, n);
        pressure.fill(0.0);
        for _ in 0..PRESSURE_STEPS {
            for (i, &[a, b, c, d]) in adjacent.iter().enumerate() {
                next[i] =
                    (2.0 * pressure[i] + pressure[a] + pressure[b] + pressure[c] + pressure[d]
                        - rhs[i])
                        / 6.0;
            }
            std::mem::swap(&mut pressure, &mut next);
        }
        for (i, &[x, _, y, _]) in adjacent.iter().enumerate() {
            field[0][i] -= pressure[i] - pressure[x];
            field[1][i] -= pressure[i] - pressure[y];
        }
    }
    field
}

fn fluid_gpu(
    gpu: &Session<'_>,
    seed: &[Vec<f64>; 2],
    n: usize,
    steps: usize,
    dt: f64,
    viscosity: f64,
) -> Result<([Vec<f64>; 2], f64), String> {
    let (fields, ms) = fluid_gpu_f32(
        gpu,
        &seed.each_ref().map(|field| as_f32(field)),
        n,
        steps,
        [
            (dt * n as f64) as f32,
            (viscosity * dt * (n * n) as f64) as f32,
        ],
        PRESSURE_STEPS,
    )?;
    Ok((fields.map(as_f64), ms))
}

fn fluid_gpu_f32(
    gpu: &Session<'_>,
    seed: &[Vec<f32>; 2],
    n: usize,
    steps: usize,
    coefficients: [f32; 2],
    pressure_steps: usize,
) -> Result<([Vec<f32>; 2], f64), String> {
    let advect = gpu.kernel(c"advect_mac")?;
    let diffuse = gpu.kernel(c"diffuse_mac")?;
    let divergence = gpu.kernel(c"pressure_rhs")?;
    let clear = gpu.kernel(c"clear")?;
    let jacobi = gpu.kernel(c"jacobi")?;
    let project = gpu.kernel(c"project_mac")?;
    let u = gpu.upload(&seed[0])?;
    let v = gpu.upload(&seed[1])?;
    let a = gpu.allocate::<f32>(n * n)?;
    let b = gpu.allocate::<f32>(n * n)?;
    let rhs = gpu.allocate::<f32>(n * n)?;
    let mut pressure = gpu.allocate::<f32>(n * n)?;
    let mut next = gpu.allocate::<f32>(n * n)?;
    let [tau, r] = coefficients;
    let start = Instant::now();
    for _ in 0..steps.max(1) {
        if steps > 0 {
            launch!(
                gpu,
                advect,
                n * n,
                u.address(),
                v.address(),
                a.address(),
                b.address(),
                n as i32,
                tau
            )?;
            launch!(
                gpu,
                diffuse,
                n * n,
                a.address(),
                b.address(),
                u.address(),
                v.address(),
                n as i32,
                r
            )?;
        }
        launch!(
            gpu,
            divergence,
            n * n,
            u.address(),
            v.address(),
            rhs.address(),
            n as i32
        )?;
        // On a periodic MAC grid the RHS telescopes to zero in exact arithmetic.
        // Start at zero gauge. Any roundoff-level constant offset cancels in Gp.
        launch!(gpu, clear, n * n, pressure.address(), (n * n) as i32)?;
        for _ in 0..pressure_steps {
            launch!(
                gpu,
                jacobi,
                n * n,
                pressure.address(),
                rhs.address(),
                next.address(),
                n as i32,
                2.0f32 / 3.0,
                1i32
            )?;
            std::mem::swap(&mut pressure, &mut next);
        }
        launch!(
            gpu,
            project,
            n * n,
            u.address(),
            v.address(),
            pressure.address(),
            n as i32
        )?;
    }
    gpu.sync()?;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(([gpu.download(&u)?, gpu.download(&v)?], ms))
}

fn vector_norm(field: &[Vec<f64>; 2]) -> f64 {
    norm(&field[0]).hypot(norm(&field[1]))
}

fn vector_error(a: &[Vec<f64>; 2], b: &[Vec<f64>; 2]) -> f64 {
    vector_norm(&[error(&a[0], &b[0]), error(&a[1], &b[1])])
}

fn fluid(gpu: &Session<'_>) -> Result<(), String> {
    let n = 32;
    let q: Vec<_> = (0..n * n)
        .map(|i| {
            let (x, y) = (
                TAU * (i % n) as f64 / n as f64,
                TAU * (i / n) as f64 / n as f64,
            );
            x.sin() * y.cos() + 0.25 * (2.0 * x).cos() * (3.0 * y).sin()
        })
        .collect();
    let mut gradient = [vec![0.0; n * n], vec![0.0; n * n]];
    for i in 0..n * n {
        let [x, _, y, _] = neighbors(i, n);
        gradient[0][i] = q[i] - q[x];
        gradient[1][i] = q[i] - q[y];
    }
    let (projected, ms) = fluid_gpu(gpu, &gradient, n, 0, 0.0, 0.0)?;
    let removed = vector_norm(&projected) / vector_norm(&gradient);
    let divergence_ratio = norm(&divergence(&projected, n)) / norm(&divergence(&gradient, n));
    expect("fluid projection removes a gradient", removed, 1e-4)?;
    expect("fluid projection divergence ratio", divergence_ratio, 1e-3)?;
    let vortex = taylor_green(n, 1.0);
    let (projected, _) = fluid_gpu(gpu, &vortex, n, 0, 0.0, 0.0)?;
    let preserved = vector_error(&projected, &vortex) / vector_norm(&vortex);
    expect(
        "fluid projection preserves solenoidal field",
        preserved,
        1e-6,
    )?;
    println!(
        "fluid MAC projection {n}x{n} {PRESSURE_STEPS} pressure steps: resident CUDA/Yae (same kernels) {ms:.3} ms; remaining gradient {removed:.3e}, divergence ratio {divergence_ratio:.3e}, solenoidal error {preserved:.3e}"
    );

    let steps = 8;
    let time = 1.0 / 64.0;
    let dt = time / steps as f64;
    let viscosity = 0.01;
    let scale = (-2.0 * TAU * TAU * viscosity * time).exp();
    let mut coarse_error = None;
    for n in [32, 64] {
        let seed = taylor_green(n, 1.0);
        let analytic = taylor_green(n, scale);
        let start = Instant::now();
        let reference = fluid_cpu(&seed, n, steps, dt, viscosity);
        let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (result, ms) = fluid_gpu(gpu, &seed, n, steps, dt, viscosity)?;
        let speed_error = vector_error(&result, &analytic) / vector_norm(&analytic);
        let cpu_error = vector_error(&result, &reference) / vector_norm(&reference);
        let div = norm(&divergence(&result, n)) / vector_norm(&result);
        expect("fluid Taylor-Green velocity vs analytic", speed_error, 0.02)?;
        expect("fluid Taylor-Green velocity vs CPU FP64", cpu_error, 1e-5)?;
        expect("fluid Taylor-Green discrete divergence", div, 1e-4)?;
        if let Some(coarse) = coarse_error {
            expect(
                "fluid Taylor-Green error at refined resolution",
                speed_error,
                coarse,
            )?;
        }
        coarse_error = Some(speed_error);
        println!(
            "fluid Taylor-Green {n}x{n}, {steps} steps: CPU FP64 {cpu_ms:.3} ms, resident CUDA/Yae manual bilinear (same kernels) {ms:.3} ms; velocity error {speed_error:.3e}, FP64 parity {cpu_error:.3e}, scaled divergence {div:.3e}"
        );
    }
    Ok(())
}

pub fn run() -> Result<(), String> {
    let start = Instant::now();
    with_gpu(SOURCE, |gpu| {
        println!(
            "PDE follow-up prototypes. Resident timing is host dispatch plus synchronization and excludes setup, upload and final download unless noted. These prototypes use the ordinary CUDA buffer layout. The MAC texture comparison isolates advection."
        );
        wave(gpu)?;
        gray(gpu)?;
        poisson(gpu)?;
        fluid(gpu)?;
        texture::run(gpu)
    })?;
    println!(
        "PDE follow-up suite wall time with setup, references and validation: {:.3} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

#[path = "pde_scale.rs"]
mod scaling;

pub fn scale() -> Result<(), String> {
    with_gpu(SOURCE, scaling::run)
}

pub fn poisson_experiment() -> Result<(), String> {
    with_gpu(SOURCE, scaling::poisson)
}
