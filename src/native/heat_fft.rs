use crate::cuda::{
    heat::{self, Options},
    native::{Buffer, Kernel, Session, with_gpu},
};
use libloading::{Library, Symbol};
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{env, ffi::c_void, path::PathBuf, sync::Arc, time::Instant};

type Plan2d = unsafe extern "system" fn(*mut i32, i32, i32, i32) -> i32;
type SetStream = unsafe extern "system" fn(i32, *mut c_void) -> i32;
type Exec = unsafe extern "system" fn(i32, *mut c_void, *mut c_void) -> i32;
type Destroy = unsafe extern "system" fn(i32) -> i32;

struct Cufft<'a> {
    plan: Symbol<'a, Plan2d>,
    stream: Symbol<'a, SetStream>,
    forward: Symbol<'a, Exec>,
    inverse: Symbol<'a, Exec>,
    destroy: Symbol<'a, Destroy>,
}

struct Plan<'a> {
    value: i32,
    destroy: &'a Symbol<'a, Destroy>,
}

impl Drop for Plan<'_> {
    fn drop(&mut self) {
        // The linked cuFFT library and CUDA context outlive this plan.
        unsafe { (self.destroy)(self.value) };
    }
}

fn cufft_library() -> Result<Library, String> {
    let root = env::var_os("CUDA_PATH")
        .map(PathBuf::from)
        .ok_or("CUDA_PATH is missing")?;
    let path = [
        root.join("bin/x64/cufft64_12.dll"),
        root.join("bin/cufft64_12.dll"),
    ]
    .into_iter()
    .find(|path| path.is_file())
    .ok_or("cuFFT 12 DLL not found under CUDA_PATH")?;
    // The library comes from the local CUDA Toolkit selected by CUDA_PATH.
    unsafe { Library::new(&path) }.map_err(|e| format!("{}: {e}", path.display()))
}

fn check_cufft(code: i32, label: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{label} failed with cuFFT status {code}"))
    }
}

impl<'a> Cufft<'a> {
    fn new(library: &'a Library) -> Result<Self, String> {
        // These signatures match the installed Win64 cufft.h declarations.
        unsafe {
            (|| {
                Ok::<_, libloading::Error>(Self {
                    plan: library.get(b"cufftPlan2d\0")?,
                    stream: library.get(b"cufftSetStream\0")?,
                    forward: library.get(b"cufftExecR2C\0")?,
                    inverse: library.get(b"cufftExecC2R\0")?,
                    destroy: library.get(b"cufftDestroy\0")?,
                })
            })()
        }
        .map_err(|e| e.to_string())
    }

    fn plan(&self, gpu: &Session<'_>, n: usize, kind: i32) -> Result<Plan<'_>, String> {
        let mut value = 0;
        check_cufft(
            unsafe { (self.plan)(&mut value, n as i32, n as i32, kind) },
            "cufftPlan2d",
        )?;
        let plan = Plan {
            value,
            destroy: &self.destroy,
        };
        check_cufft(
            unsafe { (self.stream)(plan.value, gpu.stream()) },
            "cufftSetStream",
        )?;
        Ok(plan)
    }
}

struct GpuPlan<'a> {
    forward: Plan<'a>,
    inverse: Plan<'a>,
    real: Buffer<'a, f32>,
    spectrum: Buffer<'a, u64>,
    weights: Buffer<'a, f32>,
    sines: Buffer<'a, f64>,
    prepare: Kernel<'a>,
    scale: Kernel<'a>,
    n: u32,
    bins: u32,
}

impl<'a> GpuPlan<'a> {
    fn new(
        gpu: &'a Session<'_>,
        api: &'a Cufft<'_>,
        sines: &[f64],
        n: usize,
    ) -> Result<Self, String> {
        let bins = n * (n / 2 + 1);
        Ok(Self {
            forward: api.plan(gpu, n, 0x2a)?,
            inverse: api.plan(gpu, n, 0x2c)?,
            real: gpu.allocate(n * n)?,
            spectrum: gpu.allocate(bins)?,
            weights: gpu.allocate(bins)?,
            sines: gpu.upload(sines)?,
            prepare: gpu.kernel(c"heat_fft_weights")?,
            scale: gpu.kernel(c"heat_fft_apply")?,
            n: n as u32,
            bins: bins as u32,
        })
    }

    fn set_weights(&self, gpu: &Session<'_>, steps: usize) -> Result<(), String> {
        let mut sines = self.sines.address();
        let mut weights = self.weights.address();
        let mut size = self.n;
        let mut steps = steps as i32;
        let mut args = [
            std::ptr::from_mut(&mut sines).cast(),
            std::ptr::from_mut(&mut weights).cast(),
            std::ptr::from_mut(&mut size).cast(),
            std::ptr::from_mut(&mut steps).cast(),
        ];
        // All arguments are live for dispatch and the grid covers the half spectrum.
        unsafe {
            gpu.launch(
                &self.prepare,
                [(size / 2 + 1).div_ceil(32), size.div_ceil(8), 1],
                [32, 8, 1],
                &mut args,
            )
        }?;
        gpu.sync()
    }

    fn evolve(&self, gpu: &Session<'_>, api: &Cufft<'_>) -> Result<(), String> {
        let real = self.real.address();
        let mut spectrum = self.spectrum.address();
        let mut weights = self.weights.address();
        let mut bins = self.bins;
        // These are CUDA addresses in the active Session's context. cuFFT's
        // stream is the same stream used by the scaling kernel and its events.
        let real_ptr = real as usize as *mut c_void;
        let spectrum_ptr = spectrum as usize as *mut c_void;
        check_cufft(
            unsafe { (api.forward)(self.forward.value, real_ptr, spectrum_ptr) },
            "cufftExecR2C",
        )?;
        let mut args = [
            std::ptr::from_mut(&mut spectrum).cast(),
            std::ptr::from_mut(&mut weights).cast(),
            std::ptr::from_mut(&mut bins).cast(),
        ];
        // Spectrum is a CUDA allocation for bins of layout-compatible float2.
        unsafe {
            gpu.launch(
                &self.scale,
                [bins.div_ceil(256), 1, 1],
                [256, 1, 1],
                &mut args,
            )
        }?;
        check_cufft(
            unsafe { (api.inverse)(self.inverse.value, spectrum_ptr, real_ptr) },
            "cufftExecC2R",
        )
    }
}

struct CpuPlan {
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    field: Vec<Complex32>,
    transposed: Vec<Complex32>,
    weights: Vec<f32>,
    n: usize,
}

impl CpuPlan {
    fn new(n: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        Self {
            forward: planner.plan_fft_forward(n),
            inverse: planner.plan_fft_inverse(n),
            field: vec![Complex32::default(); n * n],
            transposed: vec![Complex32::default(); n * n],
            weights: vec![0.0; n * n],
            n,
        }
    }

    fn set_weights(&mut self, pool: &rayon::ThreadPool, sines: &[f64], steps: usize) {
        let n = self.n;
        pool.install(|| {
            self.weights
                .par_chunks_exact_mut(n)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, weight) in row.iter_mut().enumerate() {
                        *weight = ((1.0 - 0.5 * (sines[x] + sines[y])).powi(steps as i32)
                            / (n * n) as f64) as f32;
                    }
                })
        });
    }

    fn apply(&mut self, pool: &rayon::ThreadPool, input: &[f32], output: &mut [f32]) {
        let n = self.n;
        pool.install(|| {
            self.field
                .par_iter_mut()
                .zip(input)
                .for_each(|(target, &value)| *target = Complex32::new(value, 0.0));
            transform(&self.forward, &mut self.field, n);
            transpose(&self.field, &mut self.transposed, n);
            transform(&self.forward, &mut self.transposed, n);
            // Transposing exchanges the frequencies. The gain is symmetric.
            self.transposed
                .par_iter_mut()
                .zip(&self.weights)
                .for_each(|(value, &gain)| *value *= gain);
            transform(&self.inverse, &mut self.transposed, n);
            transpose(&self.transposed, &mut self.field, n);
            transform(&self.inverse, &mut self.field, n);
            output
                .par_iter_mut()
                .zip(&self.field)
                .for_each(|(out, value)| *out = value.re);
        });
    }
}

fn transform(fft: &Arc<dyn Fft<f32>>, field: &mut [Complex32], n: usize) {
    field.par_chunks_mut(4 * n).for_each_init(
        || vec![Complex32::default(); fft.get_inplace_scratch_len()],
        |scratch, rows| fft.process_with_scratch(rows, scratch),
    );
}

fn transpose(input: &[Complex32], output: &mut [Complex32], n: usize) {
    const TILE: usize = 16;
    output
        .par_chunks_mut(n * TILE)
        .enumerate()
        .for_each(|(block, rows)| {
            let row_base = block * TILE;
            for x in (0..n).step_by(TILE) {
                for (local, row) in rows.chunks_exact_mut(n).enumerate() {
                    for k in x..(x + TILE).min(n) {
                        row[k] = input[k * n + row_base + local];
                    }
                }
            }
        });
}

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
fn median(mut x: [f64; 3]) -> f64 {
    x.sort_by(f64::total_cmp);
    x[1]
}

fn field(n: usize) -> Vec<f32> {
    let trig = |k: usize| {
        (0..n)
            .map(|i| (std::f64::consts::TAU * (k as f64) * (i as f64) / (n as f64)).sin() as f32)
            .collect::<Vec<_>>()
    };
    let x = trig(1);
    let y = trig(3);
    let high = trig((n / 16).max(1));
    (0..n * n)
        .map(|i| {
            let row = i / n;
            let col = i % n;
            let noise =
                ((i as u32).wrapping_mul(0xa5a4_9be7).rotate_left(13) >> 24) as f32 / 255.0 - 0.5;
            0.125 + x[col] * y[row] + 0.25 * high[col] * high[row] + 0.05 * noise
        })
        .collect()
}

fn discrepancy(values: &[f32], reference: &[f32]) -> f64 {
    values
        .iter()
        .zip(reference)
        .map(|(&a, &b)| f64::from(a - b).abs())
        .try_fold(0.0f64, |error, delta| {
            delta.is_finite().then_some(error.max(delta))
        })
        .unwrap_or(f64::INFINITY)
}

pub(super) fn run() -> Result<(), String> {
    let library = cufft_library()?;
    let api = Cufft::new(&library)?;
    let threads = std::thread::available_parallelism().map_or(1, |value| value.get().min(16));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    println!(
        "Periodic heat final field, same 5-point discrete scheme at r=1/8. Plans, buffers and per-(width,steps) spectral weights reused. CPU RustFFT FP32 C2C {threads} threads; cuFFT FP32 R2C/C2R. cuFFT warm copies both ways. CPU and cuFFT timings are 3-trial medians; CUDA stencil timing uses existing 3-trial means."
    );
    with_gpu(include_str!("../../heat-fft.cu"), |gpu| {
        for n in [32usize, 64, 128, 256, 512, 1024, 2048, 4096] {
            let input = field(n);
            let sines: Vec<_> = (0..n)
                .map(|i| (std::f64::consts::PI * i as f64 / n as f64).sin().powi(2))
                .collect();
            let start = Instant::now();
            let plan = GpuPlan::new(gpu, &api, &sines, n)?;
            let gpu_plan_ms = milliseconds(start);
            let start = Instant::now();
            let mut cpu_plan = CpuPlan::new(n);
            let cpu_plan_ms = milliseconds(start);
            let mut cpu_result = vec![0.0; n * n];
            let mut gpu_result = vec![0.0; n * n];
            for steps in [16, 256, 1024] {
                let start = Instant::now();
                plan.set_weights(gpu, steps)?;
                let gpu_weights_ms = milliseconds(start);
                let start = Instant::now();
                cpu_plan.set_weights(&pool, &sines, steps);
                let cpu_weights_ms = milliseconds(start);
                let (stencil_cpu, first_direct) = super::heat::cpu(&input, n, steps, Some(&pool));
                let mut cpu_direct = [first_direct, 0.0, 0.0];
                for sample in &mut cpu_direct[1..] {
                    let (_, elapsed) = super::heat::cpu(&input, n, steps, Some(&pool));
                    *sample = elapsed;
                }
                let cpu_direct_ms = median(cpu_direct);
                let stencil_gpu = heat::run(
                    &input,
                    n,
                    steps,
                    Options {
                        tiled: false,
                        threshold: None,
                        fuse: false,
                        repeats: 3,
                    },
                )?;
                let mut cpu = [0.0; 3];
                let mut event = [0.0; 3];
                let mut resident = [0.0; 3];
                let mut exchange = [0.0; 3];
                for trial in 0..=3 {
                    let start = Instant::now();
                    cpu_plan.apply(&pool, &input, &mut cpu_result);
                    let cpu_ms = milliseconds(start);
                    let start = Instant::now();
                    gpu.write(&plan.real, &input)?;
                    let ((), event_ms, resident_ms) = gpu.timed(|| plan.evolve(gpu, &api))?;
                    gpu.download_into(&plan.real, &mut gpu_result)?;
                    let exchange_ms = milliseconds(start);
                    let heat_error = discrepancy(&gpu_result, &stencil_cpu)
                        .max(discrepancy(&cpu_result, &stencil_cpu))
                        .max(discrepancy(&stencil_gpu.field, &stencil_cpu));
                    if heat_error > 1e-4 {
                        return Err(format!(
                            "heat FFT FP32 mismatch {n}x{n} steps={steps} max_abs={heat_error:.3e}"
                        ));
                    }
                    if trial > 0 {
                        cpu[trial - 1] = cpu_ms;
                        event[trial - 1] = event_ms;
                        resident[trial - 1] = resident_ms;
                        exchange[trial - 1] = exchange_ms;
                    }
                }
                let error = discrepancy(&gpu_result, &stencil_cpu)
                    .max(discrepancy(&cpu_result, &stencil_cpu));
                println!(
                    "heat-fft n={n} steps={steps} cpu_stencil={cpu_direct_ms:.4} cpu_fft={:.4} cuda_stencil_device={:.4} cuda_stencil_exchange={:.4} cufft_device={:.4} cufft_resident={:.4} cufft_exchange={:.4} cpu_plan={cpu_plan_ms:.4} cpu_weights={cpu_weights_ms:.4} cufft_plan={gpu_plan_ms:.4} cufft_weights={gpu_weights_ms:.4} ms max_abs={error:.3e}",
                    median(cpu),
                    stencil_gpu.gpu_ms,
                    stencil_gpu.transfer_ms,
                    median(event),
                    median(resident),
                    median(exchange)
                );
            }
        }
        Ok(())
    })
}
