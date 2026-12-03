use super::heat;
use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use rayon::prelude::*;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const SOURCE: &str = concat!(
    include_str!("../../heat2d.cu"),
    "\n",
    include_str!("../../heat-render.cu")
);
const REPEATS: usize = 5;
const BLOCK: u32 = 256;

struct Frame<'a> {
    seed: Buffer<'a, f32>,
    first: Buffer<'a, f32>,
    second: Buffer<'a, f32>,
    rgba: Buffer<'a, u32>,
    width: u32,
}

impl<'a> Frame<'a> {
    fn new(gpu: &Session<'a>, seed: &[f32], width: u32) -> Result<Self, String> {
        Ok(Self {
            seed: gpu.upload(seed)?,
            first: gpu.allocate(seed.len())?,
            second: gpu.allocate(seed.len())?,
            rgba: gpu.allocate(seed.len())?,
            width,
        })
    }

    fn solve(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        steps: usize,
    ) -> Result<&Buffer<'a, f32>, String> {
        let (mut previous, mut next) = (&self.seed, &self.first);
        let mut shift = self.width.ilog2();
        let mut disabled = 0i32;
        let mut threshold = 0f32;
        let mut unused = 0u64;
        for _ in 0..steps {
            let (mut src, mut dst) = (previous.address(), next.address());
            let mut args = [
                std::ptr::from_mut(&mut src).cast(),
                std::ptr::from_mut(&mut dst).cast(),
                std::ptr::from_mut(&mut shift).cast(),
                std::ptr::from_mut(&mut disabled).cast(),
                std::ptr::from_mut(&mut threshold).cast(),
                std::ptr::from_mut(&mut unused).cast(),
            ];
            // Power-of-two fixture dimensions fill the entire grid. Source
            // and destination are disjoint; the disabled counter is unused.
            unsafe {
                gpu.launch(
                    kernel,
                    [self.width * self.width / BLOCK, 1, 1],
                    [BLOCK, 1, 1],
                    &mut args,
                )?
            };
            previous = next;
            next = if std::ptr::eq(next, &self.first) {
                &self.second
            } else {
                &self.first
            };
        }
        Ok(previous)
    }

    fn color(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        field: &Buffer<'_, f32>,
        palette: &Buffer<'_, u32>,
    ) -> Result<(), String> {
        let mut field = field.address();
        let mut palette = palette.address();
        let mut output = self.rgba.address();
        let mut cells = self.width * self.width;
        let mut args = [
            std::ptr::from_mut(&mut field).cast(),
            std::ptr::from_mut(&mut palette).cast(),
            std::ptr::from_mut(&mut output).cast(),
            std::ptr::from_mut(&mut cells).cast(),
        ];
        // One thread per output pixel; palette indices are clamped in the kernel.
        unsafe {
            gpu.launch(
                kernel,
                [cells.div_ceil(BLOCK), 1, 1],
                [BLOCK, 1, 1],
                &mut args,
            )
        }
    }
}

fn cpu_solve<'a>(
    seed: &'a [f32],
    scratch: &'a mut [Vec<f32>; 2],
    width: usize,
    steps: usize,
    pool: &rayon::ThreadPool,
) -> &'a [f32] {
    let [mut next, mut other] = scratch.each_mut().map(Vec::as_mut_slice);
    if steps == 0 {
        return seed;
    }
    pool.install(|| {
        let sweep = |src: &[f32], dst: &mut [f32]| {
            dst.par_chunks_exact_mut(width)
                .enumerate()
                .for_each(|(y, line)| heat::row(src, line, y, width));
        };
        sweep(seed, next);
        for _ in 1..steps {
            sweep(next, other);
            std::mem::swap(&mut next, &mut other);
        }
    });
    next
}

fn fixture(width: usize) -> Vec<f32> {
    (0..width * width)
        .map(|i| {
            let x = (i % width) as f32 / width as f32;
            let y = (i / width) as f32 / width as f32;
            let heat = |cx: f32, cy: f32, scale: f32| {
                (-scale * ((x - cx).powi(2) + (y - cy).powi(2))).exp()
            };
            (0.9 * heat(0.33, 0.35, 110.) + 0.65 * heat(0.72, 0.64, 55.) + 0.05).min(1.)
        })
        .collect()
}

fn median(mut times: [f64; REPEATS]) -> f64 {
    times.sort_unstable_by(f64::total_cmp);
    times[REPEATS / 2]
}

fn palette() -> [u32; 256] {
    std::array::from_fn(|i| {
        let [r, g, b] = heat::heat_color(i as f32 / 255.);
        u32::from_le_bytes([r, g, b, 255])
    })
}

pub fn preview(path: &Path) -> Result<(), String> {
    const WIDTH: usize = 512;
    let pixels = with_gpu(SOURCE, |gpu| {
        let seed = fixture(WIDTH);
        let frame = Frame::new(gpu, &seed, WIDTH as u32)?;
        let palette = gpu.upload(&palette())?;
        let solve = gpu.kernel(c"heat_linear")?;
        let color = gpu.kernel(c"heat_rgba")?;
        let field = frame.solve(gpu, &solve, 128)?;
        frame.color(gpu, &color, field, &palette)?;
        gpu.download(&frame.rgba)
    })?;
    let rgb: Vec<u8> = pixels
        .into_iter()
        .flat_map(|pixel| {
            let [r, g, b, _] = pixel.to_le_bytes();
            [r, g, b]
        })
        .collect();
    let file = std::fs::File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut file = BufWriter::new(file);
    write!(file, "P6\n{WIDTH} {WIDTH}\n255\n")
        .and_then(|()| file.write_all(&rgb))
        .and_then(|()| file.flush())
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|e| e.to_string())?;
    let palette = palette();
    println!(
        "Periodic FP32 heat -> RGBA8 pixels in VRAM; 16 CPU threads. Warm buffers/modules. Median of {REPEATS} per mode, ms. Output stays in VRAM, pixel readback for parity is excluded."
    );
    with_gpu(SOURCE, |gpu| {
        let solve = gpu.kernel(c"heat_linear")?;
        let color = gpu.kernel(c"heat_rgba")?;
        let device_palette = gpu.upload(&palette)?;
        for width in [256, 1024, 2048, 4096] {
            let seed = fixture(width);
            let frame = Frame::new(gpu, &seed, width as u32)?;
            let mut scratch = [vec![0.; seed.len()], vec![0.; seed.len()]];
            let mut cpu_rgba = vec![0; seed.len()];
            let mut actual = vec![0; seed.len()];
            for steps in [1, 32, 128] {
                let gpu_frame = || {
                    let field = frame.solve(gpu, &solve, steps)?;
                    frame.color(gpu, &color, field, &device_palette)
                };
                let mut cpu_frame = |color_on_gpu| {
                    let field = cpu_solve(&seed, &mut scratch, width, steps, &pool);
                    if color_on_gpu {
                        gpu.write(&frame.first, field)?;
                        frame.color(gpu, &color, &frame.first, &device_palette)
                    } else {
                        pool.install(|| {
                            cpu_rgba
                                .par_iter_mut()
                                .zip(field)
                                .for_each(|(pixel, &value)| {
                                    *pixel = palette[(value.clamp(0., 1.) * 255.) as usize];
                                });
                        });
                        gpu.write(&frame.rgba, &cpu_rgba)
                    }
                };
                let mut mode = |variant| match variant {
                    0 => gpu_frame(),
                    1 => {
                        gpu.write(&frame.seed, &seed)?;
                        gpu_frame()
                    }
                    2 => cpu_frame(true),
                    _ => cpu_frame(false),
                };
                mode(3)?;
                let expected = gpu.download(&frame.rgba)?;
                for variant in 0..3 {
                    mode(variant)?;
                    gpu.download_into(&frame.rgba, &mut actual)?;
                    if actual != expected {
                        return Err(format!(
                            "RGBA mismatch for {width}x{width}, steps={steps}, mode={variant}"
                        ));
                    }
                }
                let mut times = [[0.; 4]; REPEATS];
                for (sample, row) in times.iter_mut().enumerate() {
                    for i in 0..4 {
                        let variant = (sample + i) % 4;
                        let start = Instant::now();
                        mode(variant)?;
                        gpu.sync()?;
                        row[variant] = start.elapsed().as_secs_f64() * 1000.;
                    }
                }
                mode(0)?;
                gpu.download_into(&frame.rgba, &mut actual)?;
                if actual != expected {
                    return Err("Repeated GPU frame changed".into());
                }
                let [resident, with_upload, cpu_gpu_color, cpu_color] =
                    std::array::from_fn(|mode| median(times.map(|row| row[mode])));
                let solved = frame.solve(gpu, &solve, steps)?;
                gpu.sync()?;
                let mut device = [0.; REPEATS];
                let mut gpu_color = [0.; REPEATS];
                let mut upload = [0.; REPEATS];
                for ((combined, raster), host_upload) in
                    device.iter_mut().zip(&mut gpu_color).zip(&mut upload)
                {
                    *combined = gpu.timed(gpu_frame)?.1;
                    *raster = gpu
                        .timed(|| frame.color(gpu, &color, solved, &device_palette))?
                        .1;
                    let start = Instant::now();
                    gpu.write(&frame.seed, &seed)?;
                    *host_upload = start.elapsed().as_secs_f64() * 1000.;
                }
                println!(
                    "heat-render width={width} steps={steps} pixels={} frame_bytes={} gpu_events={:.4} gpu_color_events={:.4} h2d_only={:.4} gpu_resident={resident:.4} gpu_host_seed={with_upload:.4} cpu16_field_upload_gpu_color={cpu_gpu_color:.4} cpu16_rgba_upload={cpu_color:.4} pixels_exact=true",
                    seed.len(),
                    size_of_val(expected.as_slice()),
                    median(device),
                    median(gpu_color),
                    median(upload)
                );
            }
        }
        Ok(())
    })
}
