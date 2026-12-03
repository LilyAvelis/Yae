use super::heat;
use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use std::time::Instant;

struct Frames<'a> {
    a: Buffer<'a, f32>,
    b: Buffer<'a, f32>,
    early: Buffer<'a, f32>,
    unused_counter: Buffer<'a, u32>,
    width: u32,
}

impl<'a> Frames<'a> {
    fn new(gpu: &Session<'a>, width: u32) -> Result<Self, String> {
        let size = (width * width) as usize;
        Ok(Self {
            a: gpu.allocate(size)?,
            b: gpu.allocate(size)?,
            early: gpu.allocate(size)?,
            unused_counter: gpu.allocate(1)?,
            width,
        })
    }

    fn compute(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        group: u32,
    ) -> Result<(&Buffer<'a, f32>, u32), String> {
        let mut previous = &self.a;
        let mut step = 0;
        let mut launches = 0;
        for frame in [5, 65] {
            while step < frame {
                let mut steps = group.min(frame - step);
                let output = if step + steps == 5 {
                    &self.early
                } else if std::ptr::eq(previous, &self.a) {
                    &self.b
                } else {
                    &self.a
                };
                let (mut source, mut target) = (previous.address(), output.address());
                let mut shift = self.width.ilog2();
                let mut fused = 0i32;
                let mut threshold = 0.0f32;
                let mut count = self.unused_counter.address();
                let prefix = [
                    std::ptr::from_mut(&mut source).cast(),
                    std::ptr::from_mut(&mut target).cast(),
                    std::ptr::from_mut(&mut shift).cast(),
                ];
                // Both launches cover the whole square and use disjoint input/output.
                unsafe {
                    if group == 1 {
                        let mut args = [
                            prefix[0],
                            prefix[1],
                            prefix[2],
                            std::ptr::from_mut(&mut fused).cast(),
                            std::ptr::from_mut(&mut threshold).cast(),
                            std::ptr::from_mut(&mut count).cast(),
                        ];
                        gpu.launch(
                            kernel,
                            [self.width * self.width / 256, 1, 1],
                            [256, 1, 1],
                            &mut args,
                        )?;
                    } else {
                        let mut args = [
                            prefix[0],
                            prefix[1],
                            prefix[2],
                            std::ptr::from_mut(&mut steps).cast(),
                        ];
                        gpu.launch(
                            kernel,
                            [self.width / 16, self.width / 16, 1],
                            [256, 1, 1],
                            &mut args,
                        )?;
                    }
                }
                previous = output;
                step += steps;
                launches += 1;
            }
        }
        Ok((previous, launches))
    }
}

pub(super) fn run() -> Result<(), String> {
    let cpu_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|error| error.to_string())?;
    with_gpu(include_str!("../../heat2d.cu"), |gpu| {
        let baseline = gpu.kernel(c"heat_linear")?;
        let tiled = gpu.kernel(c"heat_time_tile")?;
        for width in [32usize, 256, 1024, 2048] {
            let mut input = vec![0.; width * width];
            for (i, cell) in input.iter_mut().enumerate() {
                let (x, y) = (i % width, i / width);
                *cell = f32::from((x + y).is_multiple_of(11)) * 0.25
                    + f32::from(x == 0 || y + 1 == width);
            }
            let (first, cpu_first) = heat::cpu(&input, width, 5, Some(&cpu_pool));
            let (last, cpu_last) = heat::cpu(&first, width, 60, Some(&cpu_pool));
            let device = Frames::new(gpu, width as u32)?;
            for group in [1, 2, 4, 8] {
                let kernel = if group == 1 { &baseline } else { &tiled };
                let mut device_ms = [0.; 5];
                let mut exchange_ms = [0.; 5];
                let mut launches = 0;
                let mut error = 0f32;
                for (resident, exchange) in device_ms.iter_mut().zip(&mut exchange_ms) {
                    let start = Instant::now();
                    gpu.write(&device.a, &input)?;
                    let ((final_frame, groups), gpu_ms, _) =
                        gpu.timed(|| device.compute(gpu, kernel, group))?;
                    let early_read = gpu.download(&device.early)?;
                    let final_read = gpu.download(final_frame)?;
                    *exchange = start.elapsed().as_secs_f64() * 1000.;
                    *resident = gpu_ms;
                    launches = groups;
                    for (actual, expected) in early_read
                        .iter()
                        .zip(&first)
                        .chain(final_read.iter().zip(&last))
                    {
                        if !actual.is_finite() {
                            return Err("Heat tile produced a non-finite cell".into());
                        }
                        error = error.max((actual - expected).abs());
                    }
                    if error > 5e-6 {
                        return Err(format!("Heat tile replay error exceeds 5e-6: {error}"));
                    }
                }
                device_ms.sort_by(f64::total_cmp);
                exchange_ms.sort_by(f64::total_cmp);
                println!(
                    "heat-tiles n={width} group={group} frames=5,65 launches={launches} cpu16={:.4} resident={:.4} exchange_two_frames={:.4} max_error={error:.3e} parity=OK",
                    cpu_first + cpu_last,
                    device_ms[2],
                    exchange_ms[2]
                );
            }
        }
        Ok(())
    })
}
