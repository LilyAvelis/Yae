use super::native::with_gpu;
use std::ptr;
use std::time::Instant;

pub struct Options {
    pub tiled: bool,
    pub threshold: Option<f32>,
    pub fuse: bool,
    pub repeats: usize,
}

pub struct Report {
    pub field: Vec<f32>,
    pub above: Option<u32>,
    pub gpu_ms: f64,
    pub resident_ms: f64,
    pub transfer_ms: f64,
    pub first_ms: f64,
}

pub fn run(initial: &[f32], n: usize, steps: usize, options: Options) -> Result<Report, String> {
    if !(32..=8192).contains(&n)
        || !n.is_power_of_two()
        || initial.len() != n * n
        || options.repeats == 0
        || initial.iter().any(|value| !value.is_finite())
        || options.threshold.is_some_and(|value| !value.is_finite())
    {
        return Err(
            "Expected a finite square FP32 field with power-of-two width 32 to 8192".into(),
        );
    }
    let first_start = Instant::now();
    with_gpu(include_str!("../../heat2d.cu"), |gpu| {
        let stencil = gpu.kernel(if options.tiled {
            c"heat_tiled"
        } else {
            c"heat_linear"
        })?;
        let reduce = gpu.kernel(c"count_above")?;
        let a = gpu.allocate::<f32>(initial.len())?;
        let b = gpu.allocate::<f32>(initial.len())?;
        let counter = gpu.allocate::<u32>(1)?;
        let mut packed = if options.tiled {
            vec![0.; initial.len()]
        } else {
            Vec::new()
        };
        let mut field = vec![0.; initial.len()];
        let mut above = None;
        let mut shift = n.trailing_zeros();
        let mut cells = initial.len() as u32;
        let grid = [cells.div_ceil(256), 1, 1];
        let mut threshold = options.threshold.unwrap_or(0.);
        let mut total = (0., 0., 0.);
        let mut first_ms = 0.;
        for repeat in 0..=options.repeats {
            let start = Instant::now();
            let upload = if options.tiled {
                for (tile, out) in packed.chunks_exact_mut(256).enumerate() {
                    let x = tile % (n / 32) * 32;
                    let y = tile / (n / 32) * 8;
                    for (row, dst) in out.chunks_exact_mut(32).enumerate() {
                        let i = (y + row) * n + x;
                        dst.copy_from_slice(&initial[i..i + 32]);
                    }
                }
                packed.as_slice()
            } else {
                initial
            };
            gpu.write(&a, upload)?;
            if options.threshold.is_some() {
                gpu.write(&counter, &[0])?;
            }
            let mut counter_ptr = counter.address();
            let fused = options.fuse && options.threshold.is_some() && steps != 0;
            let (last, gpu_ms, resident) = gpu.timed(|| {
                let (mut src, mut dst) = (&a, &b);
                for step in 0..steps {
                    let mut src_ptr = src.address();
                    let mut dst_ptr = dst.address();
                    let mut count = i32::from(fused && step + 1 == steps);
                    let mut args = [
                        ptr::from_mut(&mut src_ptr).cast(),
                        ptr::from_mut(&mut dst_ptr).cast(),
                        ptr::from_mut(&mut shift).cast(),
                        ptr::from_mut(&mut count).cast(),
                        ptr::from_mut(&mut threshold).cast(),
                        ptr::from_mut(&mut counter_ptr).cast(),
                    ];
                    // The grid covers every cell. Input and output buffers are disjoint.
                    unsafe {
                        gpu.launch(&stencil, grid, [256, 1, 1], &mut args)?;
                    }
                    std::mem::swap(&mut src, &mut dst);
                }
                if options.threshold.is_some() && !fused {
                    let mut src_ptr = src.address();
                    let mut args = [
                        ptr::from_mut(&mut src_ptr).cast(),
                        ptr::from_mut(&mut cells).cast(),
                        ptr::from_mut(&mut threshold).cast(),
                        ptr::from_mut(&mut counter_ptr).cast(),
                    ];
                    // The reduction reads the complete field in its current layout.
                    unsafe {
                        gpu.launch(&reduce, grid, [256, 1, 1], &mut args)?;
                    }
                }
                Ok(src)
            })?;
            if options.tiled {
                gpu.download_into(last, &mut packed)?;
                for (tile, input) in packed.chunks_exact(256).enumerate() {
                    let x = tile % (n / 32) * 32;
                    let y = tile / (n / 32) * 8;
                    for (row, src) in input.chunks_exact(32).enumerate() {
                        let i = (y + row) * n + x;
                        field[i..i + 32].copy_from_slice(src);
                    }
                }
            } else {
                gpu.download_into(last, &mut field)?;
            }
            if options.threshold.is_some() {
                above = Some(gpu.download(&counter)?[0]);
            }
            if repeat == 0 {
                first_ms = first_start.elapsed().as_secs_f64() * 1000.;
            } else {
                total.0 += gpu_ms;
                total.1 += resident;
                total.2 += start.elapsed().as_secs_f64() * 1000.;
            }
        }
        let repeats = options.repeats as f64;
        Ok(Report {
            field,
            above,
            gpu_ms: total.0 / repeats,
            resident_ms: total.1 / repeats,
            transfer_ms: total.2 / repeats,
            first_ms,
        })
    })
}
