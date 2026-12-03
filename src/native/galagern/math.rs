use super::{abi::*, arg};
use crate::cuda::native::{Buffer, Kernel, Session, graph::Graph};

pub(super) fn is_math(command: &str) -> bool {
    matches!(
        command.split_ascii_whitespace().next(),
        Some("作数列" | "算图行" | "算图批" | "查数果" | "作亮层" | "算亮和" | "算亮显" | "查亮点")
    )
}

pub(super) fn short_reply(command: &str) -> bool {
    command.split_ascii_whitespace().next() != Some("查数果")
}

pub(super) struct Runtime<'session, 'context> {
    graph: Option<([u32; 2], Graph<'session, 'context>)>,
    batch_graph: Option<([u32; 2], Graph<'session, 'context>)>,
    gpu: &'session Session<'context>,
    prepare: Kernel<'session>,
    compute: Kernel<'session>,
    batch: Kernel<'session>,
    brightness: Kernel<'session>,
    arena: Buffer<'context, u32>,
    job: Buffer<'context, u8>,
    pub count: u32,
}

impl<'session, 'context: 'session> Runtime<'session, 'context> {
    pub fn new(gpu: &'session Session<'context>) -> Result<Option<Self>, String> {
        let Some(arena) = gpu.try_allocate(MATH_ARENA_WORDS)? else {
            return Ok(None);
        };
        let Some(job) = gpu.try_allocate(MATH_JOB_BYTES)? else {
            return Ok(None);
        };
        gpu.write(&job, &[0u8; MATH_JOB_BYTES])?;
        Ok(Some(Self {
            graph: None,
            batch_graph: None,
            gpu,
            prepare: gpu.kernel(c"galagern_math_prepare")?,
            compute: gpu.kernel(c"galagern_math_compute")?,
            batch: gpu.kernel(c"galagern_math_batch")?,
            brightness: gpu.kernel(c"galagern_brightness_compute")?,
            arena,
            job,
            count: 0,
        }))
    }

    pub fn launch(
        &mut self,
        command: &str,
        mut state: u64,
        mut packet: u64,
        mut reply: u64,
    ) -> Result<(), String> {
        let mut words = command.split_ascii_whitespace();
        // The size hint only selects grid geometry, including for malformed text.
        // The GPU checks all parameters and its grid-stride loop handles any valid count.
        let head = words.next();
        let batch = head == Some("算图批");
        let lanes = match head {
            Some("作数列") => words
                .next()
                .and_then(|text| text.parse::<u32>().ok())
                .filter(|&count| count as usize <= MATH_LIMIT)
                .unwrap_or(1),
            Some("作亮层") => words
                .next()
                .and_then(|text| text.parse::<u32>().ok())
                .filter(|&width| width <= BRIGHT_MAX_WIDTH)
                .map(|width| width * width)
                .unwrap_or(1),
            Some("算图行" | "算图批" | "算亮和" | "算亮显") => self.count,
            _ => 1,
        };
        let threads = if matches!(head, Some("作亮层" | "算亮和" | "算亮显" | "查亮点"))
        {
            BRIGHT_THREADS
        } else {
            MATH_THREADS
        };
        let grid = lanes.max(1).div_ceil(threads);
        let geometry = [grid, threads];
        let cached = if batch {
            &self.batch_graph
        } else {
            &self.graph
        };
        if let Some((_, graph)) = cached.as_ref().filter(|(size, _)| *size == geometry) {
            return graph.launch();
        }
        let (mut job, mut arena) = (self.job.address(), self.arena.address());
        let graph = unsafe {
            self.gpu.capture(|| {
                self.gpu.launch(
                    &self.prepare,
                    [1, 1, 1],
                    [1, 1, 1],
                    &mut [
                        arg(&mut state),
                        arg(&mut packet),
                        arg(&mut job),
                        arg(&mut reply),
                        arg(&mut arena),
                    ],
                )?;
                if batch {
                    self.launch_compute(&self.batch, grid, threads)
                } else {
                    self.compute(grid, threads)
                }
            })?
        };
        let cached = if batch {
            &mut self.batch_graph
        } else {
            &mut self.graph
        };
        let (_, graph) = cached.insert((geometry, graph));
        graph.launch()
    }

    fn compute(&self, grid: u32, threads: u32) -> Result<(), String> {
        let kernel = if threads == BRIGHT_THREADS {
            &self.brightness
        } else {
            &self.compute
        };
        self.launch_compute(kernel, grid, threads)
    }

    fn launch_compute(&self, kernel: &Kernel<'_>, grid: u32, threads: u32) -> Result<(), String> {
        let (mut job, mut arena) = (self.job.address(), self.arena.address());
        unsafe {
            self.gpu.launch(
                kernel,
                [grid, 1, 1],
                [threads, 1, 1],
                &mut [arg(&mut job), arg(&mut arena)],
            )
        }
    }

    pub fn results(&self) -> Result<Vec<u32>, String> {
        let mut result = vec![0; self.count as usize * 3];
        self.gpu
            .download_range_into(&self.arena, MATH_LIMIT, &mut result)?;
        Ok(result)
    }

    pub fn brightness_results(&self, pixel_bytes: usize) -> Result<Vec<u32>, String> {
        let pixels = self.count as usize;
        if !pixels.is_multiple_of(4) || !matches!(pixel_bytes, 1 | 2) {
            return Err("Invalid brightness verification size".into());
        }
        let mut result = vec![0; pixels * pixel_bytes / 4];
        self.gpu
            .download_range_into(&self.arena, pixels / 2, &mut result)?;
        Ok(result)
    }

    pub fn brightness_kernel_us(&self) -> Result<f64, String> {
        let grid = self.count.div_ceil(BRIGHT_THREADS);
        Ok(self.gpu.timed(|| self.compute(grid, BRIGHT_THREADS))?.1 * 1000.0)
    }

    /// Same CUDA kernel and current inputs for both physical instruction layouts.
    pub fn compare(&self, packed: &[[u32; 2]], samples: usize) -> Result<[f64; 3], String> {
        let grid = self.count.div_ceil(MATH_THREADS);
        let baseline = self.gpu.upload(packed.as_flattened())?;
        let comparison = self.gpu.kernel(c"galagern_math_compare")?;
        let (mut job, mut arena) = (self.job.address(), self.arena.address());
        let mut source = baseline.address();
        let mut compare = |mut stride: u32| unsafe {
            self.gpu.launch(
                &comparison,
                [grid, 1, 1],
                [MATH_THREADS, 1, 1],
                &mut [
                    arg(&mut job),
                    arg(&mut arena),
                    arg(&mut source),
                    arg(&mut stride),
                ],
            )
        };
        let mut series: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::with_capacity(samples));
        for _ in 0..2 {
            self.compute(grid, MATH_THREADS)?;
            compare(1)?;
            compare(2)?;
        }
        for sample in 0..samples {
            series[0].push(self.gpu.timed(|| self.compute(grid, MATH_THREADS))?.1);
            for index in [1 + sample % 2, 2 - sample % 2] {
                series[index].push(self.gpu.timed(|| compare(index as u32))?.1);
            }
        }

        // Verify packed versus planar regardless of which variant was timed last.
        compare(2)?;
        self.gpu.sync()?;
        let packed_result = self.results()?;
        compare(1)?;
        self.gpu.sync()?;
        if self.results()? != packed_result {
            return Err("YAE1 packed versus planar results differ".into());
        }
        Ok(series.map(|mut samples| {
            samples.sort_by(f64::total_cmp);
            samples[samples.len() / 2] * 1000.0
        }))
    }
}
