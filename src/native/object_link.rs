use crate::cuda::native::{Buffer, Kernel, Session, staging::Staging, with_gpu};
use rayon::prelude::*;
use std::{
    ffi::c_void,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Instant,
};

const SOURCE: &str = include_str!("../../object-link.cu");
const BLOCK: u32 = 256;
const TICKS: usize = 16;
const TRIALS: usize = 11;

// Four words per object: export ID, two imports, and an operation.
type Object = [u32; 4];
type Links = [u32; 2];

fn mix(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846ca68b);
    value ^ (value >> 16)
}

fn fixture(count: usize) -> (Vec<Object>, Vec<u32>) {
    let symbol = |slot: usize| (slot as u32 + 1).wrapping_mul(0x9e3779b9);
    let objects = (0..count)
        .map(|slot| {
            let a = mix(slot as u32) as usize & (count - 1);
            let b = mix(slot as u32 ^ 0x42ca6e91) as usize & (count - 1);
            [symbol(slot), symbol(a), symbol(b), slot as u32 % 3]
        })
        .collect();
    let seeds = (0..count).map(|slot| mix(slot as u32 ^ 7)).collect();
    (objects, seeds)
}

struct Cpu {
    table: Vec<AtomicU64>,
    links: Vec<Links>,
    state: [Vec<u32>; 2],
}

impl Cpu {
    fn new(count: usize) -> Self {
        Self {
            table: (0..count.next_power_of_two() * 2)
                .map(|_| AtomicU64::new(0))
                .collect(),
            links: vec![[0; 2]; count],
            state: [vec![0; count], vec![0; count]],
        }
    }

    fn link(&mut self, objects: &[Object], parallel: bool, parallel_build: bool) {
        let mask = self.table.len() - 1;
        // The CPU oracle receives only fixtures with unique, nonzero exports.
        if parallel_build {
            self.table
                .par_iter_mut()
                .for_each(|slot| *slot.get_mut() = 0);
            objects.par_iter().enumerate().for_each(|(i, &[id, ..])| {
                let mut slot = mix(id) as usize & mask;
                let entry = (u64::from(id) << 32) | i as u64;
                while self.table[slot]
                    .compare_exchange(0, entry, Relaxed, Relaxed)
                    .is_err()
                {
                    slot = (slot + 1) & mask;
                }
            });
        } else {
            self.table.iter_mut().for_each(|slot| *slot.get_mut() = 0);
            for (i, &[id, ..]) in objects.iter().enumerate() {
                let mut slot = mix(id) as usize & mask;
                while *self.table[slot].get_mut() != 0 {
                    slot = (slot + 1) & mask;
                }
                *self.table[slot].get_mut() = (u64::from(id) << 32) | i as u64;
            }
        }
        let resolve = |id| {
            let mut slot = mix(id) as usize & mask;
            loop {
                let entry = self.table[slot].load(Relaxed);
                if entry >> 32 == u64::from(id) {
                    return entry as u32;
                }
                assert_ne!(entry, 0, "invalid fixture reference");
                slot = (slot + 1) & mask;
            }
        };
        let patch = |(links, &[_, left, right, _]): (&mut Links, &Object)| {
            *links = [resolve(left), resolve(right)];
        };
        if parallel {
            self.links.par_iter_mut().zip(objects).for_each(patch);
        } else {
            self.links.iter_mut().zip(objects).for_each(patch);
        }
    }

    fn execute(&mut self, objects: &[Object], seeds: &[u32], parallel: bool) -> &[u32] {
        for tick in 0..TICKS {
            let [even, odd] = &mut self.state;
            let (state, next) = match tick {
                0 => (seeds, even),
                tick if tick % 2 == 0 => (odd.as_slice(), even),
                _ => (even.as_slice(), odd),
            };
            let eval = |(i, out): (usize, &mut u32)| {
                let [a, b] = self.links[i].map(|slot| state[slot as usize]);
                let v = state[i];
                *out = match objects[i][3] {
                    0 => v.wrapping_add(a).wrapping_add(b),
                    1 => v ^ a.wrapping_add(b.wrapping_mul(17)),
                    2 => v.wrapping_add(a).wrapping_mul(3).wrapping_sub(b),
                    _ => unreachable!("fixture opcode"),
                };
            };
            if parallel {
                next.par_iter_mut().enumerate().for_each(eval);
            } else {
                next.iter_mut().enumerate().for_each(eval);
            }
        }
        &self.state[(TICKS - 1) % 2]
    }
}

pub(super) fn launch(
    session: &Session<'_>,
    kernel: &Kernel<'_>,
    work: u32,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    // Used only by Job, whose arguments match the scalar signatures and address
    // allocations large enough for the declared work size.
    unsafe { session.launch(kernel, [work.div_ceil(BLOCK), 1, 1], [BLOCK, 1, 1], args) }
}

pub(super) fn param<T>(value: &T) -> *mut c_void {
    std::ptr::from_ref(value).cast_mut().cast()
}

struct Kernels<'s> {
    clear: Kernel<'s>,
    index: Kernel<'s>,
    patch: Kernel<'s>,
    tick: Kernel<'s>,
    digest: Kernel<'s>,
}

impl<'s> Kernels<'s> {
    fn load(gpu: &'s Session<'_>) -> Result<Self, String> {
        Ok(Self {
            clear: gpu.kernel(c"clear_symbols")?,
            index: gpu.kernel(c"index_exports")?,
            patch: gpu.kernel(c"patch_imports")?,
            tick: gpu.kernel(c"execute_tick")?,
            digest: gpu.kernel(c"digest_state")?,
        })
    }
}

struct Job<'ctx> {
    objects: Buffer<'ctx, u32>,
    seeds: Buffer<'ctx, u32>,
    table: Buffer<'ctx, u64>,
    links: Buffer<'ctx, u32>,
    state: [Buffer<'ctx, u32>; 2],
    summary: Buffer<'ctx, u32>,
    count: u32,
    capacity: u32,
}

impl<'ctx> Job<'ctx> {
    fn new(gpu: &Session<'ctx>, count: usize) -> Result<Self, String> {
        let capacity = count.next_power_of_two() * 2;
        Ok(Self {
            objects: gpu.allocate(count * 4)?,
            seeds: gpu.allocate(count)?,
            table: gpu.allocate(capacity)?,
            links: gpu.allocate(count * 2)?,
            state: [gpu.allocate(count)?, gpu.allocate(count)?],
            summary: gpu.allocate(2)?,
            count: count as u32,
            capacity: capacity as u32,
        })
    }

    fn upload(
        &self,
        staging: &mut Staging<'_, '_>,
        objects: &[Object],
        seeds: &[u32],
    ) -> Result<(), String> {
        staging.write(&self.objects, objects.as_flattened())?;
        staging.write(&self.seeds, seeds)
    }

    fn link(&self, gpu: &Session<'_>, k: &Kernels<'_>) -> Result<(), String> {
        let table = self.table.address();
        let summary = self.summary.address();
        let objects = self.objects.address();
        let links = self.links.address();
        let mask = self.capacity - 1;
        let count = param(&self.count);
        launch(
            gpu,
            &k.clear,
            self.capacity,
            &mut [param(&table), param(&summary), param(&self.capacity)],
        )?;
        launch(
            gpu,
            &k.index,
            self.count,
            &mut [
                param(&objects),
                param(&table),
                param(&summary),
                count,
                param(&mask),
            ],
        )?;
        launch(
            gpu,
            &k.patch,
            self.count,
            &mut [
                param(&objects),
                param(&table),
                param(&links),
                param(&summary),
                count,
                param(&mask),
            ],
        )
    }

    fn execute(&self, gpu: &Session<'_>, k: &Kernels<'_>) -> Result<(), String> {
        let objects = self.objects.address();
        let links = self.links.address();
        let summary = self.summary.address();
        let mut previous = self.seeds.address();
        for tick in 0..TICKS {
            let next = self.state[tick % 2].address();
            launch(
                gpu,
                &k.tick,
                self.count,
                &mut [
                    param(&objects),
                    param(&links),
                    param(&previous),
                    param(&next),
                    param(&summary),
                    param(&self.count),
                ],
            )?;
            previous = next;
        }
        Ok(())
    }

    fn output(&self) -> &Buffer<'ctx, u32> {
        &self.state[(TICKS - 1) % 2]
    }

    fn digest(&self, gpu: &Session<'_>, k: &Kernels<'_>) -> Result<(), String> {
        launch(
            gpu,
            &k.digest,
            self.count,
            &mut [
                param(&self.output().address()),
                param(&self.summary.address()),
                param(&self.count),
            ],
        )
    }
}

fn error_cases(gpu: &Session<'_>, k: &Kernels<'_>) -> Result<(), String> {
    let job = Job::new(gpu, 2)?;
    let mut staging = Staging::new(gpu, 32)?;
    for (objects, flags) in [
        ([[0, 1, 1, 0], [1, 1, 1, 0]], 1),
        ([[1, 1, 1, 0], [1, 1, 1, 0]], 2),
        ([[1, 2, 3, 0], [2, 2, 1, 0]], 4),
        ([[1, 2, 1, 3], [2, 1, 2, 0]], 8),
    ] {
        let untouched = [10, 20];
        for state in &job.state {
            gpu.write(state, &untouched)?;
        }
        job.upload(&mut staging, &objects, &[1, 2])?;
        job.link(gpu, k)?;
        job.execute(gpu, k)?;
        job.digest(gpu, k)?;
        if gpu.download(&job.summary)? != [flags, 0] {
            return Err(format!("Expected object linker error {flags}"));
        }
        for state in &job.state {
            if gpu.download(state)? != untouched {
                return Err("Linker error did not stop object execution".into());
            }
        }
    }
    Ok(())
}

fn us(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}

fn median(mut values: [f64; TRIALS]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[TRIALS / 2]
}

fn benchmark(
    gpu: &Session<'_>,
    k: &Kernels<'_>,
    pool: &rayon::ThreadPool,
    count: usize,
) -> Result<(), String> {
    let (objects, seeds) = fixture(count);
    let mut cpu = Cpu::new(count);
    cpu.link(&objects, false, false);
    for (obj, links) in objects.iter().zip(&cpu.links) {
        if objects[links[0] as usize][0] != obj[1] || objects[links[1] as usize][0] != obj[2] {
            return Err("CPU resolved an import to the wrong object".into());
        }
    }
    let expected = cpu.execute(&objects, &seeds, false).to_vec();
    let digest = expected
        .iter()
        .enumerate()
        .fold(0, |acc, (i, &value)| acc ^ mix(i as u32 ^ value));
    let job = Job::new(gpu, count)?;
    let mut staging = Staging::new(gpu, size_of_val(objects.as_slice()))?;
    job.upload(&mut staging, &objects, &seeds)?;
    staging.finish()?;
    let start = Instant::now();
    // All captured addresses belong to job, which outlives all three graphs.
    let (link, execution, program) = unsafe {
        (
            gpu.capture(|| job.link(gpu, k))?,
            gpu.capture(|| job.execute(gpu, k))?,
            gpu.capture(|| {
                job.link(gpu, k)?;
                job.execute(gpu, k)?;
                job.digest(gpu, k)
            })?,
        )
    };
    let graph_setup = us(start);
    for _ in 0..4 {
        link.launch()?;
        execution.launch()?;
        program.launch()?;
    }
    let verify = |cpu: &Cpu| -> Result<(), String> {
        if gpu.download(&job.summary)? != [0, digest]
            || gpu.download(&job.links)? != cpu.links.as_flattened()
            || gpu.download(job.output())? != expected
        {
            return Err(format!(
                "CPU/GPU object program mismatch at {count} objects"
            ));
        }
        Ok(())
    };
    verify(&cpu)?;

    for (parallel, parallel_build) in [(false, false), (true, false), (true, true)] {
        let mut samples = [[0.; 3]; TRIALS];
        let mut measure = || -> Result<(), String> {
            for [link, ticks, total] in &mut samples {
                let start = Instant::now();
                cpu.link(&objects, parallel, parallel_build);
                *link = us(start);
                let tick_start = Instant::now();
                let output = cpu.execute(&objects, &seeds, parallel);
                *ticks = us(tick_start);
                *total = us(start);
                if output != expected {
                    return Err("CPU program result differs between runners".into());
                }
            }
            Ok(())
        };
        if parallel {
            pool.install(measure)?;
        } else {
            measure()?;
        }
        let [link, execute, total] =
            std::array::from_fn(|column| median(samples.map(|row| row[column])));
        println!(
            "objects={count} cpu_threads={} index_threads={} link_us={link:.2} ticks_us={execute:.2} link_and_ticks_us={total:.2}",
            if parallel { 16 } else { 1 },
            if parallel_build { 16 } else { 1 }
        );
    }

    let mut samples = [[0.; 5]; TRIALS];
    let mut summary = [0; 2];
    for [link_time, tick_time, device_time, wall_time, full_time] in &mut samples {
        *link_time = 1000. * gpu.timed(|| link.launch())?.1;
        *tick_time = 1000. * gpu.timed(|| execution.launch())?.1;
        let (_, device, wall) = gpu.timed(|| program.launch())?;
        *device_time = 1000. * device;
        *wall_time = 1000. * wall;
        let start = Instant::now();
        job.upload(&mut staging, &objects, &seeds)?;
        program.launch()?;
        gpu.download_into(&job.summary, &mut summary)?;
        *full_time = us(start);
        if summary != [0, digest] {
            return Err("Object program returned an unexpected checksum or status".into());
        }
    }
    verify(&cpu)?;
    let [link, execute, device, wall, full] =
        std::array::from_fn(|column| median(samples.map(|row| row[column])));
    println!(
        "objects={count} gpu_link_us={link:.2} gpu_ticks_us={execute:.2} gpu_program_us={device:.2} submit_wait_us={wall:.2} upload_and_summary_us={full:.2} graph_setup_us={graph_setup:.2} parity=OK"
    );
    Ok(())
}

pub(super) fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|error| error.to_string())?;
    println!(
        "{TICKS} ticks, two symbol imports per object, medians of {TRIALS}. One CUDA graph submission for linking + execution + checksum. Full includes host staging, upload, and 8-byte readback."
    );
    let setup = Instant::now();
    with_gpu(SOURCE, |gpu| {
        let kernels = Kernels::load(gpu)?;
        println!("cuda_context_compile_and_load_us={:.2}", us(setup));
        error_cases(gpu, &kernels)?;
        println!("link errors: invalid symbol, duplicate, unresolved, invalid opcode: OK");
        for count in [64, 1_024, 2_048, 4_096, 8_192, 16_384, 262_144, 1_048_576] {
            benchmark(gpu, &kernels, &pool, count)?;
        }
        Ok(())
    })
}
