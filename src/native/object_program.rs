mod fixtures;

use super::object_link::{launch, param};
use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use fixtures::{Cpu, Program, fixture};
use std::time::Instant;

const SOURCE: &str = concat!(
    include_str!("../../object-link.cu"),
    "\n",
    include_str!("../../object-program.cu")
);
const SAMPLES: usize = 15;
const MAX_PACKED_OBJECTS: usize = 1 << 24;
const MAX_PACKED_RULES: usize = 256;

#[derive(Clone, Copy)]
enum Symbols {
    Hash,
    Dense,
}

#[derive(Clone, Copy)]
enum Executor {
    Global,
    Tiled,
    Packed,
}

struct Kernels<'s> {
    clear_hash: Kernel<'s>,
    index_hash: Kernel<'s>,
    patch_hash: Kernel<'s>,
    clear_dense: Kernel<'s>,
    index_dense: Kernel<'s>,
    patch_dense: Kernel<'s>,
    patch_packed: Kernel<'s>,
    tick: Kernel<'s>,
    tile: Kernel<'s>,
    tick_packed: Kernel<'s>,
}

impl<'s> Kernels<'s> {
    fn load(gpu: &'s Session<'_>) -> Result<Self, String> {
        Ok(Self {
            clear_hash: gpu.kernel(c"clear_symbols")?,
            index_hash: gpu.kernel(c"index_exports")?,
            patch_hash: gpu.kernel(c"program_patch_hash")?,
            clear_dense: gpu.kernel(c"program_clear_dense")?,
            index_dense: gpu.kernel(c"program_index_dense")?,
            patch_dense: gpu.kernel(c"program_patch_dense")?,
            patch_packed: gpu.kernel(c"program_patch_dense_packed")?,
            tick: gpu.kernel(c"program_tick")?,
            tile: gpu.kernel(c"program_tiled")?,
            tick_packed: gpu.kernel(c"program_tick_packed")?,
        })
    }
}

struct Job<'ctx> {
    objects: Buffer<'ctx, u32>,
    rules: Buffer<'ctx, u32>,
    seeds: Buffer<'ctx, u32>,
    hash: Buffer<'ctx, u64>,
    dense: Buffer<'ctx, u32>,
    linked: Buffer<'ctx, u32>,
    packed: Buffer<'ctx, u32>,
    state: [Buffer<'ctx, u32>; 2],
    summary: Buffer<'ctx, u32>,
    count: u32,
    rule_count: u32,
    hash_capacity: u32,
    ticks: u32,
}

impl<'ctx> Job<'ctx> {
    fn new(gpu: &Session<'ctx>, program: &Program) -> Result<Self, String> {
        let count = program.objects.len();
        let rules = program.rules.len();
        if count == 0
            || count > MAX_PACKED_OBJECTS
            || count != program.seeds.len()
            || rules == 0
            || rules > MAX_PACKED_RULES
            || program.ticks == 0
        {
            return Err("Invalid object program dimensions".into());
        }
        let capacity = count.next_power_of_two() * 2;
        Ok(Self {
            objects: gpu.upload(program.objects.as_slice().as_flattened())?,
            rules: gpu.upload(program.rules.as_slice().as_flattened())?,
            seeds: gpu.upload(&program.seeds)?,
            hash: gpu.allocate(capacity)?,
            dense: gpu.allocate(count)?,
            linked: gpu.allocate(count * 4)?,
            packed: gpu.allocate(count * 2)?,
            state: [gpu.allocate(count)?, gpu.allocate(count)?],
            summary: gpu.allocate(2)?,
            count: count as u32,
            rule_count: rules as u32,
            hash_capacity: capacity as u32,
            ticks: program.ticks,
        })
    }

    fn prepare(
        &self,
        gpu: &Session<'_>,
        k: &Kernels<'_>,
        mode: Symbols,
        executor: Executor,
    ) -> Result<(), String> {
        let objects = self.objects.address();
        let rules = self.rules.address();
        let summary = self.summary.address();
        let (table, capacity, bound, clear, index, patch, linked) = match (mode, executor) {
            (Symbols::Hash, Executor::Packed) => {
                return Err("Packed path requires a dense symbol map".into());
            }
            (Symbols::Hash, _) => (
                self.hash.address(),
                self.hash_capacity,
                self.hash_capacity - 1,
                &k.clear_hash,
                &k.index_hash,
                &k.patch_hash,
                self.linked.address(),
            ),
            (Symbols::Dense, executor) => (
                self.dense.address(),
                self.count,
                self.count,
                &k.clear_dense,
                &k.index_dense,
                if matches!(executor, Executor::Packed) {
                    &k.patch_packed
                } else {
                    &k.patch_dense
                },
                if matches!(executor, Executor::Packed) {
                    self.packed.address()
                } else {
                    self.linked.address()
                },
            ),
        };
        // Both linkers write the same resolved graph and validate its rule IDs.
        launch(
            gpu,
            clear,
            capacity,
            &mut [param(&table), param(&summary), param(&capacity)],
        )?;
        launch(
            gpu,
            index,
            self.count,
            &mut [
                param(&objects),
                param(&table),
                param(&summary),
                param(&self.count),
                param(&bound),
            ],
        )?;
        launch(
            gpu,
            patch,
            self.count,
            &mut [
                param(&objects),
                param(&rules),
                param(&table),
                param(&linked),
                param(&summary),
                param(&self.count),
                param(&bound),
                param(&self.rule_count),
            ],
        )
    }

    fn execute(&self, gpu: &Session<'_>, k: &Kernels<'_>, mode: Executor) -> Result<(), String> {
        let rules = self.rules.address();
        let summary = self.summary.address();
        let mut previous = self.seeds.address();
        let (links, kernel) = match mode {
            Executor::Global => (self.linked.address(), &k.tick),
            Executor::Packed => (self.packed.address(), &k.tick_packed),
            Executor::Tiled => {
                return launch(
                    gpu,
                    &k.tile,
                    self.count,
                    &mut [
                        param(&self.linked.address()),
                        param(&rules),
                        param(&previous),
                        param(&self.output(mode).address()),
                        param(&summary),
                        param(&self.count),
                        param(&self.ticks),
                    ],
                );
            }
        };
        for tick in 0..self.ticks {
            let next = self.state[(tick % 2) as usize].address();
            launch(
                gpu,
                kernel,
                self.count,
                &mut [
                    param(&links),
                    param(&rules),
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

    fn output(&self, mode: Executor) -> &Buffer<'ctx, u32> {
        match mode {
            Executor::Tiled => &self.state[0],
            _ => &self.state[((self.ticks - 1) % 2) as usize],
        }
    }

    fn verify(
        &self,
        gpu: &Session<'_>,
        variant: Variant,
        program: &Program,
        links: &[[u32; 2]],
        expected: &[u32],
    ) -> Result<(), String> {
        let summary = gpu.download(&self.summary)?;
        if summary != [0, u32::from(!program.closed_tiles)] {
            return Err(format!(
                "{}: wrong link status or graph partition: {summary:?}",
                variant.name
            ));
        }
        let correct_links = match variant.executor {
            Executor::Packed => gpu
                .download(&self.packed)?
                .chunks_exact(2)
                .zip(links)
                .zip(&program.objects)
                .all(|((actual, &[left, right]), object)| {
                    actual == [left | ((object[3] - 1) << 24), right]
                }),
            _ => gpu
                .download(&self.linked)?
                .chunks_exact(4)
                .zip(links)
                .zip(&program.objects)
                .all(|((actual, &[left, right]), object)| {
                    actual == [left, right, object[3] - 1, 0]
                }),
        };
        if !correct_links {
            return Err(format!(
                "{}: linked object or rule differs from CPU",
                variant.name
            ));
        }
        if gpu.download(self.output(variant.executor))? != expected {
            return Err(format!("{}: program output differs from CPU", variant.name));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Variant {
    name: &'static str,
    symbols: Symbols,
    executor: Executor,
}

const HASH: Variant = Variant {
    name: "hash_global",
    symbols: Symbols::Hash,
    executor: Executor::Global,
};
const DENSE: Variant = Variant {
    name: "dense_global",
    symbols: Symbols::Dense,
    executor: Executor::Global,
};
const TILED: Variant = Variant {
    name: "dense_tiled",
    symbols: Symbols::Dense,
    executor: Executor::Tiled,
};
const PACKED: Variant = Variant {
    name: "dense_packed",
    symbols: Symbols::Dense,
    executor: Executor::Packed,
};

fn median(mut values: [f64; SAMPLES]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[SAMPLES / 2]
}

fn medians<const C: usize>(samples: [[f64; C]; SAMPLES]) -> [f64; C] {
    std::array::from_fn(|column| median(samples.map(|sample| sample[column])))
}

fn cpu_measure(
    program: &Program,
    pool: &rayon::ThreadPool,
    links: &[[u32; 2]],
    expected: &[u32],
) -> Result<(), String> {
    let mut cpu = Cpu::new(program);
    let modes = [(false, false), (true, false), (true, true)];
    for (parallel, parallel_index) in modes {
        for tiled in [false, true] {
            if tiled && !program.closed_tiles {
                continue;
            }
            let mut samples = [[0.; 3]; SAMPLES];
            let mut measure = || -> Result<(), String> {
                cpu.link(program, parallel, parallel_index)?;
                if !cpu.links().eq(links.iter().copied())
                    || cpu.execute(program, parallel, tiled) != expected
                {
                    return Err("CPU linking or execution changed between paths".into());
                }
                for [link, execute, total] in &mut samples {
                    let start = Instant::now();
                    cpu.link(program, parallel, parallel_index)?;
                    let tick_start = Instant::now();
                    let output = cpu.execute(program, parallel, tiled);
                    let end = Instant::now();
                    *link = tick_start.duration_since(start).as_secs_f64() * 1e6;
                    *execute = end.duration_since(tick_start).as_secs_f64() * 1e6;
                    *total = end.duration_since(start).as_secs_f64() * 1e6;
                    if output != expected {
                        return Err("Repeated CPU object program output differs".into());
                    }
                }
                Ok(())
            };
            if parallel {
                pool.install(measure)?;
            } else {
                measure()?;
            }
            let [link, execute, total] = medians(samples);
            let threads = if parallel { 16 } else { 1 };
            let mode = if tiled { "tiled" } else { "global" };
            let index_threads = if parallel_index { 16 } else { 1 };
            println!(
                "cpu={mode} threads={threads} index_threads={index_threads} link_us={link:.3} execute_us={execute:.3} total_us={total:.3}"
            );
        }
    }
    Ok(())
}

fn gpu_measure(
    gpu: &Session<'_>,
    kernels: &Kernels<'_>,
    job: &Job<'_>,
    program: &Program,
    links: &[[u32; 2]],
    expected: &[u32],
) -> Result<(), String> {
    let variants = [HASH, DENSE, PACKED, TILED];
    let mut graphs = Vec::with_capacity(variants.len());
    for variant in variants {
        if matches!(variant.executor, Executor::Tiled) && !program.closed_tiles {
            continue;
        }
        let prepare = || job.prepare(gpu, kernels, variant.symbols, variant.executor);
        let execute = || job.execute(gpu, kernels, variant.executor);
        // Job's buffers, module and stream outlive these captured launches.
        let (link, run, whole) = unsafe {
            (
                gpu.capture(prepare)?,
                gpu.capture(execute)?,
                gpu.capture(|| {
                    prepare()?;
                    execute()
                })?,
            )
        };
        for _ in 0..4 {
            whole.launch()?;
        }
        gpu.sync()?;
        job.verify(gpu, variant, program, links, expected)?;
        graphs.push((variant, link, run, whole, [[0.; 4]; SAMPLES]));
    }
    let variants = graphs.len();
    for sample in 0..SAMPLES {
        // Rotate the order so each variant sees the early and late slots.
        for offset in 0..variants {
            let (_, link, run, whole, samples) = &mut graphs[(sample + offset) % variants];
            let link_us = gpu.timed(|| link.launch())?.1 * 1000.;
            let execute_us = gpu.timed(|| run.launch())?.1 * 1000.;
            let (_, device_ms, wall_ms) = gpu.timed(|| whole.launch())?;
            samples[sample] = [link_us, execute_us, device_ms * 1000., wall_ms * 1000.];
        }
    }
    for (variant, _, _, whole, samples) in graphs {
        whole.launch()?;
        gpu.sync()?;
        job.verify(gpu, variant, program, links, expected)?;
        let [link, execute, total, wait] = medians(samples);
        println!(
            "gpu={} link_us={link:.3} execute_us={execute:.3} total_us={total:.3} launch_wait_us={wait:.3} parity=OK",
            variant.name
        );
    }
    Ok(())
}

fn benchmark(
    gpu: &Session<'_>,
    kernels: &Kernels<'_>,
    pool: &rayon::ThreadPool,
    stars: u32,
    count: usize,
) -> Result<(), String> {
    let program = fixture(stars, count);
    let mut reference = Cpu::new(&program);
    reference.link(&program, false, false)?;
    let links: Vec<_> = reference.links().collect();
    for (object, &[a, b]) in program.objects.iter().zip(&links) {
        if program.objects[a as usize][0] != object[1]
            || program.objects[b as usize][0] != object[2]
        {
            return Err("Reference linker selected the wrong object".into());
        }
    }
    let crossings = links
        .iter()
        .enumerate()
        .map(|(i, edge)| {
            edge.iter()
                .filter(|&&slot| slot as usize / 256 != i / 256)
                .count()
        })
        .sum::<usize>();
    if (crossings == 0) != program.closed_tiles {
        return Err("Fixture does not match its declared graph partition".into());
    }
    let expected = reference.execute(&program, false, false).to_vec();
    println!(
        "stars={stars} program={} objects={count} imports={} rules={} ticks={} cross_tile_imports={crossings}",
        program.name,
        2 * count,
        program.rules.len(),
        program.ticks
    );
    cpu_measure(&program, pool, &links, &expected)?;
    let job = Job::new(gpu, &program)?;
    gpu_measure(gpu, kernels, &job, &program, &links, &expected)
}

fn verify_edge_cases(gpu: &Session<'_>, k: &Kernels<'_>) -> Result<(), String> {
    let reference = Program {
        name: "partial tile",
        objects: vec![[2, 1, 1, 1], [1, 2, 2, 2]],
        rules: vec![[0, 3, 0, 0], [2, 5, 10, 0]],
        seeds: vec![4, 9],
        ticks: 2,
        closed_tiles: true,
    };
    let linked = [[1, 1], [0, 0]];
    let expected = [9, 31];
    let tiny = Job::new(gpu, &reference)?;
    for variant in [HASH, DENSE, PACKED, TILED] {
        tiny.prepare(gpu, k, variant.symbols, variant.executor)?;
        tiny.execute(gpu, k, variant.executor)?;
        gpu.sync()?;
        tiny.verify(gpu, variant, &reference, &linked, &expected)?;
    }

    let mut sparse = reference.objects.clone();
    for object in &mut sparse {
        for id in &mut object[..3] {
            *id = id.wrapping_mul(0xbaad_feed);
        }
    }
    gpu.write(&tiny.objects, sparse.as_slice().as_flattened())?;
    tiny.prepare(gpu, k, Symbols::Hash, Executor::Global)?;
    tiny.execute(gpu, k, Executor::Global)?;
    gpu.sync()?;
    tiny.verify(gpu, HASH, &reference, &linked, &expected)?;

    for (word, value, status) in [(0, 1, 6), (1, 3, 4), (3, 0, 16)] {
        let mut input = reference.objects.clone();
        input[0][word] = value;
        gpu.write(&tiny.objects, input.as_slice().as_flattened())?;
        gpu.write(tiny.output(Executor::Global), &[42, 42])?;
        tiny.prepare(gpu, k, Symbols::Dense, Executor::Global)?;
        tiny.execute(gpu, k, Executor::Global)?;
        gpu.sync()?;
        if gpu.download(&tiny.summary)? != [status, 0]
            || gpu.download(tiny.output(Executor::Global))? != [42, 42]
        {
            return Err(format!(
                "Invalid graph did not stop execution at status {status}"
            ));
        }
    }
    gpu.write(&tiny.objects, [[2, 1, 1, 1], [1, 2, 2, 1]].as_flattened())?;
    gpu.write(&tiny.rules, [[0, 3, 0, 0], [4, 0, 0, 0]].as_flattened())?;
    tiny.prepare(gpu, k, Symbols::Dense, Executor::Packed)?;
    gpu.sync()?;
    if gpu.download(&tiny.summary)? != [8, 0] {
        return Err("Linker accepted an invalid unused rule".into());
    }

    let mesh = fixture(4, 512);
    let job = Job::new(gpu, &mesh)?;
    gpu.write(job.output(Executor::Tiled), &mesh.seeds)?;
    job.prepare(gpu, k, Symbols::Dense, Executor::Tiled)?;
    job.execute(gpu, k, Executor::Tiled)?;
    gpu.sync()?;
    if gpu.download(&job.summary)? != [0, 1]
        || gpu.download(job.output(Executor::Tiled))? != mesh.seeds
    {
        return Err("Tiled executor accepted an edge crossing its boundary".into());
    }
    println!("partial tile, sparse symbols, link errors and cross-tile guard: OK");
    Ok(())
}

pub(super) fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|error| error.to_string())?;
    println!(
        "Object programs, resident CPU/GPU inputs and outputs, medians of {SAMPLES} in us. GPU stages use CUDA events; launch_wait includes host submission and wait. Allocations, uploads, capture, and verification are outside timing."
    );
    with_gpu(SOURCE, |gpu| {
        let kernels = Kernels::load(gpu)?;
        verify_edge_cases(gpu, &kernels)?;
        for stars in 1..=4 {
            for count in [512, 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576] {
                benchmark(gpu, &kernels, &pool, stars, count)?;
            }
        }
        Ok(())
    })
}
