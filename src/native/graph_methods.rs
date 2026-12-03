use super::{cpu_distances, graph};
use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use std::{hint::black_box, time::Instant};

const N: usize = 1024;
const SAMPLES: usize = 21;

macro_rules! launch {
    ($gpu:expr, $kernel:expr, $grid:expr, $threads:expr $(, $arg:expr)* $(,)?) => {{
        // The Win64 CUDA ABI reads a u32 scalar from the low bytes of its slot.
        let mut slots: [u64; _] = [$(u64::from($arg)),*];
        let mut args = slots.each_mut().map(|slot| std::ptr::from_mut(slot).cast());
        unsafe { $gpu.launch($kernel, [$grid, 1, 1], [$threads, 1, 1], &mut args) }
    }};
}

#[path = "graph_ring.rs"]
mod ring;
pub(in crate::native) use ring::run as ring_experiment;

struct Csr<'a> {
    offsets: Buffer<'a, u32>,
    edges: Buffer<'a, u32>,
}

impl<'a> Csr<'a> {
    fn upload(gpu: &Session<'a>, graph: &[Vec<usize>]) -> Result<Self, String> {
        let mut offsets = vec![0];
        let mut edges = Vec::new();
        for row in graph {
            edges.extend(row.iter().map(|&vertex| vertex as u32));
            offsets.push(edges.len() as u32);
        }
        Ok(Self {
            offsets: gpu.upload(&offsets)?,
            edges: gpu.upload(&edges)?,
        })
    }

    fn traverse(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        job: &Job<'_>,
        bundle: u32,
        instrument: bool,
    ) -> Result<(), String> {
        // Fixtures have 1024 vertices and valid CSR indices. The bundle is <=32.
        launch!(
            gpu,
            kernel,
            job.count.div_ceil(bundle),
            128,
            self.offsets.address(),
            self.edges.address(),
            job.sources.address(),
            N as u32,
            job.count,
            bundle,
            job.output.address(),
            job.stats.address(),
            u32::from(instrument),
        )
    }
}

struct Job<'a> {
    sources: Buffer<'a, u32>,
    output: Buffer<'a, u32>,
    stats: Buffer<'a, u32>,
    count: u32,
}

impl<'a> Job<'a> {
    fn new(gpu: &Session<'a>, sources: &[u32]) -> Result<Self, String> {
        Ok(Self {
            sources: gpu.upload(sources)?,
            output: gpu.allocate(N * sources.len())?,
            stats: gpu.allocate(2 * sources.len())?,
            count: sources.len() as u32,
        })
    }
}

fn median(mut samples: [f64; SAMPLES]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

fn verify_cyclic(rows: &[Vec<usize>]) -> Result<(), String> {
    for (u, neighbors) in rows.iter().enumerate() {
        let mut shifted: Vec<_> = neighbors.iter().map(|&v| (v + N - u) % N).collect();
        shifted.sort_unstable();
        if shifted != rows[0] {
            return Err("Local graph is not invariant under cyclic shifts".into());
        }
    }
    Ok(())
}

fn path_coordinates(graph: &[Vec<usize>]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut positions = vec![0; graph.len()];
    let mut components = vec![u32::MAX; graph.len()];
    if graph.iter().any(|neighbors| neighbors.len() > 2) {
        return Err("Path index requires degree at most two".into());
    }
    for (root, neighbors) in graph.iter().enumerate() {
        if neighbors.len() > 1 || components[root] != u32::MAX {
            continue;
        }
        let (mut last, mut vertex, mut position) = (None, Some(root), 0);
        while let Some(v) = vertex {
            if components[v] != u32::MAX {
                return Err("Path index encountered a cycle".into());
            }
            positions[v] = position;
            components[v] = root as u32;
            vertex = graph[v].iter().copied().find(|&next| Some(next) != last);
            last = Some(v);
            position += 1;
        }
    }
    if components.contains(&u32::MAX) {
        return Err("Path index encountered a component without an endpoint".into());
    }
    Ok((positions, components))
}

fn cpu_time(
    output: &mut [u32],
    expected: &[u32],
    mut fill: impl FnMut(&mut [u32]),
) -> Result<f64, String> {
    let elapsed = median(std::array::from_fn(|_| {
        let start = Instant::now();
        fill(black_box(output));
        start.elapsed().as_secs_f64() * 1e6
    }));
    if output != expected {
        return Err("CPU indexed output differs from queue BFS".into());
    }
    Ok(elapsed)
}

fn gpu_time(
    gpu: &Session<'_>,
    name: &str,
    job: &Job<'_>,
    expected: &[u32],
    mut operation: impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    operation()?;
    let mut actual = vec![0; expected.len()];
    gpu.download_into(&job.output, &mut actual)?;
    if actual != expected {
        return Err(format!("{name}: distances differ from independent BFS"));
    }
    let mut device = [0.; SAMPLES];
    let mut returned = [0.; SAMPLES];
    for (dev, wall) in device.iter_mut().zip(&mut returned) {
        *dev = 1000. * gpu.timed(&mut operation)?.1;
        let start = Instant::now();
        operation()?;
        gpu.download_into(&job.output, &mut actual)?;
        *wall = start.elapsed().as_secs_f64() * 1e6;
    }
    if actual != expected {
        return Err(format!(
            "{name}: repeat distances differ from independent BFS"
        ));
    }
    println!(
        "method={name} sources={} bytes={} device_us={:.3} return_us={:.3} parity=OK",
        job.count,
        size_of_val(expected),
        median(device),
        median(returned)
    );
    Ok(())
}

pub(in crate::native) fn run() -> Result<(), String> {
    let mut paths = vec![Vec::new(); N];
    let permute = |i| (i * 369 + 27) % N;
    for i in 1..N {
        if i == N / 2 {
            continue;
        }
        paths[permute(i - 1)].push(permute(i));
        paths[permute(i)].push(permute(i - 1));
    }
    with_gpu(include_str!("../../graph-methods.cu"), |gpu| {
        let bfs = gpu.kernel(c"csr_frontier")?;
        let shift = gpu.kernel(c"shifted_rows")?;
        let build_path = gpu.kernel(c"path_index")?;
        let path_query = gpu.kernel(c"coordinate_rows")?;
        let empty = gpu.kernel(c"empty_query")?;
        for (name, rows, path) in [
            ("sparse-ring", graph(N, false), false),
            ("dense-ring", graph(N, true), false),
            ("shuffled-disjoint-paths", paths, true),
        ] {
            // Check the local generator's invariant before treating one row as an index.
            if !path {
                verify_cyclic(&rows)?;
            }
            let now = Instant::now();
            let csr = Csr::upload(gpu, &rows)?;
            let csr_prepare = now.elapsed().as_secs_f64() * 1e6;
            let one = Job::new(gpu, &[0])?;
            let position = gpu.allocate::<u32>(N)?;
            let component = gpu.allocate::<u32>(N)?;
            let status = gpu.allocate::<u32>(1)?;
            let now = Instant::now();
            let coordinates = path.then(|| path_coordinates(&rows)).transpose()?;
            let cpu_row = (!path).then(|| cpu_distances(&rows, 0, false));
            let cpu_prepare = now.elapsed().as_secs_f64() * 1e6;
            let (_, gpu_index, index_wall) = gpu.timed(|| {
                if path {
                    launch!(
                        gpu,
                        &build_path,
                        1,
                        1,
                        csr.offsets.address(),
                        csr.edges.address(),
                        N as u32,
                        position.address(),
                        component.address(),
                        status.address()
                    )
                } else {
                    csr.traverse(gpu, &bfs, &one, 1, false)
                }
            })?;
            println!(
                "graph={name} n={N} csr_pack_upload_us={csr_prepare:.3} cpu_index_us={cpu_prepare:.3} gpu_index_us={:.3} gpu_index_wall_us={:.3}",
                gpu_index * 1000.,
                index_wall * 1000.
            );
            for count in [2usize, 32, 128, 1024] {
                let sources: Vec<_> = if count == 2 {
                    vec![0, (N * 2 / 3) as u32]
                } else {
                    (0..count).map(|i| (i * N / count) as u32).collect()
                };
                let queue = |out: &mut [u32]| {
                    for (&source, row) in sources.iter().zip(out.chunks_exact_mut(N)) {
                        row.copy_from_slice(&cpu_distances(&rows, source as usize, false));
                    }
                };
                let mut expected = vec![0; N * count];
                queue(&mut expected);
                let mut scratch = vec![0; expected.len()];
                let cpu_bfs = cpu_time(&mut scratch, &expected, queue)?;
                let cpu_index = cpu_time(&mut scratch, &expected, |out| {
                    for (&s, row) in sources.iter().zip(out.chunks_exact_mut(N)) {
                        let s = s as usize;
                        if let Some((cpu_positions, cpu_components)) = &coordinates {
                            for (v, d) in row.iter_mut().enumerate() {
                                *d = if cpu_components[s] == cpu_components[v] {
                                    cpu_positions[s].abs_diff(cpu_positions[v])
                                } else {
                                    u32::MAX
                                };
                            }
                        } else if let Some(cpu_row) = &cpu_row {
                            let cut = N - s;
                            row[..s].copy_from_slice(&cpu_row[cut..]);
                            row[s..].copy_from_slice(&cpu_row[..cut]);
                        }
                    }
                })?;
                println!(
                    "graph={name} sources={count} cpu_bfs_us={cpu_bfs:.3} cpu_index_us={cpu_index:.3}"
                );
                let job = Job::new(gpu, &sources)?;
                gpu.write(&job.output, &expected)?;
                gpu_time(gpu, "empty-return", &job, &expected, || {
                    launch!(gpu, &empty, 1, 1)
                })?;
                gpu_time(gpu, "csr-1", &job, &expected, || {
                    csr.traverse(gpu, &bfs, &job, 1, false)
                })?;
                gpu_time(gpu, "csr-32", &job, &expected, || {
                    csr.traverse(gpu, &bfs, &job, 32, false)
                })?;
                csr.traverse(gpu, &bfs, &job, 32, true)?;
                let mut counts = vec![0; 2 * count.div_ceil(32)];
                gpu.download_prefix_into(&job.stats, &mut counts)?;
                let (physical, logical) =
                    counts.chunks_exact(2).fold((0u64, 0u64), |(p, l), row| {
                        (p + u64::from(row[0]), l + u64::from(row[1]))
                    });
                println!(
                    "graph={name} sources={count} csr-32_edge_reads={physical} independent_edge_visits={logical}"
                );
                gpu_time(
                    gpu,
                    if path { "coordinates" } else { "shift" },
                    &job,
                    &expected,
                    || {
                        let grid = (N as u32 * job.count).div_ceil(256);
                        if path {
                            launch!(
                                gpu,
                                &path_query,
                                grid,
                                256,
                                position.address(),
                                component.address(),
                                job.sources.address(),
                                N as u32,
                                job.count,
                                status.address(),
                                job.output.address()
                            )
                        } else {
                            launch!(
                                gpu,
                                &shift,
                                grid,
                                256,
                                one.output.address(),
                                job.sources.address(),
                                N as u32,
                                job.count,
                                job.output.address()
                            )
                        }
                    },
                )?;
            }
            if path && gpu.download(&status)? != [0] {
                return Err("GPU rejected a valid union of paths".into());
            }
        }
        Ok(())
    })
}
