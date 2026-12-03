use super::*;

struct Distances<'a> {
    rows: Buffer<'a, u64>,
    sources: Buffer<'a, u32>,
    current: Buffer<'a, u32>,
    next: Buffer<'a, u32>,
    changed: Buffer<'a, u32>,
    output: Buffer<'a, u32>,
    n: u32,
    jobs: u32,
}

impl<'a> Distances<'a> {
    fn new(gpu: &Session<'a>, graph: &[Vec<usize>], sources: &[u32]) -> Result<Self, String> {
        let n = graph.len();
        if !(1..=1024).contains(&n)
            || !(1..=1024).contains(&sources.len())
            || sources.iter().any(|&source| source as usize >= n)
        {
            return Err("Expected 1–1024 vertices and valid source indices".into());
        }
        Ok(Self {
            rows: gpu.upload(&masks(graph))?,
            sources: gpu.upload(sources)?,
            current: gpu.allocate(n)?,
            next: gpu.allocate(n)?,
            changed: gpu.allocate(1)?,
            output: gpu.allocate(n * sources.len())?,
            n: n as u32,
            jobs: sources.len() as u32,
        })
    }

    fn submit_resident(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        weighted: bool,
    ) -> Result<(), String> {
        let (mut rows, mut sources, mut output) = (
            self.rows.address(),
            self.sources.address(),
            self.output.address(),
        );
        let (mut n, mut words, mut weighted) = (self.n, self.n.div_ceil(64), u32::from(weighted));
        let mut args = [
            p(&mut rows),
            p(&mut sources),
            p(&mut n),
            p(&mut words),
            p(&mut weighted),
            p(&mut output),
        ];
        // One block per source, preceded by initialization in shared memory.
        // n <= 1024 fits the kernel's two shared distance arrays.
        unsafe { gpu.launch(kernel, [self.jobs, 1, 1], [256, 1, 1], &mut args) }
    }

    fn resident(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        weighted: bool,
    ) -> Result<Vec<u32>, String> {
        self.submit_resident(gpu, kernel, weighted)?;
        gpu.download(&self.output)
    }

    fn validate(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        weighted: bool,
        status: &Buffer<'_, u32>,
    ) -> Result<(), String> {
        let (mut rows, mut sources, mut output, mut status) = (
            self.rows.address(),
            self.sources.address(),
            self.output.address(),
            status.address(),
        );
        let (mut n, mut words, mut weighted) = (self.n, self.n.div_ceil(64), u32::from(weighted));
        let mut args = [
            p(&mut rows),
            p(&mut sources),
            p(&mut n),
            p(&mut words),
            p(&mut weighted),
            p(&mut output),
            p(&mut status),
        ];
        // The certificate uses the same graph and sources. One status slot per job.
        unsafe { gpu.launch(kernel, [self.jobs, 1, 1], [256, 1, 1], &mut args) }
    }

    fn grouped(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        sources: &[u32],
        window: u32,
    ) -> Result<(Vec<u32>, u32), String> {
        let mut initial = vec![u32::MAX; self.n as usize];
        let mut results = Vec::with_capacity(initial.len() * sources.len());
        let mut total_rounds = 0;
        for &source in sources {
            initial[source as usize] = 0;
            gpu.write(&self.current, &initial)?;
            initial[source as usize] = u32::MAX;
            let (mut current, mut next) = (&self.current, &self.next);
            let mut rounds = 0;
            while rounds < self.n {
                gpu.write(&self.changed, &[0])?;
                let count = window.min(self.n - rounds);
                for i in 0..count {
                    let (mut rows, mut src, mut dst) =
                        (self.rows.address(), current.address(), next.address());
                    // Only the last round reports convergence. Iterating past a fixed point
                    // leaves the field unchanged, so this preserves every distance.
                    let mut changed = if i + 1 == count {
                        self.changed.address()
                    } else {
                        0
                    };
                    let (mut n, mut words) = (self.n, self.n.div_ceil(64));
                    let mut args = [
                        p(&mut rows),
                        p(&mut src),
                        p(&mut dst),
                        p(&mut n),
                        p(&mut words),
                        p(&mut changed),
                    ];
                    unsafe { gpu.launch(kernel, [n.div_ceil(128), 1, 1], [128, 1, 1], &mut args)? };
                    std::mem::swap(&mut current, &mut next);
                }
                rounds += count;
                if gpu.download(&self.changed)? == [0] {
                    break;
                }
            }
            results.extend(gpu.download(current)?);
            total_rounds += rounds;
        }
        Ok((results, total_rounds))
    }
}

fn trials(
    expected: &[u32],
    mut operation: impl FnMut() -> Result<(Vec<u32>, u32), String>,
) -> Result<(f64, u32), String> {
    let mut times = [0.; 5];
    let mut rounds = 0;
    for time in &mut times {
        let start = Instant::now();
        let (actual, count) = operation()?;
        *time = start.elapsed().as_secs_f64() * 1000.;
        if actual != expected {
            return Err("Graph distance array differs from CPU".into());
        }
        rounds = count;
    }
    times.sort_unstable_by(f64::total_cmp);
    Ok((times[2], rounds))
}

pub(in crate::native) fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|error| error.to_string())?;
    with_gpu(include_str!("../../native-graph.cu"), |gpu| {
        let resident = gpu.kernel(c"resident_distances")?;
        let bfs = gpu.kernel(c"scale_bfs")?;
        let path = gpu.kernel(c"scale_path")?;
        println!(
            "Graph distance arrays. Undirected fixtures and positive weights. Milliseconds including full return; graph in VRAM."
        );
        for n in [128, 512, 1024] {
            let mut disconnected = vec![Vec::new(); n];
            for u in 1..n {
                if u != n / 2 {
                    disconnected[u].push(u - 1);
                    disconnected[u - 1].push(u);
                }
            }
            for (profile, graph) in [
                ("long-disconnected", disconnected),
                ("circulant-sparse", graph(n, false)),
                ("circulant-dense", graph(n, true)),
            ] {
                let possible_sources = [0, (n * 2 / 3) as u32];
                for sources in [&possible_sources[..1], &possible_sources[..]] {
                    let distance = Distances::new(gpu, &graph, sources)?;
                    for weighted in [false, true] {
                        let reference = || {
                            sources
                                .iter()
                                .flat_map(|&source| {
                                    cpu_distances(&graph, source as usize, weighted)
                                })
                                .collect::<Vec<_>>()
                        };
                        let expected = reference();
                        let (cpu, _) = trials(&expected, || Ok((reference(), 0)))?;
                        let (device, _) = trials(&expected, || {
                            Ok((distance.resident(gpu, &resident, weighted)?, 0))
                        })?;
                        let kernel = if weighted { &path } else { &bfs };
                        for window in [1, 2, 4, 8] {
                            let (grouped, rounds) = trials(&expected, || {
                                distance.grouped(gpu, kernel, sources, window)
                            })?;
                            println!(
                                "graph-rounds n={n} profile={profile} sources={} weighted={weighted} check_every={window} rounds={rounds} cpu={cpu:.4} grouped_return={grouped:.4} resident_return={device:.4} parity=OK",
                                sources.len()
                            );
                        }
                    }
                }
            }
        }
        for n in [512, 1024] {
            let graph = graph(n, true);
            for count in [16, 128] {
                let sources: Vec<_> = (0..count).map(|i| (i * n / count) as u32).collect();
                let distance = Distances::new(gpu, &graph, &sources)?;
                for weighted in [false, true] {
                    let expected: Vec<_> = sources
                        .iter()
                        .flat_map(|&u| cpu_distances(&graph, u as usize, weighted))
                        .collect();
                    let (cpu16, _) = trials(&expected, || {
                        let by_source: Vec<_> = pool.install(|| {
                            sources
                                .par_iter()
                                .map(|&u| cpu_distances(&graph, u as usize, weighted))
                                .collect()
                        });
                        Ok((by_source.into_iter().flatten().collect(), 0))
                    })?;
                    let (resident_return, _) = trials(&expected, || {
                        Ok((distance.resident(gpu, &resident, weighted)?, 0))
                    })?;
                    println!(
                        "graph-batched n={n} profile=circulant-dense sources={count} weighted={weighted} cpu16={cpu16:.4} resident_return={resident_return:.4} parity=OK"
                    );
                }
            }
        }
        Ok(())
    })
}

pub(in crate::native) fn validate_on_device() -> Result<(), String> {
    with_gpu(include_str!("../../native-graph.cu"), |gpu| {
        let solve = gpu.kernel(c"resident_distances")?;
        let validate = gpu.kernel(c"validate_distances")?;
        let sources: Vec<_> = (0..128).collect();
        let batch = Distances::new(gpu, &graph(1024, true), &sources)?;
        let status = gpu.allocate(sources.len())?;
        for weighted in [false, true] {
            batch.submit_resident(gpu, &solve, weighted)?;
            batch.validate(gpu, &validate, weighted, &status)?;
            if gpu.download(&status)?.iter().any(|&failed| failed != 0) {
                return Err("GPU rejected a computed distance field".into());
            }
        }

        let small = Distances::new(gpu, &[vec![1], vec![0, 2], vec![1], vec![]], &[0])?;
        let status = gpu.allocate(1)?;
        for (result, expected) in [
            ([0, 1, 2, u32::MAX], 0),
            ([1, 2, 3, u32::MAX], 1),
            ([0, 1, u32::MAX, u32::MAX], 1),
            ([0, 1, 1, u32::MAX], 1),
            ([0, 1, 2, 3], 1),
        ] {
            gpu.write(&small.output, &result)?;
            small.validate(gpu, &validate, false, &status)?;
            if gpu.download(&status)? != [expected] {
                return Err(format!("GPU certificate classified {result:?} incorrectly"));
            }
        }
        println!(
            "GPU graph certificate: 128 BFS + 128 positive-weight results accepted, one known result accepted and four damaged results rejected. Status-only return."
        );
        Ok(())
    })
}
