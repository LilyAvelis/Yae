use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use rayon::prelude::*;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, VecDeque},
    ffi::c_void,
    time::Instant,
};

#[path = "graph_rounds.rs"]
mod rounds;
pub(in crate::native) use rounds::{run as round_experiment, validate_on_device};
#[path = "graph_methods.rs"]
mod methods;
pub(in crate::native) use methods::{ring_experiment, run as method_experiment};

fn p<T>(x: &mut T) -> *mut c_void {
    (x as *mut T).cast()
}
pub(in crate::native) fn graph(n: usize, dense: bool) -> Vec<Vec<usize>> {
    let mut g = vec![Vec::new(); n];
    for u in 0..n {
        let offsets: Vec<usize> = if dense {
            (1..=n / 16).collect()
        } else {
            vec![1, 3, 7, 13]
        };
        for d in offsets {
            let v = (u + d) % n;
            if u != v {
                g[u].push(v);
                g[v].push(u);
            }
        }
    }
    for row in &mut g {
        row.sort_unstable();
        row.dedup();
    }
    g
}
fn edges(g: &[Vec<usize>]) -> Vec<(usize, usize)> {
    g.iter()
        .enumerate()
        .flat_map(|(u, row)| {
            row.iter()
                .copied()
                .filter(move |&v| u < v)
                .map(move |v| (u, v))
        })
        .collect()
}
fn masks(g: &[Vec<usize>]) -> Vec<u64> {
    let n = g.len();
    let w = n.div_ceil(64);
    let mut r = vec![0; n * w];
    for (u, row) in g.iter().enumerate() {
        for &v in row {
            r[u * w + v / 64] |= 1u64 << (v % 64);
        }
    }
    r
}
fn changed(g: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut h = g.to_vec();
    let n = g.len();
    for u in (0..n / 2).step_by(16) {
        let removed = u + 1;
        let added = u + n / 2;
        let i = h[u].binary_search(&removed).unwrap();
        h[u].remove(i);
        let i = h[removed].binary_search(&u).unwrap();
        h[removed].remove(i);
        assert!(h[u].binary_search(&added).is_err());
        h[u].push(added);
        h[added].push(u);
        h[u].sort_unstable();
        h[added].sort_unstable();
    }
    h
}
fn cpu(op: usize, g: &[Vec<usize>], h: &[Vec<usize>]) -> Vec<u32> {
    let n = g.len();
    match op {
        0 => edges(g)
            .iter()
            .flat_map(|&(u, v)| {
                let (mut i, mut j, mut c, mut t) = (0, 0, 0, 0);
                while i < g[u].len() && j < g[v].len() {
                    let (a, b) = (g[u][i], g[v][j]);
                    if a == b {
                        c += 1;
                        if a > v {
                            t += 1;
                        }
                        i += 1;
                        j += 1;
                    } else if a < b {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                [c, t]
            })
            .collect(),
        1 => cpu_distances(g, 0, false),
        2 => {
            let mut out = Vec::new();
            for u in 0..n {
                let (mut i, mut j) = (0, 0);
                while i < g[u].len() || j < h[u].len() {
                    if j == h[u].len() || (i < g[u].len() && g[u][i] < h[u][j]) {
                        out.push((u * n + g[u][i]) as u32 * 2 + 1);
                        i += 1;
                    } else if i == g[u].len() || h[u][j] < g[u][i] {
                        out.push((u * n + h[u][j]) as u32 * 2);
                        j += 1;
                    } else {
                        i += 1;
                        j += 1;
                    }
                }
            }
            out
        }
        3 => {
            let mut y = vec![0u32; n];
            for (u, row) in g.iter().enumerate() {
                for &v in row {
                    y[v] += (u % 4) as u32 * ((u + v) % 3 + 1) as u32;
                }
            }
            y
        }
        _ => cpu_distances(g, 0, true),
    }
}

fn cpu_distances(g: &[Vec<usize>], source: usize, weighted: bool) -> Vec<u32> {
    let mut distance = vec![u32::MAX; g.len()];
    distance[source] = 0;
    if !weighted {
        let mut queue = VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            for &v in &g[u] {
                if distance[v] == u32::MAX {
                    distance[v] = distance[u] + 1;
                    queue.push_back(v);
                }
            }
        }
    } else {
        let mut heap = BinaryHeap::from([(Reverse(0u32), source)]);
        while let Some((Reverse(du), u)) = heap.pop() {
            if du != distance[u] {
                continue;
            }
            for &v in &g[u] {
                let candidate = du + ((u + v) % 3 + 1) as u32;
                if candidate < distance[v] {
                    distance[v] = candidate;
                    heap.push((Reverse(candidate), v));
                }
            }
        }
    }
    distance
}
fn cpu_common_parallel(g: &[Vec<usize>], pool: &rayon::ThreadPool) -> Vec<u32> {
    pool.install(|| {
        edges(g)
            .par_iter()
            .map(|&(u, v)| {
                let (mut i, mut j, mut c, mut t) = (0, 0, 0, 0);
                while i < g[u].len() && j < g[v].len() {
                    let (a, b) = (g[u][i], g[v][j]);
                    if a == b {
                        c += 1;
                        if a > v {
                            t += 1;
                        }
                        i += 1;
                        j += 1;
                    } else if a < b {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                [c, t]
            })
            .flatten()
            .collect()
    })
}
fn cpu_common_bitset(g: &[Vec<usize>]) -> Vec<u32> {
    let n = g.len();
    let words = n.div_ceil(64);
    let packed = masks(g);
    edges(g)
        .iter()
        .flat_map(|&(u, v)| {
            let mut common = 0;
            let mut triangle = 0;
            for k in 0..words {
                let bits = packed[u * words + k] & packed[v * words + k];
                common += bits.count_ones();
                if k * 64 > v {
                    triangle += bits.count_ones();
                } else if k * 64 + 63 > v {
                    triangle += (bits & (u64::MAX << (v - k * 64 + 1))).count_ones();
                }
            }
            [common, triangle]
        })
        .collect()
}
fn cpu_common_bitset_parallel(g: &[Vec<usize>], pool: &rayon::ThreadPool) -> Vec<u32> {
    let n = g.len();
    let words = n.div_ceil(64);
    let packed = masks(g);
    let pairs = edges(g);
    pool.install(|| {
        pairs
            .par_iter()
            .flat_map_iter(|&(u, v)| {
                let (mut common, mut triangle) = (0, 0);
                for k in 0..words {
                    let bits = packed[u * words + k] & packed[v * words + k];
                    common += bits.count_ones();
                    if k * 64 > v {
                        triangle += bits.count_ones();
                    } else if k * 64 + 63 > v {
                        triangle += (bits & (u64::MAX << (v - k * 64 + 1))).count_ones();
                    }
                }
                [common, triangle]
            })
            .collect()
    })
}
fn gpu(s: &Session<'_>, op: usize, g: &[Vec<usize>], h: &[Vec<usize>]) -> Result<Vec<u32>, String> {
    let n = g.len();
    let words = n.div_ceil(64);
    let input = masks(g);
    let a = s.upload(&input)?;
    let mut ap = a.address();
    let mut nn = n as u32;
    let mut ww = words as u32;
    let blocks = nn.div_ceil(128);
    match op {
        0 => {
            let ed = edges(g);
            let flat: Vec<u32> = ed.iter().flat_map(|&(u, v)| [u as u32, v as u32]).collect();
            let db = s.upload(&flat)?;
            let out = s.allocate::<u32>(ed.len() * 2)?;
            let (mut ep, mut outp, mut m) = (db.address(), out.address(), ed.len() as u32);
            let k = s.kernel(c"scale_common")?;
            let mut args = [p(&mut ap), p(&mut ep), p(&mut m), p(&mut ww), p(&mut outp)];
            unsafe { s.launch(&k, [m.div_ceil(128), 1, 1], [128, 1, 1], &mut args)? };
            s.sync()?;
            s.download(&out)
        }
        1 | 4 => {
            let mut init = vec![u32::MAX; n];
            init[0] = 0;
            let a0 = s.upload(&init)?;
            let a1 = s.allocate::<u32>(n)?;
            let flag = s.upload(&[0u32])?;
            let mut flag_ptr = flag.address();
            let (mut x, mut y) = (a0.address(), a1.address());
            let k = if op == 1 {
                s.kernel(c"scale_bfs")?
            } else {
                s.kernel(c"scale_path")?
            };
            let mut rounds = 0;
            for _ in 0..n {
                s.write(&flag, &[0])?;
                let mut args = [
                    p(&mut ap),
                    p(&mut x),
                    p(&mut y),
                    p(&mut nn),
                    p(&mut ww),
                    p(&mut flag_ptr),
                ];
                unsafe { s.launch(&k, [blocks, 1, 1], [128, 1, 1], &mut args)? };
                std::mem::swap(&mut x, &mut y);
                rounds += 1;
                if s.download(&flag)?[0] == 0 {
                    break;
                }
            }
            s.sync()?;
            if rounds % 2 == 0 {
                s.download(&a0)
            } else {
                s.download(&a1)
            }
        }
        2 => {
            let b = s.upload(&masks(h))?;
            let added = s.allocate::<u64>(input.len())?;
            let removed = s.allocate::<u64>(input.len())?;
            let (mut bp, mut xp, mut yp, mut len) = (
                b.address(),
                added.address(),
                removed.address(),
                input.len() as u32,
            );
            let k = s.kernel(c"scale_diff")?;
            let mut args = [p(&mut ap), p(&mut bp), p(&mut xp), p(&mut yp), p(&mut len)];
            unsafe { s.launch(&k, [len.div_ceil(128), 1, 1], [128, 1, 1], &mut args)? };
            s.sync()?;
            let x = s.download(&added)?;
            let y = s.download(&removed)?;
            let mut out = Vec::new();
            for u in 0..n {
                for word in 0..words {
                    let index = u * words + word;
                    let mut remaining = x[index] | y[index];
                    while remaining != 0 {
                        let bit = remaining.trailing_zeros() as usize;
                        let v = word * 64 + bit;
                        let kind = u32::from(y[index] & (1u64 << bit) != 0);
                        if v < n {
                            out.push((u * n + v) as u32 * 2 + kind);
                        }
                        remaining &= remaining - 1;
                    }
                }
            }
            Ok(out)
        }
        _ => {
            let input: Vec<f32> = (0..n).map(|u| (u % 4) as f32).collect();
            let x = s.upload(&input)?;
            let out = s.allocate::<f32>(n)?;
            let (mut xp, mut yp) = (x.address(), out.address());
            let k = s.kernel(c"scale_signal")?;
            let mut args = [p(&mut ap), p(&mut xp), p(&mut yp), p(&mut nn), p(&mut ww)];
            unsafe { s.launch(&k, [blocks, 1, 1], [128, 1, 1], &mut args)? };
            s.sync()?;
            s.download(&out)?
                .into_iter()
                .map(|v| {
                    if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > 16_777_216.0 {
                        return Err(format!("signal produced non-exact value {v}"));
                    }
                    Ok(v as u32)
                })
                .collect()
        }
    }
}
pub fn scale() -> Result<(), String> {
    println!(
        "Graph scale: deterministic undirected circulant fixtures, sparse degree ≤8 and dense degree n/8; 1 warmup + median 3; CPU one thread adjacency lists (plus Rayon and bitset common batch), inputs sorted adjacency lists, outputs per-edge common and ordered triangle counts / distances / changed edge list / signal values / distances; GPU wall includes packing, upload, launches, sync, download, unpack; excludes NVRTC/context creation. Distances stop on convergence with a host/device flag transfer and synchronization each round."
    );
    with_gpu(include_str!("../../native-graph.cu"), |s| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .map_err(|e| e.to_string())?;
        for (op, name) in ["common+triangles", "BFS", "diff", "signal", "min-plus"]
            .into_iter()
            .enumerate()
        {
            let sizes: &[usize] = match op {
                0 => &[256, 512, 1024, 2048, 4096, 8192, 12_288, 16_384],
                1 | 4 => &[64, 128, 256, 512, 1024, 2048],
                _ => &[256, 512, 1024, 2048, 4096],
            };
            for &n in sizes {
                for dense in [false, true] {
                    if (op == 0 && !dense && n > 4096)
                        || ((op == 1 || op == 4) && !dense && n > 1024)
                        || (dense && n == 64)
                    {
                        continue;
                    }
                    let g = graph(n, dense);
                    let h = if op == 2 {
                        let modified = changed(&g);
                        let delta = cpu(2, &g, &modified);
                        if !delta.iter().any(|v| v % 2 == 0) || !delta.iter().any(|v| v % 2 == 1) {
                            return Err(format!(
                                "diff fixture n={n} must contain additions and removals"
                            ));
                        }
                        modified
                    } else {
                        Vec::new()
                    };
                    let mut ct = Vec::new();
                    let mut gt = Vec::new();
                    let mut pt = Vec::new();
                    let mut bt = Vec::new();
                    let mut bpt = Vec::new();
                    for rep in 0..4 {
                        let t = Instant::now();
                        let large_common = op == 0 && dense && n > 4096;
                        let expected = if large_common {
                            cpu_common_bitset(&g)
                        } else {
                            cpu(op, &g, &h)
                        };
                        let c = t.elapsed().as_secs_f64() * 1000.;
                        if op == 0 {
                            if large_common {
                                if rep > 0 {
                                    bt.push(c);
                                }
                            } else {
                                let t = Instant::now();
                                let bitset = cpu_common_bitset(&g);
                                let duration = t.elapsed().as_secs_f64() * 1000.;
                                if bitset != expected {
                                    return Err(format!("{name} n={n}: CPU bitset mismatch"));
                                }
                                if rep > 0 {
                                    bt.push(duration);
                                }
                            }
                            let t = Instant::now();
                            let bitset_parallel = cpu_common_bitset_parallel(&g, &pool);
                            let duration = t.elapsed().as_secs_f64() * 1000.;
                            if bitset_parallel != expected {
                                return Err(format!("{name} n={n}: parallel CPU bitset mismatch"));
                            }
                            if rep > 0 {
                                bpt.push(duration);
                            }
                            if !large_common {
                                let t = Instant::now();
                                let parallel = cpu_common_parallel(&g, &pool);
                                let duration = t.elapsed().as_secs_f64() * 1000.;
                                if parallel != expected {
                                    return Err(format!("{name} n={n}: parallel CPU mismatch"));
                                }
                                if rep > 0 {
                                    pt.push(duration);
                                }
                            }
                        }
                        let t = Instant::now();
                        let actual = gpu(s, op, &g, &h)?;
                        let z = t.elapsed().as_secs_f64() * 1000.;
                        if actual != expected {
                            return Err(format!("{name} n={n}: CPU/GPU mismatch"));
                        }
                        if rep > 0 {
                            ct.push(c);
                            gt.push(z);
                        }
                    }
                    ct.sort_by(f64::total_cmp);
                    gt.sort_by(f64::total_cmp);
                    if op == 0 {
                        pt.sort_by(f64::total_cmp);
                        bt.sort_by(f64::total_cmp);
                        bpt.sort_by(f64::total_cmp);
                        let list_parallel = if pt.is_empty() {
                            "skipped (>4096 dense)".to_owned()
                        } else {
                            format!("{:.4}ms", pt[1])
                        };
                        println!(
                            "common+triangles n={n} dense={dense} CPU_list_parallel={} CPU_bitset_including_pack={:.4}ms CPU_bitset_16threads={:.4}ms rayon_threads={}",
                            list_parallel,
                            bt[1],
                            bpt[1],
                            pool.current_num_threads()
                        );
                    }
                    println!(
                        "{name} n={n} dense={dense} edges={} CPU_{}={:.4}ms GPU_end_to_end={:.4}ms parity=OK",
                        g.iter().map(Vec::len).sum::<usize>() / 2,
                        if op == 0 && dense && n > 4096 {
                            "bitset"
                        } else {
                            "list"
                        },
                        ct[1],
                        gt[1]
                    );
                }
            }
        }
        Ok(())
    })
}

struct Frontiers {
    vertices: Vec<u32>,
    visited: Vec<u64>,
    words: usize,
    active: usize,
}

impl Frontiers {
    fn new(n: usize, jobs: usize, active: usize) -> Self {
        let words = n.div_ceil(64);
        let mut vertices = Vec::with_capacity(jobs * active);
        let mut visited = vec![0; jobs * words];
        for (job, seen) in visited.chunks_exact_mut(words).enumerate() {
            for i in 0..active {
                // Odd stride visits distinct vertices in our power-of-two fixtures.
                let vertex = (job * 37 + i * 159) % n;
                vertices.push(vertex as u32);
                seen[vertex / 64] |= 1 << (vertex % 64);
            }
            let extra = (job * 317 + 129) % n;
            seen[extra / 64] |= 1 << (extra % 64);
        }
        Self {
            vertices,
            visited,
            words,
            active,
        }
    }

    fn cpu(
        &self,
        pool: Option<&rayon::ThreadPool>,
        include: impl Fn(&[u32], &mut [u64]) + Sync,
    ) -> Vec<u64> {
        let mut result = vec![0; self.visited.len()];
        let row = |job: usize, output: &mut [u64]| {
            include(
                &self.vertices[job * self.active..(job + 1) * self.active],
                output,
            );
            for (i, word) in output.iter_mut().enumerate() {
                *word &= !self.visited[job * self.words + i];
            }
        };
        if let Some(pool) = pool {
            pool.install(|| {
                result
                    .par_chunks_exact_mut(self.words)
                    .enumerate()
                    .for_each(|(j, out)| row(j, out))
            });
        } else {
            for (job, output) in result.chunks_exact_mut(self.words).enumerate() {
                row(job, output);
            }
        }
        result
    }
}

struct FrontierBuffers<'a> {
    frontier: Buffer<'a, u32>,
    visited: Buffer<'a, u64>,
    output: Buffer<'a, u64>,
    kernel: Kernel<'a>,
}

impl<'a> FrontierBuffers<'a> {
    fn new(s: &'a Session<'_>, input: &Frontiers) -> Result<Self, String> {
        Ok(Self {
            frontier: s.allocate(input.vertices.len())?,
            visited: s.allocate(input.visited.len())?,
            output: s.allocate(input.visited.len())?,
            kernel: s.kernel(c"frontier_overlay")?,
        })
    }

    fn run(
        &self,
        s: &Session<'_>,
        atlas: &Buffer<'_, u64>,
        input: &Frontiers,
    ) -> Result<(Vec<u64>, f64), String> {
        s.write(&self.frontier, &input.vertices)?;
        s.write(&self.visited, &input.visited)?;
        let (mut a, mut f, mut v, mut out) = (
            atlas.address(),
            self.frontier.address(),
            self.visited.address(),
            self.output.address(),
        );
        let (mut words, mut active, mut jobs) = (
            input.words as u32,
            input.active as u32,
            (input.vertices.len() / input.active) as u32,
        );
        let mut args = [
            p(&mut a),
            p(&mut f),
            p(&mut v),
            p(&mut words),
            p(&mut active),
            p(&mut jobs),
            p(&mut out),
        ];
        let start = Instant::now();
        unsafe {
            s.launch(
                &self.kernel,
                [(input.visited.len() as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                &mut args,
            )?
        };
        s.sync()?;
        let kernel_ms = start.elapsed().as_secs_f64() * 1000.;
        Ok((s.download(&self.output)?, kernel_ms))
    }
}

fn overlay_median(times: &mut [f64]) -> f64 {
    times.sort_unstable_by(f64::total_cmp);
    times[times.len() / 2]
}

pub fn overlay() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|e| e.to_string())?;
    println!(
        "One BFS level: union active vertex tiles and remove visited vertices. Each job returns the whole next-frontier bitmap to the host. Median of 5 after warm-up. CPU list and bitset, 1/16 threads. GPU reuses context; ready reuses the graph and buffers, full includes packing, allocation and upload, kernel includes launch+sync."
    );
    with_gpu(include_str!("../../native-graph.cu"), |s| {
        for (n, dense) in [
            (1024, false),
            (1024, true),
            (4096, false),
            (4096, true),
            (8192, true),
        ] {
            let graph = graph(n, dense);
            let packed = masks(&graph);
            let atlas = s.upload(&packed)?;
            let store_lists = |front: &[u32], result: &mut [u64]| {
                for &vertex in front {
                    for &neighbor in &graph[vertex as usize] {
                        result[neighbor / 64] |= 1 << (neighbor % 64);
                    }
                }
            };
            for (jobs, active) in [(1, 16), (64, 16), (1024, 16), (1024, 128)] {
                let input = Frontiers::new(n, jobs, active);
                let buffers = FrontierBuffers::new(s, &input)?;
                let store_bits = |front: &[u32], result: &mut [u64]| {
                    for &vertex in front {
                        let start = vertex as usize * input.words;
                        for (out, bits) in result.iter_mut().zip(&packed[start..]) {
                            *out |= bits;
                        }
                    }
                };
                let expected = input.cpu(None, store_lists);
                let mut times = [[0.; 5]; 7];
                for trial in 0..6 {
                    let mut sample = [0.; 7];
                    for (i, worker) in [None, Some(&pool)].into_iter().enumerate() {
                        let start = Instant::now();
                        let got = input.cpu(worker, store_lists);
                        sample[i] = start.elapsed().as_secs_f64() * 1000.;
                        if got != expected {
                            return Err("List frontiers differ".into());
                        }
                        let start = Instant::now();
                        let got = input.cpu(worker, store_bits);
                        sample[2 + i] = start.elapsed().as_secs_f64() * 1000.;
                        if got != expected {
                            return Err("Bitset frontiers differ".into());
                        }
                    }
                    let start = Instant::now();
                    let (got, kernel_ms) = buffers.run(s, &atlas, &input)?;
                    sample[4] = start.elapsed().as_secs_f64() * 1000.;
                    sample[5] = kernel_ms;
                    if got != expected {
                        return Err("Resident Graph Atlas frontiers differ".into());
                    }
                    let start = Instant::now();
                    let (got, _) = {
                        let packed = masks(&graph);
                        let fresh = s.upload(&packed)?;
                        FrontierBuffers::new(s, &input)?.run(s, &fresh, &input)?
                    };
                    sample[6] = start.elapsed().as_secs_f64() * 1000.;
                    if got != expected {
                        return Err("Full Graph Atlas frontiers differ".into());
                    }
                    if trial > 0 {
                        for (samples, time) in times.iter_mut().zip(sample) {
                            samples[trial - 1] = time;
                        }
                    }
                }
                let [list, list16, bit, bit16, ready, kernel, full] =
                    times.each_mut().map(|samples| overlay_median(samples));
                println!(
                    "n={n} dense={dense} jobs={jobs} active={active} list={list:.4} list16={list16:.4} bit={bit:.4} bit16={bit16:.4} ready={ready:.4} kernel={kernel:.4} full={full:.4} ms parity=OK"
                );
            }
        }
        Ok(())
    })
}
