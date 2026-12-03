use crate::cuda::native::{Session, with_gpu};
use std::{ffi::c_void, time::Instant};
const N: usize = 64;
const INF: i32 = 1_000_000_000;
fn ptr<T>(x: &mut T) -> *mut c_void {
    (x as *mut T).cast()
}
fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
fn graph() -> Vec<u64> {
    let mut a = vec![0u64; N];
    for u in 0..N {
        for v in u + 1..N {
            if (u * 17 + v * 31 + u * v) % 13 < 3 || v == u + 1 {
                a[u] |= 1 << v;
                a[v] |= 1 << u;
            }
        }
    }
    a
}
fn assert_eq_named<T: PartialEq + std::fmt::Debug>(
    name: &str,
    a: &[T],
    b: &[T],
) -> Result<(), String> {
    if a != b {
        return Err(format!(
            "{name} CPU/GPU mismatch: first {:?}",
            a.iter().zip(b).position(|(x, y)| x != y)
        ));
    }
    Ok(())
}
pub fn run() -> Result<(), String> {
    println!(
        "Graph MVP: 64-vertex graph cases, 256-vertex batches, and separate weighted edge cases. GPU times are one resident launch+sync sample per case. Path sentinel INF=1e9."
    );
    let a = graph();
    with_gpu(include_str!("../../native-graph.cu"), |g| {
        println!("case: empty graph");
        execute(g, &vec![0u64; N])?;
        let mut disconnected = a.clone();
        for (u, row) in disconnected.iter_mut().enumerate() {
            for v in 0..N {
                if (u < N / 2) != (v < N / 2) {
                    *row &= !(1u64 << v);
                }
            }
        }
        println!("case: disconnected graph");
        execute(g, &disconnected)?;
        println!("case: connected graph");
        execute(g, &a)?;
        common_batch(g)?;
        weighted_diff(g)?;
        bellman_ford_cases(g)
    })
}
fn execute(g: &Session<'_>, a: &[u64]) -> Result<(), String> {
    let device = g.upload(a)?;
    let mut a_ptr = device.address();
    let start = Instant::now();
    let mut reference = vec![0u32; N * N];
    for u in 0..N {
        for v in 0..N {
            for k in 0..N {
                if (a[u] >> k) & 1 != 0 && (a[v] >> k) & 1 != 0 {
                    reference[u * N + v] += 1;
                }
            }
        }
    }
    let mut triangles = 0u32;
    for u in 0..N {
        for v in u + 1..N {
            if (a[u] >> v) & 1 != 0 {
                for w in v + 1..N {
                    if (a[u] >> w) & 1 != 0 && (a[v] >> w) & 1 != 0 {
                        triangles += 1;
                    }
                }
            }
        }
    }
    let cpu = elapsed(start);
    let out = g.allocate::<u32>(N * N)?;
    let mut out_ptr = out.address();
    let kernel = g.kernel(c"common")?;
    for transposed in [false, true] {
        // The undirected fixture is symmetric, so row and column bitsets coincide.
        let mut mode = i32::from(transposed);
        let mut args = [ptr(&mut a_ptr), ptr(&mut out_ptr), ptr(&mut mode)];
        let start = Instant::now();
        unsafe { g.launch(&kernel, [16, 1, 1], [256, 1, 1], &mut args)? };
        g.sync()?;
        let gpu = elapsed(start);
        let got = g.download(&out)?;
        assert_eq_named("common", &got, &reference)?;
        let mut via = 0u32;
        for u in 0..N {
            for v in u + 1..N {
                if (a[u] >> v) & 1 != 0 {
                    via += got[u * N + v];
                }
            }
        }
        if via != triangles * 3 {
            return Err("triangle count mismatch".into());
        }
        println!(
            "common/triangles {}: cpu={cpu:.3}ms gpu={gpu:.3}ms triangles={triangles}",
            if transposed { "column" } else { "row" }
        );
    }
    let start = Instant::now();
    let mut dist = vec![u32::MAX; N];
    dist[0] = 0;
    let mut queue = std::collections::VecDeque::from([0usize]);
    while let Some(u) = queue.pop_front() {
        for v in 0..N {
            if (a[u] >> v) & 1 != 0 && dist[v] == u32::MAX {
                dist[v] = dist[u] + 1;
                queue.push_back(v);
            }
        }
    }
    let cpu = elapsed(start);
    let mut initial = vec![u32::MAX; N];
    initial[0] = 0;
    let d0 = g.upload(&initial)?;
    let d1 = g.allocate::<u32>(N)?;
    let (mut p, mut q) = (d0.address(), d1.address());
    let k = g.kernel(c"bfs")?;
    let start = Instant::now();
    for mut level in 0..N as u32 {
        let mut args = [ptr(&mut a_ptr), ptr(&mut p), ptr(&mut q), ptr(&mut level)];
        unsafe { g.launch(&k, [1, 1, 1], [64, 1, 1], &mut args)? };
        std::mem::swap(&mut p, &mut q);
    }
    g.sync()?;
    let gpu = elapsed(start);
    let got = g.download(&d0)?;
    assert_eq_named("BFS", &got, &dist)?;
    println!("BFS: cpu={cpu:.3}ms gpu={gpu:.3}ms (64 fixed rounds)");
    let mut b = a.to_vec();
    for (u, v) in [(0, 1), (1, 8), (10, 55)] {
        b[u] ^= 1u64 << v;
        b[v] ^= 1u64 << u;
    }
    let start = Instant::now();
    let added: Vec<_> = a.iter().zip(&b).map(|(x, y)| y & !x).collect();
    let removed: Vec<_> = a.iter().zip(&b).map(|(x, y)| x & !y).collect();
    let cpu = elapsed(start);
    let db = g.upload(&b)?;
    let da = g.allocate::<u64>(N)?;
    let dr = g.allocate::<u64>(N)?;
    let (mut bp, mut ap, mut rp) = (db.address(), da.address(), dr.address());
    let k = g.kernel(c"diff")?;
    let mut args = [ptr(&mut a_ptr), ptr(&mut bp), ptr(&mut ap), ptr(&mut rp)];
    let start = Instant::now();
    unsafe { g.launch(&k, [1, 1, 1], [64, 1, 1], &mut args)? };
    g.sync()?;
    let gpu = elapsed(start);
    assert_eq_named("diff added", &g.download(&da)?, &added)?;
    assert_eq_named("diff removed", &g.download(&dr)?, &removed)?;
    println!("diff: cpu={cpu:.3}ms gpu={gpu:.3}ms");
    let weights: Vec<f32> = (0..N * N)
        .map(|i| ((i * 7 % 5) as i32 - 2) as f32)
        .collect();
    let x: Vec<f32> = (0..N).map(|i| (i % 4) as f32).collect();
    let start = Instant::now();
    let mut y = vec![0f32; N];
    for i in 0..N {
        for j in 0..N {
            if (a[i] >> j) & 1 != 0 {
                y[j] += x[i] * weights[i * N + j];
            }
        }
    }
    for v in &mut y {
        *v = v.max(0.0);
    }
    let cpu = elapsed(start);
    let dx = g.upload(&x)?;
    let dy = g.allocate::<f32>(N)?;
    let (mut xp, mut yp) = (dx.address(), dy.address());
    let k = g.kernel(c"signal")?;
    for transposed in [false, true] {
        let mut w = weights.clone();
        if transposed {
            for i in 0..N {
                for j in 0..N {
                    w[j * N + i] = weights[i * N + j];
                }
            }
        }
        let dw = g.upload(&w)?;
        let mut wp = dw.address();
        let mut mode = i32::from(transposed);
        let mut args = [
            ptr(&mut a_ptr),
            ptr(&mut wp),
            ptr(&mut xp),
            ptr(&mut yp),
            ptr(&mut mode),
        ];
        let start = Instant::now();
        unsafe { g.launch(&k, [1, 1, 1], [64, 1, 1], &mut args)? };
        g.sync()?;
        let gpu = elapsed(start);
        assert_eq_named("signal", &g.download(&dy)?, &y)?;
        println!(
            "signal {}: cpu={cpu:.3}ms gpu={gpu:.3}ms",
            if transposed {
                "destination-major"
            } else {
                "source-major"
            }
        );
    }
    let w: Vec<i32> = (0..N * N).map(|i| (i % 7 + 1) as i32).collect();
    let start = Instant::now();
    let mut d = vec![INF; N];
    d[0] = 0;
    let mut used = [false; N];
    for _ in 0..N {
        let u = (0..N).filter(|&i| !used[i]).min_by_key(|&i| d[i]).unwrap();
        if d[u] == INF {
            break;
        }
        used[u] = true;
        for v in 0..N {
            if (a[u] >> v) & 1 != 0 {
                d[v] = d[v].min(d[u] + w[u * N + v]);
            }
        }
    }
    let cpu = elapsed(start);
    let dw = g.upload(&w)?;
    let mut wp = dw.address();
    let mut init = vec![INF; N];
    init[0] = 0;
    let d0 = g.upload(&init)?;
    let d1 = g.allocate::<i32>(N)?;
    let (mut p, mut q) = (d0.address(), d1.address());
    let k = g.kernel(c"paths")?;
    let start = Instant::now();
    for _ in 0..N {
        let mut args = [ptr(&mut a_ptr), ptr(&mut wp), ptr(&mut p), ptr(&mut q)];
        unsafe { g.launch(&k, [1, 1, 1], [64, 1, 1], &mut args)? };
        std::mem::swap(&mut p, &mut q);
    }
    g.sync()?;
    let gpu = elapsed(start);
    assert_eq_named("min-plus", &g.download(&d0)?, &d)?;
    println!("min-plus: cpu={cpu:.3}ms gpu={gpu:.3}ms (positive weights, 64 fixed rounds)");
    Ok(())
}

fn common_batch(g: &Session<'_>) -> Result<(), String> {
    const V: usize = 256;
    const WORDS: usize = V / 64;
    let kernel = g.kernel(c"common_batch")?;
    for density in [1usize, 10, 50] {
        let mut rows = vec![0u64; V * WORDS];
        for u in 0..V {
            for v in u + 1..V {
                // Stable integer hash produces varied, reproducible degrees.
                let h = ((u as u32).wrapping_mul(0x9e3779b9) ^ (v as u32).wrapping_mul(0x85ebca6b))
                    .wrapping_mul(0xc2b2ae35);
                if h % 100 < density as u32 {
                    rows[u * WORDS + v / 64] |= 1u64 << (v % 64);
                    rows[v * WORDS + u / 64] |= 1u64 << (u % 64);
                }
            }
        }
        let start = Instant::now();
        let mut expected = vec![0u32; V * V];
        for u in 0..V {
            for v in 0..V {
                expected[u * V + v] = (0..WORDS)
                    .map(|k| (rows[u * WORDS + k] & rows[v * WORDS + k]).count_ones())
                    .sum();
            }
        }
        let cpu = elapsed(start);
        let input = g.upload(&rows)?;
        let output = g.allocate::<u32>(V * V)?;
        let (mut src, mut dst, mut n, mut words) =
            (input.address(), output.address(), V as u32, WORDS as u32);
        let mut args = [ptr(&mut src), ptr(&mut dst), ptr(&mut n), ptr(&mut words)];
        let start = Instant::now();
        unsafe {
            g.launch(&kernel, [256, 1, 1], [256, 1, 1], &mut args)?;
        }
        g.sync()?;
        let gpu = elapsed(start);
        assert_eq_named("common batch", &g.download(&output)?, &expected)?;
        println!(
            "common batch V={V} density≈{density}%: CPU bitset={cpu:.3}ms GPU wall={gpu:.3}ms"
        );
    }
    Ok(())
}

fn weighted_diff(g: &Session<'_>) -> Result<(), String> {
    let mut old = vec![0u64; N];
    let mut new = vec![0u64; N];
    let mut ow = vec![0i32; N * N];
    let mut nw = vec![0i32; N * N];
    // Present zero is an edge, independent of its numeric weight.
    for &(u, v, w) in &[(0, 1, 0), (1, 2, 4), (2, 3, -2), (3, 4, 0)] {
        old[u] |= 1 << v;
        ow[u * N + v] = w;
    }
    for &(u, v, w) in &[(0, 1, 0), (1, 2, 0), (2, 3, -2), (4, 5, 0)] {
        new[u] |= 1 << v;
        nw[u * N + v] = w;
    }
    let start = Instant::now();
    let mut expected = vec![0u32; N * N];
    for u in 0..N {
        for v in 0..N {
            let a = (old[u] >> v) & 1 != 0;
            let b = (new[u] >> v) & 1 != 0;
            expected[u * N + v] = match (a, b) {
                (false, true) => 1,
                (true, false) => 2,
                (true, true) if ow[u * N + v] != nw[u * N + v] => 3,
                _ => 0,
            };
        }
    }
    let cpu = elapsed(start);
    let (dm, dn, dw, dx) = (
        g.upload(&old)?,
        g.upload(&new)?,
        g.upload(&ow)?,
        g.upload(&nw)?,
    );
    let result = g.allocate::<u32>(N * N)?;
    let (mut m, mut n, mut w, mut x, mut out) = (
        dm.address(),
        dn.address(),
        dw.address(),
        dx.address(),
        result.address(),
    );
    let k = g.kernel(c"weighted_diff")?;
    let mut args = [
        ptr(&mut m),
        ptr(&mut n),
        ptr(&mut w),
        ptr(&mut x),
        ptr(&mut out),
    ];
    let start = Instant::now();
    unsafe { g.launch(&k, [16, 1, 1], [256, 1, 1], &mut args)? };
    g.sync()?;
    let gpu = elapsed(start);
    assert_eq_named("weighted diff", &g.download(&result)?, &expected)?;
    println!("weighted diff (added/removed/changed; zero weight): CPU={cpu:.3}ms GPU={gpu:.3}ms");
    Ok(())
}

fn bellman_ford_cases(g: &Session<'_>) -> Result<(), String> {
    const V: usize = 8;
    type Case = (&'static str, &'static [(usize, usize, i32)], bool);
    let cases: [Case; 3] = [
        (
            "negative edge",
            &[(0, 1, 4), (0, 2, 5), (1, 2, -3), (2, 3, 2)],
            false,
        ),
        (
            "reachable negative cycle",
            &[(0, 1, 1), (1, 2, -2), (2, 1, 1), (2, 3, 1)],
            true,
        ),
        (
            "unreachable negative cycle",
            &[(0, 1, 2), (1, 2, -1), (4, 5, -2), (5, 4, 1)],
            false,
        ),
    ];
    let kernel = g.kernel(c"bf_directed")?;
    for (name, edges, cycle_expected) in cases {
        let mut mask = vec![0u64; V];
        let mut weights = vec![0i32; V * V];
        for &(u, v, w) in edges {
            mask[u] |= 1 << v;
            weights[u * V + v] = w;
        }
        let start = Instant::now();
        let mut reference = vec![INF; V];
        reference[0] = 0;
        // Edge-list Bellman–Ford uses synchronous rounds to match the iteration contract.
        for _ in 0..V - 1 {
            let mut next = reference.clone();
            for &(u, v, w) in edges {
                if reference[u] != INF {
                    next[v] = next[v].min(reference[u] + w);
                }
            }
            reference = next;
        }
        let mut check_round = reference.clone();
        for &(u, v, w) in edges {
            if reference[u] != INF {
                check_round[v] = check_round[v].min(reference[u] + w);
            }
        }
        let cycle = check_round != reference;
        let cpu = elapsed(start);
        if cycle != cycle_expected {
            return Err(format!("{name}: CPU cycle fixture failed"));
        }
        let dm = g.upload(&mask)?;
        let dw = g.upload(&weights)?;
        let mut init = vec![INF; V];
        init[0] = 0;
        let d0 = g.upload(&init)?;
        let d1 = g.allocate::<i32>(V)?;
        let (mut mp, mut wp, mut p, mut q, mut n) = (
            dm.address(),
            dw.address(),
            d0.address(),
            d1.address(),
            V as u32,
        );
        let start = Instant::now();
        for _ in 0..V - 1 {
            let mut args = [
                ptr(&mut mp),
                ptr(&mut wp),
                ptr(&mut p),
                ptr(&mut q),
                ptr(&mut n),
            ];
            unsafe { g.launch(&kernel, [1, 1, 1], [32, 1, 1], &mut args)? };
            std::mem::swap(&mut p, &mut q);
        }
        g.sync()?;
        let first_ms = elapsed(start);
        // Seven rounds: result lives in d1. The eighth is a distinct check pass into d0.
        assert_eq_named("Bellman-Ford V-1", &g.download(&d1)?, &reference)?;
        let start = Instant::now();
        let mut args = [
            ptr(&mut mp),
            ptr(&mut wp),
            ptr(&mut p),
            ptr(&mut q),
            ptr(&mut n),
        ];
        unsafe { g.launch(&kernel, [1, 1, 1], [32, 1, 1], &mut args)? };
        g.sync()?;
        let check_ms = elapsed(start);
        let gpu_check = g.download(&d0)?;
        assert_eq_named("Bellman-Ford V", &gpu_check, &check_round)?;
        if (gpu_check != reference) != cycle_expected {
            return Err(format!("{name}: GPU cycle detection failed"));
        }
        println!(
            "Bellman-Ford {name}: CPU={cpu:.3}ms GPU V-1={first_ms:.3}ms V-check={check_ms:.3}ms reachable_cycle={cycle}"
        );
    }
    Ok(())
}
#[path = "graph_scale.rs"]
mod graph_scale;
pub(super) use graph_scale::graph as index_fixture;
pub(super) use graph_scale::method_experiment;
pub use graph_scale::overlay;
pub(super) use graph_scale::ring_experiment;
pub(super) use graph_scale::round_experiment;
pub(super) use graph_scale::validate_on_device;
pub fn scale() -> Result<(), String> {
    graph_scale::scale()
}
