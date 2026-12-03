use super::*;
use crate::cuda::native::{Word, staging::PinnedDownload};

const SOURCE: &str = concat!(
    include_str!("../../graph-methods.cu"),
    "\n",
    include_str!("../../graph-ring.cu")
);
const CELLS: usize = N * N;
const TRIALS: usize = 51;

fn middle(mut samples: [f64; TRIALS]) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    samples[TRIALS / 2]
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}

fn cpu<T: Word + PartialEq>(
    label: &str,
    output: &mut [T],
    expected: &[T],
    mut operation: impl FnMut(&mut [T]),
) -> Result<(), String> {
    operation(output);
    let duration = middle(std::array::from_fn(|_| {
        let start = Instant::now();
        operation(black_box(output));
        elapsed(start)
    }));
    if output != expected {
        return Err(format!("CPU parity failed for {label}"));
    }
    println!("cpu={label} us={duration:.3} parity=OK");
    Ok(())
}

fn gpu_measure<T: Word + PartialEq>(
    gpu: &Session<'_>,
    label: &str,
    output: &Buffer<'_, T>,
    pinned: &mut PinnedDownload<'_, '_, T>,
    expected: &[T],
    operation: impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    operation()?;
    if pinned.read(output)? != expected {
        return Err(format!("GPU parity failed for {label}"));
    }
    let mut measurements = [[0.; TRIALS]; 4];
    let [events, wait, copy, full] = &mut measurements;
    for i in 0..TRIALS {
        events[i] = 1000. * gpu.timed(&operation)?.1;
        let start = Instant::now();
        operation()?;
        gpu.sync()?;
        wait[i] = elapsed(start);
        let start = Instant::now();
        pinned.read(output)?;
        copy[i] = elapsed(start);
        let start = Instant::now();
        operation()?;
        pinned.read(output)?;
        full[i] = elapsed(start);
    }
    if pinned.read(output)? != expected {
        return Err(format!("GPU repeated parity failed for {label}"));
    }
    let [events, wait, copy, full] = measurements.map(middle);
    println!(
        "gpu={label} bytes={} event_us={events:.3} launch_wait_us={wait:.3} pinned_copy_us={copy:.3} full_us={full:.3} parity=OK",
        size_of_val(expected)
    );
    Ok(())
}

fn rotated<T: Copy>(output: &mut [T], doubled: &[T], sources: &[u32]) {
    for (row, &source) in output.chunks_exact_mut(N).zip(sources) {
        let start = 0usize.wrapping_sub(source as usize) & (N - 1);
        row.copy_from_slice(&doubled[start..start + N]);
    }
}

pub(in crate::native) fn run() -> Result<(), String> {
    let sources: Vec<u32> = (0..N as u32).collect();
    let selected: Vec<u8> = (0..N)
        .map(|v| u8::from(v % 7 == 1 || v % 13 == 5))
        .collect();
    println!(
        "1024 sources for each 1024-vertex ring, medians of {TRIALS}, microseconds. Prepared inputs, preallocated output. GPU full is launch + synchronous pinned readback. CPU scalar/SIMD on one core."
    );
    with_gpu(SOURCE, |gpu| {
        let bfs = gpu.kernel(c"csr_frontier")?;
        let make_index = gpu.kernel(c"ring_make_index")?;
        let cache = gpu.kernel(c"ring_cache")?;
        let doubled = gpu.kernel(c"ring_doubled")?;
        let shared = gpu.kernel(c"ring_shared")?;
        let compact = gpu.kernel(c"ring_pack_bytes")?;
        let count_index = gpu.kernel(c"ring_count_index")?;
        let count_matrix = gpu.kernel(c"ring_count_matrix")?;
        let device_sources = gpu.upload(&sources)?;
        let device_mask = gpu.upload(&selected)?;
        for (profile, dense, diameter) in [("sparse", false, 42), ("dense", true, 8)] {
            let rows = graph(N, dense);
            verify_cyclic(&rows)?;
            let start = Instant::now();
            let row = cpu_distances(&rows, 0, false);
            let expected_bytes = row
                .iter()
                .copied()
                .map(u8::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "Ring contains a distance outside u8")?;
            if row.iter().copied().max() != Some(diameter) {
                return Err(format!("{profile} diameter changed"));
            }
            let host_doubled = row.repeat(2);
            let host_compact = expected_bytes.repeat(2);
            let cpu_prep = elapsed(start);
            let mut expected = Vec::with_capacity(CELLS);
            for &s in &sources {
                expected.extend(cpu_distances(&rows, s as usize, false));
            }
            let bytes: Vec<_> = expected.iter().map(|&d| d as u8).collect();
            let start = Instant::now();
            let csr = Csr::upload(gpu, &rows)?;
            let csr_prep = elapsed(start);
            let row_job = Job::new(gpu, &[0])?;
            let device_doubled = gpu.allocate::<u32>(2 * N)?;
            let device_compact = gpu.allocate::<u8>(2 * N)?;
            let (_, ready_build, _) = gpu.timed(|| {
                csr.traverse(gpu, &bfs, &row_job, 1, false)?;
                launch!(
                    gpu,
                    &make_index,
                    4,
                    256,
                    row_job.output.address(),
                    device_doubled.address(),
                    device_compact.address()
                )
            })?;
            if gpu.download(&row_job.output)? != row
                || gpu.download(&device_doubled)? != host_doubled
                || gpu.download(&device_compact)? != host_compact
            {
                return Err("GPU ring table parity failed".into());
            }
            println!(
                "ring={profile} diameter={diameter} cpu_index_us={cpu_prep:.3} csr_pack_upload_us={csr_prep:.3} gpu_index_event_us={:.3}",
                ready_build * 1000.
            );

            let mut cpu_wide = vec![0; CELLS];
            let mut cpu_bytes = vec![0; CELLS];
            cpu("doubled-u32", &mut cpu_wide, &expected, |out| {
                rotated(out, &host_doubled, &sources)
            })?;
            cpu("doubled-u8", &mut cpu_bytes, &bytes, |out| {
                rotated(out, &host_compact, &sources)
            })?;
            let matrix = gpu.allocate::<u32>(CELLS)?;
            let packed = gpu.allocate::<u8>(CELLS)?;
            let mut pin32 = PinnedDownload::new(gpu, CELLS)?;
            let mut pin8 = PinnedDownload::new(gpu, CELLS)?;
            let materialize = |kernel: &Kernel<'_>, index: u64| {
                launch!(
                    gpu,
                    kernel,
                    256,
                    256,
                    index,
                    device_sources.address(),
                    matrix.address()
                )
            };
            let materialize_cache = || materialize(&cache, row_job.output.address());
            let materialize_packed = || {
                launch!(
                    gpu,
                    &compact,
                    256,
                    256,
                    device_compact.address(),
                    device_sources.address(),
                    packed.address()
                )
            };
            for (name, kernel, index) in [
                ("cache-u32", &cache, row_job.output.address()),
                ("doubled-u32", &doubled, device_doubled.address()),
                ("shared-u32", &shared, row_job.output.address()),
            ] {
                gpu_measure(gpu, name, &matrix, &mut pin32, &expected, || {
                    materialize(kernel, index)
                })?;
            }
            gpu_measure(
                gpu,
                "packed-u8",
                &packed,
                &mut pin8,
                &bytes,
                materialize_packed,
            )?;
            let mut expanded = vec![0u32; CELLS];
            let mut expand_samples = [0.; TRIALS];
            for time in &mut expand_samples {
                let start = Instant::now();
                materialize_packed()?;
                let output = pin8.read(&packed)?;
                for (wide, &small) in expanded.iter_mut().zip(output) {
                    *wide = u32::from(small);
                }
                black_box(&expanded);
                *time = elapsed(start);
            }
            if expanded != expected {
                return Err("Expanded u8 does not match the u32 matrix".into());
            }
            println!(
                "gpu=packed-to-host-u32 full_us={:.3} parity=OK",
                middle(expand_samples)
            );

            // Count selected vertices within each source-specific radius. A
            // nonuniform target mask keeps the answer dependent on the source.
            let radii: Vec<_> = sources
                .iter()
                .map(|&s| (s * 19 + 7) % (diameter + 1))
                .collect();
            let device_radii = gpu.upload(&radii)?;
            let reference: Vec<u32> = expected
                .chunks_exact(N)
                .zip(&radii)
                .map(|(row, &r)| {
                    row.iter()
                        .zip(&selected)
                        .map(|(&d, &keep)| u32::from(keep != 0 && d <= r))
                        .sum()
                })
                .collect();
            let mut host_counts = vec![0; N];
            cpu("count-from-index", &mut host_counts, &reference, |out| {
                for ((entry, &s), &r) in out.iter_mut().zip(&sources).zip(&radii) {
                    let start = 0usize.wrapping_sub(s as usize) & (N - 1);
                    *entry = host_doubled[start..start + N]
                        .iter()
                        .zip(&selected)
                        .map(|(&d, &keep)| u32::from(keep != 0 && d <= r))
                        .sum();
                }
            })?;
            let counts = gpu.allocate::<u32>(N)?;
            let mut pin_counts = PinnedDownload::new(gpu, N)?;
            let submit_count = |kernel: &Kernel<'_>, input: u64| {
                launch!(
                    gpu,
                    kernel,
                    N as u32,
                    256,
                    input,
                    device_sources.address(),
                    device_mask.address(),
                    device_radii.address(),
                    counts.address()
                )
            };
            gpu_measure(
                gpu,
                "count-direct-index",
                &counts,
                &mut pin_counts,
                &reference,
                || submit_count(&count_index, row_job.output.address()),
            )?;
            gpu_measure(
                gpu,
                "matrix-then-count",
                &counts,
                &mut pin_counts,
                &reference,
                || {
                    materialize_cache()?;
                    submit_count(&count_matrix, matrix.address())
                },
            )?;
        }
        Ok(())
    })
}
