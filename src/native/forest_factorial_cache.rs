use super::*;
use forest_cpu::{ordinary_interleave, ordinary_tree, smallest_prime_factors};

pub(in crate::native) fn run() -> Result<(), String> {
    let sizes = [(1024, 128), (2048, 32), (4096, 64), (8192, 8), (16384, 1)];
    let gmp = Gmp::load()?;
    let arithmetic = gmp.word_arithmetic()?;
    let spf = smallest_prime_factors(sizes.iter().map(|&(size, _)| size).max().unwrap());
    println!(
        "Forest factorial cache, timings ms, {} Rayon threads. Both variants use the same exponent subtraction and odd product with a final left shift. Full includes parent upload and the complete padded binary output. The GPU has ready buffers and SPF, and the cached variant has a prepared v_p(n!) row.",
        rayon::current_num_threads()
    );
    with_gpu(SOURCE, |gpu| {
        let kernels = Kernels::load(gpu)?;
        let device_spf = gpu.upload(&spf)?;
        let spf_address = device_spf.address();
        for (size, batch) in sizes {
            let profile = if batch == 1 { "random" } else { "mixed" };
            let fixture = fixture(profile, size, batch);
            let prime_count = spf[..=size]
                .iter()
                .enumerate()
                .skip(2)
                .filter(|&(p, &small)| p as u32 == small)
                .count();
            let forest = GpuForest::new(gpu, &fixture, prime_count)?;
            let expected = fixture.map(false, |row, parallel| {
                ordinary_tree(&arithmetic, row, parallel)
            })?;
            let cpu_tree = cpu_time("CPU GMP tree", &expected, || {
                fixture.map(true, |row, parallel| {
                    ordinary_tree(&arithmetic, row, parallel)
                })
            })?;
            let cpu_interleave = cpu_time("CPU GMP binomial interleaving", &expected, || {
                fixture.map(true, |row, parallel| {
                    ordinary_interleave(&arithmetic, row, parallel)
                })
            })?;
            let cpu_gmp = cpu_tree.min(cpu_interleave);

            let now = Instant::now();
            let seed = gpu.allocate::<u32>(size + 1)?;
            let seed_address = seed.address();
            let row_size = forest.size;
            launch!(
                gpu,
                &kernels.exponent_init,
                [(row_size + 1).div_ceil(BLOCK), 1, 1],
                BLOCK,
                spf_address,
                seed_address,
                row_size
            )?;
            gpu.sync()?;
            let setup = now.elapsed().as_secs_f64() * 1000.;

            let compute = |cached| {
                forest.compute_hooks(gpu, &kernels)?;
                if cached {
                    forest.compute_exponents_with(
                        gpu,
                        &kernels,
                        spf_address,
                        &kernels.exponent_seed,
                        seed_address,
                    )?;
                } else {
                    forest.compute_exponents(gpu, &kernels, spf_address)?;
                }
                forest.product_tree(
                    gpu,
                    &kernels,
                    Leaves::OddPrime(forest.exponents.address()),
                    Assembly::Parallel,
                )
            };
            let mut actual = vec![0; (forest.capacity as usize + 2) * batch];
            let measure_full = |cached, actual: &mut [u32]| {
                let now = Instant::now();
                gpu.write(&forest.parents, &fixture.parents)?;
                compute(cached)?;
                gpu.download_into(&forest.binary, actual)?;
                let elapsed = now.elapsed().as_secs_f64() * 1000.;
                forest.check_binary(actual, &expected, "forest factorial cache full output")?;
                Ok::<_, String>(elapsed)
            };
            for cached in [false, true] {
                measure_full(cached, &mut actual)?;
            }
            let mut samples = [[[0.; 2]; 2]; REPEATS];
            for (trial, row) in samples.iter_mut().enumerate() {
                for mode in [trial % 2, 1 - trial % 2] {
                    row[mode][0] = measure_full(mode == 1, &mut actual)?;
                    row[mode][1] = gpu.timed(|| compute(mode == 1))?.1;
                    gpu.download_into(&forest.binary, &mut actual)?;
                    forest.check_binary(
                        &actual,
                        &expected,
                        "forest factorial cache resident output",
                    )?;
                }
            }
            let [[base_full, base_device], [cached_full, cached_device]] =
                std::array::from_fn(|mode| {
                    std::array::from_fn(|metric| median(samples.map(|row| row[mode][metric])))
                });
            println!(
                "forest-factorial-cache profile={profile} n={size} batch={batch} cpu_gmp={cpu_gmp:.6} prepared_cache_bytes={} setup={setup:.6} base_full={base_full:.6} base_device={base_device:.6} cached_full={cached_full:.6} cached_device={cached_device:.6} parent_bytes={} binary_bytes={} parity=OK",
                (size + 1) * size_of::<u32>(),
                fixture.parents.len() * size_of::<u32>(),
                actual.len() * size_of::<u32>()
            );
        }
        Ok(())
    })
}
