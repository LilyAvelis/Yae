use super::*;

impl Device<'_> {
    fn count_fused(&self, g: &Session<'_>, kernel: &Kernel<'_>) -> Result<(), String> {
        let (mut a, mut b, mut region, mut bounds) = (
            self.index_a.address(),
            self.index_b.address(),
            self.region.address(),
            self.bounds.address(),
        );
        let (mut words, mut n, mut counts) = (self.words, self.n, self.counts.address());
        // Each tile writes one initialized count. The kernel masks the final
        // partial word and checks the logical word count before index loads.
        unsafe {
            g.launch(
                kernel,
                [self.tiles, 1, 1],
                [TILE as u32, 1, 1],
                &mut [
                    ptr(&mut a),
                    ptr(&mut b),
                    ptr(&mut region),
                    ptr(&mut bounds),
                    ptr(&mut words),
                    ptr(&mut n),
                    ptr(&mut counts),
                ],
            )?;
        }
        self.finish_counts(g, false)
    }
}

fn count_trials(
    g: &Session<'_>,
    device: &Device<'_>,
    fused: &Kernel<'_>,
    expected: u32,
) -> Result<[[f64; 2]; 2], String> {
    let mut kernel = [[0.; TRIALS]; 2];
    let mut returned = [[0.; TRIALS]; 2];
    let dispatch = |variant| match variant {
        0 => device.dispatch(g, true, Output::Count),
        _ => device.count_fused(g, fused),
    };
    let verify = || {
        let mut got = [0];
        g.download_into(&device.total, &mut got)?;
        check(&[expected], &got, "GPU range count")
    };
    for variant in [0, 1] {
        dispatch(variant)?;
        verify()?;
    }
    for sample in 0..TRIALS {
        for variant in [sample % 2, 1 - sample % 2] {
            kernel[variant][sample] = g.timed(|| dispatch(variant))?.1;
            let start = Instant::now();
            dispatch(variant)?;
            let mut got = [0];
            g.download_into(&device.total, &mut got)?;
            returned[variant][sample] = ms(start);
            check(&[expected], &got, "timed GPU range count")?;
        }
    }
    Ok(std::array::from_fn(|variant| {
        [median(kernel[variant]), median(returned[variant])]
    }))
}

pub fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .map_err(|error| error.to_string())?;
    println!(
        "Fused range COUNT and coordinate export. CPU {} threads, medians of {TRIALS}, ms.",
        THREADS
    );
    with_gpu(include_str!("../../../range-mask.cu"), |g| {
        let fused = g.kernel(c"count_ranges_fused")?;
        for n in [65_539, 1_048_589, 16_777_216, 67_108_864] {
            let field = Field::fixture(n);
            let (device, upload) = Device::new(g, &field)?;
            let (_, build, _) = g.timed(|| device.pack(g))?;
            println!("range-fused n={n} raw_upload={upload:.4} gpu_build={build:.4}");
            for (profile, bounds) in &PROFILES {
                let expected = pool.install(|| field.raw_count(bounds));
                let cpu = pool.install(|| {
                    wall(&expected, "CPU range count", || Ok(field.raw_count(bounds)))
                })?;
                g.write(&device.bounds, bounds)?;
                let [[staged, staged_return], [fused_ms, fused_return]] =
                    count_trials(g, &device, &fused, expected)?;
                println!(
                    "range-fused n={n} profile={profile} hits={expected} cpu16={cpu:.4} staged_gpu={staged:.4} staged_return={staged_return:.4} fused_gpu={fused_ms:.4} fused_return={fused_return:.4} parity=OK"
                );
                if matches!(*profile, "rare" | "dense") {
                    coordinate_trials(g, &device, &field, bounds, &pool, profile)?;
                }
            }
        }
        Ok(())
    })
}

fn coordinate_trials(
    g: &Session<'_>,
    device: &Device<'_>,
    field: &Field,
    bounds: &Bounds,
    pool: &rayon::ThreadPool,
    profile: &str,
) -> Result<(), String> {
    let expected = pool.install(|| field.raw_positions(bounds));
    let [positions_gpu, positions_return] = device.timed(g, true, Output::Positions, &expected)?;
    let mask_return = wall(&expected, "GPU mask export + CPU coordinates", || {
        device.dispatch(g, true, Output::Mask)?;
        let mask = device.read(g, Output::Mask)?;
        Ok(pool.install(|| compact_cpu(&mask)))
    })?;
    println!(
        "range-coordinates n={} profile={profile} hits={} list_bytes={} mask_bytes={} positions_gpu={positions_gpu:.4} positions_return={positions_return:.4} mask_return_cpu_expand={mask_return:.4} parity=OK",
        device.n,
        expected.len(),
        expected.len() * size_of::<u32>(),
        device.words as usize * size_of::<u32>(),
    );
    Ok(())
}
