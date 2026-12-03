use super::*;

/// The two alternatives use the same exact arithmetic and return all limbs.
pub(in crate::native) fn run_reuse(gmp: &Gmp) -> Result<(), String> {
    with_gpu(SOURCE, |gpu| {
        let kernels = Kernels::new(gpu)?;
        check_edge_cases(gpu, &kernels, gmp)?;
        for limbs in [1, 17, 131, 4097, 65_536, 262_144] {
            let (mut a, mut b) = operands(limbs);
            if limbs < 132 {
                a.fill(if limbs == 1 { 0 } else { u64::MAX });
                b.fill(u64::MAX);
            }
            let baseline = Product::new(gpu, &kernels, limbs, limbs)?;
            let mut plan = Product::new(gpu, &kernels, limbs, limbs)?;
            let mut expected = vec![0; limbs * 2];
            gmp.square(&a, &mut expected);
            let cpu_square = cpu_bench(|| gmp.square(&a, &mut expected));
            println!("number-reuse operation=square limbs={limbs}");
            gpu_bench(
                gpu,
                limbs * 64,
                cpu_square,
                &expected,
                || baseline.compute(gpu, &kernels),
                || baseline.upload(gpu, &a, &a),
                |result| gpu.download_into(&baseline.result, result),
            )?;
            plan.upload(gpu, &a, &a)?;
            plan.square(gpu, &kernels)?;
            plan.verify(gpu, &expected)?;
            println!("number-reuse operation=square-specialized limbs={limbs}");
            gpu_bench(
                gpu,
                limbs * 64,
                cpu_square,
                &expected,
                || plan.square(gpu, &kernels),
                || gpu.write(&plan.a, &a),
                |result| gpu.download_into(&plan.result, result),
            )?;

            let start = Instant::now();
            let fixed = plan.fix_right(gpu, &kernels, &b)?;
            gpu.sync()?;
            let prepare_ms = start.elapsed().as_secs_f64() * 1000.;
            // Use two distinct left operands against the same cached image of b.
            for left in [&b, &a] {
                gmp.mul(left, &b, &mut expected);
                gpu.write(&fixed.plan.a, left)?;
                fixed.compute(gpu, &kernels)?;
                fixed.plan.verify(gpu, &expected)?;
            }
            let cpu = cpu_bench(|| gmp.mul(&a, &b, &mut expected));
            println!("number-reuse operation=product limbs={limbs}");
            gpu_bench(
                gpu,
                limbs * 64,
                cpu,
                &expected,
                || baseline.compute(gpu, &kernels),
                || baseline.upload(gpu, &a, &b),
                |result| gpu.download_into(&baseline.result, result),
            )?;
            println!(
                "number-reuse operation=product-fixed-right limbs={limbs} prepare_ms={prepare_ms:.4}"
            );
            gpu_bench(
                gpu,
                limbs * 64,
                cpu,
                &expected,
                || fixed.compute(gpu, &kernels),
                || gpu.write(&fixed.plan.a, &a),
                |result| gpu.download_into(&fixed.plan.result, result),
            )?;
        }
        Ok(())
    })
}

pub(in crate::native) fn run_carry(gmp: &Gmp) -> Result<(), String> {
    with_gpu(SOURCE, |gpu| {
        let kernels = Kernels::new(gpu)?;
        let tags: Vec<u32> = (0..8192)
            .map(|i| if i % 197 == 0 { 2 * i + 3 } else { 0 })
            .collect();
        let mut maximum = 0;
        let expected: Vec<_> = tags
            .iter()
            .map(|&tag| {
                let prefix = maximum;
                maximum = maximum.max(tag);
                prefix
            })
            .collect();
        let flags = gpu.upload(&tags)?;
        CarryScan::new(gpu, 8192 * BLOCK)?.prefix(gpu, &kernels, 8192, flags.address())?;
        if gpu.download(&flags)? != expected {
            return Err("Hierarchical carry prefix differs across tiles".into());
        }
        for limbs in [17, 131_071, 131_073, 262_144, 1_048_576] {
            let (mut a, mut b) = operands(limbs);
            if limbs <= 131_073 {
                a.fill(u64::MAX);
                b.fill(u64::MAX);
            }
            let plan = Product::new(gpu, &kernels, limbs, limbs)?;
            let scan = CarryScan::new(gpu, plan.chunks)?;
            let mut expected = vec![0; limbs * 2];
            gmp.mul(&a, &b, &mut expected);
            plan.upload(gpu, &a, &b)?;
            plan.forward(gpu, &kernels, 0, 4)?;
            let (_, crt_pipeline, _) = gpu.timed(|| plan.coefficients(gpu, &kernels, false))?;
            let mut times = [[0.; 2]; 7];
            for (sample, row) in times.iter_mut().enumerate() {
                for variant in [sample % 2, 1 - sample % 2] {
                    let scan = (variant == 1).then_some(&scan);
                    row[variant] = gpu.timed(|| plan.carry(gpu, &kernels, scan))?.1;
                    plan.verify(gpu, &expected)?;
                }
            }
            let median = |variant: usize| {
                let mut samples = times.map(|row| row[variant]);
                samples.sort_by(f64::total_cmp);
                samples[3]
            };
            println!(
                "number-carry limbs={limbs} output_bytes={} groups={} inverse_plus_crt_ms={crt_pipeline:.4} serial_group_carry_ms={:.4} hierarchical_carry_ms={:.4} parity=OK",
                limbs * 16,
                plan.chunks.div_ceil(BLOCK),
                median(0),
                median(1)
            );
        }
        Ok(())
    })
}
