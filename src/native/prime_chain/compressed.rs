use super::*;

fn pack(ops: &[u32], entries: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(ops.len() * 2);
    for &op in ops {
        let id = (op & !DIVIDE) as usize;
        if id >= entries || id >= 32768 {
            return Err("compressed catalog index outside 15-bit range".into());
        }
        let code = id as u16 | if op & DIVIDE != 0 { 0x8000 } else { 0 };
        out.extend_from_slice(&code.to_le_bytes());
    }
    Ok(out)
}
fn pack_u8(ops: &[u32], entries: usize) -> Result<Vec<u8>, String> {
    ops.iter()
        .map(|&op| {
            let id = (op & !DIVIDE) as usize;
            if id >= entries || id >= 128 {
                return Err("compressed catalog index outside 7-bit range".into());
            }
            Ok(id as u8 | if op & DIVIDE != 0 { 0x80 } else { 0 })
        })
        .collect()
}
fn dense_factors(catalog: &[u32], primes: &[u32]) -> Result<Vec<u8>, String> {
    let mut result = vec![0; catalog.len() * BASIS];
    for (entry, terms) in factor_catalog(catalog, primes).iter().enumerate() {
        for &(prime, exponent) in terms {
            result[entry * BASIS + prime] =
                u8::try_from(exponent).map_err(|_| "exponent exceeds u8")?;
        }
    }
    Ok(result)
}
fn cpu_histogram(ops: &[u32], factors: &[u8], entries: usize) -> Vec<i64> {
    let mut hist = vec![0i32; entries];
    for &op in ops {
        hist[(op & !DIVIDE) as usize] += if op & DIVIDE == 0 { 1 } else { -1 };
    }
    let mut out = vec![0i64; BASIS];
    for (id, &count) in hist.iter().enumerate() {
        for p in 0..BASIS {
            out[p] += i64::from(count) * i64::from(factors[id * BASIS + p]);
        }
    }
    out
}
fn median(mut samples: [f64; 5]) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    samples[2]
}

pub(in crate::native) fn run() -> Result<(), String> {
    let table = prime_table();
    let primes: Vec<u32> = table[..BASIS].iter().copied().map(u32::from).collect();
    println!(
        "Prime Chain signed histogram: catalog is already factored into dense u8 exponents over first 64 primes. Outputs 64 signed i64 exponents, including rational values. u32/u16/u8 plans have identical semantics; timing excludes initial catalog factorization and includes clear, histogram, reduction and full signed result."
    );
    with_gpu(SOURCE, |gpu| {
        let original = GpuChain::new(gpu, &table[..BASIS], &primes)?;
        let clear = gpu.kernel(c"chain_hist_clear")?;
        let wide = gpu.kernel(c"chain_hist_u32")?;
        let compact = gpu.kernel(c"chain_hist_u16")?;
        let tiny = gpu.kernel(c"chain_hist_u8")?;
        let reduce = gpu.kernel(c"chain_hist_reduce")?;
        for groups in [64usize, 1024, 16_384, 65_536] {
            for pool in [16usize, 256] {
                for fractional in [false, true] {
                    let mut chain = fixture(&primes, groups, pool, true);
                    if fractional {
                        chain.ops.push(DIVIDE | 1);
                    }
                    let factors = dense_factors(&chain.catalog, &primes)?;
                    let reference_i32 =
                        sum_slice(&chain.ops, &factor_catalog(&chain.catalog, &primes));
                    let reference: Vec<i64> = reference_i32.iter().map(|&x| i64::from(x)).collect();
                    if fractional && !reference.iter().any(|&x| x < 0) {
                        return Err("fractional fixture did not produce a negative exponent".into());
                    }
                    let mut cpu_output = Vec::new();
                    let cpu_ms = cpu_bench(|| {
                        cpu_output =
                            black_box(cpu_histogram(&chain.ops, &factors, chain.catalog.len()))
                    });
                    if cpu_output != reference {
                        return Err("signed histogram CPU mismatch".into());
                    }
                    if !fractional {
                        let mut value = 0;
                        let ordinary_ms =
                            cpu_bench(|| value = black_box(grouped_words(&chain, false)));
                        if value != chain.expected {
                            return Err("ordinary CPU integer chain mismatch".into());
                        }
                        println!(
                            "chain ordinary integer groups={groups} CPU_grouped={ordinary_ms:.4}ms parity=OK (returns u64, different output from signed exponents)"
                        );
                        let prior = original.measure(gpu, &chain)?;
                        println!(
                            "chain original GPU integer groups={groups} device={:.4}ms full={:.4}ms parity=OK (GPU factor+reduce; returns u64)",
                            prior[1], prior[4]
                        );
                    }
                    let u16_plan = pack(&chain.ops, chain.catalog.len())?;
                    let u8_plan = if chain.catalog.len() <= 128 {
                        Some(pack_u8(&chain.ops, chain.catalog.len())?)
                    } else {
                        None
                    };
                    let a = gpu.upload(&chain.ops)?;
                    let b = gpu.upload(&u16_plan)?;
                    let c = if let Some(ref data) = u8_plan {
                        Some(gpu.upload(data)?)
                    } else {
                        None
                    };
                    let f = gpu.upload(&factors)?;
                    let histogram = gpu.allocate::<i32>(chain.catalog.len())?;
                    let output = gpu.allocate::<i64>(BASIS)?;
                    let (count, entries) = (chain.ops.len() as u32, chain.catalog.len() as u32);
                    let (aa, bb, ff, hh, oo) = (
                        a.address(),
                        b.address(),
                        f.address(),
                        histogram.address(),
                        output.address(),
                    );
                    let cc = c.as_ref().map(|x| x.address()).unwrap_or(0);
                    let run = |kind: u8| -> Result<(), String> {
                        launch!(gpu, &clear, entries.div_ceil(BLOCK), BLOCK, hh, entries)?;
                        if kind == 1 {
                            launch!(gpu, &compact, count.div_ceil(BLOCK), BLOCK, bb, count, hh)?;
                        } else if kind == 2 {
                            launch!(gpu, &tiny, count.div_ceil(BLOCK), BLOCK, cc, count, hh)?;
                        } else {
                            launch!(gpu, &wide, count.div_ceil(BLOCK), BLOCK, aa, count, hh)?;
                        }
                        launch!(gpu, &reduce, 1, BLOCK, hh, ff, entries, oo)
                    };
                    let mut actual = vec![0i64; BASIS];
                    for kind in 0..if c.is_some() { 3 } else { 2 } {
                        run(kind)?;
                        gpu.download_into(&output, &mut actual)?;
                        if actual != reference {
                            return Err(format!(
                                "signed GPU histogram warmup mismatch groups={groups} plan={kind}"
                            ));
                        }
                        let mut device = [0f64; 5];
                        let mut full = [0f64; 5];
                        for trial in 0..5 {
                            let (_, ms, _) = gpu.timed(|| run(kind))?;
                            device[trial] = ms;
                            gpu.download_into(&output, &mut actual)?;
                            if actual != reference {
                                return Err("signed GPU histogram resident mismatch".into());
                            }
                            let start = Instant::now();
                            if kind == 1 {
                                let data = pack(&chain.ops, chain.catalog.len())?;
                                gpu.write(&b, &data)?;
                            } else if kind == 2 {
                                let data = pack_u8(&chain.ops, chain.catalog.len())?;
                                gpu.write(c.as_ref().unwrap(), &data)?;
                            } else {
                                gpu.write(&a, &chain.ops)?;
                            }
                            gpu.write(&f, &factors)?;
                            run(kind)?;
                            gpu.download_into(&output, &mut actual)?;
                            full[trial] = start.elapsed().as_secs_f64() * 1000.;
                            if actual != reference {
                                return Err("signed GPU histogram transfer mismatch".into());
                            }
                        }
                        println!(
                            "chain histogram groups={groups} ops={count} catalog={entries} fractional={fractional} plan={} bytes={} CPU_histogram={cpu_ms:.4}ms GPU_device={:.4}ms GPU_plan_factors_return={:.4}ms parity=OK",
                            ["u32", "u16", "u8"][kind as usize],
                            chain.ops.len() * [4, 2, 1][kind as usize],
                            median(device),
                            median(full)
                        );
                    }
                }
            }
        }
        Ok(())
    })
}
