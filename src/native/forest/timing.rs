use super::{Buffer, REPEATS, Session};
use std::time::Instant;

pub(super) fn median(mut samples: [f64; REPEATS]) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    samples[REPEATS / 2]
}

pub(super) fn verify<T: PartialEq>(actual: &T, expected: &T, label: &str) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!("Forest parity failed in {label}"))
    }
}

pub(super) fn cpu_time<T: PartialEq>(
    label: &str,
    expected: &T,
    compute: impl Fn() -> Result<T, String>,
) -> Result<f64, String> {
    verify(&compute()?, expected, label)?;
    let mut samples = [0.; REPEATS];
    for time in &mut samples {
        let now = Instant::now();
        let result = compute()?;
        *time = now.elapsed().as_secs_f64() * 1000.;
        verify(&result, expected, label)?;
    }
    Ok(median(samples))
}

pub(super) fn gpu_time(
    gpu: &Session<'_>,
    input: &Buffer<'_, u32>,
    parents: &[u32],
    output: &Buffer<'_, u32>,
    output_words: usize,
    compute: impl Fn() -> Result<(), String>,
    check: impl Fn(&[u32]) -> Result<(), String>,
) -> Result<[f64; 3], String> {
    let mut actual = vec![0; output_words];
    gpu.write(input, parents)?;
    compute()?;
    gpu.download_into(output, &mut actual)?;
    check(&actual)?;
    let mut samples = [[0.; 3]; REPEATS];
    for [device, returned, full] in &mut samples {
        let ((), elapsed, _) = gpu.timed(&compute)?;
        *device = elapsed;
        let now = Instant::now();
        compute()?;
        gpu.download_into(output, &mut actual)?;
        *returned = now.elapsed().as_secs_f64() * 1000.;
        check(&actual)?;
        let now = Instant::now();
        gpu.write(input, parents)?;
        compute()?;
        gpu.download_into(output, &mut actual)?;
        *full = now.elapsed().as_secs_f64() * 1000.;
        check(&actual)?;
    }
    Ok(std::array::from_fn(|column| {
        median(samples.map(|row| row[column]))
    }))
}
