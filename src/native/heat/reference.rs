use rayon::prelude::*;
use std::time::Instant;

pub(crate) fn row(src: &[f32], dst: &mut [f32], y: usize, n: usize) {
    let up = (y.wrapping_sub(1) & (n - 1)) * n;
    let down = ((y + 1) & (n - 1)) * n;
    let same = &src[y * n..(y + 1) * n];
    let above = &src[up..up + n];
    let below = &src[down..down + n];
    let cell = |left, center, right, up, down| 0.5 * center + 0.125 * (left + right + up + down);
    dst[0] = cell(same[n - 1], same[0], same[1], above[0], below[0]);
    for ((out, window), (&up, &down)) in dst[1..n - 1]
        .iter_mut()
        .zip(same.windows(3))
        .zip(above[1..n - 1].iter().zip(&below[1..n - 1]))
    {
        *out = cell(window[0], window[1], window[2], up, down);
    }
    let last = n - 1;
    dst[last] = cell(
        same[last - 1],
        same[last],
        same[0],
        above[last],
        below[last],
    );
}

pub(crate) fn cpu(
    initial: &[f32],
    n: usize,
    steps: usize,
    pool: Option<&rayon::ThreadPool>,
) -> (Vec<f32>, f64) {
    let mut src = initial.to_vec();
    let mut dst = vec![0.; initial.len()];
    let start = Instant::now();
    if let Some(pool) = pool {
        pool.install(|| {
            for _ in 0..steps {
                dst.par_chunks_exact_mut(n)
                    .enumerate()
                    .for_each(|(y, dst)| row(&src, dst, y, n));
                std::mem::swap(&mut src, &mut dst);
            }
        });
    } else {
        for _ in 0..steps {
            for (y, dst) in dst.chunks_exact_mut(n).enumerate() {
                row(&src, dst, y, n);
            }
            std::mem::swap(&mut src, &mut dst);
        }
    }
    (src, start.elapsed().as_secs_f64() * 1000.)
}

pub(super) fn cpu64(initial: &[f64], n: usize, steps: usize) -> Vec<f64> {
    let mut current = initial.to_vec();
    let mut next = vec![0.; initial.len()];
    let mask = n - 1;
    for _ in 0..steps {
        for (i, output) in next.iter_mut().enumerate() {
            let (x, y) = (i % n, i / n);
            let up = current[(y.wrapping_sub(1) & mask) * n + x];
            let down = current[((y + 1) & mask) * n + x];
            let left = current[y * n + (x.wrapping_sub(1) & mask)];
            let right = current[y * n + ((x + 1) & mask)];
            *output = current[i] + (up + down + left + right - 4. * current[i]) / 8.;
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}
