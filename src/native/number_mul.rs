use super::number_atlas::{Gmp, cpu_bench, gpu_bench, operands};
use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
use std::ffi::c_void;
use std::time::Instant;

pub(super) const P1: u32 = 2_013_265_921;
pub(super) const P2: u32 = 1_811_939_329;
const SHARED_TILE: u32 = 1024;
const CARRY_TILE: u32 = 64;
const BLOCK: u32 = 128;

macro_rules! launch {
    ($gpu:expr,$function:expr,$grid:expr,$($argument:expr),+ $(,)?) => {{
        // CUDA copies parameters at dispatch. Win64 stores u32 in the low bytes.
        let mut storage = [$(u64::from($argument)),+];
        let mut args = storage.each_mut().map(|parameter| {
            std::ptr::from_mut(parameter).cast::<c_void>()
        });
        unsafe { $gpu.launch($function, $grid, [BLOCK, 1, 1], &mut args) }
    }};
}

pub(super) fn pow_mod(mut base: u32, mut exponent: u32, modulus: u32) -> u32 {
    let product = |a, b| (u64::from(a) * u64::from(b) % u64::from(modulus)) as u32;
    let mut out = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            out = product(out, base);
        }
        base = product(base, base);
        exponent >>= 1;
    }
    out
}

struct Kernels<'a> {
    roots: Kernel<'a>,
    load: Kernel<'a>,
    forward: Kernel<'a>,
    forward_local: Kernel<'a>,
    inverse: Kernel<'a>,
    inverse_local: Kernel<'a>,
    crt: Kernel<'a>,
    carry_local: Kernel<'a>,
    carry_prefix: Kernel<'a>,
    carry_groups: Kernel<'a>,
    carry_fix: Kernel<'a>,
}

impl<'a> Kernels<'a> {
    fn new(gpu: &'a Session<'_>) -> Result<Self, String> {
        Ok(Self {
            roots: gpu.kernel(c"roots")?,
            load: gpu.kernel(c"load_digits")?,
            forward: gpu.kernel(c"forward_stage")?,
            forward_local: gpu.kernel(c"forward_local")?,
            inverse: gpu.kernel(c"inverse_stage")?,
            inverse_local: gpu.kernel(c"inverse_local")?,
            crt: gpu.kernel(c"crt")?,
            carry_local: gpu.kernel(c"carry_local")?,
            carry_prefix: gpu.kernel(c"carry_prefix")?,
            carry_groups: gpu.kernel(c"carry_groups")?,
            carry_fix: gpu.kernel(c"carry_fix")?,
        })
    }
}

struct Product<'a> {
    a: Buffer<'a, u64>,
    b: Buffer<'a, u64>,
    values: Buffer<'a, u32>,
    roots: Buffer<'a, u32>,
    coefficients: Buffer<'a, u64>,
    tails: Buffer<'a, u64>,
    thresholds: Buffer<'a, u64>,
    local_flags: Buffer<'a, u32>,
    group_flags: Buffer<'a, u32>,
    status: Buffer<'a, u32>,
    result: Buffer<'a, u64>,
    n: u32,
    digits: u32,
    chunks: u32,
    bytes_a: u32,
    bytes_b: u32,
    inv1: u32,
    inv2: u32,
}

impl<'a> Product<'a> {
    fn new(
        gpu: &'a Session<'_>,
        kernels: &Kernels<'_>,
        limbs_a: usize,
        limbs_b: usize,
    ) -> Result<Self, String> {
        let width = limbs_a
            .checked_add(limbs_b)
            .ok_or("integer product width overflow")?;
        let digits = width
            .checked_mul(4)
            .ok_or("integer product digit count overflow")?;
        let n = digits
            .checked_next_power_of_two()
            .ok_or("NTT transform length overflow")?;
        if limbs_a == 0 || limbs_b == 0 || n > 1 << 26 {
            return Err("NTT requires nonempty inputs and a transform at most 2^26".into());
        }
        // Exact CRT needs the largest possible coefficient below P1*P2.
        let overlap = limbs_a.min(limbs_b) as u64 * 4;
        let max_coefficient = overlap * 65535u64.pow(2);
        if max_coefficient >= u64::from(P1) * u64::from(P2) || max_coefficient >= (1u64 << 62) {
            return Err("CRT/carry range is insufficient for these operand lengths".into());
        }
        let digits = digits as u32;
        let n = n as u32;
        let chunks = digits.div_ceil(CARRY_TILE);
        let plan = Self {
            a: gpu.allocate(limbs_a)?,
            b: gpu.allocate(limbs_b)?,
            values: gpu.allocate(4 * n as usize)?,
            roots: gpu.allocate(2 * n as usize)?,
            coefficients: gpu.allocate(digits as usize)?,
            tails: gpu.allocate(chunks as usize)?,
            thresholds: gpu.allocate(chunks as usize)?,
            local_flags: gpu.allocate(chunks as usize)?,
            group_flags: gpu.allocate(chunks.div_ceil(BLOCK) as usize)?,
            status: gpu.allocate(1)?,
            result: gpu.allocate(width)?,
            n,
            digits,
            chunks,
            bytes_a: (limbs_a * 8) as u32,
            bytes_b: (limbs_b * 8) as u32,
            inv1: pow_mod(n, P1 - 2, P1),
            inv2: pow_mod(n, P2 - 2, P2),
        };
        let root_pair = |p, g| -> [u32; 2] {
            let root = pow_mod(g, (p - 1) / n, p);
            let encode = |x| ((u64::from(x) << 32) % u64::from(p)) as u32;
            [encode(root), encode(pow_mod(root, p - 2, p))]
        };
        let [f1, r1] = root_pair(P1, 31);
        let [f2, r2] = root_pair(P2, 13);
        let half = n / 2;
        launch!(
            gpu,
            &kernels.roots,
            [half.div_ceil(BLOCK), 4, 1],
            plan.roots.address(),
            half,
            f1,
            f2,
            r1,
            r2
        )?;
        gpu.sync()?;
        Ok(plan)
    }

    fn compute(&self, gpu: &Session<'_>, kernels: &Kernels<'_>) -> Result<(), String> {
        let n = self.n;
        let values = self.values.address();
        let roots = self.roots.address();
        let tile = n.min(SHARED_TILE);
        let log = (n / tile).ilog2();
        launch!(
            gpu,
            &kernels.load,
            [n.div_ceil(BLOCK), 4, 1],
            self.a.address(),
            self.b.address(),
            self.bytes_a,
            self.bytes_b,
            values,
            n
        )?;
        let blocks = (n / 2).div_ceil(BLOCK);
        for k in 0..log {
            launch!(
                gpu,
                &kernels.forward,
                [blocks, 4, 1],
                values,
                roots,
                n,
                n >> (k + 1),
                k
            )?;
        }
        launch!(
            gpu,
            &kernels.forward_local,
            [n / tile, 4, 1],
            values,
            roots,
            n,
            tile,
            log
        )?;
        launch!(
            gpu,
            &kernels.inverse_local,
            [n / tile, 2, 1],
            values,
            roots,
            n,
            tile,
            log
        )?;
        for k in (0..log).rev() {
            launch!(
                gpu,
                &kernels.inverse,
                [blocks, 2, 1],
                values,
                roots,
                n,
                n >> (k + 1),
                k
            )?;
        }
        launch!(
            gpu,
            &kernels.crt,
            [self.digits.div_ceil(BLOCK), 1, 1],
            values,
            self.coefficients.address(),
            n,
            self.digits,
            self.inv1,
            self.inv2
        )?;
        let grid = [self.chunks.div_ceil(BLOCK), 1, 1];
        launch!(
            gpu,
            &kernels.carry_local,
            grid,
            self.coefficients.address(),
            self.result.address(),
            self.tails.address(),
            self.thresholds.address(),
            self.digits
        )?;
        launch!(
            gpu,
            &kernels.carry_prefix,
            grid,
            self.tails.address(),
            self.thresholds.address(),
            self.local_flags.address(),
            self.group_flags.address(),
            self.chunks
        )?;
        launch!(
            gpu,
            &kernels.carry_groups,
            [1, 1, 1],
            self.group_flags.address(),
            grid[0]
        )?;
        launch!(
            gpu,
            &kernels.carry_fix,
            grid,
            self.result.address(),
            self.tails.address(),
            self.local_flags.address(),
            self.group_flags.address(),
            self.digits,
            self.status.address()
        )
    }

    fn upload(&self, gpu: &Session<'_>, a: &[u64], b: &[u64]) -> Result<(), String> {
        gpu.write(&self.a, a)?;
        gpu.write(&self.b, b)
    }

    fn verify(&self, gpu: &Session<'_>, expected: &[u64]) -> Result<(), String> {
        if gpu.download(&self.status)? != [0] {
            return Err("integer multiplication carry exceeded the output width".into());
        }
        if gpu.download(&self.result)? != expected {
            return Err("exact integer multiplication differs from GMP".into());
        }
        Ok(())
    }
}

fn check_edge_cases(gpu: &Session<'_>, kernels: &Kernels<'_>, gmp: &Gmp) -> Result<(), String> {
    for (width, a_word, b_word) in [
        (1, 0, 1),
        (1, u64::MAX, u64::MAX),
        (17, u64::MAX, u64::MAX),
        (131, u64::MAX, u64::MAX),
        (4097, u64::MAX, u64::MAX),
        (130, u64::MAX, 0x0001_0000_0000_0001),
    ] {
        let a = vec![a_word; width];
        let b = vec![b_word; width];
        let mut expected = vec![0; 2 * width];
        gmp.mul(&a, &b, &mut expected);
        let plan = Product::new(gpu, kernels, width, width)?;
        plan.upload(gpu, &a, &b)?;
        plan.compute(gpu, kernels)?;
        plan.verify(gpu, &expected)?;
    }
    Ok(())
}

fn fresh_plan_bench(
    gpu: &Session<'_>,
    kernels: &Kernels<'_>,
    a: &[u64],
    b: &[u64],
    expected: &[u64],
) -> Result<f64, String> {
    let mut actual = vec![0; expected.len()];
    let mut timings = [0.0; 3];
    for time in &mut timings {
        let start = Instant::now();
        let plan = Product::new(gpu, kernels, a.len(), b.len())?;
        plan.upload(gpu, a, b)?;
        plan.compute(gpu, kernels)?;
        gpu.download_into(&plan.result, &mut actual)?;
        *time = start.elapsed().as_secs_f64() * 1000.0;
        if actual != expected || gpu.download(&plan.status)? != [0] {
            return Err("fresh-plan multiplication differs from GMP or overflowed".into());
        }
    }
    timings.sort_by(f64::total_cmp);
    Ok(timings[1])
}

pub(super) fn run(gmp: &Gmp) -> Result<(), String> {
    with_gpu(include_str!("../../number-mul.cu"), |gpu| {
        let kernels = Kernels::new(gpu)?;
        check_edge_cases(gpu, &kernels, gmp)?;
        println!(
            "integer multiply: unsigned GMP limbs, CUDA double-prime NTT, CRT and carry in VRAM; exact full output"
        );
        for limbs in [
            256, 1024, 2048, 4096, 8192, 16384, 65536, 262144, 1048576, 2097152,
        ] {
            let bits = limbs * 64;
            let (a, b) = operands(limbs);
            let mut expected = vec![0; 2 * limbs];
            gmp.mul(&a, &b, &mut expected);
            let cpu_ms = cpu_bench(|| gmp.mul(&a, &b, &mut expected));
            let start = Instant::now();
            let plan = Product::new(gpu, &kernels, limbs, limbs)?;
            println!(
                "multiply bits={bits}, digits per input={}, NTT n={}, setup {:.3} ms (work allocations and reusable twiddles)",
                limbs * 4,
                plan.n,
                start.elapsed().as_secs_f64() * 1000.0
            );
            plan.upload(gpu, &a, &b)?;
            plan.compute(gpu, &kernels)?;
            plan.verify(gpu, &expected)?;
            gpu_bench(
                gpu,
                bits,
                cpu_ms,
                &expected,
                || plan.compute(gpu, &kernels),
                || plan.upload(gpu, &a, &b),
                |result| gpu.download_into(&plan.result, result),
            )?;
            drop(plan);
            let full = fresh_plan_bench(gpu, &kernels, &a, &b, &expected)?;
            println!(
                "multiply bits={bits} fresh_plan_exchange={full:.6} ms (median of 3, warm CUDA module/context, work allocations + twiddles + H2D + compute + full D2H) parity=OK"
            );
        }
        Ok(())
    })
}
