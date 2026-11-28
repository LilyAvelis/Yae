use crate::cuda::native::{Buffer, Kernel, Session};
use crate::native::number_mul::{P1, P2, pow_mod};
use std::ffi::c_void;

const BLOCK: u32 = 128;
const LOCAL: u32 = 1024;

macro_rules! launch {
    ($gpu:expr,$kernel:expr,$grid:expr,$($arg:expr),+ $(,)?) => {{
        let mut data = [$(u64::from($arg)),+];
        let mut args = data.each_mut().map(|v| std::ptr::from_mut(v).cast::<c_void>());
        // Each address is a device allocation from this session; CUDA copies arguments at launch.
        unsafe { $gpu.launch($kernel,$grid,[BLOCK,1,1],&mut args) }
    }};
}
struct Roots<'a> {
    width: u32,
    data: Buffer<'a, u32>,
    inv1: u32,
    inv2: u32,
}
struct Kernels<'a> {
    roots: Kernel<'a>,
    load: Kernel<'a>,
    forward: Kernel<'a>,
    forward_local: Kernel<'a>,
    inverse: Kernel<'a>,
    inverse_local: Kernel<'a>,
    crt: Kernel<'a>,
    carry: Kernel<'a>,
}
/// Scratch and all twiddles are created once and reused across levels and repetitions.
pub(super) struct NttPlan<'a> {
    kernels: Kernels<'a>,
    roots: Vec<Roots<'a>>,
    values: Buffer<'a, u32>,
    coefficients: Buffer<'a, u64>,
    leafcap: u32,
    batch: u32,
}

pub(super) struct Level {
    pub(super) values: [u64; 2],
    pub(super) lengths: [u64; 2],
    pub(super) input_width: u32,
    pub(super) groups: u32,
    pub(super) status: u64,
}

impl<'a> NttPlan<'a> {
    pub(super) fn new(
        gpu: &'a Session<'_>,
        min_input_width: u32,
        max_input_width: u32,
        leafcap: u32,
        batch: u32,
    ) -> Result<Self, String> {
        if min_input_width < 2
            || !min_input_width.is_power_of_two()
            || !max_input_width.is_power_of_two()
            || max_input_width < min_input_width
            || !leafcap.is_power_of_two()
            || batch == 0
            || max_input_width > leafcap
            || max_input_width > (1 << 25)
        {
            return Err("Invalid forest NTT plan widths, leafcap or batch".into());
        }
        let k = Kernels {
            roots: gpu.kernel(c"roots")?,
            load: gpu.kernel(c"forest_ntt_load")?,
            forward: gpu.kernel(c"forest_ntt_forward")?,
            forward_local: gpu.kernel(c"forest_ntt_forward_local")?,
            inverse: gpu.kernel(c"forest_ntt_inverse")?,
            inverse_local: gpu.kernel(c"forest_ntt_inverse_local")?,
            crt: gpu.kernel(c"forest_ntt_crt")?,
            carry: gpu.kernel(c"forest_ntt_carry_cta")?,
        };
        let total = (leafcap as usize)
            .checked_mul(batch as usize)
            .and_then(|x| x.checked_mul(2))
            .ok_or("forest NTT scratch size overflow")?;
        let value_count = total
            .checked_mul(4)
            .ok_or("forest NTT value count overflow")?;
        let values = gpu.allocate(value_count)?;
        let coefficients = gpu.allocate(total)?;
        let mut roots = Vec::new();
        let mut input_width = min_input_width;
        loop {
            let width = input_width * 2;
            let max_coefficient = u64::from(input_width) * 65535u64.pow(2);
            if max_coefficient >= u64::from(P1) * u64::from(P2) {
                return Err("forest NTT CRT bound exceeded".into());
            }
            let data = gpu.allocate((width as usize) * 2)?;
            let pair = |p: u32, g: u32| {
                let root = pow_mod(g, (p - 1) / width, p);
                let encode = |x: u32| ((u64::from(x) << 32) % u64::from(p)) as u32;
                [encode(root), encode(pow_mod(root, p - 2, p))]
            };
            let [f1, r1] = pair(P1, 31);
            let [f2, r2] = pair(P2, 13);
            let half = width / 2;
            launch!(
                gpu,
                &k.roots,
                [half.div_ceil(BLOCK), 4, 1],
                data.address(),
                half,
                f1,
                f2,
                r1,
                r2
            )?;
            roots.push(Roots {
                width,
                data,
                inv1: pow_mod(width, P1 - 2, P1),
                inv2: pow_mod(width, P2 - 2, P2),
            });
            if input_width == max_input_width {
                break;
            }
            input_width *= 2;
        }
        gpu.sync()?;
        Ok(Self {
            kernels: k,
            roots,
            values,
            coefficients,
            leafcap,
            batch,
        })
    }
    pub(super) fn compute_level(&self, gpu: &Session<'_>, level: Level) -> Result<(), String> {
        let Level {
            values: [old_values, out_values],
            lengths: [old_lengths, out_lengths],
            input_width,
            groups,
            status,
        } = level;
        if !groups.is_power_of_two() || input_width.checked_mul(groups) != Some(self.leafcap) {
            return Err("forest NTT level dimensions inconsistent with leafcap".into());
        }
        let width = input_width.checked_mul(2).ok_or("NTT width overflow")?;
        let root = self
            .roots
            .iter()
            .find(|r| r.width == width)
            .ok_or("NTT width absent from plan")?;
        let pairs = self
            .batch
            .checked_mul(groups)
            .filter(|&n| n <= 65535)
            .ok_or("forest NTT grid.z exceeds 65535 pairs")?;
        let k = &self.kernels;
        let values = self.values.address();
        let coeff = self.coefficients.address();
        let roots = root.data.address();
        let leafcap = self.leafcap;
        let tile = width.min(LOCAL);
        let log = (width / tile).ilog2();
        let half = width / 2;
        launch!(
            gpu,
            &k.load,
            [width.div_ceil(BLOCK), 4, pairs],
            old_values,
            old_lengths,
            values,
            width,
            groups,
            leafcap
        )?;
        for stage in 0..log {
            launch!(
                gpu,
                &k.forward,
                [half.div_ceil(BLOCK), 4, pairs],
                values,
                roots,
                old_lengths,
                width,
                groups,
                leafcap,
                width >> (stage + 1),
                stage
            )?;
        }
        launch!(
            gpu,
            &k.forward_local,
            [width / tile, 4, pairs],
            values,
            roots,
            old_lengths,
            width,
            groups,
            leafcap,
            tile,
            log
        )?;
        launch!(
            gpu,
            &k.inverse_local,
            [width / tile, 2, pairs],
            values,
            roots,
            old_lengths,
            width,
            groups,
            leafcap,
            tile,
            log
        )?;
        for stage in (0..log).rev() {
            launch!(
                gpu,
                &k.inverse,
                [half.div_ceil(BLOCK), 2, pairs],
                values,
                roots,
                old_lengths,
                width,
                groups,
                leafcap,
                width >> (stage + 1),
                stage
            )?;
        }
        launch!(
            gpu,
            &k.crt,
            [width.div_ceil(BLOCK), 1, pairs],
            old_values,
            old_lengths,
            values,
            coeff,
            width,
            groups,
            leafcap,
            root.inv1,
            root.inv2
        )?;
        launch!(
            gpu,
            &k.carry,
            [pairs, 1, 1],
            coeff,
            old_lengths,
            out_values,
            out_lengths,
            input_width,
            groups,
            leafcap,
            self.batch,
            status
        )
    }
}
