use crate::cuda::native::{Buffer, Session};
use std::ffi::c_void;

pub const SOURCE: &str = include_str!("../../number-add.cu");
fn arg<T>(value: &mut T) -> *mut c_void {
    (value as *mut T).cast()
}

/// Inputs are equally sized, little-endian base-2^64 limbs. Result has n+1
/// limbs, including the final carry even when zero.
pub struct AddGpu<'a> {
    a: Buffer<'a, u64>,
    b: Buffer<'a, u64>,
    tiles: Buffer<'a, u32>,
    n: u32,
    prefix: Vec<Buffer<'a, u32>>,
    blocks: Vec<Buffer<'a, u32>>,
    sizes: Vec<u32>,
    output: Buffer<'a, u64>,
    saved: Option<(Buffer<'a, u64>, Buffer<'a, u32>)>,
}
impl<'a> AddGpu<'a> {
    pub fn new(g: &'a Session<'_>, a: &[u64], b: &[u64]) -> Result<Self, String> {
        Self::new_mode(g, a, b, false)
    }
    fn new_mode(g: &'a Session<'_>, a: &[u64], b: &[u64], save: bool) -> Result<Self, String> {
        if a.is_empty() || a.len() != b.len() || a.len() >= u32::MAX as usize {
            return Err("Addition needs equal nonempty arrays of fewer than 2^32-1 limbs".into());
        }
        let mut sizes = Vec::new();
        let mut prefix = Vec::new();
        let mut blocks = Vec::new();
        let mut n = a.len().div_ceil(256);
        loop {
            sizes.push(n as u32);
            prefix.push(g.allocate(n)?);
            let groups = n.div_ceil(256);
            blocks.push(g.allocate(groups)?);
            if groups == 1 {
                break;
            }
            n = groups;
        }
        Ok(Self {
            a: g.upload(a)?,
            b: g.upload(b)?,
            tiles: g.allocate(a.len().div_ceil(256))?,
            n: a.len() as u32,
            prefix,
            blocks,
            sizes,
            output: g.allocate(a.len() + 1)?,
            saved: if save {
                Some((g.allocate(a.len())?, g.allocate(a.len().div_ceil(32))?))
            } else {
                None
            },
        })
    }
    pub fn write_inputs(&self, g: &Session<'_>, a: &[u64], b: &[u64]) -> Result<(), String> {
        g.write(&self.a, a)?;
        g.write(&self.b, b)
    }
    pub fn calculate(&self, g: &Session<'_>) -> Result<(), String> {
        let setup = g.kernel(if self.saved.is_some() {
            c"reduce_tiles_saved"
        } else {
            c"reduce_tiles"
        })?;
        let scan = g.kernel(c"scan_states")?;
        let apply = g.kernel(c"apply_blocks")?;
        let finish = g.kernel(if self.saved.is_some() {
            c"finish_add_saved"
        } else {
            c"finish_add"
        })?;
        let mut n = self.n;
        let (mut a, mut b, mut tiles) = (self.a.address(), self.b.address(), self.tiles.address());
        if let Some((sums, flags)) = &self.saved {
            let (mut sums, mut flags) = (sums.address(), flags.address());
            let mut args = [
                arg(&mut a),
                arg(&mut b),
                arg(&mut sums),
                arg(&mut flags),
                arg(&mut tiles),
                arg(&mut n),
            ];
            unsafe {
                g.launch(&setup, [n.div_ceil(256), 1, 1], [256, 1, 1], &mut args)?;
            }
        } else {
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut tiles), arg(&mut n)];
            unsafe {
                g.launch(&setup, [n.div_ceil(256), 1, 1], [256, 1, 1], &mut args)?;
            }
        }
        for (level, &count) in self.sizes.iter().enumerate() {
            let mut count = count;
            let mut input = if level == 0 {
                self.tiles.address()
            } else {
                self.blocks[level - 1].address()
            };
            let (mut output, mut blocks) =
                (self.prefix[level].address(), self.blocks[level].address());
            let mut args = [
                arg(&mut input),
                arg(&mut output),
                arg(&mut blocks),
                arg(&mut count),
            ];
            unsafe {
                g.launch(&scan, [count.div_ceil(256), 1, 1], [256, 1, 1], &mut args)?;
            }
        }
        for level in (0..self.sizes.len() - 1).rev() {
            let mut count = self.sizes[level];
            let (mut values, mut parent) = (
                self.prefix[level].address(),
                self.prefix[level + 1].address(),
            );
            let mut args = [arg(&mut values), arg(&mut parent), arg(&mut count)];
            unsafe {
                g.launch(&apply, [count.div_ceil(256), 1, 1], [256, 1, 1], &mut args)?;
            }
        }
        let (mut prefix, mut output) = (self.prefix[0].address(), self.output.address());
        let (mut first, mut second) = if let Some((sums, flags)) = &self.saved {
            (sums.address(), flags.address())
        } else {
            (a, b)
        };
        let mut args = [
            arg(&mut first),
            arg(&mut second),
            arg(&mut prefix),
            arg(&mut output),
            arg(&mut n),
        ];
        unsafe {
            g.launch(&finish, [n.div_ceil(256), 1, 1], [256, 1, 1], &mut args)?;
        }
        Ok(())
    }
    pub fn read(&self, g: &Session<'_>) -> Result<Vec<u64>, String> {
        g.download(&self.output)
    }
}

pub(super) fn run(gmp: &super::number_atlas::Gmp) -> Result<(), String> {
    use super::number_atlas::{cpu_bench, gpu_bench, operands};
    use crate::cuda::native::with_gpu;
    println!(
        "Addition: one unsigned pair, equal little-endian u64 limbs, exact n+1-limb output. GMP includes final carry; GPU prefix is hierarchical and stays on device."
    );
    with_gpu(SOURCE, |g| {
        // Check carry through partial and multiple 256-limb blocks, including a
        // carry spanning an entire hierarchy level (256 * 256 limbs).
        for n in [1usize, 255, 256, 257, 65_537] {
            let a = vec![u64::MAX; n];
            let mut b = vec![0; n];
            b[0] = 1;
            let mut expected = vec![0; n + 1];
            gmp.add(&a, &b, &mut expected);
            let gpu = AddGpu::new(g, &a, &b)?;
            gpu.calculate(g)?;
            let actual = gpu.read(g)?;
            if actual != expected {
                return Err(format!(
                    "addition full-carry verification failed for {n} limbs"
                ));
            }
            let zeros = vec![0u64; n];
            gpu.write_inputs(g, &zeros, &zeros)?;
            gpu.calculate(g)?;
            if gpu.read(g)? != vec![0u64; n + 1] {
                return Err(format!("addition zero verification failed for {n} limbs"));
            }
        }
        println!(
            "add verification: zero and whole-number carry across padding and 256² hierarchy OK"
        );
        for n in [
            1usize, 256, 4096, 65_536, 131_072, 196_608, 262_144, 393_216, 524_288, 1_048_576,
            2_097_152, 3_145_728, 4_194_304, 8_388_608, 16_777_216,
        ] {
            let (a, b) = operands(n);
            let mut expected = vec![0u64; n + 1];
            let cpu_ms = cpu_bench(|| gmp.add(&a, &b, &mut expected));
            let gpu = AddGpu::new(g, &a, &b)?;
            gpu_bench(
                g,
                n * 64,
                cpu_ms,
                &expected,
                || gpu.calculate(g),
                || gpu.write_inputs(g, &a, &b),
                |out| g.download_into(&gpu.output, out),
            )?;
        }
        Ok(())
    })
}

pub(super) fn run_local(gmp: &super::number_atlas::Gmp) -> Result<(), String> {
    use super::number_atlas::{cpu_bench, gpu_bench, operands};
    use crate::cuda::native::with_gpu;
    println!(
        "Addition A/B: identical u64 limbs and exact n+1 output; reread inputs versus save u64 sums plus one generate bit per limb. GPU times exclude setup and include full output as labelled; saved path uses extra scratch, initial operands are unchanged."
    );
    with_gpu(SOURCE, |g| {
        for n in [1usize, 31, 32, 33, 255, 256, 257, 65_537] {
            for carry in [false, true] {
                let a = vec![if carry { u64::MAX } else { 0 }; n];
                let mut b = vec![0u64; n];
                if carry {
                    b[0] = 1;
                }
                let mut expected = vec![0; n + 1];
                gmp.add(&a, &b, &mut expected);
                for save in [false, true] {
                    let gpu = AddGpu::new_mode(g, &a, &b, save)?;
                    gpu.calculate(g)?;
                    if gpu.read(g)? != expected {
                        return Err(format!(
                            "addition A/B boundary failed n={n} carry={carry} saved={save}"
                        ));
                    }
                }
            }
        }
        println!(
            "Addition A/B zero and complete carry, boundaries 1/31/32/33/255/256/257/65537: OK"
        );
        for n in [
            256usize, 4096, 65_536, 262_144, 524_288, 1_048_576, 2_097_152, 4_194_304, 8_388_608,
        ] {
            let (a, b) = operands(n);
            let mut expected = vec![0u64; n + 1];
            let cpu_ms = cpu_bench(|| gmp.add(&a, &b, &mut expected));
            for save in [false, true] {
                println!(
                    "addition method={} n_limbs={n}",
                    if save {
                        "saved-sum-and-carry-bits"
                    } else {
                        "reread-inputs"
                    }
                );
                let gpu = AddGpu::new_mode(g, &a, &b, save)?;
                gpu_bench(
                    g,
                    n * 64,
                    cpu_ms,
                    &expected,
                    || gpu.calculate(g),
                    || gpu.write_inputs(g, &a, &b),
                    |out| g.download_into(&gpu.output, out),
                )?;
            }
        }
        Ok(())
    })
}
