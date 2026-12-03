use super::{forest_cpu, number_atlas::Gmp};
use crate::cuda::native::{Buffer, Kernel, Session, with_gpu};
mod fixture;
mod timing;
use fixture::{Fixture, fixture};
use std::time::Instant;
use timing::{cpu_time, gpu_time, median, verify};

#[path = "forest_ntt.rs"]
mod forest_ntt;
#[path = "forest_species.rs"]
mod forest_species;
pub(super) use forest_factorial_cache::run as factorial_cache_experiment;
use forest_ntt::{Level, NttPlan};
pub(super) use forest_species::run as species_experiment;

const ROOT: u32 = u32::MAX;
const BLOCK: u32 = 256;
const REPEATS: usize = 5;
const FOLD_LEAVES: u32 = 16;
const NTT_MIN_SIDE: u32 = 512;
const SOURCE: &str = concat!(
    include_str!("../../forest-hooks.cu"),
    "\n",
    include_str!("../../forest-exponents.cu"),
    "\n",
    include_str!("../../forest-bigint.cu"),
    "\n",
    include_str!("../../forest-product.cu"),
    "\n",
    include_str!("../../forest-ordinary.cu"),
    "\n",
    include_str!("../../ntt-common.cuh"),
    "\n",
    include_str!("../../forest-ntt.cu"),
    "\n",
    include_str!("../../forest-fold.cu"),
    "\n",
    include_str!("../../forest-ntt-leaves.cu"),
);

#[derive(Clone, Copy)]
enum Assembly<'a, 'gpu> {
    Schoolbook,
    Folded,
    Parallel,
    Ntt {
        plan: &'a NttPlan<'gpu>,
        min_side: u32,
        count: Option<u64>,
    },
}

impl Assembly<'_, '_> {
    fn parallel(self) -> bool {
        matches!(self, Self::Parallel | Self::Ntt { .. })
    }
}

#[derive(Clone, Copy)]
enum Leaves {
    Prime(u64),
    OddPrime(u64),
    Ordinary(u64),
}

macro_rules! launch {
    ($gpu:expr, $kernel:expr, $grid:expr, $block:expr, $($arg:ident),+) => {{
        let mut args = [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+];
        // All pointers stay within buffers owned by the CUDA session. The arguments
        // follow the corresponding kernel's pointer and scalar ABI.
        unsafe { $gpu.launch($kernel, $grid, [$block, 1, 1], &mut args) }
    }};
}

#[path = "forest_factorial_cache.rs"]
mod forest_factorial_cache;

struct Kernels<'a> {
    hook_tiles: Kernel<'a>,
    hook_top: Kernel<'a>,
    hooks: Kernel<'a>,
    exponent_init: Kernel<'a>,
    exponent_seed: Kernel<'a>,
    exponent_subtract: Kernel<'a>,
    binary: Kernel<'a>,
    reconstruct: Kernel<'a>,
    product_leaves: Kernel<'a>,
    product_coeff: Kernel<'a>,
    product_carry: Kernel<'a>,
    parallel_carry: Kernel<'a>,
    product_output: Kernel<'a>,
    product_output_shifted: Kernel<'a>,
    hist_clear: Kernel<'a>,
    hist_count: Kernel<'a>,
    plain_leaves: Kernel<'a>,
    plain_divide: Kernel<'a>,
    fold_leaves: Kernel<'a>,
    count_ntt_pairs: Kernel<'a>,
    leaf_clear: Kernel<'a>,
    leaf_count: Kernel<'a>,
    leaf_count_odd: Kernel<'a>,
    leaf_offsets: Kernel<'a>,
    leaf_emit: Kernel<'a>,
    leaf_emit_odd: Kernel<'a>,
}

impl<'a> Kernels<'a> {
    fn load(gpu: &'a Session<'_>) -> Result<Self, String> {
        Ok(Self {
            hook_tiles: gpu.kernel(c"forest_init_tiles")?,
            hook_top: gpu.kernel(c"forest_build_top")?,
            hooks: gpu.kernel(c"forest_hooks")?,
            exponent_init: gpu.kernel(c"forest_exponents_init")?,
            exponent_seed: gpu.kernel(c"forest_exponents_seed")?,
            exponent_subtract: gpu.kernel(c"forest_exponents_subtract")?,
            binary: gpu.kernel(c"forest_binary")?,
            reconstruct: gpu.kernel(c"forest_from_exponents")?,
            product_leaves: gpu.kernel(c"forest_product_leaves")?,
            product_coeff: gpu.kernel(c"forest_product_coeff")?,
            product_carry: gpu.kernel(c"forest_product_carry")?,
            parallel_carry: gpu.kernel(c"forest_ntt_carry_cta")?,
            product_output: gpu.kernel(c"forest_product_output")?,
            product_output_shifted: gpu.kernel(c"forest_product_output_shifted")?,
            hist_clear: gpu.kernel(c"forest_hist_clear")?,
            hist_count: gpu.kernel(c"forest_hist_count")?,
            plain_leaves: gpu.kernel(c"forest_plain_leaves")?,
            plain_divide: gpu.kernel(c"forest_plain_divide")?,
            fold_leaves: gpu.kernel(c"forest_fold_leaves")?,
            count_ntt_pairs: gpu.kernel(c"forest_count_ntt_pairs")?,
            leaf_clear: gpu.kernel(c"forest_leaf_clear")?,
            leaf_count: gpu.kernel(c"forest_leaf_count")?,
            leaf_count_odd: gpu.kernel(c"forest_leaf_count_odd")?,
            leaf_offsets: gpu.kernel(c"forest_leaf_offsets")?,
            leaf_emit: gpu.kernel(c"forest_leaf_emit")?,
            leaf_emit_odd: gpu.kernel(c"forest_leaf_emit_odd")?,
        })
    }
}

struct GpuForest<'a> {
    parents: Buffer<'a, u32>,
    tree: Buffer<'a, u32>,
    hooks: Buffer<'a, u32>,
    exponents: Buffer<'a, u32>,
    binary: Buffer<'a, u32>,
    leaf_values: [Buffer<'a, u32>; 2],
    leaf_lengths: [Buffer<'a, u32>; 2],
    coefficients: Buffer<'a, u64>,
    leaf_status: Buffer<'a, u32>,
    leaf_scan: Option<LeafScan<'a>>,
    histogram: Buffer<'a, u32>,
    leafcap: u32,
    size: u32,
    batch: u32,
    capacity: u32,
}

struct LeafScan<'a> {
    offsets: Buffer<'a, u64>,
    sums: Buffer<'a, u64>,
    tile_offsets: Buffer<'a, u64>,
    tiles: u32,
}

impl<'a> GpuForest<'a> {
    fn new(gpu: &'a Session<'_>, fixture: &Fixture, prime_count: usize) -> Result<Self, String> {
        let Fixture { size, batch, .. } = *fixture;
        // Each factor of n! is at most n. Both intermediates and the final ratio fit.
        let capacity = (size * (size.ilog2() as usize + 1)).div_ceil(32) + 1;
        // A full packed word has at least 32-ceil(log2(n)) bits, except the last.
        let bits = size.next_power_of_two().ilog2() as usize;
        let parallel_packing = size >= 1024;
        // Independent prime packs can leave one partially filled word per prime.
        let partial_packs = if parallel_packing { prime_count } else { 0 };
        let leafcap = ((size * bits).div_ceil(32 - bits) + 1 + partial_packs).next_power_of_two();
        let leaf_scan = if parallel_packing {
            let tiles = (size + 1).div_ceil(BLOCK as usize);
            Some(LeafScan {
                offsets: gpu.allocate((size + 1) * batch)?,
                sums: gpu.allocate(tiles * batch)?,
                tile_offsets: gpu.allocate(tiles * batch)?,
                tiles: tiles as u32,
            })
        } else {
            None
        };
        Ok(Self {
            parents: gpu.allocate(size * batch)?,
            tree: gpu.allocate(2 * size.next_power_of_two() * batch)?,
            hooks: gpu.allocate(size * batch)?,
            exponents: gpu.allocate((size + 1) * batch)?,
            binary: gpu.allocate((capacity + 2) * batch)?,
            leaf_values: [
                gpu.allocate(2 * leafcap * batch)?,
                gpu.allocate(2 * leafcap * batch)?,
            ],
            leaf_lengths: [
                gpu.allocate(leafcap * batch)?,
                gpu.allocate(leafcap * batch)?,
            ],
            coefficients: gpu.allocate(2 * leafcap * batch)?,
            histogram: gpu.allocate((size + 1) * batch)?,
            leaf_status: gpu.allocate(batch)?,
            leaf_scan,
            leafcap: leafcap as u32,
            size: size as u32,
            batch: batch as u32,
            capacity: capacity as u32,
        })
    }

    fn compute_hooks(&self, gpu: &Session<'_>, kernels: &Kernels<'_>) -> Result<(), String> {
        let Self { size, batch, .. } = *self;
        let base = size.next_power_of_two();
        let parents = self.parents.address();
        let tree = self.tree.address();
        let hooks = self.hooks.address();
        launch!(
            gpu,
            &kernels.hook_tiles,
            [base.div_ceil(BLOCK), batch, 1],
            BLOCK,
            parents,
            tree,
            size,
            base
        )?;
        if base > BLOCK {
            launch!(gpu, &kernels.hook_top, [1, batch, 1], BLOCK, tree, base)?;
        }
        launch!(
            gpu,
            &kernels.hooks,
            [size.div_ceil(BLOCK), batch, 1],
            BLOCK,
            tree,
            hooks,
            size,
            base
        )
    }

    fn compute_exponents(
        &self,
        gpu: &Session<'_>,
        kernels: &Kernels<'_>,
        spf: u64,
    ) -> Result<(), String> {
        self.compute_exponents_with(gpu, kernels, spf, &kernels.exponent_init, spf)
    }

    fn compute_exponents_with(
        &self,
        gpu: &Session<'_>,
        kernels: &Kernels<'_>,
        spf: u64,
        initialize: &Kernel<'_>,
        source: u64,
    ) -> Result<(), String> {
        let Self { size, batch, .. } = *self;
        let hooks = self.hooks.address();
        let exponents = self.exponents.address();
        launch!(
            gpu,
            initialize,
            [(size + 1).div_ceil(BLOCK), batch, 1],
            BLOCK,
            source,
            exponents,
            size
        )?;
        launch!(
            gpu,
            &kernels.exponent_subtract,
            [size.div_ceil(BLOCK), batch, 1],
            BLOCK,
            hooks,
            spf,
            exponents,
            size
        )
    }

    fn compute_binary(
        &self,
        gpu: &Session<'_>,
        kernel: &Kernel<'_>,
        source: u64,
    ) -> Result<(), String> {
        let Self {
            size,
            batch,
            capacity,
            ..
        } = *self;
        let binary = self.binary.address();
        let meta = binary + u64::from(capacity) * u64::from(batch) * 4;
        launch!(
            gpu,
            kernel,
            [batch, 1, 1],
            1,
            source,
            size,
            binary,
            capacity,
            meta
        )
    }

    fn product_tree(
        &self,
        gpu: &Session<'_>,
        kernels: &Kernels<'_>,
        leaves: Leaves,
        assembly: Assembly<'_, '_>,
    ) -> Result<(), String> {
        let root = self.product_root(gpu, kernels, leaves, assembly)?;
        self.write_product(gpu, kernels, leaves, root)
    }

    fn product_root(
        &self,
        gpu: &Session<'_>,
        kernels: &Kernels<'_>,
        leaves: Leaves,
        assembly: Assembly<'_, '_>,
    ) -> Result<[u64; 2], String> {
        let Self {
            size,
            batch,
            leafcap,
            ..
        } = *self;
        let scratch_status = self.leaf_status.address();
        let mut values = self.leaf_values[0].address();
        let mut lengths = self.leaf_lengths[0].address();
        let mut next_values = self.leaf_values[1].address();
        let mut next_lengths = self.leaf_lengths[1].address();
        let coefficients = self.coefficients.address();
        if let (Leaves::Prime(source) | Leaves::OddPrime(source), Some(scan), true) =
            (leaves, &self.leaf_scan, assembly.parallel())
        {
            let (count, emit) = if matches!(leaves, Leaves::OddPrime(_)) {
                (&kernels.leaf_count_odd, &kernels.leaf_emit_odd)
            } else {
                (&kernels.leaf_count, &kernels.leaf_emit)
            };
            let tiles = scan.tiles;
            let offsets = scan.offsets.address();
            let sums = scan.sums.address();
            let tile_offsets = scan.tile_offsets.address();
            launch!(
                gpu,
                &kernels.leaf_clear,
                [leafcap.div_ceil(BLOCK), batch, 1],
                BLOCK,
                lengths,
                scratch_status,
                leafcap,
                batch
            )?;
            launch!(
                gpu,
                count,
                [tiles, batch, 1],
                BLOCK,
                source,
                size,
                offsets,
                sums,
                scratch_status
            )?;
            launch!(
                gpu,
                &kernels.leaf_offsets,
                [1, batch, 1],
                BLOCK,
                sums,
                tile_offsets,
                scratch_status,
                tiles,
                leafcap
            )?;
            launch!(
                gpu,
                emit,
                [tiles, batch, 1],
                BLOCK,
                source,
                size,
                offsets,
                tile_offsets,
                values,
                lengths,
                leafcap,
                scratch_status
            )?;
        } else {
            let (kernel, source) = match leaves {
                Leaves::Prime(addr) => (&kernels.product_leaves, addr),
                Leaves::Ordinary(addr) => (&kernels.plain_leaves, addr),
                Leaves::OddPrime(_) => return Err("Odd product requires parallel leaves".into()),
            };
            launch!(
                gpu,
                kernel,
                [batch.div_ceil(BLOCK), 1, 1],
                BLOCK,
                source,
                size,
                values,
                lengths,
                leafcap,
                scratch_status,
                batch
            )?;
        }
        let mut input_width = 2u32;
        let mut groups = leafcap / 2;
        if !matches!(assembly, Assembly::Schoolbook) && leafcap >= FOLD_LEAVES {
            let fold_groups = batch * (leafcap / FOLD_LEAVES);
            launch!(
                gpu,
                &kernels.fold_leaves,
                [fold_groups.div_ceil(BLOCK), 1, 1],
                BLOCK,
                values,
                lengths,
                next_values,
                next_lengths,
                leafcap,
                batch
            )?;
            std::mem::swap(&mut values, &mut next_values);
            std::mem::swap(&mut lengths, &mut next_lengths);
            input_width = 2 * FOLD_LEAVES;
            groups = leafcap / (2 * FOLD_LEAVES);
        }
        while groups > 0 {
            if let Assembly::Ntt {
                plan,
                min_side,
                count,
            } = assembly
                && input_width >= min_side
            {
                if let Some(count) = count {
                    launch!(
                        gpu,
                        &kernels.count_ntt_pairs,
                        [(groups * batch).div_ceil(BLOCK), 1, 1],
                        BLOCK,
                        lengths,
                        leafcap,
                        groups,
                        batch,
                        count
                    )?;
                }
                plan.compute_level(
                    gpu,
                    Level {
                        values: [values, next_values],
                        lengths: [lengths, next_lengths],
                        input_width,
                        groups,
                        status: scratch_status,
                    },
                )?;
            } else {
                launch!(
                    gpu,
                    &kernels.product_coeff,
                    [(batch * 2 * leafcap).div_ceil(BLOCK), 1, 1],
                    BLOCK,
                    values,
                    lengths,
                    coefficients,
                    input_width,
                    groups,
                    leafcap,
                    batch
                )?;
                if assembly.parallel() && input_width >= 128 {
                    launch!(
                        gpu,
                        &kernels.parallel_carry,
                        [batch * groups, 1, 1],
                        128,
                        coefficients,
                        lengths,
                        next_values,
                        next_lengths,
                        input_width,
                        groups,
                        leafcap,
                        batch,
                        scratch_status
                    )?;
                } else {
                    launch!(
                        gpu,
                        &kernels.product_carry,
                        [(batch * groups).div_ceil(BLOCK), 1, 1],
                        BLOCK,
                        coefficients,
                        lengths,
                        next_values,
                        next_lengths,
                        input_width,
                        groups,
                        leafcap,
                        batch
                    )?;
                }
            }
            std::mem::swap(&mut values, &mut next_values);
            std::mem::swap(&mut lengths, &mut next_lengths);
            input_width *= 2;
            groups /= 2;
        }
        Ok([values, lengths])
    }

    fn write_product(
        &self,
        gpu: &Session<'_>,
        kernels: &Kernels<'_>,
        leaves: Leaves,
        [values, lengths]: [u64; 2],
    ) -> Result<(), String> {
        let Self {
            size,
            batch,
            capacity,
            leafcap,
            ..
        } = *self;
        let scratch_status = self.leaf_status.address();
        let out = self.binary.address();
        let meta = out + u64::from(capacity) * u64::from(batch) * 4;
        let grid = [(batch * capacity).div_ceil(BLOCK), 1, 1];
        if let Leaves::OddPrime(exponents) = leaves {
            return launch!(
                gpu,
                &kernels.product_output_shifted,
                grid,
                BLOCK,
                values,
                lengths,
                scratch_status,
                leafcap,
                out,
                capacity,
                meta,
                batch,
                exponents,
                size
            );
        }
        launch!(
            gpu,
            &kernels.product_output,
            grid,
            BLOCK,
            values,
            lengths,
            scratch_status,
            leafcap,
            out,
            capacity,
            meta,
            batch
        )
    }

    fn ordinary_product(
        &self,
        gpu: &Session<'_>,
        kernels: &Kernels<'_>,
        assembly: Assembly<'_, '_>,
    ) -> Result<(), String> {
        let Self {
            size,
            batch,
            capacity,
            ..
        } = *self;
        let histogram = self.histogram.address();
        let hooks = self.hooks.address();
        launch!(
            gpu,
            &kernels.hist_clear,
            [(size + 1).div_ceil(BLOCK), batch, 1],
            BLOCK,
            histogram,
            size
        )?;
        launch!(
            gpu,
            &kernels.hist_count,
            [size.div_ceil(BLOCK), batch, 1],
            BLOCK,
            hooks,
            histogram,
            size
        )?;
        self.product_tree(gpu, kernels, Leaves::Ordinary(histogram), assembly)?;
        let out = self.binary.address();
        let meta = out + u64::from(capacity) * u64::from(batch) * 4;
        launch!(
            gpu,
            &kernels.plain_divide,
            [batch, 1, 1],
            1,
            histogram,
            size,
            out,
            capacity,
            meta
        )
    }

    fn check_binary(
        &self,
        actual: &[u32],
        expected: &[Vec<u32>],
        label: &str,
    ) -> Result<(), String> {
        let capacity = self.capacity as usize;
        let (body, meta) = actual.split_at(capacity * self.batch as usize);
        for (i, ((row, status), expected)) in body
            .chunks_exact(capacity)
            .zip(meta.chunks_exact(2))
            .zip(expected)
            .enumerate()
        {
            let (len, error) = (status[0] as usize, status[1]);
            if error != 0
                || len != expected.len()
                || row[..len] != *expected
                || row[len..].iter().any(|&x| x != 0)
            {
                return Err(format!(
                    "{label}: mismatch for row {i} (GPU words={len}, CPU words={}, status={error})",
                    expected.len()
                ));
            }
        }
        Ok(())
    }
}

fn power_of_two_ab(
    gpu: &Session<'_>,
    kernels: &Kernels<'_>,
    forest: &GpuForest<'_>,
    fixture: &Fixture,
    expected: &[Vec<u32>],
    spf: u64,
    assembly: Assembly<'_, '_>,
) -> Result<[[f64; 6]; 2], String> {
    let source = forest.exponents.address();
    let variants = [Leaves::Prime(source), Leaves::OddPrime(source)];
    let labels = ["GPU full prime product", "GPU odd prime product with shift"];
    let compute = |leaves| {
        forest.compute_hooks(gpu, kernels)?;
        forest.compute_exponents(gpu, kernels, spf)?;
        forest.product_tree(gpu, kernels, leaves, assembly)
    };
    let mut actual = vec![0; (forest.capacity as usize + 2) * fixture.batch];
    let read = |actual: &mut [u32]| gpu.download_into(&forest.binary, actual);
    gpu.write(&forest.parents, &fixture.parents)?;
    for (leaves, label) in variants.into_iter().zip(labels) {
        compute(leaves)?;
        read(&mut actual)?;
        forest.check_binary(&actual, expected, label)?;
    }

    let mut samples = [[[0.; 6]; 2]; REPEATS];
    for (repeat, sample) in samples.iter_mut().enumerate() {
        // Alternate which variant goes first, with the same buffers and plan.
        for variant in [repeat % 2, 1 - repeat % 2] {
            let leaves = variants[variant];
            let label = labels[variant];
            let [device, returned, full, output, upload, download] = &mut sample[variant];
            let ((), elapsed, _) = gpu.timed(|| compute(leaves))?;
            *device = elapsed;
            read(&mut actual)?;
            forest.check_binary(&actual, expected, label)?;

            let now = Instant::now();
            compute(leaves)?;
            read(&mut actual)?;
            *returned = now.elapsed().as_secs_f64() * 1000.;
            forest.check_binary(&actual, expected, label)?;

            let now = Instant::now();
            gpu.write(&forest.parents, &fixture.parents)?;
            *upload = now.elapsed().as_secs_f64() * 1000.;
            compute(leaves)?;
            read(&mut actual)?;
            *full = now.elapsed().as_secs_f64() * 1000.;
            forest.check_binary(&actual, expected, label)?;

            let root = forest.product_root(gpu, kernels, leaves, assembly)?;
            *output = gpu
                .timed(|| forest.write_product(gpu, kernels, leaves, root))?
                .1;
            // The event has completed, so this copy does not wait for the product.
            let now = Instant::now();
            read(&mut actual)?;
            *download = now.elapsed().as_secs_f64() * 1000.;
            forest.check_binary(&actual, expected, label)?;
        }
    }
    Ok(std::array::from_fn(|variant| {
        std::array::from_fn(|column| median(samples.map(|row| row[variant][column])))
    }))
}

pub(super) fn run() -> Result<(), String> {
    use forest_cpu::{
        exponents_with_spf, from_exponents, ordinary_direct, ordinary_interleave, ordinary_tree,
        smallest_prime_factors, subtree_sizes,
    };
    let cases = [
        ("balanced", 127, 1),
        ("forest", 511, 1),
        ("balanced", 2047, 1),
        ("random", 8192, 1),
        ("random", 16384, 1),
        ("path", 2048, 1),
        ("star", 2048, 1),
        ("mixed", 127, 64),
        ("mixed", 512, 64),
        ("mixed", 1024, 128),
        ("mixed", 2048, 32),
        ("mixed", 4096, 64),
        ("mixed", 8192, 8),
    ];
    let gmp = Gmp::load()?;
    let arithmetic = gmp.word_arithmetic()?;
    let now = Instant::now();
    let spf = smallest_prime_factors(cases.iter().map(|&(_, n, _)| n).max().unwrap());
    let spf_ms = now.elapsed().as_secs_f64() * 1000.;
    println!(
        "Forest linear extensions via n! / product of subtree sizes. Input is a DFS-preorder parent array. CPU Rayon threads={}; timings ms.",
        rayon::current_num_threads()
    );
    println!(
        "GPU full = one parent upload, GPU subtree sizes, complete arithmetic, one output download. Buffers, context and SPF are prepared. Exponents include all n+1 indexed slots; binary includes padding and length/status."
    );
    with_gpu(SOURCE, |gpu| {
        let kernels = Kernels::load(gpu)?;
        let now = Instant::now();
        let device_spf = gpu.upload(&spf)?;
        println!(
            "forest SPF limit={} cpu_build_ms={spf_ms:.6} gpu_upload_ms={:.6}",
            spf.len() - 1,
            now.elapsed().as_secs_f64() * 1000.
        );
        for (profile, size, batch) in cases {
            println!("forest begin profile={profile} n={size} batch={batch}");
            let fixture = fixture(profile, size, batch);
            let prime_count = spf[..=size]
                .iter()
                .enumerate()
                .skip(2)
                .filter(|&(p, &small)| p as u32 == small)
                .count();
            let forest = GpuForest::new(gpu, &fixture, prime_count)?;
            let check_hooks: Vec<u32> = fixture
                .map(false, |row, _| subtree_sizes(row))?
                .into_iter()
                .flatten()
                .collect();
            let exact = fixture.map(false, |row, _| ordinary_tree(&arithmetic, row, false))?;
            let exact_exponents =
                fixture.map(false, |row, _| exponents_with_spf(row, &spf, false))?;
            let check_exponents: Vec<u32> = exact_exponents.into_iter().flatten().collect();
            let direct_ms = cpu_time("CPU direct GMP", &exact, || {
                fixture.map(false, |row, _| ordinary_direct(&arithmetic, row))
            })?;
            let tree_ms = cpu_time("CPU tree GMP serial", &exact, || {
                fixture.map(false, |row, par| ordinary_tree(&arithmetic, row, par))
            })?;
            let tree_par_ms = cpu_time("CPU tree GMP parallel", &exact, || {
                fixture.map(true, |row, par| ordinary_tree(&arithmetic, row, par))
            })?;
            let interleave_ms = cpu_time("CPU subtree interleaving", &exact, || {
                fixture.map(false, |row, par| ordinary_interleave(&arithmetic, row, par))
            })?;
            let interleave_parallel_ms =
                cpu_time("CPU parallel subtree interleaving", &exact, || {
                    fixture.map(true, |row, par| ordinary_interleave(&arithmetic, row, par))
                })?;
            let prime_cpu = |par| {
                Ok(fixture
                    .map(par, |row, workers| exponents_with_spf(row, &spf, workers))?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>())
            };
            let prime_binary_cpu = |par| {
                fixture.map(par, |row, workers| {
                    let exponents = exponents_with_spf(row, &spf, workers)?;
                    Ok(from_exponents(&arithmetic, &exponents, workers))
                })
            };
            let exponent_ms = cpu_time("CPU exponents serial", &check_exponents, || {
                prime_cpu(false)
            })?;
            let exponent_par_ms = cpu_time("CPU exponents parallel", &check_exponents, || {
                prime_cpu(true)
            })?;
            let prime_binary_ms = cpu_time("CPU exponent reconstruction serial", &exact, || {
                prime_binary_cpu(false)
            })?;
            let prime_binary_par_ms =
                cpu_time("CPU exponent reconstruction parallel", &exact, || {
                    prime_binary_cpu(true)
                })?;
            gpu.write(&forest.parents, &fixture.parents)?;
            forest.compute_hooks(gpu, &kernels)?;
            verify(
                &gpu.download(&forest.hooks)?,
                &check_hooks,
                "GPU hook lengths",
            )?;
            let hooks = || forest.compute_hooks(gpu, &kernels);
            let prime = || {
                hooks()?;
                forest.compute_exponents(gpu, &kernels, device_spf.address())
            };
            let ordinary = || {
                hooks()?;
                forest.compute_binary(gpu, &kernels.binary, forest.hooks.address())
            };
            let prime_binary = || {
                prime()?;
                forest.compute_binary(gpu, &kernels.reconstruct, forest.exponents.address())
            };
            let prime_tree = |assembly| {
                prime()?;
                forest.product_tree(
                    gpu,
                    &kernels,
                    Leaves::Prime(forest.exponents.address()),
                    assembly,
                )
            };
            let ordinary_tree_gpu = |assembly| {
                hooks()?;
                forest.ordinary_product(gpu, &kernels, assembly)
            };
            let binary_words = (forest.capacity as usize + 2) * batch;
            let exponent_words = (size + 1) * batch;
            let [exp_device, exp_return, exp_full] = gpu_time(
                gpu,
                &forest.parents,
                &fixture.parents,
                &forest.exponents,
                exponent_words,
                prime,
                |actual| verify(&actual, &check_exponents.as_slice(), "GPU exponents"),
            )?;
            let [ordinary_device, ordinary_return, ordinary_full] = gpu_time(
                gpu,
                &forest.parents,
                &fixture.parents,
                &forest.binary,
                binary_words,
                ordinary,
                |actual| forest.check_binary(actual, &exact, "GPU direct binary"),
            )?;
            let [prime_device, prime_return, prime_full] = gpu_time(
                gpu,
                &forest.parents,
                &fixture.parents,
                &forest.binary,
                binary_words,
                prime_binary,
                |actual| forest.check_binary(actual, &exact, "GPU exponent reconstruction"),
            )?;
            let [
                ordinary_tree_device,
                ordinary_tree_return,
                ordinary_tree_full,
            ] = gpu_time(
                gpu,
                &forest.parents,
                &fixture.parents,
                &forest.binary,
                binary_words,
                || ordinary_tree_gpu(Assembly::Schoolbook),
                |actual| forest.check_binary(actual, &exact, "GPU ordinary product tree"),
            )?;
            let [prime_tree_device, prime_tree_return, prime_tree_full] = gpu_time(
                gpu,
                &forest.parents,
                &fixture.parents,
                &forest.binary,
                binary_words,
                || prime_tree(Assembly::Schoolbook),
                |actual| forest.check_binary(actual, &exact, "GPU exponent product tree"),
            )?;
            let max_bits = exact
                .iter()
                .map(|row| {
                    (row.len() - 1) * 32 + (32 - row.last().unwrap().leading_zeros()) as usize
                })
                .max()
                .unwrap();
            println!(
                "forest profile={} n={size} batch={batch} max_bits={max_bits} exp_bytes={} binary_bytes={} cpu_gmp_direct={direct_ms:.6} cpu_gmp_tree={tree_ms:.6} cpu_gmp_tree_par={tree_par_ms:.6} cpu_exp={exponent_ms:.6} cpu_exp_par={exponent_par_ms:.6} cpu_prime_binary={prime_binary_ms:.6} cpu_prime_binary_par={prime_binary_par_ms:.6} gpu_exp_device={exp_device:.6} gpu_exp_return={exp_return:.6} gpu_exp_full={exp_full:.6} gpu_direct_device={ordinary_device:.6} gpu_direct_return={ordinary_return:.6} gpu_direct_full={ordinary_full:.6} gpu_prime_binary_device={prime_device:.6} gpu_prime_binary_return={prime_return:.6} gpu_prime_binary_full={prime_full:.6} gpu_direct_tree_device={ordinary_tree_device:.6} gpu_direct_tree_return={ordinary_tree_return:.6} gpu_direct_tree_full={ordinary_tree_full:.6} gpu_prime_tree_device={prime_tree_device:.6} gpu_prime_tree_return={prime_tree_return:.6} gpu_prime_tree_full={prime_tree_full:.6} parity=OK",
                fixture.profile,
                exponent_words * 4,
                binary_words * 4
            );
            let checked_time = |label, compute: &dyn Fn() -> Result<(), String>| {
                gpu_time(
                    gpu,
                    &forest.parents,
                    &fixture.parents,
                    &forest.binary,
                    binary_words,
                    compute,
                    |actual| forest.check_binary(actual, &exact, label),
                )
            };
            let checked_power_of_two = |method, assembly| {
                let [
                    [device, returned, full, output, upload, download],
                    [
                        odd_device,
                        odd_return,
                        odd_full,
                        odd_output,
                        odd_upload,
                        odd_download,
                    ],
                ] = power_of_two_ab(
                    gpu,
                    &kernels,
                    &forest,
                    &fixture,
                    &exact,
                    device_spf.address(),
                    assembly,
                )?;
                let cpu_gmp = direct_ms
                    .min(tree_ms)
                    .min(tree_par_ms)
                    .min(interleave_ms)
                    .min(interleave_parallel_ms);
                let removed: u32 = check_exponents
                    .chunks_exact(size + 1)
                    .map(|row| row[2].div_ceil(31))
                    .sum();
                println!(
                    "forest-power2 profile={profile} n={size} batch={batch} method={method} removed_leaves={removed} parent_bytes={} binary_bytes={} cpu_gmp={cpu_gmp:.6} base_device={device:.6} base_return={returned:.6} base_full={full:.6} base_output={output:.6} base_h2d={upload:.6} base_d2h={download:.6} odd_device={odd_device:.6} odd_return={odd_return:.6} odd_full={odd_full:.6} odd_output={odd_output:.6} odd_h2d={odd_upload:.6} odd_d2h={odd_download:.6} parity=OK",
                    size * batch * size_of::<u32>(),
                    binary_words * size_of::<u32>(),
                );
                Ok::<_, String>([device, returned, full])
            };
            let report = |method: &str,
                          direct: [f64; 3],
                          prime: [f64; 3],
                          pairs: [u32; 2],
                          setup: f64| {
                println!(
                    "forest-assembly profile={profile} n={size} batch={batch} method={method} cpu_interleave={interleave_ms:.6} cpu_interleave_par={interleave_parallel_ms:.6} ordinary_device={:.6} ordinary_return={:.6} ordinary_full={:.6} prime_device={:.6} prime_return={:.6} prime_full={:.6} ordinary_ntt_pairs={} prime_ntt_pairs={} plan_setup={setup:.6} parity=OK",
                    direct[0],
                    direct[1],
                    direct[2],
                    prime[0],
                    prime[1],
                    prime[2],
                    pairs[0],
                    pairs[1]
                );
            };
            let folded = Assembly::Folded;
            report(
                "folded",
                checked_time("GPU ordinary folded", &|| ordinary_tree_gpu(folded))?,
                checked_time("GPU prime folded", &|| prime_tree(folded))?,
                [0, 0],
                0.,
            );
            let parallel = Assembly::Parallel;
            report(
                "parallel",
                checked_time("GPU ordinary parallel", &|| ordinary_tree_gpu(parallel))?,
                if forest.leaf_scan.is_some() {
                    checked_power_of_two("parallel", parallel)?
                } else {
                    checked_time("GPU prime parallel", &|| prime_tree(parallel))?
                },
                [0, 0],
                0.,
            );
            if forest.leafcap >= NTT_MIN_SIDE {
                let start = Instant::now();
                let plan = NttPlan::new(
                    gpu,
                    NTT_MIN_SIDE,
                    forest.leafcap,
                    forest.leafcap,
                    forest.batch,
                )?;
                let setup = start.elapsed().as_secs_f64() * 1000.;
                let counts = gpu.allocate::<u32>(1)?;
                for min_side in [NTT_MIN_SIDE, 2048, 4096, 8192] {
                    if min_side > forest.leafcap {
                        continue;
                    }
                    let counted = Assembly::Ntt {
                        plan: &plan,
                        min_side,
                        count: Some(counts.address()),
                    };
                    // Count active pairs outside the timed pipeline.
                    gpu.write(&counts, &[0])?;
                    ordinary_tree_gpu(counted)?;
                    let ordinary_pairs = gpu.download(&counts)?[0];
                    gpu.write(&counts, &[0])?;
                    prime_tree(counted)?;
                    let prime_pairs = gpu.download(&counts)?[0];
                    let ntt = Assembly::Ntt {
                        plan: &plan,
                        min_side,
                        count: None,
                    };
                    report(
                        &format!("ntt-{min_side}"),
                        checked_time("GPU ordinary NTT", &|| ordinary_tree_gpu(ntt))?,
                        if min_side == 2048 && forest.leaf_scan.is_some() {
                            checked_power_of_two("ntt-2048", ntt)?
                        } else {
                            checked_time("GPU prime NTT", &|| prime_tree(ntt))?
                        },
                        [ordinary_pairs, prime_pairs],
                        setup,
                    );
                }
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an NVIDIA GPU, NVRTC and GMP"]
    fn forest_power_of_two_limb_boundaries() -> Result<(), String> {
        let size = 1024;
        let shifts = [0, 1, 31, 32, 33, 63];
        let odd_powers = [0, 20, 40];
        let fixture = fixture("path", size, shifts.len() * odd_powers.len());
        let gmp = Gmp::load()?;
        let arithmetic = gmp.word_arithmetic()?;
        let mut exponents = vec![0; (size + 1) * fixture.batch];
        let mut expected = Vec::with_capacity(fixture.batch);
        let factors = shifts.into_iter().flat_map(|shift| {
            odd_powers
                .into_iter()
                .map(move |odd_power| (shift, odd_power))
        });
        for (row, (shift, odd_power)) in exponents.chunks_exact_mut(size + 1).zip(factors) {
            row[2] = shift;
            row[3] = odd_power;
            expected.push(forest_cpu::from_exponents(&arithmetic, row, false));
        }

        with_gpu(SOURCE, |gpu| {
            let kernels = Kernels::load(gpu)?;
            let spf = forest_cpu::smallest_prime_factors(size);
            let prime_count = spf
                .iter()
                .enumerate()
                .skip(2)
                .filter(|&(p, &small)| p as u32 == small)
                .count();
            let forest = GpuForest::new(gpu, &fixture, prime_count)?;
            gpu.write(&forest.exponents, &exponents)?;
            let source = forest.exponents.address();
            for leaves in [Leaves::Prime(source), Leaves::OddPrime(source)] {
                forest.product_tree(gpu, &kernels, leaves, Assembly::Parallel)?;
                forest.check_binary(
                    &gpu.download(&forest.binary)?,
                    &expected,
                    "power-of-two limb boundaries",
                )?;
            }
            Ok(())
        })
    }
}
