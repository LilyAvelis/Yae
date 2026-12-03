use crate::cuda::native::Session;
use libloading::Library;
use std::{
    env,
    ffi::{CStr, c_char, c_int, c_long},
    marker::PhantomData,
    path::PathBuf,
    time::Instant,
};

type Add = unsafe extern "C" fn(*mut u64, *const u64, *const u64, c_long) -> u64;
type Mul = unsafe extern "C" fn(*mut u64, *const u64, *const u64, c_long);
type Square = unsafe extern "C" fn(*mut u64, *const u64, c_long);
type MulWord = unsafe extern "C" fn(*mut u64, *const u64, c_long, u64) -> u64;
type DivWord = unsafe extern "C" fn(*mut u64, *const u64, c_long, u64);
type MulUnequal = unsafe extern "C" fn(*mut u64, *const u64, c_long, *const u64, c_long) -> u64;
type DivQuotient =
    unsafe extern "C" fn(*mut u64, *mut u64, c_long, *const u64, c_long, *const u64, c_long);
type ZInit = unsafe extern "C" fn(*mut Mpz);
type ZClear = unsafe extern "C" fn(*mut Mpz);
type ZFactorial = unsafe extern "C" fn(*mut Mpz, std::ffi::c_ulong);
type ZBinomial = unsafe extern "C" fn(*mut Mpz, std::ffi::c_ulong, std::ffi::c_ulong);

#[repr(C)]
struct Mpz {
    alloc: c_int,
    size: c_int,
    words: *mut u64,
}

pub(super) struct WordArithmetic<'a> {
    mul: MulWord,
    div: DivWord,
    mul_unequal: MulUnequal,
    quotient: DivQuotient,
    z_init: ZInit,
    z_clear: ZClear,
    z_factorial: ZFactorial,
    z_binomial: ZBinomial,
    _library: PhantomData<&'a Library>,
}

impl WordArithmetic<'_> {
    pub(super) fn multiply(&self, words: &mut Vec<u64>, value: u64) {
        let len = c_long::try_from(words.len()).expect("GMP limb count fits mp_size_t");
        let ptr = words.as_mut_ptr();
        // GMP allows the source and destination to be the same for single-word operations.
        let carry = unsafe { (self.mul)(ptr, ptr, len, value) };
        if carry != 0 {
            words.push(carry);
        }
    }

    pub(super) fn divide_exact(&self, words: &mut Vec<u64>, value: u64) {
        let len = c_long::try_from(words.len()).expect("GMP limb count fits mp_size_t");
        let ptr = words.as_mut_ptr();
        // The chain fixture guarantees divisibility at every division.
        unsafe { (self.div)(ptr, ptr, len, value) };
        if words.len() > 1 && words.last() == Some(&0) {
            words.pop();
        }
    }

    pub(super) fn product(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
        let mut words = vec![0; a.len() + b.len()];
        let an = c_long::try_from(a.len()).expect("GMP limb count fits mp_size_t");
        let bn = c_long::try_from(b.len()).expect("GMP limb count fits mp_size_t");
        // The operands are normalized and the destination is separate with room for a+b limbs.
        let top = unsafe { (self.mul_unequal)(words.as_mut_ptr(), a.as_ptr(), an, b.as_ptr(), bn) };
        if top == 0 {
            words.pop();
        }
        words
    }

    pub(super) fn exact_word_quotient(&self, a: &[u64], b: &[u64]) -> u64 {
        let result = self.exact_quotient(a, b);
        assert_eq!(result.len(), 1);
        result[0]
    }

    pub(super) fn exact_quotient(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        assert!(a.len() >= b.len() && b.last().is_some_and(|&word| word != 0));
        let mut quotient = vec![0; a.len() - b.len() + 1];
        let mut remainder = vec![0; b.len()];
        let an = c_long::try_from(a.len()).expect("GMP limb count fits mp_size_t");
        let bn = c_long::try_from(b.len()).expect("GMP limb count fits mp_size_t");
        // Distinct buffers have the quotient and remainder lengths required by GMP.
        unsafe {
            (self.quotient)(
                quotient.as_mut_ptr(),
                remainder.as_mut_ptr(),
                0,
                a.as_ptr(),
                an,
                b.as_ptr(),
                bn,
            )
        };
        assert!(remainder.iter().all(|&word| word == 0));
        if quotient.len() > 1 && quotient.last() == Some(&0) {
            quotient.pop();
        }
        quotient
    }

    pub(super) fn factorial(&self, n: std::ffi::c_ulong) -> Vec<u64> {
        self.positive_integer(|value| unsafe { (self.z_factorial)(value, n) })
    }

    pub(super) fn binomial(&self, n: std::ffi::c_ulong, k: std::ffi::c_ulong) -> Vec<u64> {
        assert!(k <= n);
        self.positive_integer(|value| unsafe { (self.z_binomial)(value, n, k) })
    }

    fn positive_integer(&self, compute: impl FnOnce(*mut Mpz)) -> Vec<u64> {
        let mut value = std::mem::MaybeUninit::<Mpz>::uninit();
        // GMP initializes its public __mpz_struct, owns its limbs and clears them after our copy.
        unsafe {
            (self.z_init)(value.as_mut_ptr());
            let mut value = value.assume_init();
            compute(&mut value);
            let words = std::slice::from_raw_parts(value.words, value.size as usize).to_vec();
            (self.z_clear)(&mut value);
            words
        }
    }
}

pub(super) struct Gmp {
    add: Add,
    mul: Mul,
    square: Square,
    library: Library,
}

impl Gmp {
    pub(super) fn load() -> Result<Self, String> {
        let path = if let Some(path) = env::var_os("YAE_GMP_DLL") {
            PathBuf::from(path)
        } else {
            let entries = env::var_os("PATH").unwrap_or_default();
            env::split_paths(&entries)
                .filter(|path| path.is_absolute())
                .map(|path| path.join("libgmp-10.dll"))
                .find(|path| path.is_file())
                .ok_or("GMP library libgmp-10.dll was absent from PATH. Set YAE_GMP_DLL to a 64-bit GMP DLL.")?
        };
        if !path.is_absolute() {
            return Err("YAE_GMP_DLL must identify the library by an absolute path".into());
        }
        // The installed Windows GMP uses the x64 C ABI. Keep its DLL alive for
        // the lifetime of the copied function pointers.
        unsafe {
            let library =
                Library::new(&path).map_err(|error| format!("{}: {error}", path.display()))?;
            let limb_bits = **library
                .get::<*const c_int>(b"__gmp_bits_per_limb\0")
                .map_err(gmp_error)?;
            if limb_bits != 64 {
                return Err(format!(
                    "Number Atlas requires 64-bit GMP limbs, found {limb_bits}"
                ));
            }
            let version = **library
                .get::<*const *const c_char>(b"__gmp_version\0")
                .map_err(gmp_error)?;
            println!(
                "GMP {} | mpn_add_n / mpn_mul_n | limbs={limb_bits} | DLL={}",
                CStr::from_ptr(version).to_string_lossy(),
                path.display()
            );
            let add = *library.get::<Add>(b"__gmpn_add_n\0").map_err(gmp_error)?;
            let mul = *library.get::<Mul>(b"__gmpn_mul_n\0").map_err(gmp_error)?;
            let square = *library.get::<Square>(b"__gmpn_sqr\0").map_err(gmp_error)?;
            Ok(Self {
                add,
                mul,
                square,
                library,
            })
        }
    }

    pub(super) fn word_arithmetic(&self) -> Result<WordArithmetic<'_>, String> {
        // The returned call signatures match the same native GMP ABI as add and mul.
        unsafe {
            Ok(WordArithmetic {
                mul: *self.library.get(b"__gmpn_mul_1\0").map_err(gmp_error)?,
                div: *self
                    .library
                    .get(b"__gmpn_divexact_1\0")
                    .map_err(gmp_error)?,
                mul_unequal: *self.library.get(b"__gmpn_mul\0").map_err(gmp_error)?,
                quotient: *self.library.get(b"__gmpn_tdiv_qr\0").map_err(gmp_error)?,
                z_init: *self.library.get(b"__gmpz_init\0").map_err(gmp_error)?,
                z_clear: *self.library.get(b"__gmpz_clear\0").map_err(gmp_error)?,
                z_factorial: *self.library.get(b"__gmpz_fac_ui\0").map_err(gmp_error)?,
                z_binomial: *self.library.get(b"__gmpz_bin_uiui\0").map_err(gmp_error)?,
                _library: PhantomData,
            })
        }
    }

    pub(super) fn add(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        assert!(!a.is_empty() && a.len() == b.len() && out.len() == a.len() + 1);
        let n = c_long::try_from(a.len()).expect("GMP limb count fits mp_size_t");
        // The three separate slices do not overlap, and all n output limbs
        // plus the extra carry are writable.
        out[a.len()] = unsafe { (self.add)(out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n) };
    }

    pub(super) fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        assert!(!a.is_empty() && a.len() == b.len() && out.len() == a.len() * 2);
        let n = c_long::try_from(a.len()).expect("GMP limb count fits mp_size_t");
        // No overlap and enough output limbs for the full exact product.
        unsafe { (self.mul)(out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n) };
    }

    pub(super) fn square(&self, a: &[u64], out: &mut [u64]) {
        assert!(!a.is_empty() && out.len() == a.len() * 2);
        let n = c_long::try_from(a.len()).expect("GMP limb count fits mp_size_t");
        // No overlap and enough output limbs for the full exact square.
        unsafe { (self.square)(out.as_mut_ptr(), a.as_ptr(), n) };
    }
}

fn gmp_error(error: libloading::Error) -> String {
    format!("GMP symbol: {error}")
}

pub(super) fn operands(limbs: usize) -> (Vec<u64>, Vec<u64>) {
    let build = |salt: u64| {
        let mut words: Vec<u64> = (0..limbs)
            .map(|i| {
                let x = (i as u64 ^ salt).wrapping_mul(0x9e3779b97f4a7c15);
                let y = (x ^ (x >> 29)).wrapping_mul(0xbf58476d1ce4e5b9);
                y ^ (y >> 31)
            })
            .collect();
        if let Some(msw) = words.last_mut() {
            *msw |= 1 << 63;
        }
        words
    };
    (build(0xa3cf_19e2_b961_54d7), build(0xbc73_f864_123a_ee91))
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn trials(time_ms: f64) -> usize {
    if time_ms >= 300.0 {
        3
    } else if time_ms >= 20.0 {
        5
    } else {
        9
    }
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_unstable_by(f64::total_cmp);
    times[times.len() / 2]
}

pub(super) fn cpu_bench(mut operation: impl FnMut()) -> f64 {
    let now = Instant::now();
    operation();
    let n = trials(ms(now));
    median(
        (0..n)
            .map(|_| {
                let now = Instant::now();
                operation();
                ms(now)
            })
            .collect(),
    )
}

pub(super) fn gpu_bench(
    g: &Session<'_>,
    bits: usize,
    cpu_ms: f64,
    expected: &[u64],
    mut launch: impl FnMut() -> Result<(), String>,
    mut upload: impl FnMut() -> Result<(), String>,
    mut download: impl FnMut(&mut [u64]) -> Result<(), String>,
) -> Result<(), String> {
    let mut actual = vec![0; expected.len()];
    let check = |actual: &[u64]| {
        if actual == expected {
            Ok(())
        } else {
            let at = actual.iter().zip(expected).position(|(a, b)| a != b);
            Err(format!(
                "Product/sum differs from GMP for {bits} bits, first different limb {at:?}"
            ))
        }
    };
    upload()?;
    launch()?;
    download(&mut actual)?;
    check(&actual)?;
    let mut resident_device = Vec::new();
    let mut resident_wall = Vec::new();
    let mut returned = Vec::new();
    let mut exchange = Vec::new();
    for _ in 0..trials(cpu_ms) {
        let ((), device, wall) = g.timed(&mut launch)?;
        resident_device.push(device);
        resident_wall.push(wall);
        let start = Instant::now();
        launch()?;
        download(&mut actual)?;
        returned.push(ms(start));
        check(&actual)?;
        let start = Instant::now();
        upload()?;
        launch()?;
        download(&mut actual)?;
        exchange.push(ms(start));
        check(&actual)?;
    }
    println!(
        "number bits={bits} output_bytes={} gmp={cpu_ms:.6} device={:.6} resident_wall={:.6} return={:.6} exchange={:.6} ms parity=OK",
        expected.len() * 8,
        median(resident_device),
        median(resident_wall),
        median(returned),
        median(exchange),
    );
    Ok(())
}
