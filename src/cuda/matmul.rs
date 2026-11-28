use super::*;

const CUDA_F32: c_int = 0;
const CUDA_F16: c_int = 2;
const COMPUTE_F32: c_int = 68;
const COMPUTE_F32_PEDANTIC: c_int = 69;
const COMPUTE_TF32: c_int = 77;
const MAX_WORKSPACE_BYTES: c_int = 1;
const WORKSPACE: usize = 32 * 1024 * 1024;
const PERIOD: usize = 32;
const SAMPLES: usize = 15;

type Destroy = unsafe extern "system" fn(Handle) -> c_int;

struct Descriptor<'a>(Handle, Symbol<'a, Destroy>);

impl Drop for Descriptor<'_> {
    fn drop(&mut self) {
        // The library stays loaded for the lifetime of its symbol.
        unsafe { (self.1)(self.0) };
    }
}

impl<'a> Descriptor<'a> {
    fn new(
        lib: &'a Library,
        destructor: &[u8],
        create: impl FnOnce(&mut Handle) -> c_int,
        name: &str,
    ) -> Result<Self, String> {
        // The destructor must match the constructor passed by the caller.
        let destroy = unsafe { symbol::<Destroy>(lib, destructor) }?;
        let mut handle = ptr::null_mut();
        check(create(&mut handle), name)?;
        Ok(Self(handle, destroy))
    }
}

// cuBLASLt 13 ABI as declared in cublasLt.h.
#[repr(C)]
#[derive(Default)]
struct Heuristic {
    algo: [u64; 8],
    workspace_size: usize,
    state: c_int,
    waves_count: f32,
    reserved: [c_int; 4],
}

pub fn benchmark() -> Result<(), String> {
    let ptx = compile_source(include_bytes!("../../matrix.cu"), false)?;
    let bin = toolkit()?.join("bin");
    let path = [
        bin.join("x64/cublasLt64_13.dll"),
        bin.join("cublasLt64_13.dll"),
    ]
    .into_iter()
    .find(|path| path.is_file())
    .ok_or_else(|| "matmul-demo needs cuBLASLt from CUDA Toolkit 13.x".to_owned())?;
    let path = std::path::absolute(path).map_err(|error| error.to_string())?;
    // Load the Toolkit's cuBLASLt and resolve its CUDA dependencies from the same directory.
    let blas: Library = unsafe {
        WindowsLibrary::load_with_flags(
            &path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    }
    .map_err(|error| format!("{}: {error}", path.display()))?
    .into();
    matrix::with_device_context(|cuda| measure(cuda, &blas, &ptx))
}

fn measure(cuda: &Library, blas: &Library, ptx: &[u8]) -> Result<(), String> {
    type Matmul = unsafe extern "system" fn(
        Handle,
        Handle,
        *const f32,
        *const c_void,
        Handle,
        *const c_void,
        Handle,
        *const f32,
        *const c_void,
        Handle,
        *mut c_void,
        Handle,
        *const [u64; 8],
        *mut c_void,
        usize,
        Handle,
    ) -> c_int;
    type GetHeuristic = unsafe extern "system" fn(
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        c_int,
        *mut Heuristic,
        *mut c_int,
    ) -> c_int;
    type Launch = unsafe extern "system" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;
    // Signatures here bind the cuBLASLt 13 and CUDA driver exports on Windows x64.
    unsafe {
        let create =
            symbol::<unsafe extern "system" fn(*mut Handle) -> c_int>(blas, b"cublasLtCreate\0")?;
        let create_desc = symbol::<unsafe extern "system" fn(*mut Handle, c_int, c_int) -> c_int>(
            blas,
            b"cublasLtMatmulDescCreate\0",
        )?;
        let create_layout = symbol::<
            unsafe extern "system" fn(*mut Handle, c_int, u64, u64, i64) -> c_int,
        >(blas, b"cublasLtMatrixLayoutCreate\0")?;
        let create_pref = symbol::<unsafe extern "system" fn(*mut Handle) -> c_int>(
            blas,
            b"cublasLtMatmulPreferenceCreate\0",
        )?;
        let set_pref = symbol::<
            unsafe extern "system" fn(Handle, c_int, *const c_void, usize) -> c_int,
        >(blas, b"cublasLtMatmulPreferenceSetAttribute\0")?;
        let get_heuristic = symbol::<GetHeuristic>(blas, b"cublasLtMatmulAlgoGetHeuristic\0")?;
        let matmul = symbol::<Matmul>(blas, b"cublasLtMatmul\0")?;
        let alloc = symbol::<unsafe extern "system" fn(*mut DevicePtr, usize) -> c_int>(
            cuda,
            b"cuMemAlloc_v2\0",
        )?;
        let free =
            symbol::<unsafe extern "system" fn(DevicePtr) -> c_int>(cuda, b"cuMemFree_v2\0")?;
        let upload = symbol::<unsafe extern "system" fn(DevicePtr, *const c_void, usize) -> c_int>(
            cuda,
            b"cuMemcpyHtoD_v2\0",
        )?;
        let download = symbol::<unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> c_int>(
            cuda,
            b"cuMemcpyDtoH_v2\0",
        )?;
        let sync = symbol::<unsafe extern "system" fn() -> c_int>(cuda, b"cuCtxSynchronize\0")?;
        let load = symbol::<unsafe extern "system" fn(*mut Handle, *const c_void) -> c_int>(
            cuda,
            b"cuModuleLoadData\0",
        )?;
        let function = symbol::<
            unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> c_int,
        >(cuda, b"cuModuleGetFunction\0")?;
        let launch = symbol::<Launch>(cuda, b"cuLaunchKernel\0")?;

        let handle = Descriptor::new(
            blas,
            b"cublasLtDestroy\0",
            |out| create(out),
            "cublasLtCreate",
        )?;
        let pref = Descriptor::new(
            blas,
            b"cublasLtMatmulPreferenceDestroy\0",
            |out| create_pref(out),
            "cublasLtMatmulPreferenceCreate",
        )?;
        check(
            set_pref(
                pref.0,
                MAX_WORKSPACE_BYTES,
                ptr::from_ref(&WORKSPACE).cast(),
                size_of::<usize>(),
            ),
            "cublasLtMatmulPreferenceSetAttribute",
        )?;
        let mut workspace = 0;
        check(
            alloc(&mut workspace, WORKSPACE),
            "cuMemAlloc_v2 (workspace)",
        )?;
        let mut module = ptr::null_mut();
        check(load(&mut module, ptx.as_ptr().cast()), "cuModuleLoadData")?;
        let mut add = ptr::null_mut();
        check(
            function(&mut add, module, c"add_residual".as_ptr()),
            "cuModuleGetFunction (residual)",
        )?;

        println!(
            "width\tfp32_pedantic_ms\ttf32_ms\tfp16_ms\tfp16_split_residual_ms\tfp16_fused_residual_ms"
        );
        for n in [1024usize, 4096, 8192] {
            let mut count = (n * n) as u32;
            let a: Vec<i8> = (0..n * n).map(|i| left(i % n, i / n)).collect();
            let b: Vec<i8> = (0..n * n).map(|i| right(i % n, i / n)).collect();
            let bias: Vec<f32> = (0..n * n).map(|i| ((i % 23) as i32 - 11) as f32).collect();
            let reference = product_reference(n);
            let mut actual = vec![0.0f32; n * n];
            let bytes = size_of_val(actual.as_slice());
            let mut residual = 0;
            let mut output = 0;
            check(alloc(&mut residual, bytes), "cuMemAlloc_v2 (residual)")?;
            check(alloc(&mut output, bytes), "cuMemAlloc_v2 (product)")?;
            check(
                upload(residual, bias.as_ptr().cast(), bytes),
                "cuMemcpyHtoD_v2 (residual)",
            )?;
            let shape = |kind| {
                Descriptor::new(
                    blas,
                    b"cublasLtMatrixLayoutDestroy\0",
                    |out| create_layout(out, kind, n as u64, n as u64, n as i64),
                    "cublasLtMatrixLayoutCreate",
                )
            };
            let output_layout = shape(CUDA_F32)?;
            let mut timings = Vec::new();
            let grid = count.div_ceil(256);
            let mut add_args = [
                ptr::from_mut(&mut output).cast(),
                ptr::from_mut(&mut residual).cast(),
                ptr::from_mut(&mut count).cast(),
            ];
            for (kind, compute, mode) in [
                (CUDA_F32, COMPUTE_F32_PEDANTIC, "FP32 pedantic"),
                (CUDA_F32, COMPUTE_TF32, "TF32"),
                (CUDA_F16, COMPUTE_F32, "FP16 input, FP32 accumulator"),
            ] {
                let input_layout = shape(kind)?;
                let desc = Descriptor::new(
                    blas,
                    b"cublasLtMatmulDescDestroy\0",
                    |out| create_desc(out, compute, CUDA_F32),
                    "cublasLtMatmulDescCreate",
                )?;
                let mut heuristic = Heuristic::default();
                let mut found = 0;
                check(
                    get_heuristic(
                        handle.0,
                        desc.0,
                        input_layout.0,
                        input_layout.0,
                        output_layout.0,
                        output_layout.0,
                        pref.0,
                        1,
                        &mut heuristic,
                        &mut found,
                    ),
                    &format!("cublasLtMatmulAlgoGetHeuristic ({mode}, {n})"),
                )?;
                if found != 1 || heuristic.state != 0 {
                    return Err(format!("No suitable cuBLASLt algorithm for {mode}, {n}"));
                }
                let mut a_gpu = 0;
                let mut b_gpu = 0;
                for (device, values) in [(&mut a_gpu, &a), (&mut b_gpu, &b)] {
                    if kind == CUDA_F16 {
                        let input: Vec<_> = values.iter().map(|&n| half_small_integer(n)).collect();
                        let bytes = size_of_val(input.as_slice());
                        check(alloc(device, bytes), "cuMemAlloc_v2 (FP16 input)")?;
                        check(
                            upload(*device, input.as_ptr().cast(), bytes),
                            "cuMemcpyHtoD_v2 (FP16 input)",
                        )?;
                        check(sync(), "cuCtxSynchronize (input)")?;
                    } else {
                        let input: Vec<_> = values.iter().map(|&n| f32::from(n)).collect();
                        check(alloc(device, bytes), "cuMemAlloc_v2 (FP32 input)")?;
                        check(
                            upload(*device, input.as_ptr().cast(), bytes),
                            "cuMemcpyHtoD_v2 (FP32 input)",
                        )?;
                        check(sync(), "cuCtxSynchronize (input)")?;
                    }
                }

                let device_pointer = |address: DevicePtr| address as usize as *mut c_void;
                let multiply = |beta| {
                    check(
                        matmul(
                            handle.0,
                            desc.0,
                            &1.0,
                            device_pointer(a_gpu),
                            input_layout.0,
                            device_pointer(b_gpu),
                            input_layout.0,
                            &beta,
                            device_pointer(residual),
                            output_layout.0,
                            device_pointer(output),
                            output_layout.0,
                            &heuristic.algo,
                            device_pointer(workspace),
                            heuristic.workspace_size,
                            ptr::null_mut(),
                        ),
                        &format!("cublasLtMatmul ({mode}, {n})"),
                    )
                };
                let mut verify = |add_residual: bool| {
                    check(
                        download(actual.as_mut_ptr().cast(), output, bytes),
                        "cuMemcpyDtoH_v2 (product)",
                    )?;
                    for (i, &value) in actual.iter().enumerate() {
                        let expected = reference[(i / n % PERIOD) * PERIOD + i % n % PERIOD]
                            + if add_residual { bias[i] } else { 0.0 };
                        if value != expected {
                            return Err(format!("{mode}, {n}, element {i}: {value} != {expected}"));
                        }
                    }
                    Ok(())
                };
                let sync = || check(sync(), "cuCtxSynchronize (matmul)");
                multiply(0.0)?;
                sync()?;
                verify(false)?;
                timings.push(median_ms(|| multiply(0.0), sync)?);
                if kind == CUDA_F16 {
                    let mut separate = || {
                        multiply(0.0)?;
                        check(
                            launch(
                                add,
                                grid,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                ptr::null_mut(),
                                add_args.as_mut_ptr(),
                                ptr::null_mut(),
                            ),
                            "cuLaunchKernel (residual)",
                        )
                    };
                    separate()?;
                    sync()?;
                    verify(true)?;
                    multiply(1.0)?;
                    sync()?;
                    verify(true)?;
                    timings.push(median_ms(separate, sync)?);
                    timings.push(median_ms(|| multiply(1.0), sync)?);
                }
                for device in [a_gpu, b_gpu] {
                    check(free(device), "cuMemFree_v2 (matmul input)")?;
                }
            }
            print!("{n}");
            for time in timings {
                print!("\t{time:.4}");
            }
            println!();
            for device in [output, residual] {
                check(free(device), "cuMemFree_v2 (matmul result)")?;
            }
        }
        Ok(())
    }
}

fn median_ms(
    mut run: impl FnMut() -> Result<(), String>,
    sync: impl Fn() -> Result<(), String>,
) -> Result<f64, String> {
    let mut durations = [Duration::ZERO; SAMPLES];
    for duration in &mut durations {
        let start = Instant::now();
        run()?;
        sync()?;
        *duration = start.elapsed();
    }
    durations.sort_unstable();
    Ok(durations[SAMPLES / 2].as_secs_f64() * 1000.0)
}

fn left(row: usize, col: usize) -> i8 {
    ((row + 3 * col + (row % 8) * (col % 16)) % PERIOD) as i8 - 16
}

fn right(row: usize, col: usize) -> i8 {
    ((row * 5 + 7 * col + (col % 16) * (row % 8)) % PERIOD) as i8 - 16
}

fn product_reference(n: usize) -> Vec<f32> {
    // Both input patterns repeat every PERIOD elements along the contracted axis.
    let mut result = vec![0.0; PERIOD * PERIOD];
    for col in 0..PERIOD {
        for row in 0..PERIOD {
            let cycle: i32 = (0..PERIOD)
                .map(|k| i32::from(left(row, k)) * i32::from(right(k, col)))
                .sum();
            result[col * PERIOD + row] = (cycle * (n / PERIOD) as i32) as f32;
        }
    }
    result
}

fn half_small_integer(value: i8) -> u16 {
    if value == 0 {
        return 0;
    }
    // The small integers used by this experiment are exactly representable in binary16.
    let bits = f32::from(value).to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = ((bits >> 23) & 0xff) - 112;
    (sign | (exponent << 10) | ((bits >> 13) & 0x03ff)) as u16
}
