use super::*;

pub fn compare_cublas(
    sizes: &[usize],
    weights: &[Vec<f32>],
    inputs: &[&[f32]],
    mut consume: impl FnMut(usize, Vec<f32>, f64) -> Result<(), String>,
) -> Result<(), String> {
    let ptx = compile_source(include_bytes!("../../../neuron-atlas.cu"), false)?;
    let bin = toolkit()?.join("bin");
    let path = [bin.join("x64/cublas64_13.dll"), bin.join("cublas64_13.dll")]
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| "The dense baseline needs cuBLAS from CUDA Toolkit 13.x".to_owned())?;
    let path = std::path::absolute(path).map_err(|error| error.to_string())?;
    // Load the installed cuBLAS and its dependencies from the same Toolkit.
    let blas: Library = unsafe {
        WindowsLibrary::load_with_flags(
            &path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    }
    .map_err(|error| format!("{}: {error}", path.display()))?
    .into();
    matrix::with_device_context(|cuda| {
        type Gemv = unsafe extern "system" fn(
            Handle,
            c_int,
            c_int,
            c_int,
            *const f32,
            *const f32,
            c_int,
            *const f32,
            c_int,
            *const f32,
            *mut f32,
            c_int,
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
        // Allocations and the two activation buffers live until the context is destroyed.
        unsafe {
            let create = symbol::<unsafe extern "system" fn(*mut Handle) -> c_int>(
                &blas,
                b"cublasCreate_v2\0",
            )?;
            let destroy =
                symbol::<unsafe extern "system" fn(Handle) -> c_int>(&blas, b"cublasDestroy_v2\0")?;
            let gemv = symbol::<Gemv>(&blas, b"cublasSgemv_v2\0")?;
            let load = symbol::<unsafe extern "system" fn(*mut Handle, *const c_void) -> c_int>(
                cuda,
                b"cuModuleLoadData\0",
            )?;
            let function = symbol::<
                unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> c_int,
            >(cuda, b"cuModuleGetFunction\0")?;
            let alloc = symbol::<unsafe extern "system" fn(*mut DevicePtr, usize) -> c_int>(
                cuda,
                b"cuMemAlloc_v2\0",
            )?;
            let upload = symbol::<
                unsafe extern "system" fn(DevicePtr, *const c_void, usize) -> c_int,
            >(cuda, b"cuMemcpyHtoD_v2\0")?;
            let download = symbol::<
                unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> c_int,
            >(cuda, b"cuMemcpyDtoH_v2\0")?;
            let sync = symbol::<unsafe extern "system" fn() -> c_int>(cuda, b"cuCtxSynchronize\0")?;
            let launch = symbol::<Launch>(cuda, b"cuLaunchKernel\0")?;
            let mut module = ptr::null_mut();
            let mut kernel = ptr::null_mut();
            check(load(&mut module, ptx.as_ptr().cast()), "cuModuleLoadData")?;
            check(
                function(&mut kernel, module, c"relu_vector".as_ptr()),
                "cuModuleGetFunction (relu_vector)",
            )?;
            let mut a = 0;
            let mut b = 0;
            let activation_bytes = sizes.iter().max().unwrap() * size_of::<f32>();
            check(
                alloc(&mut a, activation_bytes),
                "cuMemAlloc_v2 (activation)",
            )?;
            check(
                alloc(&mut b, activation_bytes),
                "cuMemAlloc_v2 (activation)",
            )?;
            let mut original = 0;
            check(
                alloc(&mut original, size_of_val(inputs[0])),
                "cuMemAlloc_v2 (input)",
            )?;
            let mut matrices = Vec::new();
            for layer in weights {
                let mut device = 0;
                let bytes = size_of_val(layer.as_slice());
                check(alloc(&mut device, bytes), "cuMemAlloc_v2 (weights)")?;
                check(
                    upload(device, layer.as_ptr().cast(), bytes),
                    "cuMemcpyHtoD_v2 (weights)",
                )?;
                matrices.push(device);
            }
            let mut handle = ptr::null_mut();
            check(create(&mut handle), "cublasCreate_v2")?;
            let pointer = |address: DevicePtr| address as usize as *mut f32;
            let forward = || {
                let mut input = original;
                let mut output = a;
                for (&matrix, pair) in matrices.iter().zip(sizes.windows(2)) {
                    let (src, dst) = (pair[0] as c_int, pair[1] as c_int);
                    // Source-major weights are a column-major [destinations × sources] matrix.
                    check(
                        gemv(
                            handle,
                            0,
                            dst,
                            src,
                            &1.0,
                            pointer(matrix),
                            dst,
                            pointer(input),
                            1,
                            &0.0,
                            pointer(output),
                            1,
                        ),
                        "cublasSgemv_v2",
                    )?;
                    let mut count = dst as u32;
                    let mut args = [
                        ptr::from_mut(&mut output).cast(),
                        ptr::from_mut(&mut count).cast(),
                    ];
                    check(
                        launch(
                            kernel,
                            count.div_ceil(256),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            args.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel (relu_vector)",
                    )?;
                    input = output;
                    output = if output == a { b } else { a };
                }
                check(sync(), "cuCtxSynchronize (dense forward)")?;
                Ok::<_, String>(input)
            };
            let result = (|| {
                for (index, &input) in inputs.iter().enumerate() {
                    check(
                        upload(original, input.as_ptr().cast(), size_of_val(input)),
                        "cuMemcpyHtoD_v2 (input)",
                    )?;
                    let device_result = forward()?;
                    let mut times = [Duration::ZERO; 31];
                    for time in &mut times {
                        let start = Instant::now();
                        forward()?;
                        *time = start.elapsed();
                    }
                    times.sort_unstable();
                    let mut result = vec![0.; *sizes.last().unwrap()];
                    check(
                        download(
                            result.as_mut_ptr().cast(),
                            device_result,
                            size_of_val(result.as_slice()),
                        ),
                        "cuMemcpyDtoH_v2 (dense result)",
                    )?;
                    consume(index, result, times[times.len() / 2].as_secs_f64() * 1000.)?;
                }
                Ok(())
            })();
            result.and(check(destroy(handle), "cublasDestroy_v2"))
        }
    })
}
