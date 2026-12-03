use super::*;

const SAMPLES: usize = 21;

pub(crate) fn brightness_input(width: u32, transpose: bool) -> Vec<u8> {
    (0..width * width)
        .map(|index| {
            let (x, y) = (index % width, index / width);
            let (x, y) = if transpose { (y, x) } else { (x, y) };
            ((x * 3 + y / 3) & 255) as u8
        })
        .collect()
}

pub fn benchmark() -> Result<(), String> {
    let ptx = compile_source(include_bytes!("../../matrix.cu"), false)?;
    with_device_context(|cuda| measure(cuda, &ptx))
}

pub(super) fn with_device_context<T>(
    run: impl FnOnce(&Library) -> Result<T, String>,
) -> Result<T, String> {
    // All loaded symbols remain valid through context cleanup.
    unsafe {
        let cuda: Library =
            WindowsLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
                .map_err(|error| format!("Could not load nvcuda.dll: {error}"))?
                .into();
        let init = symbol::<unsafe extern "system" fn(c_uint) -> c_int>(&cuda, b"cuInit\0")?;
        let get_device = symbol::<unsafe extern "system" fn(*mut c_int, c_int) -> c_int>(
            &cuda,
            b"cuDeviceGet\0",
        )?;
        let create = symbol::<unsafe extern "system" fn(*mut Handle, c_uint, c_int) -> c_int>(
            &cuda,
            b"cuCtxCreate_v2\0",
        )?;
        let destroy =
            symbol::<unsafe extern "system" fn(Handle) -> c_int>(&cuda, b"cuCtxDestroy_v2\0")?;
        check(init(0), "cuInit")?;
        let mut device = 0;
        check(get_device(&mut device, 0), "cuDeviceGet")?;
        let mut context = ptr::null_mut();
        check(create(&mut context, 0, device), "cuCtxCreate_v2")?;
        let result = run(&cuda);
        let cleanup = check(destroy(context), "cuCtxDestroy_v2");
        result.and_then(|value| cleanup.map(|()| value))
    }
}

fn measure(cuda: &Library, ptx: &[u8]) -> Result<(), String> {
    type Load = unsafe extern "system" fn(*mut Handle, *const c_void) -> c_int;
    type Function = unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> c_int;
    type Alloc = unsafe extern "system" fn(*mut DevicePtr, usize) -> c_int;
    type Free = unsafe extern "system" fn(DevicePtr) -> c_int;
    type Upload = unsafe extern "system" fn(DevicePtr, *const c_void, usize) -> c_int;
    type Download = unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> c_int;
    type Sync = unsafe extern "system" fn() -> c_int;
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

    // Each launch copies the argument values before its argument array goes out of scope.
    unsafe {
        let load = symbol::<Load>(cuda, b"cuModuleLoadData\0")?;
        let function = symbol::<Function>(cuda, b"cuModuleGetFunction\0")?;
        let alloc = symbol::<Alloc>(cuda, b"cuMemAlloc_v2\0")?;
        let free = symbol::<Free>(cuda, b"cuMemFree_v2\0")?;
        let upload = symbol::<Upload>(cuda, b"cuMemcpyHtoD_v2\0")?;
        let download = symbol::<Download>(cuda, b"cuMemcpyDtoH_v2\0")?;
        let sync = symbol::<Sync>(cuda, b"cuCtxSynchronize\0")?;
        let launch = symbol::<Launch>(cuda, b"cuLaunchKernel\0")?;
        let mut module = ptr::null_mut();
        check(load(&mut module, ptx.as_ptr().cast()), "cuModuleLoadData")?;
        let kernel = |name: &std::ffi::CStr| {
            let mut kernel = ptr::null_mut();
            check(
                function(&mut kernel, module, name.as_ptr()),
                &name.to_string_lossy(),
            )?;
            Ok::<_, String>(kernel)
        };
        let add = kernel(c"add_layers")?;
        let preview = kernel(c"make_preview")?;
        let fused = kernel(c"add_and_preview")?;
        println!("width\tcpu_ms\tgpu_sum_ms\tgpu_two_pass_ms\tgpu_fused_ms\ttwo_pass_over_fused");
        for width in [1024u32, 4096, 8192] {
            let mut count = width * width;
            let size = count as usize;
            let (a, b) = (
                brightness_input(width, false),
                brightness_input(width, true),
            );
            let (mut a_gpu, mut b_gpu, mut sum_gpu, mut image_gpu) = (0, 0, 0, 0);
            for (buffer, bytes) in [
                (&mut a_gpu, size),
                (&mut b_gpu, size),
                (&mut sum_gpu, size * size_of::<u16>()),
                (&mut image_gpu, size),
            ] {
                check(alloc(buffer, bytes), "cuMemAlloc_v2 (matrix)")?;
            }
            check(
                upload(a_gpu, a.as_ptr().cast(), size),
                "cuMemcpyHtoD_v2 (A)",
            )?;
            check(
                upload(b_gpu, b.as_ptr().cast(), size),
                "cuMemcpyHtoD_v2 (B)",
            )?;
            check(sync(), "cuCtxSynchronize (upload)")?;

            let grid = count.div_ceil(256);
            let count_arg = (&mut count as *mut u32).cast();
            let mut ab_sum = [
                (&mut a_gpu as *mut DevicePtr).cast(),
                (&mut b_gpu as *mut DevicePtr).cast(),
                (&mut sum_gpu as *mut DevicePtr).cast(),
                count_arg,
            ];
            let mut sum_image = [
                (&mut sum_gpu as *mut DevicePtr).cast(),
                (&mut image_gpu as *mut DevicePtr).cast(),
                count_arg,
            ];
            let mut ab_image = [
                (&mut a_gpu as *mut DevicePtr).cast(),
                (&mut b_gpu as *mut DevicePtr).cast(),
                (&mut image_gpu as *mut DevicePtr).cast(),
                count_arg,
            ];
            let execute = |kernel, args: &mut [*mut c_void]| {
                check(
                    launch(
                        kernel,
                        grid,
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
                    "cuLaunchKernel (matrix)",
                )
            };

            execute(add, &mut ab_sum)?;
            execute(preview, &mut sum_image)?;
            let mut actual_sum = vec![0u16; size];
            let mut split = vec![0u8; size];
            let mut composed = vec![0u8; size];
            check(
                download(
                    actual_sum.as_mut_ptr().cast(),
                    sum_gpu,
                    size_of_val(actual_sum.as_slice()),
                ),
                "cuMemcpyDtoH_v2 (sum)",
            )?;
            check(
                download(split.as_mut_ptr().cast(), image_gpu, size),
                "cuMemcpyDtoH_v2 (two passes)",
            )?;
            execute(fused, &mut ab_image)?;
            check(
                download(composed.as_mut_ptr().cast(), image_gpu, size),
                "cuMemcpyDtoH_v2 (fused)",
            )?;
            if split != composed
                || a.iter().zip(&b).zip(&actual_sum).zip(&composed).any(
                    |(((&a, &b), &sum), &pixel)| {
                        sum != u16::from(a) + u16::from(b) || pixel != (sum >> 1) as u8
                    },
                )
            {
                return Err(format!("Matrix verification failed at width {width}"));
            }

            let mut timings = [[Duration::ZERO; 4]; SAMPLES];
            let mut cpu = vec![0u8; size];
            for [cpu_time, sum_time, split_time, fused_time] in &mut timings {
                let start = Instant::now();
                for ((out, &a), &b) in cpu
                    .iter_mut()
                    .zip(std::hint::black_box(&a))
                    .zip(std::hint::black_box(&b))
                {
                    *out = ((u16::from(a) + u16::from(b)) >> 1) as u8;
                }
                *cpu_time = start.elapsed();
                std::hint::black_box(&cpu);
                let start = Instant::now();
                execute(add, &mut ab_sum)?;
                check(sync(), "cuCtxSynchronize (sum)")?;
                *sum_time = start.elapsed();
                let start = Instant::now();
                execute(add, &mut ab_sum)?;
                execute(preview, &mut sum_image)?;
                check(sync(), "cuCtxSynchronize (two passes)")?;
                *split_time = start.elapsed();
                let start = Instant::now();
                execute(fused, &mut ab_image)?;
                check(sync(), "cuCtxSynchronize (fused)")?;
                *fused_time = start.elapsed();
            }
            let [cpu, add, split, fused] = [0, 1, 2, 3].map(|column| {
                let mut values = timings.map(|sample| sample[column]);
                values.sort_unstable();
                values[SAMPLES / 2].as_secs_f64() * 1000.
            });
            println!(
                "{width}\t{cpu:.4}\t{add:.4}\t{split:.4}\t{fused:.4}\t{:.2}x",
                split / fused
            );
            for buffer in [a_gpu, b_gpu, sum_gpu, image_gpu] {
                check(free(buffer), "cuMemFree_v2 (matrix)")?;
            }
        }
        Ok(())
    }
}
