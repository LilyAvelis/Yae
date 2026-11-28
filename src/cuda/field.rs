use super::*;

pub struct Run {
    pub final_frame: Vec<u32>,
    pub frames: Vec<Vec<u32>>,
    pub upload: Duration,
    pub update: Duration,
    pub download: Duration,
}

pub fn run(
    expression: &str,
    initial: &[u32],
    stride: u32,
    generations: usize,
    capture: bool,
) -> Result<Run, String> {
    let source = include_str!("../../field.cu").replace("YAE_EXPRESSION", expression);
    let ptx = compile_source(source.as_bytes(), false)?;
    let bytes = std::mem::size_of_val(initial);
    let width = stride;
    let height = initial.len() as u32 / stride;

    // Both buffers and the PTX live through every launch and synchronous download.
    unsafe {
        let cuda: Library =
            WindowsLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
                .map_err(|error| format!("Could not load nvcuda.dll: {error}"))?
                .into();
        type Init = unsafe extern "system" fn(c_uint) -> c_int;
        type Device = unsafe extern "system" fn(*mut c_int, c_int) -> c_int;
        type Create = unsafe extern "system" fn(*mut Handle, c_uint, c_int) -> c_int;
        type ContextOp = unsafe extern "system" fn(Handle) -> c_int;
        type Sync = unsafe extern "system" fn() -> c_int;
        type Load = unsafe extern "system" fn(*mut Handle, *const c_void) -> c_int;
        type Function = unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> c_int;
        type Alloc = unsafe extern "system" fn(*mut DevicePtr, usize) -> c_int;
        type Upload = unsafe extern "system" fn(DevicePtr, *const c_void, usize) -> c_int;
        type Download = unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> c_int;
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
        let init = symbol::<Init>(&cuda, b"cuInit\0")?;
        let device_get = symbol::<Device>(&cuda, b"cuDeviceGet\0")?;
        let create = symbol::<Create>(&cuda, b"cuCtxCreate_v2\0")?;
        let destroy = symbol::<ContextOp>(&cuda, b"cuCtxDestroy_v2\0")?;
        let sync = symbol::<Sync>(&cuda, b"cuCtxSynchronize\0")?;
        let load = symbol::<Load>(&cuda, b"cuModuleLoadData\0")?;
        let function = symbol::<Function>(&cuda, b"cuModuleGetFunction\0")?;
        let alloc = symbol::<Alloc>(&cuda, b"cuMemAlloc_v2\0")?;
        let upload = symbol::<Upload>(&cuda, b"cuMemcpyHtoD_v2\0")?;
        let download = symbol::<Download>(&cuda, b"cuMemcpyDtoH_v2\0")?;
        let launch = symbol::<Launch>(&cuda, b"cuLaunchKernel\0")?;
        check(init(0), "cuInit")?;
        let mut device = 0;
        check(device_get(&mut device, 0), "cuDeviceGet")?;
        let mut context = ptr::null_mut();
        check(create(&mut context, 0, device), "cuCtxCreate_v2")?;

        let result = (|| {
            let mut module = ptr::null_mut();
            check(load(&mut module, ptx.as_ptr().cast()), "cuModuleLoadData")?;
            let mut kernel = ptr::null_mut();
            check(
                function(&mut kernel, module, c"field_step".as_ptr()),
                "cuModuleGetFunction",
            )?;
            let (mut current, mut next) = (0, 0);
            check(alloc(&mut current, bytes), "cuMemAlloc_v2 (field)")?;
            check(alloc(&mut next, bytes), "cuMemAlloc_v2 (next frame)")?;
            let start = Instant::now();
            check(
                upload(current, initial.as_ptr().cast(), bytes),
                "cuMemcpyHtoD_v2 (field)",
            )?;
            check(sync(), "cuCtxSynchronize (upload)")?;
            let upload_time = start.elapsed();

            let mut frames = Vec::new();
            if capture {
                frames.push(initial.to_vec());
            }
            let start = Instant::now();
            for _ in 0..generations {
                let mut stride_arg = width;
                let mut height_arg = height;
                let mut args = [
                    (&mut current as *mut DevicePtr).cast(),
                    (&mut next as *mut DevicePtr).cast(),
                    (&mut stride_arg as *mut u32).cast(),
                    (&mut height_arg as *mut u32).cast(),
                ];
                check(
                    launch(
                        kernel,
                        width.div_ceil(32),
                        height.div_ceil(4),
                        1,
                        32,
                        4,
                        1,
                        0,
                        ptr::null_mut(),
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel (field_step)",
                )?;
                std::mem::swap(&mut current, &mut next);
                if capture {
                    let mut frame = vec![0; initial.len()];
                    check(
                        download(frame.as_mut_ptr().cast(), current, bytes),
                        "cuMemcpyDtoH_v2 (replay)",
                    )?;
                    frames.push(frame);
                }
            }
            check(sync(), "cuCtxSynchronize (generations)")?;
            let update = start.elapsed();
            let mut final_frame = vec![0; initial.len()];
            let start = Instant::now();
            check(
                download(final_frame.as_mut_ptr().cast(), current, bytes),
                "cuMemcpyDtoH_v2 (final)",
            )?;
            Ok(Run {
                final_frame,
                frames,
                upload: upload_time,
                update,
                download: start.elapsed(),
            })
        })();
        let cleanup = check(destroy(context), "cuCtxDestroy_v2");
        match (result, cleanup) {
            (Ok(run), Ok(())) => Ok(run),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        }
    }
}
