use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library as WindowsLibrary,
};
use libloading::{Library, Symbol};
pub mod field;
pub mod heat;
pub mod matmul;
pub mod matrix;
pub mod native;
pub mod neural;
use std::{
    ffi::{CString, c_char, c_int, c_uint, c_void},
    path::{Path, PathBuf},
    ptr,
    time::{Duration, Instant},
};
type Handle = *mut c_void;
type DevicePtr = u64;

unsafe fn symbol<'a, T>(lib: &'a Library, name: &[u8]) -> Result<Symbol<'a, T>, String> {
    // The caller supplies the signature for this exact DLL export.
    unsafe { lib.get(name) }
        .map_err(|e| format!("{}: {e}", String::from_utf8_lossy(&name[..name.len() - 1])))
}
fn check(code: c_int, name: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{name} failed ({code})"))
    }
}
fn find_nvrtc(dir: &Path, found: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                find_nvrtc(&path, found);
            } else if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                let name = name.to_ascii_lowercase();
                if name.starts_with("nvrtc64_") && name.ends_with(".dll") {
                    found.push(path);
                }
            }
        }
    }
}
fn toolkit() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("CUDA_PATH") {
        return Ok(path.into());
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for path in std::env::split_paths(&paths) {
            if path.join("nvcc.exe").is_file()
                && let Some(parent) = path.parent()
            {
                return Ok(parent.to_path_buf());
            }
        }
    }
    Err("CUDA Toolkit not found. Set CUDA_PATH.".into())
}
fn compile_source(source: &[u8], trace_sms: bool) -> Result<Vec<u8>, String> {
    let bin = toolkit()?.join("bin");
    let mut candidates = Vec::new();
    find_nvrtc(&bin, &mut candidates);
    candidates.sort();
    let path = candidates
        .pop()
        .ok_or_else(|| format!("NVRTC not found under {}", bin.display()))?;
    let path = std::path::absolute(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    // The signatures below match NVRTC's exported functions.
    unsafe {
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
        let rtc: Library = WindowsLibrary::load_with_flags(&path, flags)
            .map_err(|e| format!("Could not load {}: {e}", path.display()))?
            .into();
        type Version = unsafe extern "system" fn(*mut c_int, *mut c_int) -> c_int;
        let version = symbol::<Version>(&rtc, b"nvrtcVersion\0")?;
        let (mut major, mut minor) = (0, 0);
        check(version(&mut major, &mut minor), "nvrtcVersion")?;
        // NVRTC opens the builtins by name during compilation. Load the copy
        // from the same Toolkit so its directory need not be in PATH.
        let builtins = path.with_file_name(format!("nvrtc-builtins64_{major}{minor}.dll"));
        let _builtins = WindowsLibrary::load_with_flags(&builtins, flags)
            .map_err(|e| format!("Could not load {}: {e}", builtins.display()))?;
        type Create = unsafe extern "system" fn(
            *mut Handle,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int;
        type Compile = unsafe extern "system" fn(Handle, c_int, *const *const c_char) -> c_int;
        type Size = unsafe extern "system" fn(Handle, *mut usize) -> c_int;
        type Get = unsafe extern "system" fn(Handle, *mut c_char) -> c_int;
        type Destroy = unsafe extern "system" fn(*mut Handle) -> c_int;
        let create = symbol::<Create>(&rtc, b"nvrtcCreateProgram\0")?;
        let compile = symbol::<Compile>(&rtc, b"nvrtcCompileProgram\0")?;
        let log_size = symbol::<Size>(&rtc, b"nvrtcGetProgramLogSize\0")?;
        let log_get = symbol::<Get>(&rtc, b"nvrtcGetProgramLog\0")?;
        let ptx_size = symbol::<Size>(&rtc, b"nvrtcGetPTXSize\0")?;
        let ptx_get = symbol::<Get>(&rtc, b"nvrtcGetPTX\0")?;
        let destroy = symbol::<Destroy>(&rtc, b"nvrtcDestroyProgram\0")?;
        let source = CString::new(source).map_err(|e| e.to_string())?;
        let mut program = ptr::null_mut();
        check(
            create(
                &mut program,
                source.as_ptr(),
                c"execute.cu".as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            ),
            "nvrtcCreateProgram",
        )?;
        let result = (|| {
            let options = [
                c"--gpu-architecture=compute_120".as_ptr(),
                c"-DYAE_TRACE_SMS".as_ptr(),
            ];
            let code = compile(program, 1 + c_int::from(trace_sms), options.as_ptr());
            if code != 0 {
                let mut size = 0;
                if log_size(program, &mut size) == 0 && size > 0 {
                    let mut log = vec![0u8; size];
                    if log_get(program, log.as_mut_ptr().cast()) == 0 {
                        while log.last() == Some(&0) {
                            log.pop();
                        }
                        return Err(format!(
                            "nvrtcCompileProgram failed ({code}): {}",
                            String::from_utf8_lossy(&log)
                        ));
                    }
                }
                return Err(format!("nvrtcCompileProgram failed ({code})"));
            }
            let mut size = 0;
            check(ptx_size(program, &mut size), "nvrtcGetPTXSize")?;
            let mut ptx = vec![0u8; size];
            check(ptx_get(program, ptx.as_mut_ptr().cast()), "nvrtcGetPTX")?;
            Ok(ptx)
        })();
        let cleanup = check(destroy(&mut program), "nvrtcDestroyProgram");
        match (result, cleanup) {
            (Ok(ptx), Ok(())) => Ok(ptx),
            (Err(e), _) | (Ok(_), Err(e)) => Err(e),
        }
    }
}

pub fn execute(file_bytes: &[u8], values: &[u32]) -> Result<Vec<[u32; 3]>, String> {
    execute_inner(file_bytes, values, &mut [], None)
}

#[derive(Clone, Copy, Default)]
pub struct GpuSample {
    pub upload: Duration,
    pub kernel: Duration,
    pub download: Duration,
    pub batch: Duration,
}

pub fn measure(
    file_bytes: &[u8],
    values: &[u32],
    samples: &mut [GpuSample],
) -> Result<Vec<[u32; 3]>, String> {
    execute_inner(file_bytes, values, samples, None)
}

#[derive(Default)]
pub struct SmTrace {
    pub total_sms: c_int,
    pub block_sms: Vec<u32>,
}

pub fn trace_sms(
    file_bytes: &[u8],
    values: &[u32],
    trace: &mut SmTrace,
) -> Result<Vec<[u32; 3]>, String> {
    execute_inner(file_bytes, values, &mut [], Some(trace))
}

fn execute_inner(
    file_bytes: &[u8],
    values: &[u32],
    samples: &mut [GpuSample],
    mut trace: Option<&mut SmTrace>,
) -> Result<Vec<[u32; 3]>, String> {
    let ptx = compile_source(include_bytes!("../execute.cu"), trace.is_some())?;
    // The CUDA signatures below match the driver exports. Buffers and launch
    // arguments stay alive through the synchronous copy back to the host.
    unsafe {
        let cuda: Library =
            WindowsLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
                .map_err(|e| format!("Could not load nvcuda.dll: {e}"))?
                .into();
        type Init = unsafe extern "system" fn(c_uint) -> c_int;
        type Device = unsafe extern "system" fn(*mut c_int, c_int) -> c_int;
        type CtxCreate = unsafe extern "system" fn(*mut Handle, c_uint, c_int) -> c_int;
        type CtxDestroy = unsafe extern "system" fn(Handle) -> c_int;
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
        let create = symbol::<CtxCreate>(&cuda, b"cuCtxCreate_v2\0")?;
        let destroy = symbol::<CtxDestroy>(&cuda, b"cuCtxDestroy_v2\0")?;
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
            let blocks = values.len().div_ceil(128);
            let mut trace_size = 0;
            if let Some(trace) = trace.as_deref_mut() {
                trace.block_sms.clear();
                trace.block_sms.resize(blocks, u32::MAX);
                trace_size = std::mem::size_of_val(trace.block_sms.as_slice());
            }
            let mut module = ptr::null_mut();
            check(load(&mut module, ptx.as_ptr().cast()), "cuModuleLoadData")?;
            let mut kernel = ptr::null_mut();
            check(
                function(&mut kernel, module, c"execute".as_ptr()),
                "cuModuleGetFunction",
            )?;
            let (mut file, mut input, mut output) = (0, 0, 0);
            let input_size = std::mem::size_of_val(values);
            let output_size = values.len() * std::mem::size_of::<[u32; 3]>();
            check(alloc(&mut file, file_bytes.len()), "cuMemAlloc_v2 (file)")?;
            check(alloc(&mut input, input_size), "cuMemAlloc_v2 (inputs)")?;
            check(
                alloc(&mut output, output_size + trace_size),
                "cuMemAlloc_v2 (output)",
            )?;
            let trace_buffer = output + output_size as u64;
            if let Some(trace) = trace.as_deref() {
                check(
                    upload(trace_buffer, trace.block_sms.as_ptr().cast(), trace_size),
                    "cuMemcpyHtoD_v2 (SM trace)",
                )?;
            }
            check(
                upload(file, file_bytes.as_ptr().cast(), file_bytes.len()),
                "cuMemcpyHtoD_v2 (file)",
            )?;
            let mut cells = ((file_bytes.len() - 12) / 8) as u32;
            let mut count = values.len() as u32;
            let mut args = [
                (&mut file as *mut DevicePtr).cast(),
                (&mut cells as *mut u32).cast(),
                (&mut input as *mut DevicePtr).cast(),
                (&mut output as *mut DevicePtr).cast(),
                (&mut count as *mut u32).cast(),
            ];
            let mut launch_kernel = || {
                check(
                    launch(
                        kernel,
                        blocks as u32,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel",
                )
            };
            let mut results = vec![[0u32; 3]; values.len()];
            let mut run_batch = |events: Option<(&Events<'_>, &mut GpuSample)>| {
                let start = Instant::now();
                check(
                    upload(input, values.as_ptr().cast(), input_size),
                    "cuMemcpyHtoD_v2 (inputs)",
                )?;
                let uploaded = Instant::now();
                if let Some((events, _)) = &events {
                    events.record(events.start)?;
                }
                launch_kernel()?;
                if let Some((events, _)) = &events {
                    events.record(events.end)?;
                    events.wait()?;
                }
                let download_start = Instant::now();
                check(
                    download(results.as_mut_ptr().cast(), output, output_size),
                    "cuMemcpyDtoH_v2",
                )?;
                let finished = Instant::now();
                if let Some((events, sample)) = events {
                    *sample = GpuSample {
                        upload: uploaded - start,
                        kernel: events.elapsed()?,
                        download: finished - download_start,
                        ..*sample
                    };
                }
                Ok::<_, String>(())
            };
            run_batch(None)?;
            if !samples.is_empty() {
                let events = Events::new(&cuda)?;
                for sample in samples {
                    let start = Instant::now();
                    run_batch(None)?;
                    let batch = start.elapsed();
                    run_batch(Some((&events, sample)))?;
                    sample.batch = batch;
                }
            }
            if let Some(trace) = trace {
                const MULTIPROCESSOR_COUNT: c_int = 16; // CUdevice_attribute in cuda.h.
                type GetAttribute = unsafe extern "system" fn(*mut c_int, c_int, c_int) -> c_int;
                let attribute = symbol::<GetAttribute>(&cuda, b"cuDeviceGetAttribute\0")?;
                check(
                    attribute(&mut trace.total_sms, MULTIPROCESSOR_COUNT, device),
                    "cuDeviceGetAttribute (SM count)",
                )?;
                check(
                    download(
                        trace.block_sms.as_mut_ptr().cast(),
                        trace_buffer,
                        trace_size,
                    ),
                    "cuMemcpyDtoH_v2 (SM trace)",
                )?;
            }
            Ok(results)
        })();
        let cleanup = check(destroy(context), "cuCtxDestroy_v2");
        match (result, cleanup) {
            (Ok(v), Ok(())) => Ok(v),
            (Err(e), _) | (Ok(_), Err(e)) => Err(e),
        }
    }
}

struct Events<'a> {
    start: Handle,
    end: Handle,
    stream: Handle,
    record: unsafe extern "system" fn(Handle, Handle) -> c_int,
    synchronize: unsafe extern "system" fn(Handle) -> c_int,
    elapsed: unsafe extern "system" fn(*mut f32, Handle, Handle) -> c_int,
    destroy: unsafe extern "system" fn(Handle) -> c_int,
    _library: std::marker::PhantomData<&'a Library>,
}

impl<'a> Events<'a> {
    /// The owning CUDA context must be current during creation, use, and drop.
    unsafe fn new(cuda: &'a Library) -> Result<Self, String> {
        unsafe { Self::new_on_stream(cuda, ptr::null_mut()) }
    }

    /// The owning CUDA context must be current during creation, use, and drop.
    /// The stream must belong to that context and stay valid through recording.
    unsafe fn new_on_stream(cuda: &'a Library, stream: Handle) -> Result<Self, String> {
        unsafe {
            let create = symbol::<unsafe extern "system" fn(*mut Handle, c_uint) -> c_int>(
                cuda,
                b"cuEventCreate\0",
            )?;
            Self {
                start: ptr::null_mut(),
                end: ptr::null_mut(),
                stream,
                record: *symbol(cuda, b"cuEventRecord\0")?,
                synchronize: *symbol(cuda, b"cuEventSynchronize\0")?,
                elapsed: *symbol(cuda, b"cuEventElapsedTime\0")?,
                destroy: *symbol(cuda, b"cuEventDestroy_v2\0")?,
                _library: std::marker::PhantomData,
            }
            .create_pair(|event| create(event, 0))
        }
    }

    fn create_pair(mut self, mut create: impl FnMut(&mut Handle) -> c_int) -> Result<Self, String> {
        let mut create_event = |name| {
            let mut event = ptr::null_mut();
            check(create(&mut event), name)?;
            Ok::<_, String>(event)
        };
        self.start = create_event("cuEventCreate (start)")?;
        self.end = create_event("cuEventCreate (end)")?;
        Ok(self)
    }

    fn record(&self, event: Handle) -> Result<(), String> {
        check(
            unsafe { (self.record)(event, self.stream) },
            "cuEventRecord",
        )
    }

    fn elapsed(&self) -> Result<Duration, String> {
        let mut milliseconds = 0.;
        check(
            unsafe { (self.elapsed)(&mut milliseconds, self.start, self.end) },
            "cuEventElapsedTime",
        )?;
        Ok(Duration::from_secs_f64(f64::from(milliseconds) / 1000.))
    }

    fn wait(&self) -> Result<(), String> {
        // Wait for the ending event before timing the download separately.
        check(
            unsafe { (self.synchronize)(self.end) },
            "cuEventSynchronize",
        )
    }
}

impl Drop for Events<'_> {
    fn drop(&mut self) {
        for event in [self.end, self.start] {
            if !event.is_null() {
                // CUDA defers releasing a recorded event until pending work completes.
                unsafe { (self.destroy)(event) };
            }
        }
    }
}

#[cfg(test)]
mod event_tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static DESTROYED: RefCell<Vec<Handle>> = const { RefCell::new(Vec::new()) };
        static RECORDED: RefCell<Vec<(Handle, Handle)>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "system" fn destroy(event: Handle) -> c_int {
        DESTROYED.with_borrow_mut(|events| events.push(event));
        0
    }

    unsafe extern "system" fn record(event: Handle, stream: Handle) -> c_int {
        RECORDED.with_borrow_mut(|events| events.push((event, stream)));
        0
    }

    unsafe extern "system" fn synchronize(_event: Handle) -> c_int {
        0
    }

    unsafe extern "system" fn elapsed(result: *mut f32, _start: Handle, _end: Handle) -> c_int {
        unsafe { result.write(4.0) };
        0
    }

    fn events(stream: Handle) -> Events<'static> {
        Events {
            start: ptr::null_mut(),
            end: ptr::null_mut(),
            stream,
            record,
            synchronize,
            elapsed,
            destroy,
            _library: std::marker::PhantomData,
        }
    }

    #[test]
    fn second_create_failure_destroys_only_the_created_event() {
        let start = ptr::without_provenance_mut(1);
        let end = ptr::without_provenance_mut(2);
        let mut results = [(start, 0), (end, 2)].into_iter();
        let result = events(ptr::null_mut()).create_pair(|out| {
            let (handle, code) = results.next().unwrap();
            *out = handle;
            code
        });

        assert!(matches!(result, Err(error) if error == "cuEventCreate (end) failed (2)"));
        assert_eq!(DESTROYED.take(), [start]);
    }

    #[test]
    fn both_events_are_recorded_on_the_selected_stream_and_destroyed_once() {
        let start = ptr::without_provenance_mut(1);
        let end = ptr::without_provenance_mut(2);
        let stream = ptr::without_provenance_mut(3);
        let mut handles = [start, end].into_iter();
        let events = events(stream)
            .create_pair(|out| {
                *out = handles.next().unwrap();
                0
            })
            .unwrap();

        events.record(events.start).unwrap();
        events.record(events.end).unwrap();
        events.wait().unwrap();
        assert_eq!(events.elapsed().unwrap(), Duration::from_millis(4));
        assert_eq!(RECORDED.take(), [(start, stream), (end, stream)]);
        assert!(DESTROYED.with_borrow(Vec::is_empty));
        drop(events);
        assert_eq!(DESTROYED.take(), [end, start]);
    }
}
