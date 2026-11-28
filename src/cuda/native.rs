use super::*;
use std::marker::PhantomData;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

// Every bit pattern in these scalar types is valid.
pub trait Word: sealed::Sealed + Copy + Default {}
impl<T: sealed::Sealed + Copy + Default> Word for T {}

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

pub struct Buffer<'a, T> {
    address: DevicePtr,
    len: usize,
    free: &'a Symbol<'a, Free>,
    _data: PhantomData<T>,
}

impl<T> Buffer<'_, T> {
    pub fn address(&self) -> u64 {
        self.address
    }
}

impl<T> Drop for Buffer<'_, T> {
    fn drop(&mut self) {
        // Buffer borrows the active session. CUDA releases it after pending accesses.
        unsafe { (self.free)(self.address) };
    }
}

pub struct Kernel<'a> {
    handle: Handle,
    _session: PhantomData<&'a Session<'a>>,
}

pub struct Session<'a> {
    cuda: &'a Library,
    module: Handle,
    function: Symbol<'a, Function>,
    alloc: Symbol<'a, Alloc>,
    free: Symbol<'a, Free>,
    upload: Symbol<'a, Upload>,
    download: Symbol<'a, Download>,
    sync: Symbol<'a, Sync>,
    launch: Symbol<'a, Launch>,
}

pub fn with_gpu<T>(
    source: &str,
    operation: impl FnOnce(&Session<'_>) -> Result<T, String>,
) -> Result<T, String> {
    let ptx = compile_source(source.as_bytes(), false)?;
    matrix::with_device_context(|cuda| {
        let session = Session::load(cuda, &ptx)?;
        operation(&session)
    })
}

impl Session<'_> {
    pub(crate) fn driver(&self) -> &Library {
        self.cuda
    }

    fn load<'a>(cuda: &'a Library, ptx: &[u8]) -> Result<Session<'a>, String> {
        // Signatures match the CUDA driver exports. The enclosing context owns the module.
        unsafe {
            let load = symbol::<Load>(cuda, b"cuModuleLoadData\0")?;
            let mut module = ptr::null_mut();
            check(
                load(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData (native)",
            )?;
            Ok(Session {
                cuda,
                module,
                function: symbol(cuda, b"cuModuleGetFunction\0")?,
                alloc: symbol(cuda, b"cuMemAlloc_v2\0")?,
                free: symbol(cuda, b"cuMemFree_v2\0")?,
                upload: symbol(cuda, b"cuMemcpyHtoD_v2\0")?,
                download: symbol(cuda, b"cuMemcpyDtoH_v2\0")?,
                sync: symbol(cuda, b"cuCtxSynchronize\0")?,
                launch: symbol(cuda, b"cuLaunchKernel\0")?,
            })
        }
    }

    pub fn kernel(&self, name: &std::ffi::CStr) -> Result<Kernel<'_>, String> {
        let mut handle = ptr::null_mut();
        check(
            unsafe { (self.function)(&mut handle, self.module, name.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(Kernel {
            handle,
            _session: PhantomData,
        })
    }

    pub fn allocate<T: Word>(&self, len: usize) -> Result<Buffer<'_, T>, String> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .filter(|&bytes| bytes != 0)
            .ok_or_else(|| "Invalid CUDA allocation size".to_owned())?;
        let mut address = 0;
        check(
            unsafe { (self.alloc)(&mut address, bytes) },
            "cuMemAlloc_v2 (native)",
        )?;
        Ok(Buffer {
            address,
            len,
            free: &self.free,
            _data: PhantomData,
        })
    }

    pub fn write<T: Word>(&self, buffer: &Buffer<'_, T>, data: &[T]) -> Result<(), String> {
        if buffer.len != data.len() {
            return Err("CUDA upload length differs from device buffer".into());
        }
        check(
            unsafe { (self.upload)(buffer.address, data.as_ptr().cast(), size_of_val(data)) },
            "cuMemcpyHtoD_v2 (native)",
        )?;
        // Finish a staged copy before the caller may release its host slice.
        self.sync()
    }

    pub fn upload<T: Word>(&self, data: &[T]) -> Result<Buffer<'_, T>, String> {
        let buffer = self.allocate(data.len())?;
        self.write(&buffer, data)?;
        Ok(buffer)
    }

    pub fn download<T: Word>(&self, buffer: &Buffer<'_, T>) -> Result<Vec<T>, String> {
        let mut data = vec![T::default(); buffer.len];
        self.download_into(buffer, &mut data)?;
        Ok(data)
    }

    pub fn download_into<T: Word>(
        &self,
        buffer: &Buffer<'_, T>,
        data: &mut [T],
    ) -> Result<(), String> {
        if buffer.len != data.len() {
            return Err("CUDA download length differs from device buffer".into());
        }
        self.download_prefix_into(buffer, data)
    }

    pub(crate) fn download_prefix_into<T: Word>(
        &self,
        buffer: &Buffer<'_, T>,
        data: &mut [T],
    ) -> Result<(), String> {
        if data.len() > buffer.len {
            return Err("CUDA download exceeds device buffer".into());
        }
        if data.is_empty() {
            return Ok(());
        }
        check(
            unsafe { (self.download)(data.as_mut_ptr().cast(), buffer.address, size_of_val(data)) },
            "cuMemcpyDtoH_v2 (native)",
        )
    }

    pub fn sync(&self) -> Result<(), String> {
        check(unsafe { (self.sync)() }, "cuCtxSynchronize (native)")
    }

    pub fn timed<T>(
        &self,
        operation: impl FnOnce() -> Result<T, String>,
    ) -> Result<(T, f64, f64), String> {
        let events = unsafe { Events::new(self.cuda)? };
        let start = Instant::now();
        events.record(events.start)?;
        let result = operation()?;
        events.record(events.end)?;
        events.wait()?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        let device_ms = events.elapsed()?.as_secs_f64() * 1000.;
        Ok((result, device_ms, wall_ms))
    }

    /// Arguments must match the kernel signature. All device buffers accessed by the
    /// kernel must belong to this context and be valid for the launch geometry.
    pub unsafe fn launch(
        &self,
        kernel: &Kernel<'_>,
        grid: [u32; 3],
        block: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        // The driver copies parameter values during this call.
        check(
            unsafe {
                (self.launch)(
                    kernel.handle,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel (native)",
        )
    }
}
