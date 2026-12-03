use super::*;
use context::Destroy;
use std::marker::PhantomData;

mod context;
pub(crate) mod display;
pub(crate) mod graph;
pub mod staging;
pub use context::Context;
pub use staging::upload_experiment;
#[cfg(test)]
mod tests;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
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
type ClearU32 = unsafe extern "system" fn(DevicePtr, c_uint, usize, Handle) -> c_int;
type Download = unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> c_int;
type Sync = unsafe extern "system" fn() -> c_int;
type StreamCreate = unsafe extern "system" fn(*mut Handle, c_uint) -> c_int;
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

struct Dispatch {
    load: Load,
    unload: Destroy,
    stream_create: StreamCreate,
    stream_destroy: Destroy,
    stream_sync: Destroy,
    function: Function,
    alloc: Alloc,
    free: Free,
    upload: Upload,
    clear_u32: ClearU32,
    download: Download,
    context_sync: Sync,
    launch: Launch,
}

impl Dispatch {
    fn load(cuda: &Library) -> Result<Self, String> {
        // Signatures match the CUDA exports. The owning context keeps the DLL loaded.
        unsafe {
            Ok(Self {
                load: *symbol(cuda, b"cuModuleLoadData\0")?,
                unload: *symbol(cuda, b"cuModuleUnload\0")?,
                stream_create: *symbol(cuda, b"cuStreamCreate\0")?,
                stream_destroy: *symbol(cuda, b"cuStreamDestroy_v2\0")?,
                stream_sync: *symbol(cuda, b"cuStreamSynchronize\0")?,
                function: *symbol(cuda, b"cuModuleGetFunction\0")?,
                alloc: *symbol(cuda, b"cuMemAlloc_v2\0")?,
                free: *symbol(cuda, b"cuMemFree_v2\0")?,
                upload: *symbol(cuda, b"cuMemcpyHtoD_v2\0")?,
                clear_u32: *symbol(cuda, b"cuMemsetD32Async\0")?,
                download: *symbol(cuda, b"cuMemcpyDtoH_v2\0")?,
                context_sync: *symbol(cuda, b"cuCtxSynchronize\0")?,
                launch: *symbol(cuda, b"cuLaunchKernel\0")?,
            })
        }
    }
}

struct Resource<'a> {
    owner: &'a Context,
    handle: Handle,
    destroy: Destroy,
    operation: &'static str,
}

impl Drop for Resource<'_> {
    fn drop(&mut self) {
        let _ = self
            .owner
            .with_current(|| check(unsafe { (self.destroy)(self.handle) }, self.operation));
    }
}

pub struct Buffer<'a, T> {
    owner: &'a Context,
    address: DevicePtr,
    len: usize,
    free: Free,
    sync: Sync,
    _data: PhantomData<T>,
}

impl<T> Buffer<'_, T> {
    pub fn address(&self) -> u64 {
        self.address
    }
}

impl<T> Drop for Buffer<'_, T> {
    fn drop(&mut self) {
        let _ = self.owner.with_current(|| {
            // Other sessions in this context may have queued work using this allocation.
            check(
                unsafe { (self.sync)() },
                "cuCtxSynchronize before cuMemFree_v2",
            )?;
            check(
                unsafe { (self.free)(self.address) },
                "cuMemFree_v2 (native)",
            )
        });
    }
}

// Borrow the session so its module cannot be unloaded while a kernel is usable.
pub struct Kernel<'a> {
    handle: Handle,
    session: &'a Session<'a>,
}

/// A loaded module and a stream that may execute multiple jobs against resident buffers.
pub struct Session<'a> {
    context: &'a Context,
    api: Dispatch,
    stream: Resource<'a>,
    module: Resource<'a>,
}

pub fn with_gpu<T>(
    source: &str,
    operation: impl FnOnce(&Session<'_>) -> Result<T, String>,
) -> Result<T, String> {
    let context = Context::open(0)?;
    let session = context.session(source)?;
    // Some experiments use the driver directly as well as using the session.
    context.with_current(|| operation(&session))
}

impl Context {
    /// Compile once for repeated launches without recreating this context.
    pub fn session(&self, source: &str) -> Result<Session<'_>, String> {
        let ptx = compile_source(source.as_bytes(), false)?;
        Session::load(self, &ptx)
    }

    #[cfg(galagern_rust_ptx)]
    pub(crate) fn session_ptx(&self, ptx: &std::ffi::CStr) -> Result<Session<'_>, String> {
        Session::load(self, ptx.to_bytes_with_nul())
    }

    #[cfg(galagern_rust_cubin)]
    pub(crate) fn session_cubin(&self, image: &[u8]) -> Result<Session<'_>, String> {
        Session::load(self, image)
    }
}

impl<'a> Session<'a> {
    pub(crate) fn driver(&self) -> &Library {
        &self.context.library
    }

    /// For driver libraries such as cuFFT that enqueue work into this session.
    pub(crate) fn stream(&self) -> Handle {
        self.stream.handle
    }

    pub(crate) fn with_current<T>(
        &self,
        operation: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        self.context.with_current(operation)
    }

    fn load(context: &'a Context, image: &[u8]) -> Result<Self, String> {
        let api = Dispatch::load(&context.library)?;
        context.with_current(|| {
            let mut module = ptr::null_mut();
            check(
                unsafe { (api.load)(&mut module, image.as_ptr().cast()) },
                "cuModuleLoadData (native)",
            )?;
            let module = Resource {
                owner: context,
                handle: module,
                destroy: api.unload,
                operation: "cuModuleUnload",
            };
            let mut stream = ptr::null_mut();
            // A blocking stream is ordered with the legacy stream used by synchronous copies.
            check(
                unsafe { (api.stream_create)(&mut stream, 0) },
                "cuStreamCreate",
            )?;
            let stream = Resource {
                owner: context,
                handle: stream,
                destroy: api.stream_destroy,
                operation: "cuStreamDestroy_v2",
            };
            Ok(Self {
                context,
                api,
                stream,
                module,
            })
        })
    }

    pub fn kernel(&self, name: &std::ffi::CStr) -> Result<Kernel<'_>, String> {
        self.context.with_current(|| {
            let mut handle = ptr::null_mut();
            check(
                unsafe { (self.api.function)(&mut handle, self.module.handle, name.as_ptr()) },
                "cuModuleGetFunction",
            )?;
            Ok(Kernel {
                handle,
                session: self,
            })
        })
    }

    pub fn allocate<T: Word>(&self, len: usize) -> Result<Buffer<'a, T>, String> {
        self.try_allocate(len)?
            .ok_or_else(|| "cuMemAlloc_v2 (native) failed (2: out of device memory)".into())
    }

    /// CUDA reports exhaustion separately from invalid arguments or a broken context.
    pub(crate) fn try_allocate<T: Word>(
        &self,
        len: usize,
    ) -> Result<Option<Buffer<'a, T>>, String> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .filter(|&bytes| bytes != 0)
            .ok_or_else(|| "Invalid CUDA allocation size".to_owned())?;
        self.context.with_current(|| {
            let mut address = 0;
            let status = unsafe { (self.api.alloc)(&mut address, bytes) };
            if status == 2 {
                return Ok(None);
            } // CUDA_ERROR_OUT_OF_MEMORY
            check(status, "cuMemAlloc_v2 (native)")?;
            Ok(Some(Buffer {
                owner: self.context,
                address,
                len,
                free: self.api.free,
                sync: self.api.context_sync,
                _data: PhantomData,
            }))
        })
    }

    fn verify_owner<T>(&self, buffer: &Buffer<'_, T>) -> Result<(), String> {
        if !ptr::eq(self.context, buffer.owner) {
            return Err("CUDA buffer belongs to another context".into());
        }
        Ok(())
    }

    pub fn write<T: Word>(&self, buffer: &Buffer<'_, T>, data: &[T]) -> Result<(), String> {
        if buffer.len != data.len() {
            return Err("CUDA upload length differs from device buffer".into());
        }
        self.write_range(buffer, 0, data)
    }

    pub(crate) fn write_range<T: Word>(
        &self,
        buffer: &Buffer<'_, T>,
        offset: usize,
        data: &[T],
    ) -> Result<(), String> {
        self.verify_owner(buffer)?;
        if offset > buffer.len || data.len() > buffer.len - offset {
            return Err("CUDA upload exceeds device buffer".into());
        }
        if data.is_empty() {
            return Ok(());
        }
        self.context.with_current(|| {
            check(
                unsafe {
                    (self.api.upload)(
                        buffer.address + (offset * size_of::<T>()) as u64,
                        data.as_ptr().cast(),
                        size_of_val(data),
                    )
                },
                "cuMemcpyHtoD_v2 (native)",
            )?;
            // Finish a staged copy before the caller can release its host slice.
            check(
                unsafe { (self.api.context_sync)() },
                "cuCtxSynchronize after upload",
            )
        })
    }

    pub fn upload<T: Word>(&self, data: &[T]) -> Result<Buffer<'a, T>, String> {
        let buffer = self.allocate(data.len())?;
        self.write(&buffer, data)?;
        Ok(buffer)
    }

    pub(crate) fn zero_u32(&self, buffer: &Buffer<'_, u32>) -> Result<(), String> {
        self.verify_owner(buffer)?;
        self.context.with_current(|| {
            check(
                unsafe { (self.api.clear_u32)(buffer.address, 0, buffer.len, self.stream.handle) },
                "cuMemsetD32Async",
            )
        })
    }

    pub fn download<T: Word>(&self, buffer: &Buffer<'_, T>) -> Result<Vec<T>, String> {
        self.verify_owner(buffer)?;
        let mut data = vec![T::default(); buffer.len];
        self.download_prefix_into(buffer, &mut data)?;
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
        self.download_range_into(buffer, 0, data)
    }

    pub(crate) fn download_range_into<T: Word>(
        &self,
        buffer: &Buffer<'_, T>,
        offset: usize,
        data: &mut [T],
    ) -> Result<(), String> {
        self.verify_owner(buffer)?;
        if offset > buffer.len || data.len() > buffer.len - offset {
            return Err("CUDA download exceeds device buffer".into());
        }
        if data.is_empty() {
            return Ok(());
        }
        self.context.with_current(|| {
            check(
                unsafe {
                    (self.api.download)(
                        data.as_mut_ptr().cast(),
                        buffer.address + (offset * size_of::<T>()) as u64,
                        size_of_val(data),
                    )
                },
                "cuMemcpyDtoH_v2 (native)",
            )
        })
    }

    pub fn sync(&self) -> Result<(), String> {
        self.context
            .with_current(|| check(unsafe { (self.api.context_sync)() }, "cuCtxSynchronize"))
    }

    pub(crate) fn wait_stream(&self) -> Result<(), String> {
        self.context.with_current(|| {
            check(
                unsafe { (self.api.stream_sync)(self.stream.handle) },
                "cuStreamSynchronize",
            )
        })
    }

    /// Measures work submitted to this session's stream.
    pub fn timed<T>(
        &self,
        operation: impl FnOnce() -> Result<T, String>,
    ) -> Result<(T, f64, f64), String> {
        self.context.with_current(|| {
            let events = unsafe { Events::new_on_stream(self.driver(), self.stream.handle)? };
            let start = Instant::now();
            events.record(events.start)?;
            let result = operation()?;
            events.record(events.end)?;
            events.wait()?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.;
            let device_ms = events.elapsed()?.as_secs_f64() * 1000.;
            Ok((result, device_ms, wall_ms))
        })
    }

    /// Arguments must match the kernel signature. The device addresses in them must
    /// belong to this context, cover every access made by the kernel, and remain valid
    /// until the work completes. The caller must order conflicting accesses from
    /// different sessions, which execute in separate streams.
    pub unsafe fn launch(
        &self,
        kernel: &Kernel<'_>,
        grid: [u32; 3],
        block: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if !ptr::eq(kernel.session, self) {
            return Err("CUDA kernel belongs to another session".into());
        }
        self.context.with_current(|| {
            // The driver copies parameter values during this call.
            check(
                unsafe {
                    (self.api.launch)(
                        kernel.handle,
                        grid[0],
                        grid[1],
                        grid[2],
                        block[0],
                        block[1],
                        block[2],
                        0,
                        self.stream.handle,
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel (native)",
            )
        })
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // Wait before dropping the stream and unloading the module that owns its kernels.
        let _ = self.wait_stream();
    }
}
