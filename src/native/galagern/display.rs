use super::{abi::*, arg};
use crate::cuda::native::{Buffer, Kernel, Session};
use libloading::Library;
use std::{
    ffi::{CStr, c_char, c_void},
    path::Path,
    ptr::NonNull,
};

type Create = unsafe extern "C" fn(*const u16, u32) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type Copy = unsafe extern "C" fn(*mut c_void, u32, u64, *mut c_void) -> i32;
type Error = unsafe extern "C" fn() -> *const c_char;

const CELLS: u32 = (DESKTOP_WAVE_SIDE * DESKTOP_WAVE_SIDE) as u32;
const THREADS: u32 = 128;

pub(super) struct Export<'session, 'context> {
    gpu: &'session Session<'context>,
    pack: Kernel<'session>,
    rgba: Buffer<'context, u32>,
    status: Buffer<'context, u32>,
    producer: NonNull<c_void>,
    copy: Copy,
    destroy: Destroy,
    error: Error,
    _library: Library,
}

impl<'session, 'context: 'session> Export<'session, 'context> {
    pub fn open(
        gpu: &'session Session<'context>,
        library_path: &Path,
        prefix: &str,
    ) -> Result<Self, String> {
        if !library_path.is_absolute() {
            return Err("GALAGERN_GPU_DLL requires an absolute path".into());
        }
        let pack = gpu.kernel(c"galagern_display_pack")?;
        let rgba = gpu.allocate(CELLS as usize)?;
        let status = gpu.allocate(1)?;
        let library = unsafe { Library::new(library_path) }.map_err(|error| error.to_string())?;
        let (create, copy, destroy, error) = unsafe {
            (
                *library
                    .get::<Create>(b"GalagernCreate\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Copy>(b"GalagernCopy\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Destroy>(b"GalagernDestroy\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Error>(b"GalagernGpuError\0")
                    .map_err(|e| e.to_string())?,
            )
        };
        let name: Vec<_> = prefix.encode_utf16().chain([0]).collect();
        let producer = gpu.with_current(|| {
            NonNull::new(unsafe { create(name.as_ptr(), DESKTOP_WAVE_SIDE as u32) })
                .ok_or_else(|| message(error))
        })?;
        Ok(Self {
            gpu,
            pack,
            rgba,
            status,
            producer,
            copy,
            destroy,
            error,
            _library: library,
        })
    }

    pub fn publish(&self, mut state: u64, slot: u32) -> Result<u32, String> {
        let (mut rgba, mut status) = (self.rgba.address(), self.status.address());
        unsafe {
            self.gpu.launch(
                &self.pack,
                [CELLS.div_ceil(THREADS), 1, 1],
                [THREADS, 1, 1],
                &mut [arg(&mut state), arg(&mut rgba), arg(&mut status)],
            )?;
        }
        self.gpu.with_current(|| {
            if unsafe { (self.copy)(self.producer.as_ptr(), slot, rgba, self.gpu.stream()) } == 0 {
                return Err(message(self.error));
            }
            Ok(())
        })?;
        // The only download for display is the pack kernel's status word.
        // A viewer can open the completed slot as soon as the host acknowledges it.
        self.gpu.wait_stream()?;
        let mut status = [0];
        self.gpu.download_prefix_into(&self.status, &mut status)?;
        Ok(status[0])
    }
}

impl Drop for Export<'_, '_> {
    fn drop(&mut self) {
        let _ = self.gpu.wait_stream();
        let _ = self.gpu.with_current(|| {
            unsafe { (self.destroy)(self.producer.as_ptr()) };
            Ok(())
        });
    }
}

fn message(error: Error) -> String {
    unsafe { CStr::from_ptr(error()) }
        .to_string_lossy()
        .into_owned()
}
