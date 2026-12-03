//! Import a D3D12 buffer and keep the presented frame on the CUDA device.

use super::*;
use std::os::windows::io::{AsRawHandle, OwnedHandle};

const D3D12_RESOURCE: c_int = 5;
const DEDICATED: c_uint = 1;
const DEVICE: c_int = 2;
pub(crate) const MAX_DISPLAY_EDGE: u32 = 4096;
const ROW_ALIGNMENT: usize = 256;

pub(crate) fn row_pitch(width: usize) -> usize {
    (width * size_of::<u32>()).next_multiple_of(ROW_ALIGNMENT)
}

#[repr(C)]
struct ImportDescription {
    kind: c_int,
    handle: Handle,
    name: *const u16,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}

#[repr(C)]
struct BufferDescription {
    offset: u64,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}

#[repr(C)]
#[derive(Default)]
struct Copy2d {
    src_x: usize,
    src_y: usize,
    src_kind: c_int,
    src_host: *const c_void,
    src_device: DevicePtr,
    src_array: Handle,
    src_pitch: usize,
    dst_x: usize,
    dst_y: usize,
    dst_kind: c_int,
    dst_host: *mut c_void,
    dst_device: DevicePtr,
    dst_array: Handle,
    dst_pitch: usize,
    row_bytes: usize,
    height: usize,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<ImportDescription>() == 104);
    assert!(size_of::<BufferDescription>() == 88);
    assert!(size_of::<Copy2d>() == 128);
};

type Import = unsafe extern "system" fn(*mut Handle, *const ImportDescription) -> c_int;
type Map = unsafe extern "system" fn(*mut DevicePtr, Handle, *const BufferDescription) -> c_int;
type Copy = unsafe extern "system" fn(*const Copy2d, Handle) -> c_int;

impl Context {
    pub(crate) fn display_adapter(&self) -> Result<[u8; 12], String> {
        self.with_current(|| unsafe {
            let device_get = *symbol::<unsafe extern "system" fn(*mut c_int) -> c_int>(
                &self.library,
                b"cuCtxGetDevice\0",
            )?;
            let luid_get = *symbol::<
                unsafe extern "system" fn(*mut c_char, *mut c_uint, c_int) -> c_int,
            >(&self.library, b"cuDeviceGetLuid\0")?;
            let mut device = 0;
            check(device_get(&mut device), "cuCtxGetDevice")?;
            let mut output = [0; 12];
            let mut mask = 0u32;
            check(
                luid_get(output.as_mut_ptr().cast(), &mut mask, device),
                "cuDeviceGetLuid",
            )?;
            output[8..].copy_from_slice(&mask.to_le_bytes());
            Ok(output)
        })
    }
}

pub(crate) struct Surface<'a> {
    // The CUDA mapping is released before its imported allocation.
    mapping: Buffer<'a, u8>,
    _memory: Resource<'a>,
    copy: Copy,
    width: usize,
    height: usize,
}

impl<'a> Surface<'a> {
    pub(crate) fn import(
        session: &Session<'a>,
        handle: OwnedHandle,
        allocation_size: u64,
        frame: [u32; 2],
    ) -> Result<Self, String> {
        if !frame
            .into_iter()
            .all(|edge| (1..=MAX_DISPLAY_EDGE).contains(&edge))
        {
            return Err("The shared display frame is outside its size bound".into());
        }
        let [width, height] = frame.map(|d| d as usize);
        let length = row_pitch(width) * height;
        let max_allocation =
            (row_pitch(MAX_DISPLAY_EDGE as usize) * MAX_DISPLAY_EDGE as usize) as u64;
        if !(length as u64..=max_allocation).contains(&allocation_size) {
            return Err("The shared display buffer is outside its size bound".into());
        }
        let context = session.context;
        let library = &context.library;
        // The broker creates the resource on the same adapter and transfers
        // a duplicate of precisely its shared NT handle to this process.
        context.with_current(|| unsafe {
            let import = *symbol::<Import>(library, b"cuImportExternalMemory\0")?;
            let map = *symbol::<Map>(library, b"cuExternalMemoryGetMappedBuffer\0")?;
            let destroy = *symbol::<Destroy>(library, b"cuDestroyExternalMemory\0")?;
            let copy = *symbol::<Copy>(library, b"cuMemcpy2DAsync_v2\0")?;
            let mut memory = ptr::null_mut();
            let description = ImportDescription {
                kind: D3D12_RESOURCE,
                handle: handle.as_raw_handle(),
                name: ptr::null(),
                size: allocation_size,
                flags: DEDICATED,
                reserved: [0; 16],
            };
            check(import(&mut memory, &description), "cuImportExternalMemory")?;
            let memory = Resource {
                owner: context,
                handle: memory,
                destroy,
                operation: "cuDestroyExternalMemory",
            };
            let mut address = 0;
            let buffer = BufferDescription {
                offset: 0,
                size: length as u64,
                flags: 0,
                reserved: [0; 16],
            };
            check(
                map(&mut address, memory.handle, &buffer),
                "cuExternalMemoryGetMappedBuffer",
            )?;
            Ok(Self {
                mapping: Buffer {
                    owner: context,
                    address,
                    len: length,
                    free: session.api.free,
                    sync: session.api.context_sync,
                    _data: PhantomData,
                },
                _memory: memory,
                copy,
                width,
                height,
            })
        })
    }

    pub(crate) fn frame_size(&self) -> [u32; 2] {
        [self.width as u32, self.height as u32]
    }

    pub(crate) fn copy_frame(
        &self,
        session: &Session<'_>,
        rgba: &Buffer<'_, u32>,
    ) -> Result<(), String> {
        session.verify_owner(rgba)?;
        session.verify_owner(&self.mapping)?;
        if rgba.len != self.width * self.height {
            return Err("Frame dimensions differ from the shared display buffer".into());
        }
        let row_bytes = self.width * size_of::<u32>();
        let transfer = Copy2d {
            src_kind: DEVICE,
            src_device: rgba.address,
            src_pitch: row_bytes,
            dst_kind: DEVICE,
            dst_device: self.mapping.address,
            dst_pitch: row_pitch(self.width),
            row_bytes,
            height: self.height,
            ..Default::default()
        };
        session.context.with_current(|| {
            check(
                // Both addresses stay valid until the stream completes. The
                // presenter waits on its D3D12 fence before requesting reuse.
                unsafe { (self.copy)(&transfer, session.stream.handle) },
                "cuMemcpy2DAsync_v2 to display buffer",
            )
        })?;
        session.wait_stream()
    }
}
