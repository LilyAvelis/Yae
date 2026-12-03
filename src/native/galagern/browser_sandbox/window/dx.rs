use super::{HEIGHT, WIDTH};
use crate::cuda::native::display::row_pitch;
use std::{
    ffi::c_void,
    mem::ManuallyDrop,
    os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle},
    ptr,
};
use windows::{
    Win32::{
        Foundation::{GENERIC_ALL, HANDLE, HWND, LUID},
        Graphics::{
            Direct3D::D3D_FEATURE_LEVEL_11_0,
            Direct3D12::*,
            Dxgi::{Common::*, *},
        },
    },
    core::{Interface, PCWSTR},
};
use windows_sys::Win32::{
    Foundation::WAIT_OBJECT_0,
    System::Threading::{CreateEventW, WaitForSingleObject},
};

const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
const BUFFER_COUNT: usize = 2;
const FENCE_TIMEOUT_MS: u32 = 2000;

pub(super) struct Presenter {
    frame: [u32; 2],
    device: ID3D12Device,
    node: u32,
    swap: IDXGISwapChain3,
    frame_ready: OwnedHandle,
    back: [ID3D12Resource; BUFFER_COUNT],
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    commands: ID3D12GraphicsCommandList,
    submit: ID3D12CommandList,
    fence: ID3D12Fence,
    event: OwnedHandle,
    value: u64,
    shared: ID3D12Resource,
    shared_handle: OwnedHandle,
    allocation: u64,
}

impl Presenter {
    pub(super) fn open(hwnd: *mut c_void, adapter: &[u8], frame: [u32; 2]) -> Result<Self, String> {
        let [width, height] = frame;
        let luid = LUID {
            LowPart: u32::from_le_bytes(adapter[..4].try_into().unwrap()),
            HighPart: i32::from_le_bytes(adapter[4..8].try_into().unwrap()),
        };
        let node = u32::from_le_bytes(adapter[8..12].try_into().unwrap());
        if node.count_ones() != 1 {
            return Err("The CUDA display adapter reported an invalid D3D12 node mask".into());
        }
        // The adapter and node must be the ones which own the isolated CUDA
        // context. Selecting the default DXGI adapter can pick the integrated GPU.
        unsafe {
            let factory: IDXGIFactory4 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(dx_error)?;
            let matched: IDXGIAdapter1 = factory.EnumAdapterByLuid(luid).map_err(dx_error)?;
            let mut device = None::<ID3D12Device>;
            D3D12CreateDevice(&matched, D3D_FEATURE_LEVEL_11_0, &mut device).map_err(dx_error)?;
            let device = device.ok_or("D3D12 returned no device for the CUDA adapter")?;
            if node.trailing_zeros() >= device.GetNodeCount() {
                return Err("The CUDA node is outside the D3D12 adapter".into());
            }
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    NodeMask: node,
                    ..Default::default()
                })
                .map_err(dx_error)?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFER_COUNT as u32,
                Scaling: DXGI_SCALING_NONE,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                AlphaMode: DXGI_ALPHA_MODE_IGNORE,
                Flags: DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32,
                ..Default::default()
            };
            let hwnd = HWND(hwnd);
            let swap: IDXGISwapChain3 = factory
                .CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None::<&IDXGIOutput>)
                .and_then(|swap| swap.cast())
                .map_err(dx_error)?;
            swap.SetMaximumFrameLatency(1).map_err(dx_error)?;
            let ready = swap.GetFrameLatencyWaitableObject();
            if ready.is_invalid() {
                return Err("DXGI returned no frame pacing event".into());
            }
            let frame_ready = OwnedHandle::from_raw_handle(ready.0);
            factory
                .MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER)
                .map_err(dx_error)?;
            let back = [
                swap.GetBuffer(0).map_err(dx_error)?,
                swap.GetBuffer(1).map_err(dx_error)?,
            ];
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(dx_error)?;
            let commands: ID3D12GraphicsCommandList = device
                .CreateCommandList(
                    node,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None::<&ID3D12PipelineState>,
                )
                .map_err(dx_error)?;
            commands.Close().map_err(dx_error)?;
            let submit = commands.cast().map_err(dx_error)?;
            let description = buffer_description(
                (row_pitch(width as usize) * height as usize) as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            );
            let allocation = device
                .GetResourceAllocationInfo(node, &[description])
                .SizeInBytes;
            let shared = resource(
                &device,
                node,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_HEAP_FLAG_SHARED,
                &description,
                D3D12_RESOURCE_STATE_COMMON,
            )?;
            let handle = device
                .CreateSharedHandle(&shared, None, GENERIC_ALL.0, PCWSTR::null())
                .map_err(dx_error)?;
            let shared_handle = OwnedHandle::from_raw_handle(handle.0);
            let fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(dx_error)?;
            let event = CreateEventW(ptr::null(), 0, 0, ptr::null());
            if event.is_null() {
                return Err(std::io::Error::last_os_error().to_string());
            }
            Ok(Self {
                frame,
                device,
                node,
                swap,
                frame_ready,
                back,
                queue,
                allocator,
                commands,
                submit,
                fence,
                event: OwnedHandle::from_raw_handle(event),
                value: 0,
                shared,
                shared_handle,
                allocation,
            })
        }
    }

    pub(super) fn shared_handle(&self) -> (BorrowedHandle<'_>, u64) {
        (self.shared_handle.as_handle(), self.allocation)
    }

    pub(super) fn frame_event(&self) -> *mut c_void {
        self.frame_ready.as_raw_handle()
    }

    pub(super) fn show_frame(&mut self) -> Result<(), String> {
        let [width, height] = self.frame;
        self.begin()?;
        unsafe {
            let target = &self.back[self.swap.GetCurrentBackBufferIndex() as usize];
            transition(
                &self.commands,
                target,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            // A buffer in COMMON promotes to COPY_SOURCE during the copy and
            // decays back at the end of execution. This leaves it available
            // for the next CUDA write after the D3D12 fence has completed.
            let source = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(self.shared.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: FORMAT,
                            Width: width,
                            Height: height,
                            Depth: 1,
                            RowPitch: row_pitch(width as usize) as u32,
                        },
                    },
                },
            };
            let destination = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(target.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            self.commands
                .CopyTextureRegion(&destination, 0, 0, 0, &source, None);
            drop(ManuallyDrop::into_inner(source.pResource));
            drop(ManuallyDrop::into_inner(destination.pResource));
            transition(
                &self.commands,
                target,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            );
            self.finish()?;
            self.swap.Present(1, DXGI_PRESENT(0)).ok().map_err(dx_error)
        }
    }

    pub(super) fn check_pixel(&mut self, x: usize, y: usize) -> Result<[u8; 4], String> {
        if x >= WIDTH || y >= HEIGHT {
            return Err("Check pixel is outside the frame".into());
        }
        let [width, height] = self.frame.map(|d| d as usize);
        let x = (2 * x + 1) * width / (2 * WIDTH);
        let y = (2 * y + 1) * height / (2 * HEIGHT);
        // The smoke test samples the actual shared display resource. Live
        // presentation never creates or maps a readback allocation.
        unsafe {
            let probe = resource(
                &self.device,
                self.node,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_HEAP_FLAG_NONE,
                &buffer_description(4, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COPY_DEST,
            )?;
            self.begin()?;
            let offset = y * row_pitch(width) + x * 4;
            self.commands
                .CopyBufferRegion(&probe, 0, &self.shared, offset as u64, 4);
            self.finish()?;
            let mut address = ptr::null_mut();
            let readable = D3D12_RANGE { Begin: 0, End: 4 };
            probe
                .Map(0, Some(&readable), Some(&mut address))
                .map_err(dx_error)?;
            let result = address.cast::<[u8; 4]>().read();
            let unchanged = D3D12_RANGE { Begin: 0, End: 0 };
            probe.Unmap(0, Some(&unchanged));
            Ok(result)
        }
    }

    fn begin(&self) -> Result<(), String> {
        unsafe {
            self.allocator.Reset().map_err(dx_error)?;
            self.commands
                .Reset(&self.allocator, None::<&ID3D12PipelineState>)
                .map_err(dx_error)
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        unsafe {
            self.commands.Close().map_err(dx_error)?;
            self.queue.ExecuteCommandLists(&[Some(self.submit.clone())]);
            self.value += 1;
            self.queue
                .Signal(&self.fence, self.value)
                .map_err(dx_error)?;
            let event = self.event.as_raw_handle();
            self.fence
                .SetEventOnCompletion(self.value, HANDLE(event))
                .map_err(dx_error)?;
            if WaitForSingleObject(event, FENCE_TIMEOUT_MS) != WAIT_OBJECT_0 {
                return Err("D3D12 did not finish consuming the display buffer".into());
            }
            if self.fence.GetCompletedValue() == u64::MAX {
                return Err("The D3D12 display device was removed".into());
            }
            Ok(())
        }
    }
}

fn buffer_description(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

fn resource(
    device: &ID3D12Device,
    node: u32,
    heap: D3D12_HEAP_TYPE,
    flags: D3D12_HEAP_FLAGS,
    description: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap,
        CreationNodeMask: node,
        VisibleNodeMask: node,
        ..Default::default()
    };
    let mut output = None;
    unsafe {
        device
            .CreateCommittedResource(&heap, flags, description, state, None, &mut output)
            .map_err(dx_error)?;
    }
    output.ok_or_else(|| "D3D12 returned no display resource".to_owned())
}

unsafe fn transition(
    commands: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    unsafe {
        commands.ResourceBarrier(std::slice::from_ref(&barrier));
        let transition = ManuallyDrop::into_inner(barrier.Anonymous.Transition);
        drop(ManuallyDrop::into_inner(transition.pResource));
    }
}

fn dx_error(error: windows::core::Error) -> String {
    format!("Windows display: {error}")
}
