#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <wrl/wrappers/corewrappers.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cwchar>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::Wrappers::FileHandle;

namespace {
constexpr unsigned Side = 24;
constexpr unsigned Repeats = 20;

void check(HRESULT result, const char* action) {
    if (FAILED(result)) {
        char message[192];
        std::snprintf(message, sizeof(message), "%s failed (0x%08lX)", action,
            static_cast<unsigned long>(result));
        throw std::runtime_error(message);
    }
}

void check(cudaError_t result, const char* action) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(result));
}

__host__ __device__ uchar4 texel(unsigned x, unsigned y, unsigned version) {
    return make_uchar4((3 * x + y + version) & 255, (x + 5 * y + 13 * version) & 255,
        (7 * x + 3 * y + 17 * version) & 255, (x + y * 24 + 19 * version) & 255);
}

__global__ void publish(cudaSurfaceObject_t surface, unsigned version) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < Side && y < Side)
        surf2Dwrite(texel(x, y, version), surface, x * sizeof(uchar4), y);
}

FileHandle share(ID3D12Device* device, ID3D12DeviceChild* resource) {
    HANDLE handle{};
    check(device->CreateSharedHandle(resource, nullptr, GENERIC_ALL, nullptr, &handle),
        "CreateSharedHandle");
    return FileHandle(handle);
}

struct CudaSurface {
    cudaExternalMemory_t memory{};
    cudaMipmappedArray_t mip{};
    cudaSurfaceObject_t surface{};
    cudaExternalSemaphore_t ready{}, free{};
    cudaStream_t stream{};

    ~CudaSurface() {
        if (stream) cudaStreamSynchronize(stream);
        if (surface) cudaDestroySurfaceObject(surface);
        if (mip) cudaFreeMipmappedArray(mip);
        if (memory) cudaDestroyExternalMemory(memory);
        if (ready) cudaDestroyExternalSemaphore(ready);
        if (free) cudaDestroyExternalSemaphore(free);
        if (stream) cudaStreamDestroy(stream);
    }

    void import(HANDLE texture, UINT64 size, HANDLE ready_handle, HANDLE free_handle) {
        cudaExternalMemoryHandleDesc resource{};
        resource.type = cudaExternalMemoryHandleTypeD3D12Resource;
        resource.handle.win32.handle = texture;
        resource.size = size;
        resource.flags = cudaExternalMemoryDedicated;
        check(cudaImportExternalMemory(&memory, &resource), "cudaImportExternalMemory");

        cudaExternalMemoryMipmappedArrayDesc layout{};
        layout.formatDesc = cudaCreateChannelDesc<uchar4>();
        layout.extent = make_cudaExtent(Side, Side, 0);
        layout.flags = cudaArraySurfaceLoadStore;
        layout.numLevels = 1;
        check(cudaExternalMemoryGetMappedMipmappedArray(&mip, memory, &layout),
            "cudaExternalMemoryGetMappedMipmappedArray");
        cudaArray_t array{};
        check(cudaGetMipmappedArrayLevel(&array, mip, 0), "cudaGetMipmappedArrayLevel");
        cudaResourceDesc storage{};
        storage.resType = cudaResourceTypeArray;
        storage.res.array.array = array;
        check(cudaCreateSurfaceObject(&surface, &storage), "cudaCreateSurfaceObject");

        cudaExternalSemaphoreHandleDesc fence{};
        fence.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
        fence.handle.win32.handle = ready_handle;
        check(cudaImportExternalSemaphore(&ready, &fence), "cudaImportExternalSemaphore ready");
        fence.handle.win32.handle = free_handle;
        check(cudaImportExternalSemaphore(&free, &fence), "cudaImportExternalSemaphore free");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    }

    void write(unsigned version) {
        if (version > 1) {
            cudaExternalSemaphoreWaitParams previous{};
            previous.params.fence.value = version - 1;
            check(cudaWaitExternalSemaphoresAsync(&free, &previous, 1, stream), "CUDA wait free");
        }
        publish<<<dim3(3, 3), dim3(8, 8), 0, stream>>>(surface, version);
        check(cudaGetLastError(), "CUDA surface kernel");
        cudaExternalSemaphoreSignalParams done{};
        done.params.fence.value = version;
        check(cudaSignalExternalSemaphoresAsync(&ready, &done, 1, stream), "CUDA signal ready");
    }
};

ComPtr<IDXGIAdapter1> cuda_adapter(int ordinal) {
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, ordinal), "cudaGetDeviceProperties");
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(properties.luid));
    std::memcpy(&luid, properties.luid, sizeof(luid));
    if (properties.luidDeviceNodeMask != 1)
        throw std::runtime_error("Expected a single CUDA adapter node");
    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    ComPtr<IDXGIAdapter1> adapter;
    check(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)), "EnumAdapterByLuid");
    return adapter;
}

UINT64 verify(const std::byte* data, D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout, unsigned version) {
    UINT64 checksum = 0;
    for (unsigned y = 0; y < Side; ++y) {
        for (unsigned x = 0; x < Side; ++x) {
            auto offset = layout.Offset + y * layout.Footprint.RowPitch + x * sizeof(uchar4);
            uchar4 actual{};
            std::memcpy(&actual, data + offset, sizeof(actual));
            uchar4 expected = texel(x, y, version);
            if (std::memcmp(&actual, &expected, sizeof(actual)))
                throw std::runtime_error("D3D12 texel mismatch at version " + std::to_string(version)
                    + ", x=" + std::to_string(x) + ", y=" + std::to_string(y));
            checksum += actual.x + actual.y + actual.z + actual.w;
        }
    }
    return checksum;
}

void run() {
    auto adapter = cuda_adapter(0);
    check(cudaSetDevice(0), "cudaSetDevice");
    DXGI_ADAPTER_DESC1 adapter_info{};
    check(adapter->GetDesc1(&adapter_info), "GetDesc1");
    ComPtr<ID3D12Device> graphics;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&graphics)),
        "D3D12CreateDevice");

    D3D12_HEAP_PROPERTIES gpu_heap{};
    gpu_heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    gpu_heap.CreationNodeMask = gpu_heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC texture_desc{};
    texture_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texture_desc.Width = texture_desc.Height = Side;
    texture_desc.DepthOrArraySize = texture_desc.MipLevels = 1;
    texture_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    texture_desc.SampleDesc.Count = 1;
    texture_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    ComPtr<ID3D12Resource> producer_texture;
    check(graphics->CreateCommittedResource(&gpu_heap, D3D12_HEAP_FLAG_SHARED, &texture_desc,
        D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&producer_texture)), "Create shared texture");
    auto texture_handle = share(graphics.Get(), producer_texture.Get());
    ComPtr<ID3D12Resource> consumer_texture;
    check(graphics->OpenSharedHandle(texture_handle.Get(), IID_PPV_ARGS(&consumer_texture)),
        "Open shared texture");
    ComPtr<ID3D12Fence> owner_ready, owner_free, ready, free;
    check(graphics->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&owner_ready)), "Create ready fence");
    check(graphics->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&owner_free)), "Create free fence");
    auto ready_handle = share(graphics.Get(), owner_ready.Get());
    auto free_handle = share(graphics.Get(), owner_free.Get());
    check(graphics->OpenSharedHandle(ready_handle.Get(), IID_PPV_ARGS(&ready)), "Open ready fence");
    check(graphics->OpenSharedHandle(free_handle.Get(), IID_PPV_ARGS(&free)), "Open free fence");
    CudaSurface producer;
    auto allocation = graphics->GetResourceAllocationInfo(0, 1, &texture_desc);
    producer.import(texture_handle.Get(), allocation.SizeInBytes, ready_handle.Get(), free_handle.Get());

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{}, next_layout{};
    UINT64 first_bytes{};
    graphics->GetCopyableFootprints(&texture_desc, 0, 1, 0, &layout, nullptr, nullptr, &first_bytes);
    UINT64 next_offset = (first_bytes + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1)
        & ~(UINT64(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT) - 1);
    graphics->GetCopyableFootprints(&texture_desc, 0, 1, next_offset, &next_layout, nullptr, nullptr,
        nullptr);
    UINT64 bytes = next_layout.Offset + next_layout.Footprint.RowPitch * Side;
    D3D12_HEAP_PROPERTIES read_heap = gpu_heap;
    read_heap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC read_desc{};
    read_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    read_desc.Width = bytes;
    read_desc.Height = read_desc.DepthOrArraySize = read_desc.MipLevels = 1;
    read_desc.SampleDesc.Count = 1;
    read_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> readback;
    check(graphics->CreateCommittedResource(&read_heap, D3D12_HEAP_FLAG_NONE, &read_desc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback)), "Create validation readback");

    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    check(graphics->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    auto record_copy = [&](D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint,
                           ComPtr<ID3D12CommandAllocator>& allocator) {
        check(graphics->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&allocator)), "Create allocator");
        ComPtr<ID3D12GraphicsCommandList> copy;
        check(graphics->CreateCommandList(0, queue_desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&copy)),
            "Create copy command list");

        D3D12_TEXTURE_COPY_LOCATION source{};
        source.pResource = consumer_texture.Get();
        source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION target{};
        target.pResource = readback.Get();
        target.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        target.PlacedFootprint = footprint;
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {consumer_texture.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE};
        copy->ResourceBarrier(1, &barrier);
        copy->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
        std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
        copy->ResourceBarrier(1, &barrier);
        check(copy->Close(), "Close copy command list");
        return copy;
    };
    ComPtr<ID3D12CommandAllocator> allocator, next_allocator;
    auto copy = record_copy(layout, allocator);
    auto next_copy = record_copy(next_layout, next_allocator);

    HANDLE completion = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!completion) throw std::runtime_error("CreateEventW failed");
    FileHandle event(completion);
    const D3D12_RANGE readable{0, static_cast<SIZE_T>(bytes)};
    const D3D12_RANGE written{0, 0};
    std::array<double, Repeats> samples{};
    UINT64 checksum = 0;
    auto submit = [&](unsigned version, ID3D12GraphicsCommandList* commands) {
        producer.write(version);
        check(queue->Wait(ready.Get(), version), "D3D12 wait ready");
        ID3D12CommandList* const lists[]{commands};
        queue->ExecuteCommandLists(1, lists);
        check(queue->Signal(free.Get(), version), "D3D12 signal free");
    };
    auto wait = [&](unsigned version) {
        check(free->SetEventOnCompletion(version, event.Get()), "SetEventOnCompletion");
        if (WaitForSingleObject(event.Get(), 5000) != WAIT_OBJECT_0)
            throw std::runtime_error("D3D12 validation fence did not complete");
    };
    auto validate = [&](unsigned version, D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint) {
        void* mapped{};
        check(readback->Map(0, &readable, &mapped), "Map validation readback");
        try {
            checksum += verify(static_cast<const std::byte*>(mapped), footprint, version);
        } catch (...) {
            readback->Unmap(0, &written);
            throw;
        }
        readback->Unmap(0, &written);
    };
    for (unsigned version = 1; version <= Repeats + 3; ++version) {
        auto started = std::chrono::steady_clock::now();
        submit(version, copy.Get());
        wait(version);
        auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        if (version > 3) samples[version - 4] = elapsed;
        validate(version, layout);
    }

    // Delay D3D12's first read until both submissions are queued. CUDA must
    // wait on the free fence before it can overwrite the first version.
    ComPtr<ID3D12Fence> gate;
    check(graphics->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)), "Create test gate");
    check(queue->Wait(gate.Get(), 1), "D3D12 wait test gate");
    try {
        submit(Repeats + 4, copy.Get());
        submit(Repeats + 5, next_copy.Get());
    } catch (...) {
        gate->Signal(1);
        throw;
    }
    check(gate->Signal(1), "Release test gate");
    wait(Repeats + 5);
    validate(Repeats + 4, layout);
    validate(Repeats + 5, next_layout);

    std::sort(samples.begin(), samples.end());
    std::wprintf(L"%ls: %u versions x %u x %u RGBA8 passed, checksum %llu\n",
        adapter_info.Description, Repeats + 5, Side, Side, checksum);
    std::wprintf(L"The last two versions were queued before either D3D12 read was released.\n");
    std::wprintf(L"%u warmed samples, submit to validation fence: median %.3f ms, p95 %.3f ms\n",
        Repeats, (samples[9] + samples[10]) / 2, samples[18]);
}
}

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
