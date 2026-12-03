#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <wrl/wrappers/corewrappers.h>
#include <cuda.h>
#include "IUnityGraphics.h"
#include "IUnityGraphicsD3D12.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::Wrappers::FileHandle;

namespace {
constexpr unsigned Slots = 3;
IUnityInterfaces* unity = nullptr;
thread_local char last_error[256]{};

void check(HRESULT result, const char* operation) {
    if (FAILED(result)) {
        char message[128];
        std::snprintf(message, sizeof(message), "%s (0x%08lX)", operation,
            static_cast<unsigned long>(result));
        throw std::runtime_error(message);
    }
}

void check(CUresult result, const char* operation) {
    if (result != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(result, &name);
        throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA error"));
    }
}

void record(const std::exception& error) {
    std::snprintf(last_error, sizeof(last_error), "%s", error.what());
}

std::wstring name(const wchar_t* prefix, unsigned slot) {
    return std::wstring(L"Local\\") + prefix + L"_" + std::to_wstring(slot);
}

ComPtr<ID3D12Device> current_cuda_adapter() {
    CUdevice device{};
    check(cuCtxGetDevice(&device), "cuCtxGetDevice");
    char identifier[8]{};
    unsigned mask{};
    check(cuDeviceGetLuid(identifier, &mask, device), "cuDeviceGetLuid");
    if (mask != 1)
        throw std::runtime_error("Expected a single node on the CUDA adapter");
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(identifier));
    std::memcpy(&luid, identifier, sizeof(luid));

    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    ComPtr<IDXGIAdapter1> adapter;
    check(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)), "EnumAdapterByLuid");
    ComPtr<ID3D12Device> graphics;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&graphics)),
        "D3D12CreateDevice");
    return graphics;
}

struct Slot {
    ComPtr<ID3D12Resource> texture;
    FileHandle handle;
    CUexternalMemory memory{};
    CUmipmappedArray mip{};
    CUarray array{};

    ~Slot() {
        if (mip) cuMipmappedArrayDestroy(mip);
        if (memory) cuDestroyExternalMemory(memory);
    }

    void open(ID3D12Device* device, const std::wstring& shared_name, unsigned side) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = desc.Height = side;
        desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&texture)), "Create shared texture");
        HANDLE nt{};
        check(device->CreateSharedHandle(texture.Get(), nullptr, GENERIC_ALL, shared_name.c_str(), &nt),
            "Create named texture handle");
        handle.Attach(nt);

        CUDA_EXTERNAL_MEMORY_HANDLE_DESC external{};
        external.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
        external.handle.win32.handle = nt;
        external.size = device->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
        external.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
        check(cuImportExternalMemory(&memory, &external), "cuImportExternalMemory");
        CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC layout{};
        layout.arrayDesc.Width = layout.arrayDesc.Height = side;
        layout.arrayDesc.Format = CU_AD_FORMAT_UNSIGNED_INT8;
        layout.arrayDesc.NumChannels = 4;
        layout.numLevels = 1;
        check(cuExternalMemoryGetMappedMipmappedArray(&mip, memory, &layout),
            "cuExternalMemoryGetMappedMipmappedArray");
        check(cuMipmappedArrayGetLevel(&array, mip, 0), "cuMipmappedArrayGetLevel");
    }
};

struct Producer {
    ComPtr<ID3D12Device> device;
    std::array<Slot, Slots> slots;
    unsigned side;

    explicit Producer(unsigned size) : device(current_cuda_adapter()), side(size) {}
};
}

extern "C" __declspec(dllexport) const char* GalagernGpuError() {
    return last_error;
}

extern "C" __declspec(dllexport) Producer* GalagernCreate(const wchar_t* prefix, unsigned side) {
    try {
        auto producer = std::make_unique<Producer>(side);
        for (unsigned slot = 0; slot < Slots; ++slot)
            producer->slots[slot].open(producer->device.Get(), name(prefix, slot), side);
        return producer.release();
    } catch (const std::exception& error) {
        record(error);
        return nullptr;
    }
}

extern "C" __declspec(dllexport) int GalagernCopy(
    Producer* producer, unsigned slot, CUdeviceptr rgba, CUstream stream) {
    try {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = rgba;
        copy.srcPitch = copy.WidthInBytes = producer->side * 4;
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.dstArray = producer->slots.at(slot).array;
        copy.Height = producer->side;
        check(cuMemcpy2DAsync(&copy, stream), "cuMemcpy2DAsync shared texture");
        return 1;
    } catch (const std::exception& error) {
        record(error);
        return 0;
    }
}

extern "C" __declspec(dllexport) void GalagernDestroy(Producer* producer) {
    delete producer;
}

extern "C" void UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API UnityPluginLoad(IUnityInterfaces* interfaces) {
    unity = interfaces;
}

extern "C" void UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API UnityPluginUnload() {
    unity = nullptr;
}

extern "C" __declspec(dllexport) ID3D12Resource* GalagernOpen(const wchar_t* prefix, unsigned slot) {
    try {
        auto* graphics = unity ? unity->Get<IUnityGraphicsD3D12v7>() : nullptr;
        auto* device = graphics ? graphics->GetDevice() : nullptr;
        if (!device) throw std::runtime_error("Unity D3D12 device is unavailable");
        HANDLE nt{};
        check(device->OpenSharedHandleByName(name(prefix, slot).c_str(), GENERIC_ALL, &nt),
            "Open named texture handle");
        FileHandle handle(nt);
        ComPtr<ID3D12Resource> texture;
        check(device->OpenSharedHandle(handle.Get(), IID_PPV_ARGS(&texture)), "Open shared texture");
        return texture.Detach();
    } catch (const std::exception& error) {
        record(error);
        return nullptr;
    }
}

extern "C" __declspec(dllexport) void GalagernRelease(ID3D12Resource* texture) {
    if (texture) texture->Release();
}
