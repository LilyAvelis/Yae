#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define UNICODE
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#include <dwmapi.h>
#include <wrl/client.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "../../heat2d.cu"

using Microsoft::WRL::ComPtr;

namespace {
thread_local std::string last_error;

void checked(HRESULT code, const char* operation) {
    if (FAILED(code)) {
        char detail[112];
        std::snprintf(detail, sizeof(detail), "%s failed: 0x%08lX", operation,
                      static_cast<unsigned long>(code));
        throw std::runtime_error(detail);
    }
}

void checked(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
    }
}

long long ticks() {
    LARGE_INTEGER qpc;
    QueryPerformanceCounter(&qpc);
    return qpc.QuadPart;
}

long long frequency() {
    LARGE_INTEGER qpc;
    QueryPerformanceFrequency(&qpc);
    return qpc.QuadPart;
}

const char* shader = R"(
struct Vertex { float4 position : SV_Position; float2 uv : TEXCOORD; };
Vertex vertex(uint id : SV_VertexID) {
    Vertex v;
    v.uv = float2((id << 1) & 2u, id & 2u);
    v.position = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
Texture2D<float4> display_image : register(t0);
SamplerState display_sampler : register(s0);
float4 pixel(Vertex v) : SV_Target {
    return display_image.SampleLevel(display_sampler, v.uv, 0);
}
Texture2D<float> field : register(t0);
RWTexture2D<float4> image : register(u0);
cbuffer Palette : register(b0) { uint4 colors[64]; };
[numthreads(16,16,1)]
void colorize(uint2 p : SV_DispatchThreadID) {
    uint bin = (uint)(saturate(field[p]) * 255.0f);
    uint rgba = colors[bin >> 2][bin & 3];
    image[p] = float4(rgba & 255u, (rgba >> 8) & 255u, (rgba >> 16) & 255u, 255u) / 255.0f;
}
)";

ComPtr<ID3DBlob> compile(const char* entry, const char* profile) {
    ComPtr<ID3DBlob> bytes, errors;
    HRESULT result = D3DCompile(shader, std::strlen(shader), "heat-display",
        nullptr, nullptr, entry, profile, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &bytes, &errors);
    if (FAILED(result) && errors) {
        throw std::runtime_error(static_cast<const char*>(errors->GetBufferPointer()));
    }
    checked(result, entry);
    return bytes;
}

__global__ void color_surface(const float* field, const unsigned* colors,
                              cudaSurfaceObject_t texture, unsigned width) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned bin = static_cast<unsigned>(fminf(fmaxf(field[y * width + x], 0.0f), 1.0f) * 255.0f);
    surf2Dwrite(colors[bin], texture, x * sizeof(unsigned), y);
}

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    if (message == WM_CLOSE || (message == WM_KEYDOWN && wparam == VK_ESCAPE)) {
        DestroyWindow(window);
        return 0;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}

struct App {
    HWND window{};
    unsigned n{}, view{}, shift{}, ping{};
    long long refresh_ticks{};
    wchar_t monitor[32]{};
    bool use_cuda{};
    int cuda_device{};
    cudaStream_t stream{};
    cudaGraphicsResource_t registered_image{};
    float* fields[2]{};
    unsigned* colors{};
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> graphics;
    ComPtr<IDXGISwapChain1> swap;
    ComPtr<ID3D11RenderTargetView> backbuffer;
    ComPtr<ID3D11Texture2D> field_texture, image_texture;
    ComPtr<ID3D11ShaderResourceView> field_view, image_view;
    ComPtr<ID3D11UnorderedAccessView> image_output;
    ComPtr<ID3D11VertexShader> vertex;
    ComPtr<ID3D11PixelShader> pixel;
    ComPtr<ID3D11ComputeShader> raster;
    ComPtr<ID3D11Buffer> palette;
    ComPtr<ID3D11SamplerState> sampler;

    ~App() {
        if (stream) cudaStreamSynchronize(stream);
        if (registered_image) cudaGraphicsUnregisterResource(registered_image);
        for (auto field : fields) if (field) cudaFree(field);
        if (colors) cudaFree(colors);
        if (stream) cudaStreamDestroy(stream);
        if (graphics) graphics->ClearState();
        if (window && IsWindow(window)) DestroyWindow(window);
    }

    void init(unsigned width, unsigned view_size, bool gpu, const unsigned* lut) {
        if (width < 32 || width > 8192 || (width & (width - 1)) || view_size < 160 || view_size > 1920) {
            throw std::runtime_error("Expected a power-of-two field of 32..8192 and window of 160..1920");
        }
        use_cuda = gpu;
        n = width;
        view = view_size;
        for (unsigned x = n; x > 1; x >>= 1) ++shift;
        ComPtr<IDXGIFactory2> factory;
        checked(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0;; ++i) {
            auto result = factory->EnumAdapters1(i, &adapter);
            if (result == DXGI_ERROR_NOT_FOUND) break;
            checked(result, "EnumAdapters1");
            if (cudaD3D11GetDevice(&cuda_device, adapter.Get()) == cudaSuccess) break;
            adapter.Reset();
        }
        if (!adapter) throw std::runtime_error("No D3D11 adapter on the CUDA GPU");
        (void)cudaGetLastError();
        checked(cudaSetDevice(cuda_device), "cudaSetDevice");
        checked(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0,
                                  nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, &graphics),
                "D3D11CreateDevice");
        auto instance = GetModuleHandleW(nullptr);
        WNDCLASSW wc{};
        wc.lpfnWndProc = window_proc;
        wc.hInstance = instance;
        wc.lpszClassName = L"YaeHeatDisplay";
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        if (!RegisterClassW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
            throw std::runtime_error("RegisterClassW failed");
        constexpr DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        RECT rc{0, 0, static_cast<LONG>(view), static_cast<LONG>(view)};
        AdjustWindowRect(&rc, style, FALSE);
        window = CreateWindowExW(WS_EX_TOPMOST, wc.lpszClassName, L"Yae Heat Display",
                                style, CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left,
                                rc.bottom - rc.top, nullptr, nullptr, instance, nullptr);
        if (!window) throw std::runtime_error("CreateWindowExW failed");
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width = view;
        desc.Height = view;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount = 2;
        desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        checked(factory->CreateSwapChainForHwnd(device.Get(), window, &desc, nullptr, nullptr, &swap),
                "CreateSwapChainForHwnd");
        checked(factory->MakeWindowAssociation(window, DXGI_MWA_NO_ALT_ENTER), "MakeWindowAssociation");
        ComPtr<ID3D11Texture2D> back;
        checked(swap->GetBuffer(0, IID_PPV_ARGS(&back)), "GetBuffer");
        checked(device->CreateRenderTargetView(back.Get(), nullptr, &backbuffer), "CreateRenderTargetView");
        create_textures();
        create_shaders(lut);

        if (use_cuda) {
            checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
            for (auto& field : fields)
                checked(cudaMalloc(&field, static_cast<size_t>(n) * n * sizeof(float)), "cudaMalloc(field)");
            checked(cudaMalloc(&colors, 256 * sizeof(unsigned)), "cudaMalloc(palette)");
            checked(cudaMemcpy(colors, lut, 256 * sizeof(unsigned), cudaMemcpyHostToDevice), "cudaMemcpy(palette)");
            checked(cudaGraphicsD3D11RegisterResource(&registered_image, image_texture.Get(),
                    cudaGraphicsRegisterFlagsSurfaceLoadStore), "cudaGraphicsD3D11RegisterResource");
        }
        ShowWindow(window, SW_SHOWNOACTIVATE);
        pump();
        MONITORINFOEXW output{};
        output.cbSize = sizeof(output);
        DEVMODEW settings{};
        settings.dmSize = sizeof(settings);
        if (GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST),
                           reinterpret_cast<MONITORINFO*>(&output))) {
            std::memcpy(monitor, output.szDevice, sizeof(monitor));
            if (EnumDisplaySettingsW(monitor, ENUM_CURRENT_SETTINGS, &settings)
                && settings.dmDisplayFrequency > 1) refresh_ticks = frequency() / settings.dmDisplayFrequency;
        }
        DWM_TIMING_INFO timing{};
        timing.cbSize = sizeof(timing);
        if (SUCCEEDED(DwmGetCompositionTimingInfo(nullptr, &timing)) && timing.qpcRefreshPeriod > 0) {
            // Use DWM's fractional period when it agrees with the window's display rate.
            const auto period = static_cast<long long>(timing.qpcRefreshPeriod);
            if (refresh_ticks && std::abs(period - refresh_ticks) < refresh_ticks / 20)
                refresh_ticks = period;
        }
    }

    void create_textures() {
        D3D11_TEXTURE2D_DESC texture{};
        texture.Width = texture.Height = n;
        texture.MipLevels = texture.ArraySize = texture.SampleDesc.Count = 1;
        texture.Usage = D3D11_USAGE_DEFAULT;
        texture.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        texture.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        checked(device->CreateTexture2D(&texture, nullptr, &image_texture), "CreateTexture2D(RGBA)");
        checked(device->CreateShaderResourceView(image_texture.Get(), nullptr, &image_view), "CreateSRV(RGBA)");
        if (!use_cuda) {
            checked(device->CreateUnorderedAccessView(image_texture.Get(), nullptr, &image_output), "CreateUAV(RGBA)");
            texture.Format = DXGI_FORMAT_R32_FLOAT;
            texture.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            checked(device->CreateTexture2D(&texture, nullptr, &field_texture), "CreateTexture2D(field)");
            checked(device->CreateShaderResourceView(field_texture.Get(), nullptr, &field_view), "CreateSRV(field)");
        }
    }

    void create_shaders(const unsigned* lut) {
        auto vs = compile("vertex", "vs_5_0");
        auto ps = compile("pixel", "ps_5_0");
        checked(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vertex), "CreateVertexShader");
        checked(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, &pixel), "CreatePixelShader");
        D3D11_SAMPLER_DESC sample{};
        sample.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sample.AddressU = sample.AddressV = sample.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sample.ComparisonFunc = D3D11_COMPARISON_NEVER;
        sample.MaxLOD = D3D11_FLOAT32_MAX;
        checked(device->CreateSamplerState(&sample, &sampler), "CreateSamplerState");
        if (!use_cuda) {
            auto cs = compile("colorize", "cs_5_0");
            checked(device->CreateComputeShader(cs->GetBufferPointer(), cs->GetBufferSize(), nullptr, &raster), "CreateComputeShader");
            D3D11_BUFFER_DESC buffer{};
            buffer.ByteWidth = 256 * sizeof(unsigned);
            buffer.Usage = D3D11_USAGE_IMMUTABLE;
            buffer.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            D3D11_SUBRESOURCE_DATA data{lut};
            checked(device->CreateBuffer(&buffer, &data, &palette), "CreateBuffer(palette)");
        }
    }

    bool pump() {
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        return IsWindow(window);
    }

    void reset(const float* seed, unsigned pitch) {
        if (!use_cuda) throw std::runtime_error("reset is for Yae mode");
        checked(cudaMemcpy2D(fields[0], n * sizeof(float), seed, pitch,
                             n * sizeof(float), n, cudaMemcpyHostToDevice), "cudaMemcpy2D(seed)");
        ping = 0;
    }

    void simulate(unsigned steps) {
        if (!use_cuda) throw std::runtime_error("simulate is for Yae mode");
        for (unsigned i = 0; i < steps; ++i) {
            heat_linear<<<n * n / 256, 256, 0, stream>>>(
                fields[ping], fields[ping ^ 1], shift, 0, 0, nullptr);
            ping ^= 1;
        }
        checked(cudaPeekAtLastError(), "heat_linear");
        checked(cudaGraphicsMapResources(1, &registered_image, stream), "map RGBA");
        cudaSurfaceObject_t surface{};
        try {
            cudaArray_t array;
            checked(cudaGraphicsSubResourceGetMappedArray(&array, registered_image, 0, 0), "mapped RGBA array");
            cudaResourceDesc res{};
            res.resType = cudaResourceTypeArray;
            res.res.array.array = array;
            checked(cudaCreateSurfaceObject(&surface, &res), "cudaCreateSurfaceObject");
            color_surface<<<dim3(n / 16, n / 16), dim3(16, 16), 0, stream>>>(
                fields[ping], colors, surface, n);
            checked(cudaPeekAtLastError(), "color_surface");
            checked(cudaStreamSynchronize(stream), "wait RGBA surface");
            checked(cudaDestroySurfaceObject(surface), "cudaDestroySurfaceObject");
            surface = 0;
        } catch (...) {
            cudaStreamSynchronize(stream);
            if (surface) cudaDestroySurfaceObject(surface);
            cudaGraphicsUnmapResources(1, &registered_image, stream);
            throw;
        }
        checked(cudaGraphicsUnmapResources(1, &registered_image, stream), "unmap RGBA");
    }

    void upload(const float* data, unsigned pitch) {
        if (use_cuda) throw std::runtime_error("upload is for NumPy mode");
        graphics->UpdateSubresource(field_texture.Get(), 0, nullptr, data, pitch, 0);
        auto input = field_view.Get();
        auto output = image_output.Get();
        auto lut = palette.Get();
        graphics->CSSetShader(raster.Get(), nullptr, 0);
        graphics->CSSetShaderResources(0, 1, &input);
        graphics->CSSetUnorderedAccessViews(0, 1, &output, nullptr);
        graphics->CSSetConstantBuffers(0, 1, &lut);
        graphics->Dispatch(n / 16, n / 16, 1);
        input = nullptr;
        output = nullptr;
        graphics->CSSetShaderResources(0, 1, &input);
        graphics->CSSetUnorderedAccessViews(0, 1, &output, nullptr);
    }

    void draw() {
        if (!pump()) throw std::runtime_error("Demo window closed");
        D3D11_VIEWPORT viewport{0, 0, static_cast<float>(view), static_cast<float>(view), 0, 1};
        graphics->RSSetViewports(1, &viewport);
        auto target = backbuffer.Get();
        auto texture = image_view.Get();
        auto sampling = sampler.Get();
        graphics->OMSetRenderTargets(1, &target, nullptr);
        graphics->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        graphics->VSSetShader(vertex.Get(), nullptr, 0);
        graphics->PSSetShader(pixel.Get(), nullptr, 0);
        graphics->PSSetShaderResources(0, 1, &texture);
        graphics->PSSetSamplers(0, 1, &sampling);
        graphics->Draw(3, 0);
        texture = nullptr;
        graphics->PSSetShaderResources(0, 1, &texture);
    }

    unsigned present() {
        draw();
        HRESULT result = swap->Present(1, 0);
        if (result == DXGI_STATUS_OCCLUDED) throw std::runtime_error("Demo window is occluded");
        checked(result, "Present(1)");
        UINT id = 0;
        checked(swap->GetLastPresentCount(&id), "GetLastPresentCount");
        return id;
    }

    void read_texture(ID3D11Texture2D* source, unsigned width, unsigned* output) {
        D3D11_TEXTURE2D_DESC desc;
        source->GetDesc(&desc);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> staging;
        checked(device->CreateTexture2D(&desc, nullptr, &staging), "CreateTexture2D(readback)");
        graphics->CopyResource(staging.Get(), source);
        D3D11_MAPPED_SUBRESOURCE map;
        checked(graphics->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &map), "Map(readback)");
        for (unsigned y = 0; y < width; ++y)
            std::memcpy(output + static_cast<size_t>(y) * width,
                        static_cast<const char*>(map.pData) + static_cast<size_t>(y) * map.RowPitch,
                        width * sizeof(unsigned));
        graphics->Unmap(staging.Get(), 0);
    }

    long long scanout(unsigned* id) {
        DXGI_FRAME_STATISTICS info{};
        if (FAILED(swap->GetFrameStatistics(&info)) || !info.PresentCount) return 0;
        const auto delta = static_cast<long long>(info.PresentRefreshCount) - info.SyncRefreshCount;
        if (info.SyncQPCTime.QuadPart <= 0 || (delta != 0 && !refresh_ticks)) return 0;
        *id = info.PresentCount;
        return info.SyncQPCTime.QuadPart + delta * refresh_ticks;
    }
};

template<class F>
int invoke(F operation) {
    try {
        operation();
        return 1;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 0;
    }
}
}

#define EXPORT extern "C" __declspec(dllexport)
EXPORT const char* heat_error() { return last_error.c_str(); }
EXPORT long long heat_ticks() { return ticks(); }
EXPORT long long heat_frequency() { return frequency(); }
EXPORT App* heat_open(unsigned n, unsigned view, int gpu, const unsigned* palette) {
    std::unique_ptr<App> app;
    if (!invoke([&] {
        app = std::make_unique<App>();
        app->init(n, view, gpu != 0, palette);
    })) return nullptr;
    return app.release();
}
EXPORT void heat_close(App* app) { delete app; }
EXPORT int heat_alive(App* app) { return app->pump(); }
EXPORT void heat_title(App* app, const wchar_t* title) { SetWindowTextW(app->window, title); }
EXPORT const wchar_t* heat_monitor(App* app) { return app->monitor; }
EXPORT long long heat_refresh(App* app) { return app->refresh_ticks; }
EXPORT int heat_reset(App* app, const float* data, unsigned pitch) {
    return invoke([&] { app->reset(data, pitch); });
}
EXPORT int heat_step(App* app, unsigned steps) {
    return invoke([&] { app->simulate(steps); });
}
EXPORT int heat_upload(App* app, const float* data, unsigned pitch) {
    return invoke([&] { app->upload(data, pitch); });
}
EXPORT unsigned heat_present(App* app) {
    unsigned id = 0;
    return invoke([&] { id = app->present(); }) ? id : 0;
}
EXPORT long long heat_scanout(App* app, unsigned* id) { return app->scanout(id); }
EXPORT int heat_read(App* app, unsigned* output) {
    return invoke([&] { app->read_texture(app->image_texture.Get(), app->n, output); });
}
EXPORT int heat_read_view(App* app, unsigned* output) {
    return invoke([&] {
        app->draw();
        ComPtr<ID3D11Texture2D> back;
        checked(app->swap->GetBuffer(0, IID_PPV_ARGS(&back)), "GetBuffer(preview)");
        app->read_texture(back.Get(), app->view, output);
    });
}
