#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#define CUDA(call) do { auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); std::exit(1); \
} } while (0)
#endif

__device__ void count_formats(const unsigned* column, unsigned rows, unsigned bins,
                              unsigned* out, unsigned* counts) {
    for (unsigned i = threadIdx.x; i < bins; i += blockDim.x) counts[i] = 0;
    __syncthreads();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += gridDim.x * blockDim.x) {
        unsigned type = column[i];
        unsigned peers = __match_any_sync(__activemask(), type);
        if ((threadIdx.x & 31) == unsigned(__ffs(peers) - 1))
            atomicAdd(counts + type, __popc(peers));
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < bins; i += blockDim.x)
        if (counts[i]) atomicAdd(out + i, counts[i]);
}

#ifdef __CUDACC_RTC__
extern "C" __global__ void media_session_histogram(const unsigned* column, unsigned rows,
                                                    unsigned bins, unsigned* out) {
    __shared__ unsigned counts[1024];
    count_formats(column, rows, bins, out, counts);
}
#else
extern "C" __global__ void histogram(const unsigned* column, unsigned rows, unsigned bins, unsigned* out) {
    extern __shared__ unsigned counts[];
    count_formats(column, rows, bins, out, counts);
}

double median(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::ifstream input(argv[1], std::ios::binary);
    auto read = [&](unsigned* data, size_t count) {
        if (!input.read(reinterpret_cast<char*>(data), count * sizeof(unsigned))) std::exit(2);
    };
    unsigned rows, bins;
    read(&rows, 1);
    read(&bins, 1);
    if (!rows || !bins || bins > 1024) return 2;
    const size_t in_bytes = rows * sizeof(unsigned), out_bytes = bins * sizeof(unsigned);
    std::vector<unsigned> column(rows), expected(bins), cpu_out(bins);
    read(column.data(), rows);
    read(expected.data(), bins);
    if (*std::max_element(column.begin(), column.end()) >= bins) return 2;
    unsigned *device, *result, *host, *staging;
    CUDA(cudaMalloc(&device, in_bytes));
    CUDA(cudaMalloc(&result, out_bytes));
    CUDA(cudaMallocHost(&host, out_bytes));
    CUDA(cudaMallocHost(&staging, in_bytes));
    std::copy(column.begin(), column.end(), staging);
    using Clock = std::chrono::steady_clock;
    using Us = std::chrono::duration<double, std::micro>;
    CUDA(cudaFree(nullptr)); // Create the context before timing the initial upload.
    const auto upload_start = Clock::now();
    CUDA(cudaMemcpy(device, staging, in_bytes, cudaMemcpyHostToDevice));
    const double upload = Us(Clock::now() - upload_start).count();
    cudaEvent_t first, last;
    CUDA(cudaEventCreate(&first)); CUDA(cudaEventCreate(&last));
    auto count = [&] {
        CUDA(cudaMemsetAsync(result, 0, out_bytes));
        histogram<<<256, 256, out_bytes>>>(device, rows, bins, result);
        CUDA(cudaGetLastError());
    };
    std::vector<double> cpu, resident, result_only, roundtrip;
    for (int i = 0; i < 109; ++i) {
        auto now = Clock::now();
        std::fill(cpu_out.begin(), cpu_out.end(), 0);
        for (unsigned type : column) ++cpu_out[type];
        const double cpu_us = Us(Clock::now() - now).count();
        if (expected != cpu_out) return 3;
        CUDA(cudaEventRecord(first));
        count();
        CUDA(cudaEventRecord(last));
        CUDA(cudaEventSynchronize(last));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, first, last));
        now = Clock::now();
        count();
        CUDA(cudaMemcpyAsync(host, result, out_bytes, cudaMemcpyDeviceToHost));
        CUDA(cudaStreamSynchronize(nullptr));
        const double return_us = Us(Clock::now() - now).count();
        if (!std::equal(expected.begin(), expected.end(), host)) return 3;
        now = Clock::now();
        CUDA(cudaMemcpyAsync(device, staging, in_bytes, cudaMemcpyHostToDevice));
        count();
        CUDA(cudaMemcpyAsync(host, result, out_bytes, cudaMemcpyDeviceToHost));
        CUDA(cudaStreamSynchronize(nullptr));
        const double full_us = Us(Clock::now() - now).count();
        if (!std::equal(expected.begin(), expected.end(), host)) return 3;
        if (i >= 10) {
            cpu.push_back(cpu_us); resident.push_back(ms * 1000);
            result_only.push_back(return_us); roundtrip.push_back(full_us);
        }
    }
    std::printf("rows=%u groups=%u upload_us=%.3f cpu_us=%.3f resident_us=%.3f return_us=%.3f roundtrip_us=%.3f verified=all_groups\n",
                rows, bins, upload, median(cpu), median(resident), median(result_only), median(roundtrip));
    CUDA(cudaEventDestroy(first)); CUDA(cudaEventDestroy(last));
    CUDA(cudaFreeHost(staging)); CUDA(cudaFreeHost(host));
    CUDA(cudaFree(result)); CUDA(cudaFree(device));
}
#endif  // __CUDACC_RTC__
