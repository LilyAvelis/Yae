#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

constexpr unsigned absent = UINT32_MAX;
constexpr int block_size = 256;

#define CUDA(call) do { auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); std::exit(1); \
} } while (0)

struct Minimum {
    __device__ unsigned operator()(unsigned a, unsigned b) const { return min(a, b); }
};

template<bool First>
__global__ void filter(const unsigned* files, unsigned rows, unsigned needle, unsigned* result) {
    using Reduce = cub::BlockReduce<unsigned, block_size>;
    __shared__ typename Reduce::TempStorage block;
    unsigned value = First ? absent : 0;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += gridDim.x * blockDim.x) {
        if (files[row] == needle) {
            if constexpr (First) { value = row; break; }
            else ++value;
        }
    }
    if constexpr (First) {
        const unsigned first = Reduce(block).Reduce(value, Minimum{});
        if (threadIdx.x == 0 && first != absent) atomicMin(result, first);
    } else {
        const unsigned count = Reduce(block).Sum(value);
        if (threadIdx.x == 0 && count) atomicAdd(result, count);
    }
}

template<class T> T median(std::vector<T>& values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

template<bool First>
void measure(const unsigned* files, unsigned rows, unsigned needle, unsigned expected,
             unsigned* result, unsigned* host, cudaEvent_t start, cudaEvent_t stop) {
    std::vector<double> resident, full;
    auto dispatch = [&] {
        CUDA(cudaMemsetAsync(result, First ? 255 : 0, sizeof(unsigned)));
        filter<First><<<std::min(512u, (rows + block_size - 1) / block_size), block_size>>>(
            files, rows, needle, result);
        CUDA(cudaGetLastError());
    };
    for (int i = 0; i < 44; ++i) {
        CUDA(cudaEventRecord(start));
        dispatch();
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        auto before = std::chrono::steady_clock::now();
        dispatch();
        CUDA(cudaMemcpyAsync(host, result, sizeof(unsigned), cudaMemcpyDeviceToHost));
        CUDA(cudaStreamSynchronize(nullptr));
        double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - before).count();
        if (*host != expected) {
            std::fprintf(stderr, "wrong result: %u vs %u\n", *host, expected);
            std::exit(1);
        }
        if (i >= 5) { resident.push_back(ms * 1000.0); full.push_back(us); }
    }
    std::printf("%u %u %s result=%u resident_us=%.3f full_us=%.3f\n",
                rows, needle, First ? "first" : "count", expected, median(resident), median(full));
}

struct Summary {
    unsigned first;
    unsigned count;
    bool operator==(const Summary&) const = default;
};

__host__ __device__ Summary indexed(const Summary* index, unsigned size, unsigned needle) {
    return needle < size ? index[needle] : Summary{absent, 0};
}

__global__ void lookup_index(const Summary* index, unsigned size, const unsigned* keys,
                             Summary* out, unsigned count) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < count) out[row] = indexed(index, size, keys[row]);
}

void measure_index(const std::vector<unsigned>& files,
                   const std::vector<std::array<unsigned, 4>>& checks,
                   cudaEvent_t start, cudaEvent_t stop) {
    const auto before_build = std::chrono::steady_clock::now();
    const auto maximum = *std::max_element(files.begin(), files.end());
    if (maximum > 1'000'000) {
        std::puts("direct index skipped: field range exceeds benchmark capacity");
        return;
    }
    const unsigned size = maximum + 1;
    std::vector<Summary> index(size, {absent, 0});
    std::vector<unsigned> present;
    for (unsigned row = 0; row < files.size(); ++row) {
        auto& item = index[files[row]];
        if (item.count++ == 0) {
            item.first = row;
            present.push_back(files[row]);
        }
    }
    for (const auto& job : checks) {
        if (indexed(index.data(), size, job[1]) != Summary{job[2], job[3]}) std::exit(1);
    }
    const auto build_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - before_build).count();
    constexpr unsigned max_batch = 65536;
    Summary *device_index, *device_results, *host_results;
    unsigned *device_keys, *host_keys;
    const size_t index_bytes = index.size() * sizeof(Summary);
    CUDA(cudaMalloc(&device_index, index_bytes));
    CUDA(cudaMalloc(&device_results, max_batch * sizeof(Summary)));
    CUDA(cudaMalloc(&device_keys, max_batch * sizeof(unsigned)));
    CUDA(cudaMallocHost(&host_keys, max_batch * sizeof(unsigned)));
    CUDA(cudaMallocHost(&host_results, max_batch * sizeof(Summary)));
    const auto before_upload = std::chrono::steady_clock::now();
    CUDA(cudaMemcpy(device_index, index.data(), index_bytes, cudaMemcpyHostToDevice));
    const auto upload_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - before_upload).count();
    std::printf("direct_index keys=%zu slots=%u bytes=%zu build_us=%.3f upload_us=%.3f\n",
                present.size(), size, index_bytes, build_us, upload_us);
    std::mt19937 rng(29);
    for (unsigned n : {1u, 1024u, max_batch}) {
        for (unsigned i = 0; i < n; ++i) {
            host_keys[i] = i % 2 == 0 ? present[rng() % present.size()] : size + rng() % size;
        }
        std::vector<Summary> expected(n);
        for (unsigned i = 0; i < n; ++i) expected[i] = indexed(index.data(), size, host_keys[i]);
        const auto key_bytes = n * sizeof(unsigned), result_bytes = n * sizeof(Summary);
        auto launch = [&] {
            lookup_index<<<(n + block_size - 1) / block_size, block_size>>>(
                device_index, size, device_keys, device_results, n);
            CUDA(cudaGetLastError());
        };
        std::vector<double> cpu, resident, full;
        CUDA(cudaMemcpy(device_keys, host_keys, key_bytes, cudaMemcpyHostToDevice));
        for (int i = 0; i < 44; ++i) {
            const auto before_cpu = std::chrono::steady_clock::now();
            for (unsigned j = 0; j < n; ++j) host_results[j] = indexed(index.data(), size, host_keys[j]);
            const auto after_cpu = std::chrono::steady_clock::now();
            if (!std::equal(expected.begin(), expected.end(), host_results)) std::exit(1);
            CUDA(cudaEventRecord(start));
            launch();
            CUDA(cudaEventRecord(stop));
            CUDA(cudaEventSynchronize(stop));
            float ms;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            const auto before_full = std::chrono::steady_clock::now();
            CUDA(cudaMemcpyAsync(device_keys, host_keys, key_bytes, cudaMemcpyHostToDevice));
            launch();
            CUDA(cudaMemcpyAsync(host_results, device_results, result_bytes, cudaMemcpyDeviceToHost));
            CUDA(cudaStreamSynchronize(nullptr));
            const auto after_full = std::chrono::steady_clock::now();
            if (!std::equal(expected.begin(), expected.end(), host_results)) std::exit(1);
            if (i >= 5) {
                using Micros = std::chrono::duration<double, std::micro>;
                cpu.push_back(Micros(after_cpu - before_cpu).count());
                resident.push_back(ms * 1000.0);
                full.push_back(Micros(after_full - before_full).count());
            }
        }
        std::printf("batch=%u cpu_us=%.3f resident_us=%.3f full_us=%.3f\n",
                    n, median(cpu), median(resident), median(full));
    }
    CUDA(cudaFreeHost(host_results)); CUDA(cudaFreeHost(host_keys));
    CUDA(cudaFree(device_keys)); CUDA(cudaFree(device_results)); CUDA(cudaFree(device_index));
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::ifstream input(argv[1], std::ios::binary);
    unsigned rows, jobs;
    if (!input.read(reinterpret_cast<char*>(&rows), sizeof(rows)) || rows == 0) return 1;
    std::vector<unsigned> files(rows);
    const size_t bytes = files.size() * sizeof(unsigned);
    if (!input.read(reinterpret_cast<char*>(files.data()), bytes) ||
        !input.read(reinterpret_cast<char*>(&jobs), sizeof(jobs))) return 1;
    unsigned *device, *result, *host;
    CUDA(cudaMalloc(&device, bytes));
    CUDA(cudaMalloc(&result, sizeof(unsigned)));
    CUDA(cudaMallocHost(&host, sizeof(unsigned)));
    CUDA(cudaMemcpy(device, files.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    std::vector<std::array<unsigned, 4>> checks;
    for (unsigned i = 0; i < jobs; ++i) {
        std::array<unsigned, 4> job; // size, predicate, first row, count
        if (!input.read(reinterpret_cast<char*>(job.data()), sizeof(job)) || job[0] == 0 || job[0] > rows)
            return 1;
        measure<true>(device, job[0], job[1], job[2], result, host, start, stop);
        measure<false>(device, job[0], job[1], job[3], result, host, start, stop);
        if (job[0] == rows) checks.push_back(job);
    }
    measure_index(files, checks, start, stop);
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
    CUDA(cudaFreeHost(host)); CUDA(cudaFree(result)); CUDA(cudaFree(device));
}
