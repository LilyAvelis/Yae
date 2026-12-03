#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#define CUDA(call) do { auto code = (call); if (code != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(code)); std::exit(1); \
} } while (0)
#endif
constexpr unsigned limit = 25, lanes = 256;
struct Alias { unsigned offset, length, row, kind, format; };
struct Chunk { unsigned count[2], row[2][limit]; };

extern "C" __global__ void match_aliases(const Alias* aliases, unsigned count, const char* names,
                              const char* query, unsigned length, unsigned kind,
                              unsigned format, unsigned* matches) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Alias a = aliases[i];
    if ((kind && a.kind != kind) || (format && a.format != format) || a.length < length) return;
    const char* name = names + a.offset;
    for (unsigned start = 0; start <= a.length - length; ++start) {
        unsigned k = 0;
        while (k < length && name[start + k] == query[k]) ++k;
        if (k == length) {
            atomicMax(matches + a.row, a.length == length ? 2U : 1U);
            return;
        }
    }
}

extern "C" __global__ void top_in_chunks(const unsigned* matches, unsigned rows, Chunk* chunks) {
    __shared__ unsigned masks[2][lanes / 32];
    unsigned offset = blockIdx.x * lanes;
    unsigned row = offset + threadIdx.x;
    unsigned value = row < rows ? matches[row] : 0;
    for (unsigned rank = 0; rank < 2; ++rank) {
        unsigned mask = __ballot_sync(~0U, value == rank + 1);
        if ((threadIdx.x & 31) == 0) masks[rank][threadIdx.x / 32] = mask;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Chunk& chunk = chunks[blockIdx.x];
        for (unsigned rank = 0; rank < 2; ++rank) {
            unsigned next = 0;
            for (unsigned warp = 0; warp < lanes / 32 && next < limit; ++warp) {
                unsigned bits = masks[rank][warp];
                while (bits && next < limit) {
                    chunk.row[rank][next++] = offset + warp * 32 + __ffs(bits) - 1;
                    bits &= bits - 1;
                }
            }
            chunk.count[rank] = next;
        }
    }
}

extern "C" __global__ void top_result(const Chunk* chunks, unsigned count, unsigned* result) {
    __shared__ unsigned masks[lanes / 32], next;
    if (threadIdx.x == 0) next = 0;
    __syncthreads();
    for (int rank = 1; rank >= 0 && next < limit; --rank) {
        for (unsigned base = 0; base < count && next < limit; base += lanes) {
            unsigned i = base + threadIdx.x;
            unsigned mask = __ballot_sync(~0U, i < count && chunks[i].count[rank]);
            if ((threadIdx.x & 31) == 0) masks[threadIdx.x / 32] = mask;
            __syncthreads();
            if (threadIdx.x == 0) {
                for (unsigned warp = 0; warp < lanes / 32 && next < limit; ++warp) {
                    unsigned bits = masks[warp];
                    while (bits && next < limit) {
                        const Chunk& chunk = chunks[base + warp * 32 + __ffs(bits) - 1];
                        for (unsigned j = 0; j < chunk.count[rank] && next < limit; ++j)
                            result[next++] = chunk.row[rank][j];
                        bits &= bits - 1;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) while (next < limit) result[next++] = ~0U;
}

#ifndef __CUDACC_RTC__
double median(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::ifstream input(argv[1], std::ios::binary);
    auto read = [&](void* target, size_t bytes) {
        if (!input.read(static_cast<char*>(target), bytes)) std::exit(2);
    };
    unsigned dimensions[4];
    read(dimensions, sizeof(dimensions));
    auto [rows, alias_count, text_bytes, queries] = dimensions;
    if (!rows || !alias_count || !text_bytes) return 2;
    std::vector<Alias> aliases(alias_count);
    std::vector<char> text(text_bytes);
    read(aliases.data(), aliases.size() * sizeof(Alias));
    read(text.data(), text.size());
    Alias* da;
    char *dt, *dq, *pinned_query;
    unsigned *matches, *result, *host;
    Chunk* chunks;
    const unsigned blocks = (rows + lanes - 1) / lanes;
    CUDA(cudaMalloc(&da, aliases.size() * sizeof(Alias)));
    CUDA(cudaMalloc(&dt, text.size()));
    CUDA(cudaMalloc(&dq, 256));
    CUDA(cudaMallocHost(&pinned_query, 256));
    CUDA(cudaMalloc(&matches, rows * sizeof(unsigned)));
    CUDA(cudaMalloc(&chunks, blocks * sizeof(Chunk)));
    CUDA(cudaMalloc(&result, limit * sizeof(unsigned)));
    CUDA(cudaMallocHost(&host, limit * sizeof(unsigned)));
    CUDA(cudaMemcpy(da, aliases.data(), aliases.size() * sizeof(Alias), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(dt, text.data(), text.size(), cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    for (unsigned job = 0; job < queries; ++job) {
        unsigned filters[3];
        read(filters, sizeof(filters));
        auto [length, kind, format] = filters;
        if (!length || length > 256) return 2;
        read(pinned_query, length);
        std::array<unsigned, limit> expected;
        read(expected.data(), sizeof(expected));
        CUDA(cudaMemcpy(dq, pinned_query, length, cudaMemcpyHostToDevice));
        auto search = [&] {
            CUDA(cudaMemsetAsync(matches, 0, rows * sizeof(unsigned)));
            match_aliases<<<(alias_count + lanes - 1) / lanes, lanes>>>(
                da, alias_count, dt, dq, length, kind, format, matches);
            top_in_chunks<<<blocks, lanes>>>(matches, rows, chunks);
            top_result<<<1, lanes>>>(chunks, blocks, result);
            CUDA(cudaGetLastError());
        };
        std::vector<double> resident, full;
        for (unsigned i = 0; i < 60; ++i) {
            CUDA(cudaEventRecord(start));
            search();
            CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
            float ms;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            auto before = std::chrono::steady_clock::now();
            CUDA(cudaMemcpyAsync(dq, pinned_query, length, cudaMemcpyHostToDevice));
            search();
            CUDA(cudaMemcpyAsync(host, result, sizeof(expected), cudaMemcpyDeviceToHost));
            CUDA(cudaStreamSynchronize(nullptr));
            double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - before).count();
            if (!std::equal(expected.begin(), expected.end(), host)) {
                std::fprintf(stderr, "Different ordered results for job %u\n", job);
                return 3;
            }
            if (i >= 10) { resident.push_back(ms * 1000); full.push_back(us); }
        }
        std::printf("job=%u resident_us=%.3f exchange_us=%.3f verified=ordered_top25\n",
                    job, median(resident), median(full));
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
    CUDA(cudaFreeHost(host)); CUDA(cudaFreeHost(pinned_query));
    CUDA(cudaFree(result)); CUDA(cudaFree(chunks)); CUDA(cudaFree(matches));
    CUDA(cudaFree(dq)); CUDA(cudaFree(dt)); CUDA(cudaFree(da));
}
#endif  // __CUDACC_RTC__
