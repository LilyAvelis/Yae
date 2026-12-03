#include <windows.h>
#include <bcrypt.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr uint32_t missing = UINT32_MAX;
constexpr uint32_t capacity = 1 << 21;
constexpr uint32_t blobs = 1 << 20;
struct Key { uint32_t w[8]; };
struct Entry { Key key; uint32_t blob; };

#define CUDA(call) do { const auto error = (call); if (error != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); std::exit(1); \
} } while (0)

__host__ __device__ uint32_t slot(const Key& key) {
    return key.w[0] & (capacity - 1);
}

__host__ __device__ bool equal(const Key& a, const Key& b) {
    for (int i = 0; i < 8; ++i) if (a.w[i] != b.w[i]) return false;
    return true;
}

__host__ __device__ uint32_t find_slot(const Entry* table, const Key& key) {
    auto index = slot(key);
    while (table[index].blob != missing && !equal(table[index].key, key))
        index = (index + 1) & (capacity - 1);
    return index;
}

__global__ void lookup(const Entry* table, const Key* queries, uint32_t* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = table[find_slot(table, queries[i])].blob;
}

std::vector<uint16_t> alphabet(bool base80) {
    std::vector<uint16_t> chars;
    for (int c = 0x904; c <= 0x939; ++c) chars.push_back(c);
    if (base80) {
        for (int c = 0x960; c <= 0x961; ++c) chars.push_back(c);
        for (int c = 0x972; c <= 0x97f; ++c) chars.push_back(c);
    }
    for (int c = 0x966; c <= 0x96f; ++c) chars.push_back(c);
    return chars;
}

void encode(const Key& key, const std::vector<uint16_t>& chars, uint16_t* out) {
    auto bytes = reinterpret_cast<const uint8_t*>(&key);
    if (chars.size() == 64) {
        uint32_t bits = 0;
        int count = 0;
        for (int i = 0; i < 32; ++i) {
            bits = (bits << 8) | bytes[i];
            count += 8;
            while (count >= 6) { count -= 6; *out++ = chars[(bits >> count) & 63]; }
        }
        *out = chars[(bits << (6 - count)) & 63];
        return;
    }
    Key remainder = key;
    auto digits = reinterpret_cast<uint8_t*>(&remainder);
    for (int i = 40; i >= 0; --i) {
        unsigned carry = 0;
        for (int byte = 0; byte < 32; ++byte) {
            unsigned value = (carry << 8) | digits[byte];
            digits[byte] = value / 80;
            carry = value % 80;
        }
        out[i] = chars[carry];
    }
}

template<bool Base80>
bool decode(const uint16_t* in, const int* digits, Key& key) {
    auto bytes = reinterpret_cast<uint8_t*>(&key);
    if constexpr (Base80) {
        // Eight base-80 digits fit in 51 bits. Multiply in groups to limit
        // the number of full-width operations.
        key = {};
        for (int start = 0; start < 41;) {
            const int end = start == 0 ? 1 : start + 8;
            uint64_t value = 0, radix = 1;
            for (; start < end; ++start) {
                unsigned symbol = in[start] - 0x900u;
                if (symbol >= 128 || digits[symbol] < 0) return false;
                value = value * 80 + digits[symbol];
                radix *= 80;
            }
            for (int i = 31; i >= 0; --i) {
                value += uint64_t(bytes[i]) * radix;
                bytes[i] = uint8_t(value);
                value >>= 8;
            }
            if (value) return false;
        }
    } else {
        uint32_t bits = 0;
        int count = 0;
        for (int i = 0; i < 43; ++i) {
            unsigned symbol = in[i] - 0x900u;
            if (symbol >= 128 || digits[symbol] < 0) return false;
            bits = (bits << 6) | digits[symbol];
            count += 6;
            if (count >= 8) { count -= 8; *bytes++ = uint8_t(bits >> count); }
        }
        if (bits & 3) return false;
    }
    return true;
}

template<class F> double median(F run) {
    std::vector<double> times;
    for (int i = 0; i < 24; ++i) {
        auto start = Clock::now();
        run();
        auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (i >= 3) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    BCRYPT_ALG_HANDLE sha;
    if (BCryptOpenAlgorithmProvider(&sha, BCRYPT_SHA256_ALGORITHM, nullptr, 0)) return 1;
    auto hash = [&](uint32_t payload) {
        Key key;
        if (BCryptHash(sha, nullptr, 0, reinterpret_cast<PUCHAR>(&payload), sizeof(payload),
                      reinterpret_cast<PUCHAR>(&key), sizeof(key))) std::exit(1);
        return key;
    };
    std::vector<Entry> table(capacity, Entry{{}, missing});
    std::vector<Key> keys;
    std::vector<uint32_t> contents;
    keys.reserve(blobs + 1);
    contents.reserve(blobs);
    auto insert = [&](uint32_t payload, const Key& key) {
        auto& entry = table[find_slot(table.data(), key)];
        if (entry.blob == missing) {
            entry = {key, uint32_t(contents.size())};
            contents.push_back(payload);
        }
        if (contents[entry.blob] != payload) std::exit(1);
        return entry.blob;
    };
    for (uint32_t i = 0; i < blobs; ++i) {
        keys.push_back(hash(i));
        if (insert(i, keys.back()) != i) return 1;
    }
    // Each branch holds its own reference to the same physical payload.
    std::vector<uint32_t> branch_a{0}, branch_b{insert(0, hash(0))};
    if (branch_a[0] != branch_b[0] || contents.size() != blobs) return 1;
    branch_a.clear();
    if (contents[branch_b[0]] != 0) return 1;
    for (uint32_t i = blobs; i < blobs + 32768; ++i) keys.push_back(hash(i));
    BCryptCloseAlgorithmProvider(sha, 0);

    Entry* device_table;
    Key *device_keys, *queries, *decoded;
    uint32_t *device_out, *out;
    constexpr int max_batch = 65536;
    CUDA(cudaMalloc(&device_table, table.size() * sizeof(Entry)));
    CUDA(cudaMemcpy(device_table, table.data(), table.size() * sizeof(Entry), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&device_keys, max_batch * sizeof(Key)));
    CUDA(cudaMalloc(&device_out, max_batch * sizeof(uint32_t)));
    CUDA(cudaMallocHost(&queries, max_batch * sizeof(Key)));
    CUDA(cudaMallocHost(&decoded, max_batch * sizeof(Key)));
    CUDA(cudaMallocHost(&out, max_batch * sizeof(uint32_t)));
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    std::mt19937 rng(29);
    for (int n : {1, 1024, max_batch}) {
        std::vector<uint32_t> expected(n);
        for (int i = 0; i < n; ++i) {
            expected[i] = i % 2 == 0 ? rng() % blobs : missing;
            queries[i] = keys[expected[i] == missing ? blobs + i / 2 : expected[i]];
        }
        const auto in_bytes = n * sizeof(Key), out_bytes = n * sizeof(uint32_t);
        auto validate = [&] { if (!std::equal(expected.begin(), expected.end(), out)) std::exit(1); };
        auto cpu = [&](const Key* input) {
            for (int i = 0; i < n; ++i) out[i] = table[find_slot(table.data(), input[i])].blob;
        };
        auto launch = [&] { lookup<<<(n + 255) / 256, 256>>>(device_table, device_keys, device_out, n); };
        auto exchange = [&](const Key* input) {
            CUDA(cudaMemcpyAsync(device_keys, input, in_bytes, cudaMemcpyHostToDevice));
            launch();
            CUDA(cudaMemcpyAsync(out, device_out, out_bytes, cudaMemcpyDeviceToHost));
            CUDA(cudaStreamSynchronize(nullptr));
        };
        const double cpu_us = median([&] { cpu(queries); }); validate();
        const double gpu_us = median([&] { exchange(queries); }); validate();
        std::vector<float> resident;
        for (int i = 0; i < 24; ++i) {
            CUDA(cudaEventRecord(start)); launch(); CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
            float ms;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            if (i >= 3) resident.push_back(ms * 1000);
        }
        std::sort(resident.begin(), resident.end());
        std::printf("%d binary cpu=%.3f gpu_resident=%.3f gpu_roundtrip=%.3f us\n",
                    n, cpu_us, resident[resident.size() / 2], gpu_us);
        auto measure = [&]<bool Base80>() {
            constexpr int width = Base80 ? 41 : 43;
            auto chars = alphabet(Base80);
            int digits[128];
            std::fill_n(digits, 128, -1);
            for (int i = 0; i < int(chars.size()); ++i) digits[chars[i] - 0x900] = i;
            std::vector<uint16_t> encoded(n * width);
            for (int i = 0; i < n; ++i) encode(queries[i], chars, encoded.data() + i * width);
            auto parse = [&] {
                for (int i = 0; i < n; ++i)
                    if (!decode<Base80>(encoded.data() + i * width, digits, decoded[i])) std::exit(1);
            };
            const double decode_us = median(parse);
            for (int i = 0; i < n; ++i) if (!equal(decoded[i], queries[i])) std::exit(1);
            const double cpu_full = median([&] { parse(); cpu(decoded); }); validate();
            const double gpu_full = median([&] { parse(); exchange(decoded); }); validate();
            std::printf("%d Deva-%d decode=%.3f cpu_full=%.3f gpu_full=%.3f us\n",
                        n, Base80 ? 80 : 64, decode_us, cpu_full, gpu_full);
        };
        measure.operator()<false>();
        measure.operator()<true>();
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
    CUDA(cudaFreeHost(out)); CUDA(cudaFreeHost(decoded)); CUDA(cudaFreeHost(queries));
    CUDA(cudaFree(device_out)); CUDA(cudaFree(device_keys)); CUDA(cudaFree(device_table));
}
