__device__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

enum LinkError { BadSymbol = 1, Duplicate = 2, Unresolved = 4, BadOpcode = 8 };

extern "C" __global__ void clear_symbols(unsigned long long *table,
                                         unsigned *summary, unsigned capacity) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < capacity) table[i] = 0;
    if (i == 0) summary[0] = summary[1] = 0;
}

extern "C" __global__ void index_exports(const uint4 *objects,
                                        unsigned long long *table, unsigned *summary,
                                        unsigned count, unsigned mask) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned id = objects[i].x;
    if (id == 0) {
        atomicOr(summary, BadSymbol);
        return;
    }
    unsigned slot = mix(id) & mask;
    const unsigned long long entry = (static_cast<unsigned long long>(id) << 32) | i;
    // The host reserves at least two table slots per export.
    for (unsigned probe = 0; probe <= mask; ++probe) {
        const auto previous = atomicCAS(table + slot, 0ULL, entry);
        if (previous == 0) return;
        if (static_cast<unsigned>(previous >> 32) == id) {
            atomicOr(summary, Duplicate);
            return;
        }
        slot = (slot + 1) & mask;
    }
    atomicOr(summary, BadSymbol);
}

__device__ unsigned resolve(const unsigned long long *table, unsigned id, unsigned mask) {
    if (id == 0) return ~0U;
    unsigned slot = mix(id) & mask;
    for (unsigned probe = 0; probe <= mask; ++probe) {
        const auto entry = table[slot];
        if (entry == 0) break;
        if (static_cast<unsigned>(entry >> 32) == id) return static_cast<unsigned>(entry);
        slot = (slot + 1) & mask;
    }
    return ~0U;
}

extern "C" __global__ void patch_imports(const uint4 *objects,
                                        const unsigned long long *table, uint2 *links,
                                        unsigned *summary, unsigned count, unsigned mask) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint4 obj = objects[i];
    const unsigned left = resolve(table, obj.y, mask);
    const unsigned right = resolve(table, obj.z, mask);
    if (left == ~0U || right == ~0U) atomicOr(summary, Unresolved);
    if (obj.w > 2) atomicOr(summary, BadOpcode);
    links[i] = make_uint2(left, right);
}

extern "C" __global__ void execute_tick(const uint4 *objects, const uint2 *links,
                                        const unsigned *state, unsigned *next,
                                        const unsigned *summary, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || summary[0] != 0) return;
    const uint2 edge = links[i];
    const unsigned a = state[edge.x], b = state[edge.y], v = state[i];
    switch (objects[i].w) {
        case 0: next[i] = v + a + b; break;
        case 1: next[i] = v ^ (a + b * 17U); break;
        case 2: next[i] = (v + a) * 3U - b; break;
    }
}

extern "C" __global__ void digest_state(const unsigned *state,
                                        unsigned *summary, unsigned count) {
    if (summary[0] != 0) return;
    __shared__ unsigned partial[256];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    partial[threadIdx.x] = i < count ? mix(i ^ state[i]) : 0;
    for (unsigned stride = 128; stride > 0; stride >>= 1) {
        __syncthreads();
        if (threadIdx.x < stride) partial[threadIdx.x] ^= partial[threadIdx.x + stride];
    }
    if (threadIdx.x == 0) atomicXor(summary + 1, partial[0]);
}
