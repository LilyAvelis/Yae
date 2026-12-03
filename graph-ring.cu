constexpr unsigned ring_n = 1024, ring_mask = ring_n - 1, ring_rows = 4;

extern "C" __global__ void ring_make_index(const unsigned* index, unsigned* doubled,
                                          unsigned char* compact) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned d = index[i];
    doubled[i] = doubled[i + ring_n] = d;
    compact[i] = compact[i + ring_n] = (unsigned char)d;
}

extern "C" __global__ void ring_cache(const unsigned* index, const unsigned* sources,
                                    unsigned* matrix) {
    for (unsigned row = 0; row < ring_rows; ++row) {
        unsigned job = blockIdx.x * ring_rows + row, source = sources[job];
        for (unsigned v = threadIdx.x; v < ring_n; v += blockDim.x)
            matrix[job * ring_n + v] = index[(v - source) & ring_mask];
    }
}

extern "C" __global__ void ring_doubled(const unsigned* index, const unsigned* sources,
                                       unsigned* matrix) {
    for (unsigned row = 0; row < ring_rows; ++row) {
        unsigned job = blockIdx.x * ring_rows + row;
        const unsigned* first = index + ((0u - sources[job]) & ring_mask);
        for (unsigned v = threadIdx.x; v < ring_n; v += blockDim.x)
            matrix[job * ring_n + v] = first[v];
    }
}

extern "C" __global__ void ring_shared(const unsigned* index, const unsigned* sources,
                                      unsigned* matrix) {
    __shared__ unsigned table[2 * ring_n];
    for (unsigned v = threadIdx.x; v < ring_n; v += blockDim.x)
        table[v] = table[v + ring_n] = index[v];
    __syncthreads();
    for (unsigned row = 0; row < ring_rows; ++row) {
        unsigned job = blockIdx.x * ring_rows + row;
        const unsigned* first = table + ((0u - sources[job]) & ring_mask);
        for (unsigned v = threadIdx.x; v < ring_n; v += blockDim.x)
            matrix[job * ring_n + v] = first[v];
    }
}

extern "C" __global__ void ring_pack_bytes(const unsigned char* index, const unsigned* sources,
                                          unsigned* packed) {
    for (unsigned row = 0; row < ring_rows; ++row) {
        unsigned job = blockIdx.x * ring_rows + row;
        const unsigned char* first = index + ((0u - sources[job]) & ring_mask);
        unsigned v = threadIdx.x * 4;
        // The starting index need not be aligned. The output word always is.
        packed[job * (ring_n / 4) + threadIdx.x] =
            unsigned(first[v]) | (unsigned(first[v + 1]) << 8)
            | (unsigned(first[v + 2]) << 16) | (unsigned(first[v + 3]) << 24);
    }
}

template<bool FromIndex>
__device__ void count_targets(const unsigned* input, const unsigned* sources,
                              const unsigned char* selected, const unsigned* radii, unsigned* counts) {
    unsigned job = blockIdx.x, source = sources[job], hits = 0;
    unsigned radius = radii[job];
    for (unsigned v = threadIdx.x; v < ring_n; v += blockDim.x) {
        unsigned at = FromIndex ? (v - source) & ring_mask : job * ring_n + v;
        hits += selected[v] != 0 && input[at] <= radius;
    }
    for (unsigned step = 16; step > 0; step >>= 1)
        hits += __shfl_down_sync(0xffffffff, hits, step);
    __shared__ unsigned warp_hits[8];
    if (threadIdx.x % 32 == 0) warp_hits[threadIdx.x / 32] = hits;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned total = 0;
        for (unsigned i = 0; i < 8; ++i) total += warp_hits[i];
        counts[job] = total;
    }
}

extern "C" __global__ void ring_count_index(const unsigned* input, const unsigned* sources,
                                           const unsigned char* selected, const unsigned* radii,
                                           unsigned* counts) {
    count_targets<true>(input, sources, selected, radii, counts);
}

extern "C" __global__ void ring_count_matrix(const unsigned* input, const unsigned* sources,
                                            const unsigned char* selected, const unsigned* radii,
                                            unsigned* counts) {
    count_targets<false>(input, sources, selected, radii, counts);
}
