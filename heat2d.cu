template <bool tiled>
__device__ __forceinline__ unsigned index_of(unsigned x, unsigned y, unsigned shift) {
    if (tiled) {
        unsigned tile = ((y >> 3) << (shift - 5)) + (x >> 5);
        return (tile << 8) + ((y & 7) << 5) + (x & 31);
    }
    return (y << shift) + x;
}

template <bool tiled>
__device__ __forceinline__ void step(
    const float* src, float* dst, unsigned shift, int fused, float threshold, unsigned* count
) {
    // Power-of-two squares of width >= 32 fill all lanes of the launch.
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned mask = (1u << shift) - 1;
    unsigned x = i & mask;
    unsigned y = i >> shift;
    if (tiled) {
        unsigned tile = i >> 8;
        x = ((tile & (mask >> 5)) << 5) + (i & 31);
        y = ((tile >> (shift - 5)) << 3) + ((i >> 5) & 7);
    }
    float neighbors =
        src[index_of<tiled>((x - 1) & mask, y, shift)] +
        src[index_of<tiled>((x + 1) & mask, y, shift)] +
        src[index_of<tiled>(x, (y - 1) & mask, shift)] +
        src[index_of<tiled>(x, (y + 1) & mask, shift)];
    float value = 0.5f * src[i] + 0.125f * neighbors;
    dst[i] = value;
    if (fused) {
        unsigned total = __syncthreads_count(value > threshold);
        if (threadIdx.x == 0 && total) atomicAdd(count, total);
    }
}

extern "C" __global__ void heat_linear(const float* src, float* dst, unsigned shift, int fused, float threshold, unsigned* count) {
    step<false>(src, dst, shift, fused, threshold, count);
}

extern "C" __global__ void heat_tiled(const float* src, float* dst, unsigned shift, int fused, float threshold, unsigned* count) {
    step<true>(src, dst, shift, fused, threshold, count);
}

extern "C" __global__ void count_above(const float* field, unsigned size, float threshold, unsigned* count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned total = __syncthreads_count(i < size && field[i] > threshold);
    if (threadIdx.x == 0 && total) atomicAdd(count, total);
}

// The tile keeps exactly the halo needed for this group of up to eight steps.
// Each step shrinks the valid square by one cell on every side.
extern "C" __global__ void heat_time_tile(const float* src, float* dst, unsigned shift, unsigned steps) {
    __shared__ float first[32 * 32], second[32 * 32];
    const unsigned pitch = 16 + 2 * steps;
    const unsigned mask = (1u << shift) - 1;
    const unsigned x0 = blockIdx.x * 16, y0 = blockIdx.y * 16;
    for (unsigned i = threadIdx.x; i < pitch * pitch; i += blockDim.x) {
        const unsigned x = (x0 + i % pitch - steps) & mask;
        const unsigned y = (y0 + i / pitch - steps) & mask;
        first[i] = src[(y << shift) + x];
    }
    __syncthreads();
    float* current = first;
    float* next = second;
    for (unsigned step = 1; step <= steps; ++step) {
        const unsigned side = pitch - 2 * step;
        for (unsigned i = threadIdx.x; i < side * side; i += blockDim.x) {
            const unsigned at = (i / side + step) * pitch + i % side + step;
            const float neighbors = current[at - 1] + current[at + 1]
                + current[at - pitch] + current[at + pitch];
            next[at] = 0.5f * current[at] + 0.125f * neighbors;
        }
        __syncthreads();
        float* previous = current;
        current = next;
        next = previous;
    }
    const unsigned x = threadIdx.x % 16, y = threadIdx.x / 16;
    dst[((y0 + y) << shift) + x0 + x] = current[(y + steps) * pitch + x + steps];
}
