// Each CUDA thread evaluates the Yae rule for 32 adjacent binary pixels.
extern "C" __global__ void field_step(const unsigned int* previous, unsigned int* next,
                                     unsigned int stride, unsigned int height) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= stride || y >= height) return;

    const unsigned int row = y * stride;
    const unsigned int center = previous[row + x];
    const unsigned int before = previous[row + (x ? x - 1 : stride - 1)];
    const unsigned int after = previous[row + (x + 1 == stride ? 0 : x + 1)];
    const unsigned int left = (center << 1) | (before >> 31);
    const unsigned int right = (center >> 1) | (after << 31);
    next[row + x] = YAE_EXPRESSION;
}

// Rotate a packed row by a precomputed bit offset, independent of row count.
__device__ unsigned int rotated_word(const unsigned int* row, unsigned int x,
                                    unsigned int stride, unsigned int offset) {
    const unsigned int word = offset / 32;
    const unsigned int bits = offset % 32;
    const unsigned int source = x >= word ? x - word : x + stride - word;
    if (bits == 0) return row[source];
    const unsigned int previous = source == 0 ? stride - 1 : source - 1;
    return (row[source] << bits) | (row[previous] >> (32 - bits));
}

extern "C" __global__ void field_linear_jump(const unsigned int* previous, unsigned int* next,
                                             unsigned int stride, unsigned int height,
                                             unsigned int taps, unsigned int distance) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= stride || y >= height) return;

    const unsigned int* row = previous + y * stride;
    const unsigned int width = stride * 32;
    unsigned int value = 0;
    if (taps & 4u) value ^= rotated_word(row, x, stride, distance);
    if (taps & 2u) value ^= row[x];
    if (taps & 1u) value ^= rotated_word(row, x, stride, distance == 0 ? 0 : width - distance);
    next[y * stride + x] = value;
}
