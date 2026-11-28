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
