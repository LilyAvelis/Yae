extern "C" __global__ void heat_rgba(const float* field, const unsigned* palette,
                                    unsigned* output, unsigned cells) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    unsigned level = unsigned(fminf(fmaxf(field[i], 0.0f), 1.0f) * 255.0f);
    output[i] = palette[level];
}
