struct Step {
    unsigned int neurons, destinations;
    unsigned int input_base, input_stride;
    unsigned int weight_base, weight_stride;
    unsigned int output_base, output_stride;
};

extern "C" __global__ void seed_atlas(float* atlas, const float* input, Step first) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < first.neurons) atlas[first.input_base + i * first.input_stride] = input[i];
}

extern "C" __global__ void relu_vector(float* vector, unsigned int count) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) vector[i] = fmaxf(vector[i], 0.0f);
}

extern "C" __global__ void activate_layer(float* atlas, Step step) {
    const unsigned int j = blockIdx.x * 32 + threadIdx.x;
    const unsigned int part = threadIdx.y;
    __shared__ float partial[8][32];
    float value = 0.0f;
    if (j < step.destinations) {
        for (unsigned int i = part; i < step.neurons; i += 8) {
            const float activation = atlas[step.input_base + i * step.input_stride];
            const float weight = atlas[step.weight_base + i * step.weight_stride + j];
            value = fmaf(activation, weight, value);
        }
    }
    partial[part][threadIdx.x] = value;
    __syncthreads();
    if (part == 0 && j < step.destinations) {
        for (unsigned int i = 1; i < 8; ++i) value += partial[i][threadIdx.x];
        atlas[step.output_base + j * step.output_stride] = fmaxf(value, 0.0f);
    }
}
