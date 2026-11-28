extern "C" __global__ void add_layers(const unsigned char* a, const unsigned char* b,
                                      unsigned short* sum, unsigned int count) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) sum[i] = static_cast<unsigned short>(a[i] + b[i]);
}

extern "C" __global__ void make_preview(const unsigned short* sum, unsigned char* pixels,
                                        unsigned int count) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) pixels[i] = static_cast<unsigned char>(sum[i] >> 1);
}

extern "C" __global__ void add_and_preview(const unsigned char* a, const unsigned char* b,
                                           unsigned char* pixels, unsigned int count) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) pixels[i] = static_cast<unsigned char>((a[i] + b[i]) >> 1);
}

extern "C" __global__ void add_residual(float* product, const float* residual, unsigned int count) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) product[i] += residual[i];
}
