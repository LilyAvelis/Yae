extern "C" __global__ void heat_fft_weights(
        const double *squared_sines, float *weights, unsigned n, int steps) {
    unsigned x=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned y=blockIdx.y*blockDim.y+threadIdx.y;
    unsigned pitch=n/2+1;
    if (x>=pitch || y>=n) return;
    double base=1.0-0.5*(squared_sines[x]+squared_sines[y]);
    weights[y*pitch+x]=(float)(pow(base,steps)/((double)n*n));
}

extern "C" __global__ void heat_fft_apply(float2 *spectrum,const float *weights,unsigned count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    float2 value=spectrum[i];
    float gain=weights[i];
    spectrum[i]=make_float2(value.x*gain,value.y*gain);
}
