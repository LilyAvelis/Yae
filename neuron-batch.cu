// One shared atlas per layer; activations are separate columns for each sample.
extern "C" __global__ void atlas_batch(const float* weights,const float* input,float* output,
                                        unsigned sources,unsigned destinations,unsigned stride,unsigned batch) {
 unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
 if(index>=destinations*batch)return;
 unsigned sample=index/destinations,destination=index%destinations;
 float value=0;
 for(unsigned s=0;s<sources;++s)value+=input[(unsigned long long)sample*sources+s]*weights[(unsigned long long)s*stride+1+destination];
 output[index]=value>0?value:0;
}
extern "C" __global__ void batch_relu(float* data,unsigned count){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)data[i]=data[i]>0?data[i]:0;
}
