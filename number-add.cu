// (g,p) encodes carry-out g | (p & carry-in); composition is associative.
__device__ __forceinline__ unsigned combine(unsigned left, unsigned right) {
    return ((right & 1u) | ((right >> 1u) & (left & 1u))) |
           ((((right >> 1u) & (left >> 1u)) & 1u) << 1u);
}
// Inclusive scan of one 256-limb tile. All lanes, including padding, participate.
__device__ __forceinline__ unsigned tile_scan(unsigned value, unsigned* warp_totals) {
    unsigned lane=threadIdx.x & 31u, warp=threadIdx.x >> 5u;
    for(unsigned offset=1;offset<32;offset*=2) {
        unsigned prior=__shfl_up_sync(0xffffffffu,value,offset);
        if(lane>=offset)value=combine(prior,value);
    }
    if(lane==31)warp_totals[warp]=value;
    __syncthreads();
    if(warp==0) {
        unsigned t=lane<8?warp_totals[lane]:2u;
        for(unsigned offset=1;offset<32;offset*=2) {
            unsigned prior=__shfl_up_sync(0xffffffffu,t,offset);
            if(lane>=offset)t=combine(prior,t);
        }
        if(lane<8)warp_totals[lane]=t;
    }
    __syncthreads();
    return warp?combine(warp_totals[warp-1],value):value;
}
extern "C" __global__ void reduce_tiles(const unsigned long long* a,const unsigned long long* b,
                                        unsigned* blocks,unsigned n) {
    __shared__ unsigned totals[8];
    unsigned i=blockIdx.x*256u+threadIdx.x;
    unsigned state=2u;
    if(i<n){unsigned long long x=a[i]+b[i];state=(x<a[i])|((x==~0ULL)<<1);}
    unsigned prefix=tile_scan(state,totals);
    if(threadIdx.x==255)blocks[blockIdx.x]=prefix;
}
extern "C" __global__ void scan_states(const unsigned* in,unsigned* out,unsigned* blocks,unsigned n) {
    __shared__ unsigned totals[8];
    unsigned i=blockIdx.x*256u+threadIdx.x;
    unsigned prefix=tile_scan(i<n?in[i]:2u,totals);
    if(i<n)out[i]=prefix;
    if(threadIdx.x==255)blocks[blockIdx.x]=prefix;
}
extern "C" __global__ void apply_blocks(unsigned* values,const unsigned* parents,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x, b=i/256u;
    if(i<n && b>0)values[i]=combine(parents[b-1],values[i]);
}
extern "C" __global__ void finish_add(const unsigned long long* a,const unsigned long long* b,
                                       const unsigned* tile_prefix,unsigned long long* out,unsigned n) {
    __shared__ unsigned totals[8];
    unsigned i=blockIdx.x*256u+threadIdx.x, lane=threadIdx.x&31u;
    unsigned long long sum=0; unsigned state=2u;
    if(i<n){sum=a[i]+b[i];state=(sum<a[i])|((sum==~0ULL)<<1);}
    unsigned inclusive=tile_scan(state,totals);
    unsigned previous=__shfl_up_sync(0xffffffffu,inclusive,1);
    unsigned prior_tile=blockIdx.x?tile_prefix[blockIdx.x-1]:2u;
    unsigned before=threadIdx.x==0?prior_tile:combine(prior_tile,previous);
    // At each warp boundary shfl_up cannot cross warps; use scanned warp totals.
    if(lane==0 && threadIdx.x!=0)before=combine(prior_tile,totals[(threadIdx.x>>5)-1]);
    if(i<n)out[i]=sum+(before&1u);
    if(i==n-1)out[n]=combine(prior_tile,inclusive)&1u;
}
// Alternative: materialize raw limb sums and one generate-carry bit per limb.
// This trades an additional large write for avoiding the second read of both inputs.
extern "C" __global__ void reduce_tiles_saved(const unsigned long long* a,const unsigned long long* b,
        unsigned long long* sums,unsigned* generate,unsigned* blocks,unsigned n) {
    __shared__ unsigned totals[8];
    unsigned i=blockIdx.x*256u+threadIdx.x, lane=threadIdx.x&31u;
    unsigned long long sum=0; unsigned g=0, state=2u;
    if(i<n){sum=a[i]+b[i];g=sum<a[i];sums[i]=sum;state=g|((sum==~0ULL)<<1);}
    unsigned bits=__ballot_sync(0xffffffffu,g!=0);
    if(lane==0 && i<n)generate[i/32u]=bits;
    unsigned prefix=tile_scan(state,totals);
    if(threadIdx.x==255)blocks[blockIdx.x]=prefix;
}
extern "C" __global__ void finish_add_saved(const unsigned long long* sums,const unsigned* generate,
        const unsigned* tile_prefix,unsigned long long* out,unsigned n) {
    __shared__ unsigned totals[8];
    unsigned i=blockIdx.x*256u+threadIdx.x,lane=threadIdx.x&31u;
    unsigned long long sum=0;unsigned state=2u;
    if(i<n){sum=sums[i];unsigned g=(generate[i/32u]>>lane)&1u;state=g|((sum==~0ULL)<<1);}
    unsigned inclusive=tile_scan(state,totals);
    unsigned previous=__shfl_up_sync(0xffffffffu,inclusive,1);
    unsigned prior_tile=blockIdx.x?tile_prefix[blockIdx.x-1]:2u;
    unsigned before=threadIdx.x==0?prior_tile:combine(prior_tile,previous);
    if(lane==0 && threadIdx.x!=0)before=combine(prior_tile,totals[(threadIdx.x>>5)-1]);
    if(i<n)out[i]=sum+(before&1u);
    if(i==n-1)out[n]=combine(prior_tile,inclusive)&1u;
}
