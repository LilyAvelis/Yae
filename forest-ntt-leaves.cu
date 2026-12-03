// Parallel packing of a prime-exponent vector into radix-2^16 product leaves.
// One row describes one forest. The host must launch the following kernels in
// order on one stream, all with block=(256,1,1) and grid.y=batch:
//  1. forest_leaf_clear(lengths,status,leafcap,batch), x=ceil(leafcap/256)
//  2. forest_leaf_count(exponents,n,offsets,tile_sums,status), x=tiles
//  3. forest_leaf_offsets(tile_sums,tile_offsets,status,tiles,leafcap), x=1
//  4. forest_leaf_emit(exponents,n,offsets,tile_offsets,values,lengths,leafcap,status), x=tiles
// tiles=ceil((n+1)/256). offsets has batch*(n+1) u64 words; tile_sums and
// tile_offsets each have batch*tiles u64 words. values has batch*2*leafcap
// u32 digits; lengths has batch*leafcap entries; status has batch entries.
// Status bits: 1 invalid exponents, 2 insufficient leaf capacity. Kernels 2
// and 3 set status before kernel 4 writes any values. Inputs are prime-indexed
// exponent vectors: nonzero entries must denote primes, exponents <= n, and
// positions 0 and 1 must be zero. Prime validity is guaranteed by the producer.

extern "C" __global__ void forest_leaf_clear(unsigned* lengths,unsigned* status,
                                             unsigned leafcap,unsigned batch) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned forest=blockIdx.y;
    if(forest>=batch)return;
    if(i<leafcap)lengths[(unsigned long long)forest*leafcap+i]=0;
    if(i==0)status[forest]=0;
}

__device__ __forceinline__ unsigned forest_leaf_power(unsigned p,unsigned* k) {
    unsigned word=1, power=0, limit=0xffffffffu/p;
    while(word<=limit) {word*=p; ++power;}
    *k=power;
    return word;
}

template<bool odd_only>
__device__ __forceinline__ void forest_count_leaves(const unsigned* exponents,unsigned n,
    unsigned long long* offsets,unsigned long long* tile_sums,unsigned* status) {
    __shared__ unsigned long long scan[256];
    unsigned lane=threadIdx.x, p=blockIdx.x*256u+lane, forest=blockIdx.y;
    unsigned long long stride=(unsigned long long)n+1u;
    unsigned tiles=(unsigned)((stride+255u)/256u);
    unsigned long long count=0;
    if((unsigned long long)p<stride) {
        unsigned e=exponents[(unsigned long long)forest*stride+p];
        if((p<2u && e) || e>n) atomicOr(status+forest,1u);
        if(p>=(odd_only?3u:2u) && e && e<=n) {
            unsigned k; forest_leaf_power(p,&k);
            count=((unsigned long long)e+k-1u)/k;
        }
    }
    scan[lane]=count; __syncthreads();
    for(unsigned shift=1;shift<256u;shift*=2u) {
        unsigned long long left=lane>=shift?scan[lane-shift]:0u;
        unsigned long long current=scan[lane]; __syncthreads();
        scan[lane]=current+left; __syncthreads();
    }
    if((unsigned long long)p<stride) offsets[(unsigned long long)forest*stride+p]=scan[lane]-count;
    if(lane==255u)tile_sums[(unsigned long long)forest*tiles+blockIdx.x]=scan[lane];
}

extern "C" __global__ void forest_leaf_count(const unsigned* exponents,unsigned n,
    unsigned long long* offsets,unsigned long long* tile_sums,unsigned* status) {
    forest_count_leaves<false>(exponents,n,offsets,tile_sums,status);
}

extern "C" __global__ void forest_leaf_count_odd(const unsigned* exponents,unsigned n,
    unsigned long long* offsets,unsigned long long* tile_sums,unsigned* status) {
    forest_count_leaves<true>(exponents,n,offsets,tile_sums,status);
}

extern "C" __global__ void forest_leaf_offsets(const unsigned long long* tile_sums,
                                                 unsigned long long* tile_offsets,
                                                 unsigned* status,unsigned tiles,
                                                 unsigned leafcap) {
    __shared__ unsigned long long scan[256];
    __shared__ unsigned long long carry;
    unsigned lane=threadIdx.x, forest=blockIdx.y;
    unsigned long long row=(unsigned long long)forest*tiles;
    if(lane==0)carry=0; __syncthreads();
    for(unsigned base=0;base<tiles;base+=256u) {
        unsigned i=base+lane;
        unsigned long long count=i<tiles?tile_sums[row+i]:0u;
        scan[lane]=count; __syncthreads();
        for(unsigned shift=1;shift<256u;shift*=2u) {
            unsigned long long left=lane>=shift?scan[lane-shift]:0u;
            unsigned long long current=scan[lane]; __syncthreads();
            scan[lane]=current+left; __syncthreads();
        }
        unsigned long long previous=carry;
        if(i<tiles)tile_offsets[row+i]=previous+scan[lane]-count;
        __syncthreads();
        if(lane==0)carry=previous+scan[255];
        __syncthreads();
    }
    if(lane==0 && carry>leafcap)atomicOr(status+forest,2u);
}

template<bool odd_only>
__device__ __forceinline__ void forest_emit_leaves(const unsigned* exponents,unsigned n,
    const unsigned long long* offsets,const unsigned long long* tile_offsets,
    unsigned* values,unsigned* lengths,unsigned leafcap,const unsigned* status) {
    unsigned lane=threadIdx.x, p=blockIdx.x*256u+lane, forest=blockIdx.y;
    unsigned long long stride=(unsigned long long)n+1u;
    if(status[forest] || p<(odd_only?3u:2u) || (unsigned long long)p>=stride)return;
    unsigned e=exponents[(unsigned long long)forest*stride+p];
    if(!e)return;
    unsigned tiles=(unsigned)((stride+255u)/256u), k;
    unsigned full=forest_leaf_power(p,&k);
    unsigned long long out=tile_offsets[(unsigned long long)forest*tiles+blockIdx.x]
                          +offsets[(unsigned long long)forest*stride+p];
    unsigned copies=e/k, remainder=e%k;
    unsigned* digits=values+(unsigned long long)forest*2u*leafcap;
    unsigned* sizes=lengths+(unsigned long long)forest*leafcap;
    for(unsigned i=0;i<copies;++i) {
        unsigned long long at=out+i;
        if(at>=leafcap)return; // Defensive; status was checked before emission.
        digits[2u*at]=full&65535u; digits[2u*at+1u]=full>>16;
        sizes[at]=full>>16?2u:1u;
    }
    if(remainder) {
        unsigned word=1;
        for(unsigned i=0;i<remainder;++i)word*=p;
        unsigned long long at=out+copies;
        if(at>=leafcap)return;
        digits[2u*at]=word&65535u; digits[2u*at+1u]=word>>16;
        sizes[at]=word>>16?2u:1u;
    }
}

extern "C" __global__ void forest_leaf_emit(const unsigned* exponents,unsigned n,
    const unsigned long long* offsets,const unsigned long long* tile_offsets,
    unsigned* values,unsigned* lengths,unsigned leafcap,const unsigned* status) {
    forest_emit_leaves<false>(exponents,n,offsets,tile_offsets,values,lengths,leafcap,status);
}

extern "C" __global__ void forest_leaf_emit_odd(const unsigned* exponents,unsigned n,
    const unsigned long long* offsets,const unsigned long long* tile_offsets,
    unsigned* values,unsigned* lengths,unsigned leafcap,const unsigned* status) {
    forest_emit_leaves<true>(exponents,n,offsets,tile_offsets,values,lengths,leafcap,status);
}
