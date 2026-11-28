// Shared Number Atlas helpers (Montgomery arithmetic and DIF/DIT NTT passes)
// are supplied before this unit. Pair z maps directly onto forest product
// layout: width*groups == 2*leafcap, with one set of roots for every pair.
struct ForestNttPair {
    unsigned index, a_length, b_length;

    __device__ bool requires_transform() const {
        return a_length!=0 && b_length!=0;
    }
};

__device__ ForestNttPair forest_ntt_pair(const unsigned *lengths,unsigned groups,unsigned leafcap) {
    unsigned pair=blockIdx.z;
    unsigned forest=pair>>(__ffs(groups)-1);
    unsigned group=pair&(groups-1);
    const unsigned *used=lengths+(unsigned long long)forest*leafcap+2*group;
    return {pair,used[0],used[1]};
}

extern "C" __global__ void forest_ntt_load(
        const unsigned *input,const unsigned *lengths,unsigned *ntt_values,
        unsigned width,unsigned groups,unsigned leafcap) {
    ForestNttPair pair=forest_ntt_pair(lengths,groups,leafcap);
    if (!pair.requires_transform()) return;
    unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    if (index>=width) return;
    unsigned side=blockIdx.y/2;
    const unsigned *source=input+(unsigned long long)pair.index*width+side*(width/2);
    unsigned length=side ? pair.b_length:pair.a_length;
    unsigned digit=index<length ? source[index]:0;
    unsigned *target=ntt_values+((unsigned long long)pair.index*4+blockIdx.y)*width;
    target[index]=(blockIdx.y&1)==0 ? mont<P1>(digit,0x45dddde3u)
                                    : mont<P2>(digit,0x392f6852u);
}

template<bool INVERSE> __device__ const unsigned *forest_ntt_table(const unsigned *tables,unsigned width) {
    unsigned table=INVERSE ? 2+blockIdx.y:(blockIdx.y&1);
    return tables+(unsigned long long)table*(width/2);
}

template<bool INVERSE> __device__ void forest_ntt_stage(
        unsigned *ntt_values,const unsigned *tables,const unsigned *lengths,
        unsigned width,unsigned groups,unsigned leafcap,unsigned half,unsigned k) {
    ForestNttPair pair=forest_ntt_pair(lengths,groups,leafcap);
    if (!pair.requires_transform()) return;
    unsigned *values=ntt_values+((unsigned long long)pair.index*4+blockIdx.y)*width;
    const unsigned *table=forest_ntt_table<INVERSE>(tables,width);
    if ((blockIdx.y&1)==0) global_stage<P1,INVERSE>(values,table,width,half,k);
    else global_stage<P2,INVERSE>(values,table,width,half,k);
}

extern "C" __global__ void forest_ntt_forward(
        unsigned *ntt_values,const unsigned *tables,const unsigned *lengths,
        unsigned width,unsigned groups,unsigned leafcap,unsigned half,unsigned k) {
    forest_ntt_stage<false>(ntt_values,tables,lengths,width,groups,leafcap,half,k);
}

extern "C" __global__ void forest_ntt_inverse(
        unsigned *ntt_values,const unsigned *tables,const unsigned *lengths,
        unsigned width,unsigned groups,unsigned leafcap,unsigned half,unsigned k) {
    forest_ntt_stage<true>(ntt_values,tables,lengths,width,groups,leafcap,half,k);
}

template<bool INVERSE> __device__ void forest_ntt_local(
        unsigned *ntt_values,const unsigned *tables,const unsigned *lengths,
        unsigned width,unsigned groups,unsigned leafcap,unsigned tile,unsigned stride_log) {
    ForestNttPair pair=forest_ntt_pair(lengths,groups,leafcap);
    if (!pair.requires_transform()) return;
    unsigned *values=ntt_values+((unsigned long long)pair.index*4+blockIdx.y)*width;
    const unsigned *rhs=INVERSE ? values+2*width:values;
    const unsigned *table=forest_ntt_table<INVERSE>(tables,width);
    if ((blockIdx.y&1)==0) local_stages<P1,INVERSE>(values,rhs,table,width,tile,stride_log);
    else local_stages<P2,INVERSE>(values,rhs,table,width,tile,stride_log);
}

extern "C" __global__ void forest_ntt_forward_local(
        unsigned *ntt_values,const unsigned *tables,const unsigned *lengths,
        unsigned width,unsigned groups,unsigned leafcap,unsigned tile,unsigned stride_log) {
    forest_ntt_local<false>(ntt_values,tables,lengths,width,groups,leafcap,tile,stride_log);
}

extern "C" __global__ void forest_ntt_inverse_local(
        unsigned *ntt_values,const unsigned *tables,const unsigned *lengths,
        unsigned width,unsigned groups,unsigned leafcap,unsigned tile,unsigned stride_log) {
    forest_ntt_local<true>(ntt_values,tables,lengths,width,groups,leafcap,tile,stride_log);
}

extern "C" __global__ void forest_ntt_crt(
        const unsigned *input,const unsigned *lengths,const unsigned *ntt_values,
        unsigned long long *coefficients,unsigned width,unsigned groups,unsigned leafcap,
        unsigned inv1,unsigned inv2) {
    ForestNttPair pair=forest_ntt_pair(lengths,groups,leafcap);
    unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    if (index>=pair.a_length+pair.b_length) return;
    unsigned long long offset=(unsigned long long)pair.index*width;
    if (!pair.requires_transform()) {
        // A missing leaf stands for the multiplicative identity.
        coefficients[offset+index]=input[offset+index+(pair.a_length ? 0:width/2)];
        return;
    }
    const unsigned *values=ntt_values+4*offset;
    unsigned a=mont<P1>(values[index],inv1);
    unsigned b=mont<P2>(values[width+index],inv2);
    unsigned high=mont<P1>(difference<P1>(a,b),671088619u);
    // Each coefficient is at most (width/2)*(2^16-1)^2. The supported
    // transform width <= 2^26 bounds it well below P1*P2.
    coefficients[offset+index]=b+(unsigned long long)P2*high;
}

extern "C" __global__ void forest_ntt_carry(
        const unsigned long long *coefficients,const unsigned *old_lengths,
        unsigned *out,unsigned *new_lengths,unsigned input_width,
        unsigned groups,unsigned leafcap,unsigned batch,unsigned *scratch_status) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned forest=i>>(__ffs(groups)-1);
    if (forest>=batch) return;
    unsigned group=i&(groups-1);
    unsigned width=2*input_width;
    unsigned long long start=(unsigned long long)i*width;
    const unsigned *used=old_lengths+(unsigned long long)forest*leafcap+2*group;
    unsigned bound=used[0]+used[1];
    unsigned length=0;
    unsigned long long carry=0;
    for (unsigned digit=0;digit<bound;++digit) {
        unsigned long long value=coefficients[start+digit]+carry;
        unsigned low=(unsigned)value&65535u;
        out[start+digit]=low;
        if (low) length=digit+1;
        carry=value>>16;
    }
    if (carry) atomicCAS(scratch_status+forest,0u,4u);
    new_lengths[(unsigned long long)forest*leafcap+group]=length;
}

extern "C" __global__ void forest_ntt_carry_cta(
        const unsigned long long *coefficients,const unsigned *old_lengths,
        unsigned *out,unsigned *new_lengths,unsigned input_width,
        unsigned groups,unsigned leafcap,unsigned batch,unsigned *scratch_status) {
    // Launch one block per pair with a power-of-two block size of at most 256.
    __shared__ unsigned long long tails[256];
    __shared__ unsigned tags[256];
    unsigned pair=blockIdx.x;
    unsigned forest=pair>>(__ffs(groups)-1);
    if (forest>=batch) return;
    unsigned group=pair&(groups-1);
    unsigned lane=threadIdx.x;
    unsigned width=2*input_width;
    unsigned long long start=(unsigned long long)pair*width;
    const unsigned long long *source=coefficients+start;
    unsigned *target=out+start;
    unsigned long long lens=(unsigned long long)forest*leafcap;
    const unsigned *used=old_lengths+lens+2*group;
    unsigned bound=used[0]+used[1];
    if (!used[0] || !used[1]) {
        // The CRT path emits the remaining operand's already normalized digits.
        for (unsigned i=lane;i<bound;i+=blockDim.x) target[i]=(unsigned)source[i];
        if (lane==0) new_lengths[lens+group]=bound;
        return;
    }
    unsigned chunk=max(4u,(bound+blockDim.x-1)/blockDim.x);
    unsigned first=lane*chunk;
    unsigned end=min(first+chunk,bound);
    unsigned long long local=0, lower=0;
    bool upper_ones=true;
    for (unsigned i=first;i<end;++i) {
        unsigned long long value=source[i]+local;
        unsigned digit=(unsigned)value&65535u;
        target[i]=digit;
        local=value>>16;
        unsigned offset=i-first;
        if (offset<4) lower|=(unsigned long long)digit<<(16*offset);
        else upper_ones &= digit==65535u;
    }
    tails[lane]=local;
    __syncthreads();

    // If an incoming carry propagates through the entire chunk, its outgoing
    // carry increments by one. With the previous chunk's zero-input tail, the
    // increment transfer becomes constant zero, constant one, or identity.
    unsigned long long threshold=upper_ones && lower!=0 ? 0ull-lower:~0ull;
    unsigned long long prior_tail=lane ? tails[lane-1]:0;
    unsigned tag=0;
    if (threshold<=prior_tail) tag=2*lane+3;
    else if (!lane || threshold>prior_tail+1) tag=2*lane+2;
    tags[lane]=tag;
    __syncthreads();
    for (unsigned distance=1;distance<blockDim.x;distance*=2) {
        unsigned from=lane<distance ? 0:tags[lane-distance];
        __syncthreads();
        tag=max(tag,from);
        tags[lane]=tag;
        __syncthreads();
    }

    unsigned long long incoming=lane ? prior_tail+(tags[lane-1]&1u):0;
    // Preserve the prefix tags until every chunk has read its predecessor.
    __syncthreads();
    for (unsigned i=first;i<end && incoming;++i) {
        unsigned long long value=target[i]+incoming;
        target[i]=(unsigned)value&65535u;
        incoming=value>>16;
    }
    // The final (possibly shorter) chunk computes its overflow directly.
    if (first<end && end==bound && local+incoming!=0)
        atomicCAS(scratch_status+forest,0u,4u);
    unsigned length=end;
    while (length>first && target[length-1]==0) --length;
    tags[lane]=length>first ? length:0;
    __syncthreads();
    for (unsigned distance=blockDim.x/2;distance;distance/=2) {
        if (lane<distance) tags[lane]=max(tags[lane],tags[lane+distance]);
        __syncthreads();
    }
    if (lane==0) new_lengths[lens+group]=tags[0];
}
