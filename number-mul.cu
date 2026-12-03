#ifndef YAE_NTT_COMMON
#include "ntt-common.cuh"
#endif
constexpr unsigned CARRY_TILE=64;

extern "C" __global__ void load_digits(const unsigned char *a,const unsigned char *b,
                                       unsigned len_a,unsigned len_b,unsigned *values,unsigned n,unsigned first) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    unsigned lane=first+blockIdx.y;
    const unsigned char *src=lane<2 ? a:b;
    unsigned len=lane<2 ? len_a:len_b;
    unsigned at=2*i;
    unsigned digit=at<len ? src[at]:0;
    if(at+1<len) digit|=(unsigned)src[at+1]<<8;
    values[lane*n+i]=(lane&1)==0 ? mont<P1>(digit,0x45dddde3u)
                                             : mont<P2>(digit,0x392f6852u);
}

extern "C" __global__ void forward_stage(unsigned *values,const unsigned *tw,unsigned n,unsigned h,unsigned k,unsigned first) {
    unsigned lane=first+blockIdx.y;
    unsigned *v=values+lane*n;
    const unsigned *table=tw+(lane&1)*(n/2);
    if((lane&1)==0) global_stage<P1,false>(v,table,n,h,k);
    else global_stage<P2,false>(v,table,n,h,k);
}
extern "C" __global__ void inverse_stage(unsigned *values,const unsigned *tw,unsigned n,unsigned h,unsigned k) {
    unsigned *v=values+blockIdx.y*n;
    const unsigned *table=tw+(2+blockIdx.y)*(n/2);
    if(blockIdx.y==0) global_stage<P1,true>(v,table,n,h,k);
    else global_stage<P2,true>(v,table,n,h,k);
}

extern "C" __global__ void forward_local(unsigned *values,const unsigned *tw,unsigned n,unsigned tile,unsigned log,unsigned first) {
    unsigned lane=first+blockIdx.y;
    unsigned *v=values+lane*n;
    const unsigned *table=tw+(lane&1)*(n/2);
    if((lane&1)==0) local_stages<P1,false>(v,v,table,n,tile,log);
    else local_stages<P2,false>(v,v,table,n,tile,log);
}
extern "C" __global__ void inverse_local(unsigned *values,const unsigned *tw,unsigned n,unsigned tile,unsigned log,unsigned square) {
    unsigned *v=values+blockIdx.y*n;
    const unsigned *table=tw+(2+blockIdx.y)*(n/2);
    const unsigned *rhs=square ? v:v+2*n;
    if(blockIdx.y==0) local_stages<P1,true>(v,rhs,table,n,tile,log);
    else local_stages<P2,true>(v,rhs,table,n,tile,log);
}

extern "C" __global__ void crt(const unsigned *values,unsigned long long *coef,unsigned n,
                              unsigned count,unsigned inv1,unsigned inv2) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    unsigned a=mont<P1>(values[i],inv1);
    unsigned b=mont<P2>(values[n+i],inv2);
    // P2^-1 mod P1 = 10, encoded in Montgomery form.
    unsigned high=mont<P1>(difference<P1>(a,b),671088619u);
    coef[i]=b+(unsigned long long)P2*high;
}

extern "C" __global__ void carry_local(const unsigned long long *coef,unsigned short *digits,
                                      unsigned long long *tails,unsigned long long *thresholds,
                                      unsigned count) {
    unsigned chunk=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned start=chunk*CARRY_TILE;
    if(start>=count) return;
    unsigned end=min(start+CARRY_TILE,count);
    unsigned long long carry=0, low=0;
    bool high_full=true;
    for(unsigned i=start;i<end;++i) {
        unsigned long long sum=coef[i]+carry;
        unsigned digit=(unsigned)sum&65535u;
        digits[i]=(unsigned short)digit;
        carry=sum>>16;
        unsigned local=i-start;
        if(local<4) low|=(unsigned long long)digit<<(16*local);
        else high_full &= digit==65535u;
    }
    tails[chunk]=carry;
    // Every full chunk transfers incoming c as tail+(c>=threshold).
    // UINT64_MAX denotes an unreachable threshold. The last partial chunk's
    // outgoing carry is never consumed, so its threshold is irrelevant.
    thresholds[chunk]=high_full && low!=0 ? 0ull-low : ~0ull;
}

extern "C" __global__ void carry_prefix(const unsigned long long *tails,const unsigned long long *thresholds,
                                       unsigned *local_flags,unsigned *last_flags,unsigned chunks) {
    // A chunk's outgoing carry is its tail plus either zero or one.
    // Its Boolean transfer is constant 0, constant 1, or copies the prior bit.
    // Scan for the last non-copy operation, encoding index plus value in a tag.
    __shared__ unsigned tags[128];
    unsigned thread=threadIdx.x;
    unsigned i=blockIdx.x*128+thread;
    unsigned tag=0;
    if(i<chunks) {
        unsigned long long previous=i==0 ? 0:tails[i-1];
        unsigned long long threshold=thresholds[i];
        if(threshold<=previous) tag=2*i+3;
        else if(i==0 || threshold>previous+1) tag=2*i+2;
    }
    tags[thread]=tag;
    __syncthreads();
    for(unsigned distance=1;distance<128;distance*=2) {
        unsigned from=thread<distance ? 0:tags[thread-distance];
        __syncthreads();
        tag=max(tag,from);
        tags[thread]=tag;
        __syncthreads();
    }
    if(i<chunks) local_flags[i]=tag;
    if(thread==127) last_flags[blockIdx.x]=tag;
}

extern "C" __global__ void carry_groups(unsigned *last_flags,unsigned groups) {
    // At most one short serial pass per 128*64 base digits.
    unsigned preceding=0;
    for(unsigned i=0;i<groups;++i) {
        unsigned tag=last_flags[i];
        last_flags[i]=preceding;
        preceding=max(preceding,tag);
    }
}

extern "C" __global__ void carry_group_scan(const unsigned *last_flags,unsigned *prefix,
                                           unsigned *tile_maxima,unsigned groups) {
    __shared__ unsigned tags[128];
    unsigned lane=threadIdx.x;
    unsigned i=blockIdx.x*128+lane;
    unsigned tag=i<groups ? last_flags[i]:0;
    tags[lane]=tag;
    __syncthreads();
    for(unsigned offset=1;offset<128;offset*=2) {
        unsigned prior=lane>=offset ? tags[lane-offset]:0;
        __syncthreads();
        tag=max(tag,prior);
        tags[lane]=tag;
        __syncthreads();
    }
    if(i<groups) prefix[i]=lane==0 ? 0:tags[lane-1];
    if(lane==127) tile_maxima[blockIdx.x]=tag;
}

extern "C" __global__ void carry_group_join(unsigned *last_flags,const unsigned *prefix,
                                           const unsigned *tile_maxima,unsigned groups) {
    __shared__ unsigned prior;
    if(threadIdx.x==0) {
        unsigned tag=0;
        // The largest supported NTT has at most 64 tiles of 128 groups.
        for(unsigned i=0;i<blockIdx.x;++i) tag=max(tag,tile_maxima[i]);
        prior=tag;
    }
    __syncthreads();
    unsigned group=blockIdx.x*128+threadIdx.x;
    if(group<groups) last_flags[group]=max(prior,prefix[group]);
}

extern "C" __global__ void carry_fix(unsigned short *digits,const unsigned long long *tails,
                                     const unsigned *flags,const unsigned *group_flags,unsigned count,
                                     unsigned *status) {
    unsigned chunk=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned start=chunk*CARRY_TILE;
    if(start>=count) return;
    unsigned end=min(start+CARRY_TILE,count);
    unsigned previous=chunk==0 ? 0:chunk-1;
    unsigned prior_tag=flags[previous];
    if(prior_tag==0) prior_tag=group_flags[previous/128];
    unsigned long long carry=chunk==0 ? 0:tails[previous]+(prior_tag&1);
    for(unsigned i=start;i<end && carry!=0;++i) {
        unsigned long long value=carry+digits[i];
        digits[i]=(unsigned short)value;
        carry=value>>16;
    }
    if(end==count) *status=(unsigned)(tails[chunk]+carry!=0);
}
