constexpr unsigned P1=2013265921u, P2=1811939329u;
constexpr unsigned TILE=1024, CARRY_TILE=64;

template<unsigned P> __device__ unsigned mont(unsigned a,unsigned b) {
    constexpr unsigned NEG_INV = P == P1 ? 0x77ffffffu : 0x6bffffffu;
    unsigned lo=a*b;
    unsigned q=lo*NEG_INV;
    unsigned t=__umulhi(a,b)+__umulhi(q,P)+(lo!=0);
    return t>=P ? t-P : t;
}
template<unsigned P> __device__ unsigned sum(unsigned a,unsigned b) {
    unsigned s=a+b;
    return s>=P ? s-P : s;
}
template<unsigned P> __device__ unsigned difference(unsigned a,unsigned b) {
    return a>=b ? a-b : a+P-b;
}
template<unsigned P> __device__ unsigned power(unsigned a,unsigned e) {
    unsigned value=P==P1 ? 0xffffffeu : 0x27fffffeu;
    for (;e;e>>=1) {
        if (e&1) value=mont<P>(value,a);
        a=mont<P>(a,a);
    }
    return value;
}

template<unsigned P> __device__ void fill_roots(unsigned *roots,unsigned half,unsigned root) {
    __shared__ unsigned scale;
    if (threadIdx.x==0) scale=power<P>(root,blockIdx.x*blockDim.x);
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    __syncthreads();
    if (i<half) roots[i]=mont<P>(scale,power<P>(root,threadIdx.x));
}

extern "C" __global__ void roots(unsigned *tables,unsigned half,
                                 unsigned f1,unsigned f2,unsigned r1,unsigned r2) {
    unsigned *out=tables+blockIdx.y*half;
    if ((blockIdx.y&1)==0) fill_roots<P1>(out,half,blockIdx.y<2 ? f1:r1);
    else fill_roots<P2>(out,half,blockIdx.y<2 ? f2:r2);
}

extern "C" __global__ void load_digits(const unsigned char *a,const unsigned char *b,
                                       unsigned len_a,unsigned len_b,unsigned *values,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const unsigned char *src=blockIdx.y<2 ? a:b;
    unsigned len=blockIdx.y<2 ? len_a:len_b;
    unsigned at=2*i;
    unsigned digit=at<len ? src[at]:0;
    if(at+1<len) digit|=(unsigned)src[at+1]<<8;
    values[blockIdx.y*n+i]=(blockIdx.y&1)==0 ? mont<P1>(digit,0x45dddde3u)
                                             : mont<P2>(digit,0x392f6852u);
}

template<unsigned P,bool INVERSE> __device__ void butterfly(unsigned &a,unsigned &b,unsigned w) {
    unsigned left=a;
    if(INVERSE) {
        unsigned right=mont<P>(b,w);
        a=sum<P>(left,right);
        b=difference<P>(left,right);
    } else {
        unsigned right=b;
        a=sum<P>(left,right);
        b=mont<P>(difference<P>(left,right),w);
    }
}
template<unsigned P,bool INVERSE> __device__ void global_stage(
    unsigned *values,const unsigned *table,unsigned n,unsigned half,unsigned k) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n/2) return;
    unsigned j=i&(half-1);
    unsigned left=2*(i-j)+j;
    butterfly<P,INVERSE>(values[left],values[left+half],table[j<<k]);
}
extern "C" __global__ void forward_stage(unsigned *values,const unsigned *tw,unsigned n,unsigned h,unsigned k) {
    unsigned *v=values+blockIdx.y*n;
    const unsigned *table=tw+(blockIdx.y&1)*(n/2);
    if((blockIdx.y&1)==0) global_stage<P1,false>(v,table,n,h,k);
    else global_stage<P2,false>(v,table,n,h,k);
}
extern "C" __global__ void inverse_stage(unsigned *values,const unsigned *tw,unsigned n,unsigned h,unsigned k) {
    unsigned *v=values+blockIdx.y*n;
    const unsigned *table=tw+(2+blockIdx.y)*(n/2);
    if(blockIdx.y==0) global_stage<P1,true>(v,table,n,h,k);
    else global_stage<P2,true>(v,table,n,h,k);
}

template<unsigned P,bool INVERSE> __device__ void local_stages(
    unsigned *out,const unsigned *rhs,const unsigned *table,unsigned n,unsigned tile,unsigned stride_log) {
    __shared__ unsigned data[TILE];
    unsigned tile_at=blockIdx.x*tile;
    for(unsigned i=threadIdx.x;i<tile;i+=blockDim.x) {
        unsigned v=out[tile_at+i];
        data[i]=INVERSE ? mont<P>(v,rhs[tile_at+i]) : v;
    }
    __syncthreads();
    for(unsigned h=INVERSE ? 1:tile/2; h>0 && h<tile; h=INVERSE ? h*2:h/2) {
        unsigned k=__clz(h)-__clz(tile/2)+stride_log;
        for(unsigned i=threadIdx.x;i<tile/2;i+=blockDim.x) {
            unsigned j=i&(h-1);
            unsigned left=2*(i-j)+j;
            butterfly<P,INVERSE>(data[left],data[left+h],table[j<<k]);
        }
        __syncthreads();
    }
    for(unsigned i=threadIdx.x;i<tile;i+=blockDim.x) out[tile_at+i]=data[i];
}
extern "C" __global__ void forward_local(unsigned *values,const unsigned *tw,unsigned n,unsigned tile,unsigned log) {
    unsigned *v=values+blockIdx.y*n;
    const unsigned *table=tw+(blockIdx.y&1)*(n/2);
    if((blockIdx.y&1)==0) local_stages<P1,false>(v,v,table,n,tile,log);
    else local_stages<P2,false>(v,v,table,n,tile,log);
}
extern "C" __global__ void inverse_local(unsigned *values,const unsigned *tw,unsigned n,unsigned tile,unsigned log) {
    unsigned *v=values+blockIdx.y*n;
    const unsigned *table=tw+(2+blockIdx.y)*(n/2);
    if(blockIdx.y==0) local_stages<P1,true>(v,v+2*n,table,n,tile,log);
    else local_stages<P2,true>(v,v+2*n,table,n,tile,log);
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
