#ifndef YAE_NTT_COMMON
#define YAE_NTT_COMMON
constexpr unsigned P1=2013265921u, P2=1811939329u;
constexpr unsigned TILE=1024;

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

#endif
