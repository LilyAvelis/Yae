// Input validation on the host bounds sum(abs(c_k)*k) by INT64_MAX.
// Every sum below, including any block suffix, obeys that bound.
extern "C" __global__ void factorial_atlas_sparse(
        const unsigned *arguments,const long long *counts,unsigned terms,
        const unsigned *primes,unsigned prime_count,long long *out) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=prime_count) return;
    unsigned prime=primes[i];
    long long exponent=0;
    for (unsigned term=0;term<terms;++term) {
        unsigned n=arguments[term]/prime;
        unsigned order=0;
        while (n) {
            order+=n;
            n/=prime;
        }
        exponent+=counts[term]*(long long)order;
    }
    out[i]=exponent;
}

extern "C" __global__ void factorial_atlas_suffix(
        const long long *histogram,unsigned len,long long *suffix,long long *block_sums) {
    __shared__ long long scan[128];
    unsigned lane=threadIdx.x;
    unsigned i=blockIdx.x*blockDim.x+lane;
    long long value=i<len ? histogram[i]:0;
    scan[lane]=value;
    __syncthreads();
    for (unsigned width=1;width<blockDim.x;width*=2) {
        long long right=lane+width<blockDim.x ? scan[lane+width]:0;
        __syncthreads();
        value+=right;
        scan[lane]=value;
        __syncthreads();
    }
    if (i<len) suffix[i]=value;
    if (lane==0) block_sums[blockIdx.x]=value;
}

extern "C" __global__ void factorial_atlas_suffix_blocks(long long *sums,unsigned blocks) {
    if (threadIdx.x!=0) return;
    long long next=0;
    for (unsigned i=blocks;i!=0;) {
        --i;
        long long current=sums[i];
        sums[i]=next;
        next+=current;
    }
}

extern "C" __global__ void factorial_atlas_dense(
        const long long *suffix,const long long *block_sums,unsigned max_k,
        const unsigned *primes,unsigned prime_count,long long *out) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=prime_count) return;
    unsigned prime=primes[i];
    long long exponent=0;
    for (unsigned q=prime;q<=max_k;) {
        for (unsigned long long j=q;j<=max_k;j+=q) {
            exponent+=suffix[j]+block_sums[j/128];
        }
        if (q>max_k/prime) break;
        q*=prime;
    }
    out[i]=exponent;
}
