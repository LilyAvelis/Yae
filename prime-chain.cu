
constexpr Word CHAIN_BASIS = 64;
constexpr Word DIVISION = 0x80000000u;

extern "C" __global__ void chain_partial(
    const Word* operations, Word count, const Word* factors,
    const Word* coordinates, int* partials
) {
    __shared__ int powers[CHAIN_BASIS];
    if (threadIdx.x < CHAIN_BASIS) powers[threadIdx.x] = 0;
    __syncthreads();
    for (Word i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        const Word op = operations[i];
        const Word* row = factors + (op & ~DIVISION) * FACTOR_SLOTS;
        for (Word slot = 0; slot < FACTOR_SLOTS && row[slot]; ++slot) {
            const Word word = row[slot];
            const Word p = word & DIVISION ? word & 0xffffu : word;
            const int exponent = word & DIVISION ? (word >> 16) & 31u : 1;
            atomicAdd(&powers[coordinates[p]], op & DIVISION ? -exponent : exponent);
        }
    }
    __syncthreads();
    if (threadIdx.x < CHAIN_BASIS) partials[blockIdx.x * CHAIN_BASIS + threadIdx.x] = powers[threadIdx.x];
}

extern "C" __global__ void chain_finish(
    const int* partials, Word blocks, const Word* primes, Wide* result
) {
    __shared__ Wide values[CHAIN_BASIS];
    const Word lane = threadIdx.x;
    int exponent = 0;
    for (Word i = 0; i < blocks; ++i) exponent += partials[i * CHAIN_BASIS + lane];
    const Wide prime = primes[lane];
    Wide value = exponent < 0 ? 0 : 1;
    for (int i = 0; i < exponent && value; ++i) {
        value = __umul64hi(value, prime) ? 0 : value * prime;
    }
    values[lane] = value;
    __syncthreads();
    for (Word stride = CHAIN_BASIS / 2; stride; stride /= 2) {
        if (lane < stride) {
            const Wide other = values[lane + stride];
            values[lane] = __umul64hi(values[lane], other) ? 0 : values[lane] * other;
        }
        __syncthreads();
    }
    if (lane == 0) *result = values[0];
}

// In the short fixture each four-op group divides exactly within u64.
// Reassociate across those independent groups and reduce ordinary integers.
extern "C" __global__ void chain_word_partial(
    const Word* operations, Word groups, const Word* catalog, Wide* partials
) {
    __shared__ Wide products[256];
    Wide local = 1;
    for (Word i = blockIdx.x * blockDim.x + threadIdx.x; i < groups; i += blockDim.x * gridDim.x) {
        const Word* ops = operations + i * 4;
        const Wide numerator = static_cast<Wide>(catalog[ops[0]]) * catalog[ops[1]];
        const Wide denominator = static_cast<Wide>(catalog[ops[2] & ~DIVISION]) * catalog[ops[3] & ~DIVISION];
        local *= numerator / denominator;
    }
    products[threadIdx.x] = local;
    __syncthreads();
    for (Word stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) products[threadIdx.x] *= products[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = products[0];
}

extern "C" __global__ void chain_word_finish(
    const Wide* partials, Word blocks, const Word* operations, Word groups, const Word* catalog,
    Wide* result
) {
    __shared__ Wide products[256];
    Wide local = 1;
    for (Word i = threadIdx.x; i < blocks; i += blockDim.x) local *= partials[i];
    products[threadIdx.x] = local;
    __syncthreads();
    for (Word stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) products[threadIdx.x] *= products[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = products[0] * catalog[operations[4 * groups]];
}
// Signed occurrence histogram of catalog IDs. A division decreases the count;
// no divisibility-at-each-step assumption is made, so rationals remain exact
// as signed exponent vectors. Each operation references an existing catalog ID.
extern "C" __global__ void chain_hist_clear(int* histogram, Word entries) {
    Word i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<entries)histogram[i]=0;
}
extern "C" __global__ void chain_hist_u32(const Word* operations, Word count, int* histogram) {
    Word i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) { Word op=operations[i]; atomicAdd(histogram+(op&0x7fffffffu),(op&0x80000000u)?-1:1); }
}
// Two little-endian bytes per operation: 15-bit catalog index + division bit.
extern "C" __global__ void chain_hist_u16(const unsigned char* operations, Word count, int* histogram) {
    Word i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        Word op=Word(operations[2ull*i])|(Word(operations[2ull*i+1])<<8);
        atomicAdd(histogram+(op&0x7fffu),(op&0x8000u)?-1:1);
    }
}
extern "C" __global__ void chain_hist_reduce(const int* histogram,const unsigned char* factors,
                                               Word entries,long long* output) {
    Word p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=64)return;
    long long total=0;
    for(Word i=0;i<entries;++i)total+=(long long)histogram[i]*factors[(unsigned long long)i*64+p];
    output[p]=total;
}
// 7-bit catalog index + high division bit, one byte per operation.
extern "C" __global__ void chain_hist_u8(const unsigned char* operations, Word count, int* histogram) {
    Word i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) { Word op=operations[i]; atomicAdd(histogram+(op&0x7fu),(op&0x80u)?-1:1); }
}
