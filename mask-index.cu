using Word = unsigned long long;

extern "C" __global__ void build_numeric_masks(const unsigned* field, unsigned cells,
                                               unsigned words, const unsigned* colors, Word* masks) {
    __shared__ unsigned halves[8];
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned warp = threadIdx.x / 32;
    unsigned lane = threadIdx.x % 32;
    unsigned value = i < cells ? field[i] : 0;
    for (unsigned color = 0; color < 6; ++color) {
        unsigned bits = __ballot_sync(0xffffffff, i < cells && value == colors[color]);
        if (lane == 0) halves[warp] = bits;
        __syncthreads();
        if (lane == 0 && warp % 2 == 0 && i / 64 < words) {
            masks[(size_t)color * words + i / 64] =
                (Word)halves[warp] | ((Word)halves[warp + 1] << 32);
        }
        __syncthreads();
    }
}

__device__ Word block_sum(Word count) {
    __shared__ Word warps[8];
    unsigned lane = threadIdx.x % 32;
    unsigned warp = threadIdx.x / 32;
    for (int step = 16; step; step /= 2) count += __shfl_down_sync(0xffffffff, count, step);
    if (lane == 0) warps[warp] = count;
    __syncthreads();
    if (warp == 0) {
        count = lane < 8 ? warps[lane] : 0;
        for (int step = 16; step; step /= 2) count += __shfl_down_sync(0xffffffff, count, step);
    }
    return count;
}

extern "C" __global__ void field_count(const unsigned* values, const Word* areas,
                                      const uint4* query, unsigned words, unsigned cells, Word* partial) {
    uint4 q = query[blockIdx.y];
    const Word* area = areas + (size_t)q.z * words;
    Word count = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < cells; i += gridDim.x * blockDim.x) {
        bool in_area = q.z == 0 || ((area[i / 64] >> (i % 64)) & 1) != 0;
        count += (values[i] == q.x) & in_area;
    }
    count = block_sum(count);
    if (threadIdx.x == 0) partial[blockIdx.y * gridDim.x + blockIdx.x] = count;
}

extern "C" __global__ void mask_count(const Word* masks, const Word* areas,
                                     const uint4* query, unsigned words, unsigned cells, Word* partial) {
    uint4 q = query[blockIdx.y];
    const Word* left = masks + (size_t)q.x * words;
    const Word* right = masks + (size_t)q.y * words;
    Word count = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        Word bits = right[i];
        if (q.w != 0) {
            Word next = i + 1 < words ? right[i + 1] : 0;
            bits = (bits >> 1) | (next << 63);
        }
        Word hits = left[i] & bits;
        if (q.z != 0xffffffff) hits &= areas[(size_t)q.z * words + i];
        if (i + 1 == words && cells % 64 != 0) hits &= (1ULL << (cells % 64)) - 1;
        count += __popcll(hits);
    }
    count = block_sum(count);
    if (threadIdx.x == 0) partial[blockIdx.y * gridDim.x + blockIdx.x] = count;
}

extern "C" __global__ void finish_counts(const Word* partial, unsigned groups, Word* out) {
    Word count = threadIdx.x < groups ? partial[blockIdx.x * groups + threadIdx.x] : 0;
    count = block_sum(count);
    if (threadIdx.x == 0) out[blockIdx.x] = count;
}

extern "C" __global__ void triangle_counts(const Word* forward, const uint2* edges,
                                          unsigned edge_count, unsigned words, Word* partial) {
    unsigned warp = threadIdx.x / 32;
    unsigned lane = threadIdx.x % 32;
    Word count = 0;
    for (unsigned e = blockIdx.x * 8 + warp; e < edge_count; e += gridDim.x * 8) {
        uint2 edge = edges[e];
        const Word* u = forward + (size_t)edge.x * words;
        const Word* v = forward + (size_t)edge.y * words;
        for (unsigned w = lane; w < words; w += 32) count += __popcll(u[w] & v[w]);
    }
    count = block_sum(count);
    if (threadIdx.x == 0) partial[blockIdx.x] = count;
}
// Each query is [length, eight mask-row indices]; valid[0..8) has one
// start-position bitmap per phrase length. Queries and counts remain ordered.
extern "C" __global__ void phrase_diverse_count(const Word* masks,const Word* valid,
        const unsigned* queries,unsigned words,unsigned cells,Word* partial) {
    const unsigned* q=queries+(size_t)blockIdx.y*9;
    unsigned len=q[0]; Word count=0;
    for(unsigned w=blockIdx.x*blockDim.x+threadIdx.x; w<words; w+=gridDim.x*blockDim.x) {
        Word hits=valid[(size_t)(len-1)*words+w];
        for(unsigned j=0;j<len;++j) {
            const Word* row=masks+(size_t)q[j+1]*words;
            Word bits=row[w];
            if(j)bits=(bits>>j)|((w+1<words?row[w+1]:0)<<(64-j));
            hits &= bits;
        }
        if(w+1==words && cells%64)hits &= (1ULL<<(cells%64))-1;
        count+=__popcll(hits);
    }
    count=block_sum(count);
    if(threadIdx.x==0)partial[blockIdx.y*gridDim.x+blockIdx.x]=count;
}
