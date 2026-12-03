using Word = unsigned;
constexpr unsigned tile = 256;

extern "C" __global__ void pack_index(const int* values, unsigned n, unsigned words,
                                     Word* index) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned w = i / 32;
    if (w >= words) return;
    Word value = i < n ? Word(values[i]) ^ 0x80000000u : 0;
    const unsigned base = (w / tile) * (32 * tile) + w % tile;
    for (unsigned bit = 0; bit < 32; ++bit) {
        Word plane = __ballot_sync(0xffffffff, i < n && (value & (1u << bit)) != 0);
        if (threadIdx.x % 32 == 0) index[base + bit * tile] = plane;
    }
}

// After each bit the state compares the prefix of bits processed so far.
__device__ Word compare_bit(Word state, Word plane, Word limit, unsigned bit) {
    return (limit & (1u << bit)) ? (~plane | state) : (~plane & state);
}

struct RangePair {
    Word first;
    Word second;
};

__device__ RangePair evaluate_ranges(const Word* index, unsigned w, const int* limits) {
    const Word* plane = index + (w / tile) * 32 * tile + w % tile;
    Word low0 = Word(limits[0]) ^ 0x80000000u, hi0 = Word(limits[1]) ^ 0x80000000u;
    Word low1 = Word(limits[2]) ^ 0x80000000u, hi1 = Word(limits[3]) ^ 0x80000000u;
    Word lt0 = 0, le0 = ~0u, lt1 = 0, le1 = ~0u;
    for (unsigned bit = 0; bit < 32; ++bit) {
        Word column = plane[bit * tile];
        lt0 = compare_bit(lt0, column, low0, bit);
        le0 = compare_bit(le0, column, hi0, bit);
        lt1 = compare_bit(lt1, column, low1, bit);
        le1 = compare_bit(le1, column, hi1, bit);
    }
    return {~lt0 & le0, ~lt1 & le1};
}

__device__ Word valid_bits(unsigned w, unsigned words, unsigned n) {
    return (w + 1 == words && n % 32) ? (1u << (n % 32)) - 1 : ~0u;
}

__device__ Word combine(Word a0, Word a1, Word b0, Word b1, Word region) {
    return ((a0 & b0) | a1) & ~b1 & region;
}

extern "C" __global__ void make_ranges(const Word* a, const Word* b, unsigned words, unsigned n,
                                      const int* bounds, Word* output) {
    unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= words) return;
    unsigned col = blockIdx.y;
    RangePair ranges = evaluate_ranges(col == 0 ? a : b, w, bounds + col * 4);
    Word valid = valid_bits(w, words, n);
    output[(2 * col) * words + w] = ranges.first & valid;
    output[(2 * col + 1) * words + w] = ranges.second & valid;
}

extern "C" __global__ void combine_ranges(const Word* ranges, const Word* region,
                                         unsigned words, Word* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    Word a = ranges[i], b = ranges[words + i];
    Word c = ranges[words * 2 + i], d = ranges[words * 3 + i];
    output[i] = combine(a, b, c, d, region[i]);
}

__device__ bool in_range(int value, const int* bound) {
    return value >= bound[0] && value <= bound[1];
}

extern "C" __global__ void scan_ranges(const int* a, const int* b, const Word* region,
                                      const int* bounds, unsigned n, Word* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = false;
    if (i < n) {
        int x = a[i], y = b[i];
        keep = ((in_range(x, bounds) && in_range(y, bounds + 4)) || in_range(x, bounds + 2))
            && !in_range(y, bounds + 6) && ((region[i / 32] >> (i % 32)) & 1u);
    }
    Word mask = __ballot_sync(0xffffffff, keep);
    if (threadIdx.x % 32 == 0 && i < n) output[i / 32] = mask;
}

// Exclusive prefix within 256 threads. Every caller participates, including
// lanes outside the logical range with a zero contribution.
__device__ unsigned block_prefix(unsigned value) {
    __shared__ unsigned warp_totals[8];
    unsigned lane = threadIdx.x % 32;
    unsigned warp = threadIdx.x / 32;
    unsigned inclusive = value;
    for (int step = 1; step < 32; step *= 2) {
        unsigned previous = __shfl_up_sync(0xffffffff, inclusive, step);
        if (lane >= step) inclusive += previous;
    }
    if (lane == 31) warp_totals[warp] = inclusive;
    __syncthreads();
    unsigned prefix = inclusive - value;
    for (unsigned k = 0; k < warp; ++k) prefix += warp_totals[k];
    return prefix;
}

extern "C" __global__ void count_tiles(const Word* mask, unsigned words, unsigned* counts) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned hits = i < words ? __popc(mask[i]) : 0;
    unsigned prefix = block_prefix(hits);
    if (threadIdx.x == 255) counts[blockIdx.x] = prefix + hits;
}

// Evaluate both columns and count directly from registers. Only tile counts
// leave this kernel. The final reduction is shared with the staged path.
extern "C" __global__ void count_ranges_fused(const Word* a, const Word* b, const Word* region,
                                             const int* bounds, unsigned words, unsigned n,
                                             unsigned* counts) {
    unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned hits = 0;
    if (w < words) {
        RangePair x = evaluate_ranges(a, w, bounds);
        RangePair y = evaluate_ranges(b, w, bounds + 4);
        Word mask = combine(x.first, x.second, y.first, y.second, region[w]);
        hits = __popc(mask & valid_bits(w, words, n));
    }
    unsigned prefix = block_prefix(hits);
    if (threadIdx.x == 255) counts[blockIdx.x] = prefix + hits;
}

extern "C" __global__ void finish_tiles(const unsigned* counts, unsigned tiles, unsigned compact,
                                       unsigned* offsets, unsigned* total) {
    unsigned stride = (tiles + 255) / 256;
    unsigned lo = threadIdx.x * stride;
    unsigned hi = min(lo + stride, tiles);
    unsigned hits = 0;
    for (unsigned i = lo; i < hi; ++i) hits += counts[i];
    unsigned prefix = block_prefix(hits);
    if (compact) {
        for (unsigned i = lo; i < hi; ++i) {
            offsets[i] = prefix;
            prefix += counts[i];
        }
    }
    if (threadIdx.x == 255) *total = compact ? prefix : prefix + hits;
}

extern "C" __global__ void scatter_positions(const Word* mask, unsigned words,
                                            const unsigned* offsets, unsigned* positions) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    Word bits = i < words ? mask[i] : 0;
    unsigned index = offsets[blockIdx.x] + block_prefix(__popc(bits));
    while (bits != 0) {
        positions[index++] = i * 32 + __ffs(bits) - 1;
        bits &= bits - 1;
    }
}
