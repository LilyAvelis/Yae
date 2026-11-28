// Plain integer factors use the same product tree as the prime path, after
// cancelling factors with the same value in the two sides of the hook formula.
extern "C" __global__ void forest_hist_clear(unsigned *hist, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) hist[(1ull + n) * blockIdx.y + i] = 0;
}

extern "C" __global__ void forest_hist_count(const unsigned *sizes, unsigned *hist, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned size = sizes[(unsigned long long)n * blockIdx.y + i];
    unsigned *row = hist + (1ull + n) * blockIdx.y;
    if (size == 0 || size > n) {
        atomicOr(row, 1u);
    } else if (size > 1) {
        atomicAdd(row + size, 1u);
    }
}

__device__ bool forest_emit_plain(
    unsigned word, unsigned *values, unsigned *lengths, unsigned cap, unsigned &used
) {
    if (used == cap) return false;
    const unsigned high = word >> 16;
    values[2ull * used] = word & 0xffffu;
    values[2ull * used + 1] = high;
    lengths[used++] = high ? 2 : 1;
    return true;
}

extern "C" __global__ void forest_plain_leaves(
    const unsigned *hist, unsigned n, unsigned *values, unsigned *lengths,
    unsigned leafcap, unsigned *scratch_status, unsigned batch
) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) return;
    hist += (1ull + n) * row;
    const unsigned long long offset = (unsigned long long)leafcap * row;
    values += 2ull * offset;
    lengths += offset;
    unsigned used = 0;
    unsigned status = leafcap ? (hist[0] ? BAD_INPUT : OK) : CAPACITY;
    unsigned word = 1;
    if (status == OK) {
        for (unsigned i = 1; i < n; ++i) {
            const unsigned factor = i + 1;
            if (hist[factor] != 0) continue;
            if (word > MAX_WORD / factor) {
                if (!forest_emit_plain(word, values, lengths, leafcap, used)) {
                    status = CAPACITY;
                    break;
                }
                word = 1;
            }
            word *= factor;
        }
        if (status == OK && word > 1 && !forest_emit_plain(word, values, lengths, leafcap, used)) {
            status = CAPACITY;
        }
    }
    if (status != OK) used = 0;
    for (unsigned leaf = used; leaf < leafcap; ++leaf) {
        values[2ull * leaf] = values[2ull * leaf + 1] = 0;
        lengths[leaf] = 0;
    }
    scratch_status[row] = status;
}

__device__ unsigned forest_divide_duplicates(
    const unsigned *hist, unsigned n, unsigned *out, unsigned &used
) {
    unsigned word = 1;
    for (unsigned i = 1; i < n; ++i) {
        const unsigned size = i + 1;
        const unsigned limit = MAX_WORD / size;
        for (unsigned copy = 1; copy < hist[size]; ++copy) {
            if (word > limit) {
                const unsigned status = divide_word(out, used, word);
                if (status != OK) return status;
                word = 1;
            }
            word *= size;
        }
    }
    return word > 1 ? divide_word(out, used, word) : OK;
}

extern "C" __global__ void forest_plain_divide(
    const unsigned *hist, unsigned n, unsigned *out, unsigned capacity, unsigned *meta
) {
    if (threadIdx.x != 0) return;
    hist += (1ull + n) * blockIdx.x;
    out += (unsigned long long)capacity * blockIdx.x;
    meta += 2ull * blockIdx.x;
    if (meta[1] != OK) return;

    const unsigned initial = meta[0];
    unsigned used = initial;
    unsigned status = BAD_INPUT;
    if (!hist[0] && used != 0 && used <= capacity && out[used - 1] != 0) {
        status = forest_divide_duplicates(hist, n, out, used);
    }
    if (status != OK) used = 0;
    for (unsigned i = used; i < (initial < capacity ? initial : capacity); ++i) out[i] = 0;
    meta[0] = used;
    meta[1] = status;
}
