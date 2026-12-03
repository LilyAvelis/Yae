using Word = unsigned int;
using Wide = unsigned long long;

constexpr Word BLOCK = 256;
constexpr Word MOD = 998244353;

__device__ Word index(Word i, Word pitch) {
    return (i / BLOCK) * pitch + i % BLOCK;
}

__device__ Word global_thread() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

extern "C" __global__ void shift_or(
    const Word* source, Word* next, const Word* weights, Word words,
    Word pitch, Word span, Word rounds, Word round, Word bits, Word jobs
) {
    const Word item = global_thread();
    if (item >= words * jobs) return;
    const Word job = item / words;
    const Word word = item % words;
    const Word offset = job * span;
    const Word shift = weights[job * rounds + round];
    const Word skip = shift / 32;
    const Word remainder = shift % 32;
    Word value = source[offset + index(word, pitch)];
    if (word >= skip) {
        const Word base = word - skip;
        value |= source[offset + index(base, pitch)] << remainder;
        if (base && remainder) {
            value |= source[offset + index(base - 1, pitch)] >> (32 - remainder);
        }
    }
    if (word == words - 1 && bits % 32) value &= (1u << (bits % 32)) - 1;
    next[offset + index(word, pitch)] = value;
}

extern "C" __global__ void mask_bytes(
    const unsigned char* a, const unsigned char* b, unsigned char* output, Word bits
) {
    const Word i = global_thread();
    if (i >= bits) return;
    output[i] = a[i] & b[i];
    output[bits + i] = a[i] | b[i];
    output[2 * bits + i] = a[i] ^ b[i];
}

extern "C" __global__ void mask_words(
    const Word* a, const Word* b, Word* output, Word words, Word pitch, Word span, Word ops
) {
    const Word i = global_thread();
    if (i >= words) return;
    const Word at = index(i, pitch);
    output[at] = a[at] & b[at];
    if (ops > 1) {
        output[span + at] = a[at] | b[at];
        output[2 * span + at] = a[at] ^ b[at];
    }
}

__device__ void reduce_count(Word count, Word* shared, Word* result) {
    shared[threadIdx.x] = count;
    __syncthreads();
    for (Word stride = BLOCK / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    if (!threadIdx.x) result[blockIdx.x] = shared[0];
}

extern "C" __global__ void count_words(const Word* words, Word* counts, Word count, Word pitch) {
    __shared__ Word shared[BLOCK];
    const Word i = global_thread();
    reduce_count(i < count ? __popc(words[index(i, pitch)]) : 0, shared, counts);
}

extern "C" __global__ void count_and(
    const Word* a, const Word* b, Word* counts, Word words, Word pitch
) {
    __shared__ Word shared[BLOCK];
    const Word i = global_thread();
    Word count = 0;
    if (i < words) {
        const Word at = index(i, pitch);
        count = __popc(a[at] & b[at]);
    }
    reduce_count(count, shared, counts);
}

extern "C" __global__ void pair_histogram(
    const Word* a, const Word* b, Word* output, Word a_len, Word b_len, Word pitch
) {
    const Word i = global_thread();
    if (i < a_len * b_len) {
        const Word sum = a[i / b_len] + b[i % b_len];
        atomicAdd(output + index(sum, pitch), 1u);
    }
}

extern "C" __global__ void school_product(
    const Word* a, const Word* b, Word* output, Word a_len, Word b_len
) {
    const Word i = global_thread();
    if (i >= a_len + b_len - 1) return;
    const Word first = i < b_len ? 0 : i - (b_len - 1);
    const Word last = i < a_len ? i : a_len - 1;
    Word sum = 0;
    for (Word j = first; j <= last; ++j) {
        sum = (sum + static_cast<Wide>(a[j]) * b[i - j]) % MOD;
    }
    output[i] = sum;
}

extern "C" __global__ void ntt_reorder(
    const Word* source, Word* target, Word n, Word log_n, Word pitch
) {
    const Word i = global_thread();
    if (i < n) {
        const Word reversed = log_n ? __brev(i) >> (32 - log_n) : 0;
        target[index(i, pitch)] = source[index(reversed, pitch)];
    }
}

extern "C" __global__ void ntt_stage(
    Word* values, const Word* roots, Word n, Word half, Word pitch
) {
    const Word i = global_thread();
    if (i >= n / 2) return;
    const Word offset = i % half;
    const Word j = i / half * (2 * half) + offset;
    const Word x = index(j, pitch);
    const Word y = index(j + half, pitch);
    const Word left = values[x];
    const Word right = static_cast<Wide>(values[y]) * roots[offset * (n / (2 * half))] % MOD;
    const Word sum = left + right;
    values[x] = sum >= MOD ? sum - MOD : sum;
    values[y] = left >= right ? left - right : left + MOD - right;
}

extern "C" __global__ void ntt_pointwise(const Word* a, const Word* b, Word* out, Word n, Word pitch) {
    const Word i = global_thread();
    if (i < n) {
        const Word at = index(i, pitch);
        out[at] = static_cast<Wide>(a[at]) * b[at] % MOD;
    }
}

extern "C" __global__ void ntt_scale(Word* values, Word n, Word scale, Word pitch) {
    const Word i = global_thread();
    if (i < n) {
        const Word at = index(i, pitch);
        values[at] = static_cast<Wide>(values[at]) * scale % MOD;
    }
}

extern "C" __global__ void mark_composite(
    const Word* primes, Word* output, Wide start, Word bits, Word words, Word len, Word pitch
) {
    __shared__ Word composite[BLOCK];
    const Word lane = threadIdx.x;
    const Word word = blockIdx.x * BLOCK + lane;
    composite[lane] = 0;
    __syncthreads();

    const Word first_bit = blockIdx.x * BLOCK * 32;
    const Word remaining = bits - first_bit;
    const Word segment_bits = remaining < BLOCK * 32 ? remaining : BLOCK * 32;
    const Wide low = start + 2ull * first_bit;
    const Wide high = low + 2ull * (segment_bits - 1);
    for (Word i = lane; i < len; i += BLOCK) {
        const Wide p = primes[i];
        if (p * p > high) break;
        const Wide multiple = (low / p + (low % p != 0)) * p;
        Wide first = multiple > p * p ? multiple : p * p;
        if ((first & 1) == 0) first += p;
        for (Wide value = first; value <= high; value += 2 * p) {
            const Word bit = (value - low) / 2;
            atomicOr(composite + bit / 32, 1u << (bit % 32));
        }
    }
    __syncthreads();
    if (word < words) {
        Word mask = ~composite[lane];
        if (start == 1 && !word) mask &= ~1u;
        if (word == words - 1 && bits % 32) mask &= (1u << (bits % 32)) - 1;
        output[index(word, pitch)] = mask;
    }
}
// Only words up to each job's prefix-sum bound are live. Both ping-pong
// buffers start zeroed, and newly exposed source words are treated as zero.
extern "C" __global__ void shift_or_active(
    const Word* source, Word* next, const Word* weights, const Word* bounds,
    Word words, Word pitch, Word span, Word rounds, Word round, Word bits,
    Word jobs, Word launch_words
) {
    const Word item=global_thread();
    if(item>=launch_words*jobs)return;
    const Word job=item/launch_words, word=item%launch_words;
    const Word at=(job*rounds+round)*2u;
    const Word previous=bounds[at], active=bounds[at+1u];
    if(word>=active)return;
    const Word offset=job*span;
    const Word shift=weights[job*rounds+round];
    const Word skip=shift/32u, remainder=shift%32u;
    Word value=word<previous?source[offset+index(word,pitch)]:0u;
    if(word>=skip) {
        const Word base=word-skip;
        if(base<previous)value|=source[offset+index(base,pitch)]<<remainder;
        if(base && remainder && base-1u<previous)
            value|=source[offset+index(base-1u,pitch)]>>(32u-remainder);
    }
    if(word==words-1u && bits%32u)value&=(1u<<(bits%32u))-1u;
    next[offset+index(word,pitch)]=value;
}
// Batch the independent forward transforms into one launch per stage.
extern "C" __global__ void ntt_reorder_pair(
    const Word* a, const Word* b, Word* out_a, Word* out_b,
    Word n, Word log_n, Word pitch
) {
    const Word i=global_thread();
    if(i>=n)return;
    const Word reversed=log_n ? __brev(i)>>(32-log_n) : 0;
    const Word* source=blockIdx.y ? b : a;
    Word* target=blockIdx.y ? out_b : out_a;
    target[index(i,pitch)]=source[index(reversed,pitch)];
}
extern "C" __global__ void ntt_stage_pair(
    Word* a, Word* b, const Word* roots, Word n, Word half, Word pitch
) {
    const Word i=global_thread();
    if(i>=n/2)return;
    Word* values=blockIdx.y ? b : a;
    const Word offset=i%half, j=i/half*(2*half)+offset;
    const Word x=index(j,pitch), y=index(j+half,pitch);
    const Word left=values[x];
    const Word right=static_cast<Wide>(values[y])*roots[offset*(n/(2*half))]%MOD;
    const Word sum=left+right;
    values[x]=sum>=MOD?sum-MOD:sum;
    values[y]=left>=right?left-right:left+MOD-right;
}
