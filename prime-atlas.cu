using Word = unsigned int;
using Wide = unsigned long long;
using Prime = unsigned short;

constexpr Word WARP = 32;
constexpr Word ALL_LANES = 0xffffffffu;
constexpr Word FACTOR_SLOTS = 9;

struct Divisor {
    Word prime;
    Word reciprocal;
};

__device__ Word divide_by(Word n, Divisor divisor) {
    // floor(2^32 / p) makes the high product exact or one too small.
    const Word quotient = __umulhi(n, divisor.reciprocal);
    return quotient + (n - quotient * divisor.prime >= divisor.prime);
}

__device__ bool is_divisible(Word n, Divisor divisor) {
    return divide_by(n, divisor) * divisor.prime == n;
}

extern "C" __global__ void prime_block_reduce(
    const Word* inputs, Word* results, Word count, const Divisor* divisors, Word prime_count
) {
    const Word row = blockIdx.x;
    if (row >= count) return;
    const Word n = inputs[row];
    bool found = false;
    for (Word base = 0; base < prime_count; base += blockDim.x) {
        const Word lower = divisors[base].prime;
        if (lower * lower > n) break;
        const Word idx = base + threadIdx.x;
        bool divides = false;
        if (idx < prime_count) {
            const Divisor d = divisors[idx];
            divides = d.prime * d.prime <= n && is_divisible(n, d);
        }
        found = __syncthreads_or(divides);
        if (found) break;
    }
    if (threadIdx.x == 0) results[row] = n > 1 && !found;
}

extern "C" __global__ void prime_warp_reciprocal(
    const Word* inputs, Word* results, Word count, const Divisor* divisors, Word prime_count
) {
    const Word thread = blockIdx.x * blockDim.x + threadIdx.x;
    const Word row = thread / WARP;
    const Word lane = thread % WARP;
    if (row >= count) return;
    const Word n = inputs[row];
    bool found = false;
    for (Word base = 0; base < prime_count; base += WARP) {
        const Word lower = divisors[base].prime;
        if (lower * lower > n) break;
        const Word idx = base + lane;
        bool divides = false;
        if (idx < prime_count) {
            const Divisor d = divisors[idx];
            divides = d.prime * d.prime <= n && is_divisible(n, d);
        }
        found = __any_sync(ALL_LANES, divides);
        if (found) break;
    }
    if (lane == 0) results[row] = n > 1 && !found;
}

extern "C" __global__ void prime_warp(
    const Word* inputs, Word* results, Word count, const Prime* primes, Word prime_count, Word stop_early
) {
    const Word thread = blockIdx.x * blockDim.x + threadIdx.x;
    const Word row = thread / WARP;
    const Word lane = thread % WARP;
    if (row >= count) return;
    const Word n = inputs[row];
    bool found = false;
    for (Word base = 0; base < prime_count; base += WARP) {
        const Word lower = primes[base];
        if (lower * lower > n) break;
        const Word idx = base + lane;
        bool divides = false;
        if (idx < prime_count) {
            const Word p = primes[idx];
            divides = p * p <= n && n % p == 0;
        }
        found |= __any_sync(ALL_LANES, divides);
        if (stop_early && found) break;
    }
    if (lane == 0) results[row] = n > 1 && !found;
}

extern "C" __global__ void prime_poll(
    const Word* inputs, Word* results, const Prime* primes, Word prime_count
) {
    const Word row = blockIdx.x;
    const Word n = inputs[row];
    __shared__ Word found;
    if (threadIdx.x == 0) found = 0;
    __syncthreads();
    for (Word idx = threadIdx.x, round = 0; idx < prime_count; idx += blockDim.x, ++round) {
        if (round % 4 == 0 && atomicAdd(&found, 0u)) break;
        const Word p = primes[idx];
        if (p * p > n) break;
        if (n % p == 0) {
            atomicOr(&found, 1u);
            break;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) results[row] = n > 1 && !found;
}

template<bool RECIPROCAL>
__device__ Word mod_mul(Word x, Word y, Word n, Wide reciprocal) {
    const Wide product = static_cast<Wide>(x) * y;
    if constexpr (!RECIPROCAL) return product % n;
    const Wide quotient = __umul64hi(product, reciprocal);
    // q is exact or one too small, so remainder < 2*n fits in Word.
    const Word remainder = product - quotient * n;
    return remainder >= n ? remainder - n : remainder;
}

template<bool RECIPROCAL>
__device__ Word mod_pow(Word power, Word exponent, Word n, Wide reciprocal) {
    Word value = 1;
    while (exponent) {
        if (exponent & 1) value = mod_mul<RECIPROCAL>(value, power, n, reciprocal);
        power = mod_mul<RECIPROCAL>(power, power, n, reciprocal);
        exponent >>= 1;
    }
    return value;
}

template<bool RECIPROCAL>
__device__ bool miller_rabin(Word n) {
    if (n < 2) return false;
    const Word small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (Word p : small) {
        if (n % p == 0) return n == p;
    }
    const Word stages = __ffs(n - 1) - 1;
    const Word odd = (n - 1) >> stages;
    // n is odd and > 1 here, so it cannot divide 2^64.
    const Wide reciprocal = RECIPROCAL ? ~Wide{0} / n : 0;
    const Word witnesses[] = {2, 7, 61};
    for (Word a : witnesses) {
        if (a % n == 0) continue;
        Word value = mod_pow<RECIPROCAL>(a % n, odd, n, reciprocal);
        if (value == 1 || value == n - 1) continue;
        for (Word i = 1; i < stages && value != n - 1; ++i) {
            value = mod_mul<RECIPROCAL>(value, value, n, reciprocal);
        }
        if (value != n - 1) return false;
    }
    return true;
}

extern "C" __global__ void prime_miller_rabin(const Word* inputs, Word* results, Word count) {
    const Word row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < count) results[row] = miller_rabin<false>(inputs[row]);
}

extern "C" __global__ void prime_miller_reciprocal(const Word* inputs, Word* results, Word count) {
    const Word row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < count) results[row] = miller_rabin<true>(inputs[row]);
}

extern "C" __global__ void factor_warp(
    const Word* inputs, Wide* results, Word count, const Prime* primes, Word prime_count
) {
    const Word thread = blockIdx.x * blockDim.x + threadIdx.x;
    const Word row = thread / WARP;
    const Word lane = thread % WARP;
    if (row >= count) return;
    const Word n = inputs[row];
    Wide* slots = results + row * FACTOR_SLOTS;
    if (lane < FACTOR_SLOTS) slots[lane] = 0;
    __syncwarp();

    Word used = 0;
    Word residual = n;
    for (Word base = 0; base < prime_count; base += WARP) {
        const Word lower = primes[base];
        if (lower * lower > n) break;
        const Word idx = base + lane;
        Word p = 0;
        Word power = 1;
        Word exponent = 0;
        if (idx < prime_count) {
            p = primes[idx];
            if (p * p <= n) {
                Word copy = n;
                while (copy % p == 0) {
                    copy /= p;
                    power *= p;
                    ++exponent;
                }
            }
        }
        const Word matches = __ballot_sync(ALL_LANES, exponent != 0);
        if (exponent) {
            const Word earlier = __popc(matches & ((1u << lane) - 1u));
            slots[used + earlier] = (static_cast<Wide>(p) << 32) | exponent;
        }
        used += __popc(matches);
        for (Word remaining = matches; remaining; remaining &= remaining - 1) {
            const Word divisor_power = __shfl_sync(ALL_LANES, power, __ffs(remaining) - 1);
            if (lane == 0) residual /= divisor_power;
        }
    }
    if (lane == 0 && residual > 1) {
        slots[used] = (static_cast<Wide>(residual) << 32) | 1;
    }
}

__device__ Word compact_factor(Word p, Word exponent) {
    // For an exponent >= 2, p fits in 16 bits in the positive int32 domain.
    return exponent == 1 ? p : 0x80000000u | (exponent << 16) | p;
}

template<class Slot>
__device__ Slot factor_slot(Word p, Word exponent);

template<> __device__ Wide factor_slot<Wide>(Word p, Word exponent) {
    return (static_cast<Wide>(p) << 32) | exponent;
}

template<> __device__ Word factor_slot<Word>(Word p, Word exponent) {
    return compact_factor(p, exponent);
}

template<class Slot>
__device__ void factor_reciprocal(
    const Word* inputs, Slot* results, Word count, const Divisor* divisors, Word prime_count
) {
    const Word thread = blockIdx.x * blockDim.x + threadIdx.x;
    const Word row = thread / WARP;
    const Word lane = thread % WARP;
    if (row >= count) return;
    const Word n = inputs[row];
    Slot* slots = results + row * FACTOR_SLOTS;
    Word used = 0;
    Word residual = n;
    for (Word base = 0; base < prime_count; base += WARP) {
        const Word bound = __shfl_sync(ALL_LANES, residual, 0);
        const Word lower = divisors[base].prime;
        if (lower * lower > bound) break;
        const Word idx = base + lane;
        Divisor d{};
        Word exponent = 0;
        if (idx < prime_count) {
            d = divisors[idx];
            if (d.prime * d.prime <= bound) {
                Word copy = bound;
                for (Word quotient = divide_by(copy, d); quotient * d.prime == copy;
                     quotient = divide_by(copy, d)) {
                    copy = quotient;
                    ++exponent;
                }
            }
        }
        const Word matches = __ballot_sync(ALL_LANES, exponent != 0);
        if (exponent) {
            const Word earlier = __popc(matches & ((1u << lane) - 1u));
            slots[used + earlier] = factor_slot<Slot>(d.prime, exponent);
        }
        used += __popc(matches);
        for (Word remaining = matches; remaining; remaining &= remaining - 1) {
            const Word source = __ffs(remaining) - 1;
            const Divisor divisor{__shfl_sync(ALL_LANES, d.prime, source),
                                  __shfl_sync(ALL_LANES, d.reciprocal, source)};
            const Word e = __shfl_sync(ALL_LANES, exponent, source);
            if (lane == 0) {
                for (Word i = 0; i < e; ++i) residual = divide_by(residual, divisor);
            }
        }
    }
    if (lane == 0 && residual > 1) {
        slots[used] = factor_slot<Slot>(residual, 1);
    }
    const Word filled = used + (__shfl_sync(ALL_LANES, residual, 0) > 1);
    if (lane >= filled && lane < FACTOR_SLOTS) slots[lane] = 0;
}

extern "C" __global__ void factor_warp_reciprocal(
    const Word* inputs, Wide* results, Word count, const Divisor* divisors, Word prime_count
) {
    factor_reciprocal(inputs, results, count, divisors, prime_count);
}

extern "C" __global__ void factor_warp_compact(
    const Word* inputs, Word* results, Word count, const Divisor* divisors, Word prime_count
) {
    factor_reciprocal(inputs, results, count, divisors, prime_count);
}
