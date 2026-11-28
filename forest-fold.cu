// Combine the first four product levels in one pass. Each leaf is an
// unsigned word stored as up to two radix-2^16 digits.
constexpr unsigned FOLD_LEAVES = 16;

extern "C" __global__ void forest_fold_leaves(
    const unsigned* values, const unsigned* lengths, unsigned* out, unsigned* out_lengths,
    unsigned leafcap, unsigned batch
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned groups = leafcap / FOLD_LEAVES;
    if (i >= groups * batch) return;
    const unsigned row = i / groups;
    const unsigned group = i % groups;
    const unsigned first = row * leafcap + group * FOLD_LEAVES;
    unsigned words[FOLD_LEAVES];
    words[0] = 1;
    unsigned used = 1;
    bool present = false;
    for (unsigned k = 0; k < FOLD_LEAVES; ++k) {
        const unsigned len = lengths[first + k];
        if (!len) break; // both producers pack nonempty leaves before the padding
        const unsigned offset = (first + k) * 2;
        const unsigned factor = values[offset] | (len == 2 ? values[offset + 1] << 16 : 0);
        present = true;
        unsigned long long carry = 0;
        for (unsigned j = 0; j < used; ++j) {
            carry += static_cast<unsigned long long>(words[j]) * factor;
            words[j] = static_cast<unsigned>(carry);
            carry >>= 32;
        }
        if (carry) words[used++] = static_cast<unsigned>(carry);
    }
    unsigned size = 0;
    if (present) {
        size = 2 * used - ((words[used - 1] >> 16) == 0);
        for (unsigned j = 0; j < used; ++j) {
            out[2 * (first + j)] = words[j] & 65535u;
            out[2 * (first + j) + 1] = words[j] >> 16;
        }
    }
    out_lengths[row * leafcap + group] = size;
}

extern "C" __global__ void forest_count_ntt_pairs(
    const unsigned* lengths, unsigned leafcap, unsigned groups, unsigned batch, unsigned* count
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups * batch) return;
    const unsigned row = i / groups;
    const unsigned at = row * leafcap + 2 * (i % groups);
    if (lengths[at] && lengths[at + 1]) atomicAdd(count, 1u);
}
