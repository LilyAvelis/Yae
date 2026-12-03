using ForestWord = unsigned int;

extern "C" __global__ void forest_exponents_init(
    const ForestWord* spf, ForestWord* exponents, ForestWord count
) {
    const ForestWord p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p > count) return;
    ForestWord exponent = 0;
    if (p >= 2 && spf[p] == p) {
        for (ForestWord q = count / p; q; q /= p) exponent += q;
    }
    exponents[static_cast<unsigned long long>(blockIdx.y) * (count + 1) + p] = exponent;
}

extern "C" __global__ void forest_exponents_seed(
    const ForestWord* factorial, ForestWord* exponents, ForestWord count
) {
    const ForestWord p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p > count) return;
    exponents[static_cast<unsigned long long>(blockIdx.y) * (count + 1) + p] = factorial[p];
}

extern "C" __global__ void forest_exponents_subtract(
    const ForestWord* sizes, const ForestWord* spf, ForestWord* exponents, ForestWord count
) {
    const ForestWord i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    ForestWord value = sizes[static_cast<unsigned long long>(blockIdx.y) * count + i];
    if (value < 2) return;
    // Equal subtree sizes often occur next to each other in a DFS-ordered tree.
    const unsigned peers = __match_any_sync(__activemask(), value);
    if (threadIdx.x % warpSize != __ffs(peers) - 1) return;
    const ForestWord copies = __popc(peers);
    ForestWord* row = exponents + static_cast<unsigned long long>(blockIdx.y) * (count + 1);
    while (value > 1) {
        const ForestWord p = spf[value];
        ForestWord exponent = 0;
        do {
            value /= p;
            ++exponent;
        } while (value > 1 && spf[value] == p);
        atomicSub(row + p, copies * exponent);
    }
}
