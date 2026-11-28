// One warp produces one 32-token mask with coalesced token reads.
extern "C" __global__ void word_match_masks(const unsigned* tokens, unsigned length,
                                            unsigned needle, unsigned* masks) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned lane = threadIdx.x & 31u;
    unsigned word = index / 32u;
    unsigned words = length / 32u + (length % 32u != 0u);
    bool match = index < length && tokens[index] == needle;
    unsigned mask = __ballot_sync(0xffffffffu, match);
    if (lane == 0 && word < words) masks[word] = mask;
}
