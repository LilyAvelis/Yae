// Concatenated after galagern.cu. The table executor shares the DAO parser.
// A single stream orders preparation, the fused scan, and optional validation.
namespace galagern_table {
constexpr unsigned groups = 256;
constexpr unsigned words = groups * 2;
constexpr unsigned mismatch = 7;

__device__ galagern::Status read_plan(
    const unsigned char *packet, unsigned width, unsigned &threshold,
    unsigned &output_words
) {
    using namespace galagern;
    Instruction instructions[MAX_OPERATIONS];
    unsigned count = 0;
    const unsigned length = unsigned(packet[0]) | (unsigned(packet[1]) << 8);
    const Status status = parse(packet + 2, length, instructions, count);
    if (status != Ok) return status;
    if (count != 3 || instructions[0].opcode != TableLookup ||
        instructions[1].opcode != TableFilter) return Syntax;
    for (unsigned i = 0; i < count; ++i) {
        if (instructions[i].input.length || instructions[i].output.length) return Syntax;
    }
    if (width == 2 && instructions[2].opcode == TableCount) output_words = 1;
    else if (width == 4 && instructions[2].opcode == TableGroup) output_words = words;
    else return Syntax;
    threshold = instructions[1].ticks;
    return Ok;
}
}

extern "C" __global__ void galagern_table_prepare(
    const unsigned char *packet, unsigned *plan, unsigned long long *out, unsigned width
) {
    for (unsigned i = threadIdx.x; i < galagern_table::words; i += blockDim.x) out[i] = 0;
    if (threadIdx.x == 0) {
        unsigned threshold = 0, output_words = 0;
        plan[0] = galagern_table::read_plan(packet, width, threshold, output_words);
        plan[1] = threshold;
        plan[2] = output_words;
    }
}

extern "C" __global__ void galagern_table_run(
    const unsigned *plan, const unsigned *facts, unsigned rows, unsigned width,
    const unsigned *dim, unsigned dim_size, unsigned long long *out
) {
    if (plan[0] != galagern::Ok) return;
    const unsigned offset = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    const unsigned threshold = plan[1];
    if (width == 2) {
        __shared__ unsigned warp_counts[32];
        const unsigned lane = threadIdx.x & 31;
        const unsigned warp = threadIdx.x >> 5;
        unsigned count = 0;
        for (unsigned row = offset; row < rows; row += stride) {
            const uint2 fact = reinterpret_cast<const uint2 *>(facts)[row];
            count += fact.x < dim_size && (dim[fact.x] & 256) != 0 && fact.y >= threshold;
        }
        for (int step = 16; step; step /= 2) count += __shfl_down_sync(~0U, count, step);
        if (lane == 0) warp_counts[warp] = count;
        __syncthreads();
        if (warp == 0) {
            count = lane < (blockDim.x >> 5) ? warp_counts[lane] : 0;
            for (int step = 16; step; step /= 2) count += __shfl_down_sync(~0U, count, step);
            if (lane == 0 && count) atomicAdd(out, (unsigned long long)count);
        }
        return;
    }

    __shared__ unsigned counts[galagern_table::groups];
    __shared__ unsigned long long sums[galagern_table::groups];
    for (unsigned i = threadIdx.x; i < galagern_table::groups; i += blockDim.x) {
        counts[i] = 0;
        sums[i] = 0;
    }
    __syncthreads();
    for (unsigned row = offset; row < rows; row += stride) {
        const uint4 fact = reinterpret_cast<const uint4 *>(facts)[row];
        if (fact.x >= dim_size || fact.y < threshold || !(fact.z & 1)) continue;
        const unsigned attribute = dim[fact.x];
        if (!(attribute & 256)) continue;
        const unsigned group = attribute & 255;
        atomicAdd(counts + group, 1U);
        atomicAdd(sums + group, (unsigned long long)fact.w);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < galagern_table::groups; i += blockDim.x) {
        if (counts[i]) {
            atomicAdd(out + 2 * i, (unsigned long long)counts[i]);
            atomicAdd(out + 2 * i + 1, sums[i]);
        }
    }
}

extern "C" __global__ void galagern_table_validate(
    const unsigned *plan, const unsigned long long *out, const unsigned long long *expected,
    unsigned *status
) {
    if (plan[0] != galagern::Ok) {
        *status = plan[0];
        return;
    }
    for (unsigned i = 0; i < galagern_table::words; ++i) {
        if (out[i] != expected[i]) {
            *status = galagern_table::mismatch;
            return;
        }
    }
    *status = galagern::Ok;
}
