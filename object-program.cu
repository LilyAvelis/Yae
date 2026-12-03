// Appended after object-link.cu. Object and rule IDs are 1-based, whereas
// patching produces zero-based state and rule indices. The two summary words
// report link/rule errors and the presence of cross-tile edges.
constexpr unsigned BadRule = 16;
constexpr unsigned PROGRAM_TILE = 256;
constexpr unsigned MISSING_SLOT = ~0U;
constexpr unsigned PACKED_RULE_SHIFT = 24;
constexpr unsigned PACKED_LEFT_MASK = (1U << PACKED_RULE_SHIFT) - 1U;

extern "C" __global__ void program_clear_dense(
    unsigned *slots, unsigned *summary, unsigned capacity
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < capacity) slots[i] = MISSING_SLOT;
    if (i == 0) summary[0] = summary[1] = 0;
}

extern "C" __global__ void program_index_dense(
    const uint4 *objects, unsigned *slots, unsigned *summary,
    unsigned count, unsigned capacity
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned id = objects[i].x;
    if (id == 0 || id > capacity) {
        atomicOr(summary, static_cast<unsigned>(BadSymbol));
    } else if (atomicCAS(slots + id - 1, MISSING_SLOT, i) != MISSING_SLOT) {
        atomicOr(summary, static_cast<unsigned>(Duplicate));
    }
}

__device__ unsigned program_resolve(const unsigned *slots, unsigned id, unsigned capacity) {
    return id != 0 && id <= capacity ? slots[id - 1] : MISSING_SLOT;
}

__device__ unsigned program_resolve(const unsigned long long *table, unsigned id, unsigned mask) {
    return resolve(table, id, mask);
}

__device__ void program_store_link(uint4 *link, unsigned left, unsigned right, unsigned rule) {
    *link = make_uint4(left, right, rule, 0);
}

__device__ void program_store_link(uint2 *link, unsigned left, unsigned right, unsigned rule) {
    *link = make_uint2(left | (rule << PACKED_RULE_SHIFT), right);
}

template <typename Index, typename Link>
__device__ void program_patch(
    const uint4 *objects, const uint4 *rules, const Index *index, Link *linked,
    unsigned *summary, unsigned count, unsigned range, unsigned rule_count
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned errors = 0;
    bool cross = false;
    if (i < count) {
        const uint4 object = objects[i];
        const unsigned left = program_resolve(index, object.y, range);
        const unsigned right = program_resolve(index, object.z, range);
        if (left >= count || right >= count) errors |= Unresolved;
        if (object.w == 0 || object.w > rule_count) errors |= BadRule;
        const unsigned tile = i / PROGRAM_TILE;
        cross = (left < count && left / PROGRAM_TILE != tile)
             || (right < count && right / PROGRAM_TILE != tile);
        if (errors) {
            program_store_link(linked + i, 0, 0, 0);
        } else {
            program_store_link(linked + i, left, right, object.w - 1);
        }
    }

    // Validate the whole rule dictionary, including unused entries.
    const unsigned stride = gridDim.x * blockDim.x;
    for (unsigned long long rule = i; rule < rule_count; rule += stride) {
        const uint4 definition = rules[rule];
        if (definition.x > 3) errors |= BadOpcode;
        if (definition.w != 0) errors |= BadRule;
    }

    // Tail lanes contribute false, with every lane reaching this barrier.
    const bool block_cross = __syncthreads_or(cross);
    if (threadIdx.x == 0 && block_cross) atomicOr(summary + 1, 1u);

    const unsigned active = __activemask();
    const unsigned warp_errors = __reduce_or_sync(active, errors);
    const unsigned leader = static_cast<unsigned>(__ffs(active) - 1);
    if ((threadIdx.x & 31) == leader && warp_errors) atomicOr(summary, warp_errors);
}

extern "C" __global__ void program_patch_dense(
    const uint4 *objects, const uint4 *rules, const unsigned *slots, uint4 *linked,
    unsigned *summary, unsigned count, unsigned capacity, unsigned rule_count
) {
    program_patch(objects, rules, slots, linked, summary, count, capacity, rule_count);
}

extern "C" __global__ void program_patch_dense_packed(
    const uint4 *objects, const uint4 *rules, const unsigned *slots, uint2 *linked,
    unsigned *summary, unsigned count, unsigned capacity, unsigned rule_count
) {
    // Host precondition: count <= 2^24 and rule_count <= 256.
    program_patch(objects, rules, slots, linked, summary, count, capacity, rule_count);
}

extern "C" __global__ void program_patch_hash(
    const uint4 *objects, const uint4 *rules, const unsigned long long *table, uint4 *linked,
    unsigned *summary, unsigned count, unsigned mask, unsigned rule_count
) {
    program_patch(objects, rules, table, linked, summary, count, mask, rule_count);
}

__device__ __forceinline__ unsigned program_step(uint4 rule, unsigned a, unsigned b, unsigned v) {
    switch (rule.x) {
        case 0:
            return a + b + rule.y;
        case 1: {
            const unsigned value = v + a * rule.y - b;
            return __funnelshift_l(value, value, rule.z & 31u);
        }
        case 2:
            return a >= rule.y ? b + rule.z : v ^ rule.z;
        case 3:
            return (a & rule.y) != 0 ? v + b : a ^ b ^ rule.z;
    }
    return 0;  // A validated link never reaches this case.
}

extern "C" __global__ void program_tick(
    const uint4 *linked, const uint4 *rules, const unsigned *prev, unsigned *next,
    const unsigned *summary, unsigned count
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || summary[0] != 0) return;
    const uint4 link = linked[i];
    next[i] = program_step(rules[link.z], prev[link.x], prev[link.y], prev[i]);
}

extern "C" __global__ void program_tick_packed(
    const uint2 *packed, const uint4 *rules, const unsigned *prev, unsigned *next,
    const unsigned *summary, unsigned count
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || summary[0] != 0) return;
    const uint2 link = packed[i];
    const unsigned left = link.x & PACKED_LEFT_MASK;
    const unsigned rule = link.x >> PACKED_RULE_SHIFT;
    next[i] = program_step(rules[rule], prev[left], prev[link.y], prev[i]);
}

extern "C" __global__ void program_tiled(
    const uint4 *linked, const uint4 *rules, const unsigned *seeds, unsigned *result,
    const unsigned *summary, unsigned count, unsigned ticks
) {
    // Exactly one 256-thread block per tile. Errors or a cross-tile edge
    // disable this execution path for the entire launch.
    if (blockDim.x != PROGRAM_TILE || summary[0] != 0 || summary[1] != 0) return;
    __shared__ unsigned fields[2][PROGRAM_TILE];
    const unsigned lane = threadIdx.x;
    const unsigned i = blockIdx.x * PROGRAM_TILE + lane;
    const bool live = i < count;
    const uint4 link = live ? linked[i] : make_uint4(0, 0, 0, 0);
    const uint4 rule = live ? rules[link.z] : make_uint4(0, 0, 0, 0);
    const unsigned left = link.x & (PROGRAM_TILE - 1);
    const unsigned right = link.y & (PROGRAM_TILE - 1);
    unsigned *prev = fields[0];
    unsigned *next = fields[1];
    prev[lane] = live ? seeds[i] : 0;
    __syncthreads();
    for (unsigned tick = 0; tick < ticks; ++tick) {
        if (live) next[lane] = program_step(rule, prev[left], prev[right], prev[lane]);
        // Tail lanes reach every barrier. Valid imports from live objects
        // point only to live lanes of the same tile.
        __syncthreads();
        unsigned *swap = prev;
        prev = next;
        next = swap;
    }
    if (live) result[i] = prev[lane];
}
