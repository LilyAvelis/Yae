using Word = unsigned;
constexpr Word INF = ~0u;
constexpr Word MAX_N = 1024;

// One block per bundle. A queue entry carries all newly arrived source bits.
extern "C" __global__ void csr_frontier(const Word* offsets, const Word* edges,
                                         const Word* sources, Word n, Word jobs,
                                         Word bundle, Word* distances, Word* stats,
                                         Word instrument) {
    __shared__ Word seen[MAX_N], masks[2][MAX_N], queue[2][MAX_N];
    __shared__ Word count[2], edge_reads, logical_reads;
    Word lane = threadIdx.x, start = blockIdx.x * bundle;
    Word live = min(bundle, jobs - start);
    Word* out = distances + start * n;
    for (Word i = lane; i < live * n; i += blockDim.x) out[i] = INF;
    for (Word i = lane; i < n; i += blockDim.x) {
        seen[i] = 0;
        masks[0][i] = 0;
        masks[1][i] = 0;
    }
    __syncthreads();
    if (lane == 0) {
        count[0] = count[1] = edge_reads = logical_reads = 0;
        for (Word b = 0; b < live; ++b) {
            Word v = sources[start + b], bit = 1u << b;
            if (seen[v] == 0) queue[0][count[0]++] = v;
            seen[v] |= bit;
            masks[0][v] |= bit;
            out[b * n + v] = 0;
        }
    }
    __syncthreads();
    Word slot = 0, level = 0;
    while (count[slot] != 0) {
        Word next = slot ^ 1u;
        for (Word i = lane; i < count[slot]; i += blockDim.x) {
            Word v = queue[slot][i];
            Word bits = masks[slot][v];
            masks[slot][v] = 0;
            Word lo = offsets[v], hi = offsets[v + 1];
            if (instrument) {
                atomicAdd(&edge_reads, hi - lo);
                atomicAdd(&logical_reads, (hi - lo) * __popc(bits));
            }
            for (Word e = lo; e < hi; ++e) {
                Word u = edges[e];
                Word fresh = bits & ~atomicOr(&seen[u], bits);
                if (fresh == 0) continue;
                if (atomicOr(&masks[next][u], fresh) == 0)
                    queue[next][atomicAdd(&count[next], 1u)] = u;
                for (; fresh; fresh &= fresh - 1)
                    out[(__ffs(fresh) - 1) * n + u] = level + 1;
            }
        }
        __syncthreads();
        if (lane == 0) count[slot] = 0;
        __syncthreads();
        slot = next;
        ++level;
    }
    if (instrument && lane == 0) {
        stats[2 * blockIdx.x] = edge_reads;
        stats[2 * blockIdx.x + 1] = logical_reads;
    }
}

extern "C" __global__ void shifted_rows(const Word* index, const Word* sources,
                                         Word n, Word jobs, Word* output) {
    Word i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * jobs) return;
    Word v = i % n, s = sources[i / n];
    output[i] = index[v >= s ? v - s : v + n - s];
}

// Establish coordinates for a union of undirected paths from their endpoints.
// The fixture supplies symmetric, simple CSR. A branching graph or cycle fails.
extern "C" __global__ void path_index(const Word* offsets, const Word* edges, Word n,
                                       Word* position, Word* component, Word* status) {
    *status = 1;
    for (Word v = 0; v < n; ++v) {
        if (offsets[v + 1] - offsets[v] > 2) return;
        component[v] = INF;
    }
    for (Word root = 0; root < n; ++root) {
        if (component[root] != INF || offsets[root + 1] - offsets[root] > 1) continue;
        Word prior = INF, v = root, index = 0;
        while (v != INF) {
            if (component[v] != INF) return;
            position[v] = index++;
            component[v] = root;
            Word next = INF;
            for (Word e = offsets[v]; e < offsets[v + 1]; ++e)
                if (edges[e] != prior) next = edges[e];
            prior = v;
            v = next;
        }
    }
    for (Word v = 0; v < n; ++v) if (component[v] == INF) return;
    *status = 0;
}

extern "C" __global__ void coordinate_rows(const Word* position, const Word* component,
                                            const Word* sources, Word n, Word jobs,
                                            const Word* status, Word* output) {
    Word i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * jobs) return;
    Word v = i % n, s = sources[i / n];
    output[i] = *status || component[s] != component[v] ? INF
        : max(position[s], position[v]) - min(position[s], position[v]);
}

extern "C" __global__ void empty_query() {}
