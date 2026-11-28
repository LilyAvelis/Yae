// Forest input contract: vertices are in depth-first preorder; every parent
// precedes its child and each root has parent UINT_MAX. Consequently a vertex's
// subtree is a contiguous interval. Its first later non-descendant has either
// parent < vertex or is a root.
//
// The host sets base to the smallest power of two >= count, allocates 2*base
// unsigned words for tree, and launches:
//   forest_init(parents, tree, count, base) over base threads;
//   forest_build(tree, start, base) over start threads for start=base/2,...,1;
//   forest_hooks(tree, sizes, count, base) over count threads.
// Same-stream kernel ordering supplies synchronization between levels.
// Use grid.y=batch for all kernels; each forest has count vertices and its own
// 2*base-word tree. count=0 is handled by the host. Require base <= 2^30.

extern "C" __global__ void forest_init(const unsigned* parents, unsigned* tree,
                                        unsigned count, unsigned base) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= base) return;
    parents += (unsigned long long)blockIdx.y * count;
    tree += (unsigned long long)blockIdx.y * (2ull * base);
    unsigned value = 0xffffffffu;
    if (i < count) {
        unsigned parent = parents[i];
        value = parent == 0xffffffffu ? 0u : parent + 1u;
    }
    tree[base + i] = value;
}

extern "C" __global__ void forest_build(unsigned* tree, unsigned start, unsigned base) {
    unsigned offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= start) return;
    tree += (unsigned long long)blockIdx.y * (2ull * base);
    unsigned i = start + offset;
    unsigned left = tree[i * 2u], right = tree[i * 2u + 1u];
    tree[i] = left < right ? left : right;
}

extern "C" __global__ void forest_hooks(const unsigned* tree, unsigned* sizes,
                                         unsigned count, unsigned base) {
    unsigned vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex >= count) return;
    tree += (unsigned long long)blockIdx.y * (2ull * base);
    sizes += (unsigned long long)blockIdx.y * count;
    if (vertex + 1u == count) { sizes[vertex] = 1u; return; }
    // A node with minimum encoded parent <= vertex contains a boundary.
    unsigned node = base + vertex + 1u;
    unsigned end = count;
    while (node > 0u) {
        if (tree[node] <= vertex) {
            while (node < base) {
                node *= 2u;
                if (tree[node] > vertex) ++node;
            }
            end = node - base;
            break;
        }
        while (node > 1u && (node & 1u)) node >>= 1u;
        if (node <= 1u) break;
        ++node;
    }
    sizes[vertex] = end - vertex;
}

// Optimized builder: one 256-thread CTA constructs each complete local tree.
// ABI: forest_init_tiles(parents, tree, count, base), grid=(ceil(base/256),batch),
// block=(256,1,1). For base < 256, the first base lanes cover the whole tree.
extern "C" __global__ void forest_init_tiles(const unsigned* parents, unsigned* tree,
                                              unsigned count, unsigned base) {
    __shared__ unsigned local[512];
    const unsigned lane = threadIdx.x;
    const unsigned width = base < 256u ? base : 256u;
    const unsigned first = blockIdx.x * 256u;
    parents += (unsigned long long)blockIdx.y * count;
    tree += (unsigned long long)blockIdx.y * (2ull * base);
    if (lane < width) {
        unsigned i = first + lane;
        unsigned value = 0xffffffffu;
        if (i < count) {
            unsigned parent = parents[i];
            value = parent == 0xffffffffu ? 0u : parent + 1u;
        }
        local[width + lane] = value;
        tree[base + i] = value;
    }
    __syncthreads();
    for (unsigned level = width / 2u; level > 0u; level >>= 1u) {
        if (lane < level) {
            unsigned index = level + lane;
            unsigned a = local[index * 2u], b = local[index * 2u + 1u];
            unsigned value = a < b ? a : b;
            local[index] = value;
            unsigned root = (base + first) / (width / level);
            tree[root + lane] = value;
        }
        __syncthreads();
    }
}

// Complete the levels above 256-leaf tiles in one CTA per forest.
// ABI: forest_build_top(tree, base), grid=(1,batch), block=(256,1,1).
// Skip this kernel when base <= 256. A kernel launch provides the global
// synchronization between forest_init_tiles and this top-level reduction.
extern "C" __global__ void forest_build_top(unsigned* tree, unsigned base) {
    tree += (unsigned long long)blockIdx.y * (2ull * base);
    for (unsigned start = base / 512u; start > 0u; start >>= 1u) {
        for (unsigned offset = threadIdx.x; offset < start; offset += blockDim.x) {
            unsigned i = start + offset;
            unsigned left = tree[2u * i], right = tree[2u * i + 1u];
            tree[i] = left < right ? left : right;
        }
        __syncthreads();
    }
}
